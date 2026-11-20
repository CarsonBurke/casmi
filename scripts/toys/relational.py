"""Fit and evaluate a two-unknown, two-spectrum identity model on measured formula panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp

from casmi.chem import ELECTRON, MONOISOTOPIC
from casmi.metric import expected_rr
from casmi.usage import Scope, process

ALLOWED = ("enveda-180", "enveda-np-examples", "gnps", "massbank", "pluskal_ms2", "riken")
SIZES = (2, 8)
H = MONOISOTOPIC["H"]
COLS = (
    "local1",
    "local2",
    "local3",
    "tan20",
    "tan40",
    "tan60",
    "score20",
    "score40",
    "score60",
    "direct1",
    "direct2",
    "shift1",
    "shift2",
)


def arr(root, name):
    return np.load(root / (name + ".npy"), mmap_mode="r")


def stable(value):
    return int.from_bytes(hashlib.blake2b(str(value).encode(), digest_size=8).digest(), "little")


def tanimoto(a, b):
    a, b = a[:, None, :], b[None, :, :]
    both = np.bitwise_count(a & b).sum(axis=-1)
    return both / np.maximum(1, np.bitwise_count(a | b).sum(axis=-1))


def series_split(query, fps, mirror):
    # Compile the exact graph on query identities once. Duplicate acquisitions and near-twins stay together.
    mids = query["mol_id"].to_numpy()
    fp = fps[mids]
    adj = np.concatenate([tanimoto(fp[i : i + 32], fp) >= 0.9 for i in range(0, len(mids), 32)])
    for a, b in mirror:
        adj[a, b] = adj[b, a] = True
    for part in query.partition_by("key"):
        ids = part["qid"].to_numpy()
        adj[np.ix_(ids, ids)] = True
    _, groups = connected_components(csr_matrix(adj), directed=False)
    test = np.zeros(len(mids), bool)
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        keys = query[ids]["key"].to_list()
        test[ids] = (query[ids]["pool"] == "np").any() or stable(min(keys)) % 3 == 0
    return test, groups


def align(a, b, delta):
    """Highest weight one-to-one matches at identical ion and neutral-loss mass."""
    x, u = a
    y, v = b
    candidates = []
    for shifted, offset in [(False, 0), (True, delta)]:
        if shifted and abs(delta) < 0.02:
            continue
        lo = np.searchsorted(y, x - offset - 0.02)
        hi = np.searchsorted(y, x - offset + 0.02, side="right")
        for i in np.flatnonzero(hi > lo):
            candidates.extend((u[i] * v[j], i, j, shifted) for j in range(lo[i], hi[i]))
    used_a, used_b, picked = set(), set(), []
    for w, i, j, shifted in sorted(candidates, reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            picked.append((w, i, j, shifted))
    if not picked:
        return np.empty(0), np.empty(0, int), np.empty(0, int), np.empty(0, bool)
    w, i, j, s = zip(*picked, strict=True)
    return np.asarray(w), np.asarray(i), np.asarray(j), np.asarray(s)


class Evidence:
    def __init__(self, data):
        clean = data / "tmp/netseed_20261110/cache/library"
        self.rows, self.off, self.mz, self.w = (arr(clean, n) for n in ("rows", "off", "mz", "w"))
        mol = data / "molstore/corpus"
        self.fo, self.fm, self.fr, self.fi, self.fc = (
            arr(mol, n) for n in ("formula_off", "formula_mass", "frag_off", "frag_formula", "frag_cuts")
        )
        self.status = arr(mol, "status")
        self.peaks = cache(self._peaks)
        self.masses = cache(self._masses)
        self.support = cache(self._support)

    def _peaks(self, row):
        p = int(np.searchsorted(self.rows, row))
        if p >= len(self.rows) or self.rows[p] != row:
            raise ValueError(f"missing cleaned spectrum {row}")
        sl = slice(self.off[p], self.off[p + 1])
        return self.mz[sl].astype(np.float64), self.w[sl].astype(np.float64)

    def _masses(self, mol):
        a, b = self.fo[mol : mol + 2]
        c, d = self.fr[mol : mol + 2]
        cuts = np.full(b - a, 4, dtype=np.int8)
        np.minimum.at(cuts, self.fi[c:d], self.fc[c:d])
        return [np.sort(self.fm[a:b][cuts <= k]) for k in (1, 2, 3)]

    def _support(self, mol, row, sign):
        # Radical H transfer -1, 0 or +1 in addition to gaining/losing a proton.
        x, _ = self.peaks(row)
        target = x[:, None] - (sign + np.array([-1, 0, 1])) * H + sign * ELECTRON
        tol = np.maximum(0.003, x * 30.0e-6)[:, None]
        support = [
            (np.searchsorted(m, target + tol, side="right") > np.searchsorted(m, target - tol)).any(1)
            for m in self.masses(mol)
        ]
        return np.stack(support)

    def side(self, row, candidates, sign):
        x, w = self.peaks(row)
        hits = np.stack([self.support(int(c), row, sign) for c in candidates])
        return (x, w), hits, hits @ (w / w.sum())


def pair_features(left, right, fp, pmz, sign, evidence):
    _, row, a = left
    _, other, b = right
    spec_a, ha, ua = evidence.side(row, a, sign)
    spec_b, hb, ub = evidence.side(other, b, sign)
    w, i, j, s = align(spec_a, spec_b, pmz[row] - pmz[other])
    sim = tanimoto(fp[a], fp[b])
    rel = sim[:, :, None] >= [0.2, 0.4, 0.6]
    joint = []
    for shift in (False, True):
        mask = s == shift
        for cut in (0, 1):
            # Each weight belongs to a specific matched peak pair, not two independent coverages.
            both = (ha[:, cut, :][:, i[mask]] * w[mask]) @ hb[:, cut, :][:, j[mask]].T
            joint.append(both)
    x = np.concatenate(
        [ua[:, None, :] + ub[None, :, :], rel, rel * (w.sum() - 0.5), np.stack(joint, axis=-1)], axis=-1
    )
    return x, sim, float(w.sum()), int(len(w))


def fit(edges, width, columns):
    # Padding gets zero probability. Candidate 0 at either endpoint is the target, never a feature.
    x = np.zeros((len(edges), width, width, len(columns)), dtype=float)
    valid = np.zeros(x.shape[:3], bool)
    for i, e in enumerate(edges):
        u = e["x"][:width, :width, columns]
        a, b = u.shape[:2]
        x[i, :a, :b] = u
        valid[i, :a, :b] = True
    x = x.reshape(len(edges), width * width, -1)
    valid = valid.reshape(len(edges), -1)

    def loss(beta):
        score = np.where(valid, x @ beta, -np.inf)
        norm = logsumexp(score, axis=1)
        p = np.exp(score - norm[:, None])
        penalty = 0.001
        value = (norm - score[:, 0]).mean() + 0.5 * penalty * (beta @ beta)
        grad = ((p[:, None, :] @ x)[:, 0] - x[:, 0]).mean(0) + penalty * beta
        return value, grad

    opt = minimize(
        loss,
        np.zeros(len(columns)),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-13, "maxiter": 500},
    )
    grad = float(np.max(abs(opt.jac)))
    if not opt.success or grad > 2.0e-6:
        raise RuntimeError((opt.message, grad))
    return opt.x, {"iterations": int(opt.nit), "gradient": grad, "loss": float(opt.fun)}


def metric(s):
    tie = np.isclose(s, s[0], atol=1e-10, rtol=0)
    better = int(((s > s[0]) & ~tie).sum())
    return (
        float(expected_rr(np.array(better), np.array(int(tie.sum()) - 1))),
        0.0 if better else 1 / tie.sum(),
    )


def endpoints(joint):
    return [metric(logsumexp(joint, axis=axis)) for axis in (1, 0)]


def w1_scores(path, wanted, keys):
    query_ids = np.array(sorted(wanted), dtype=np.uint32)
    scores = defaultdict(dict)
    table = pq.ParquetFile(path)
    for g in range(table.num_row_groups):
        stat = table.metadata.row_group(g).column(0).statistics
        ids = query_ids[
            np.searchsorted(query_ids, stat.min) : np.searchsorted(query_ids, stat.max, side="right")
        ]
        if not len(ids):
            continue
        frame = pl.from_arrow(
            table.read_row_group(g, columns=["qid", "ik14", "rank_score"], use_threads=False)
        )
        subset = frame.join(
            pl.DataFrame(
                [(q, keys[m]) for q in ids for m in wanted[q]],
                schema={"qid": pl.UInt32, "ik14": pl.String},
                orient="row",
            ),
            on=["qid", "ik14"],
        )
        for q, key, val in subset.iter_rows():
            scores[q][key] = val
    return scores


def run(data, out):
    q = pl.read_parquet(data / "splits/queries.parquet").with_row_index("qid")
    mols = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "key", "formula"])
    assert np.array_equal(mols["mol_id"].to_numpy(), np.arange(mols.height))
    keys = mols["key"].to_numpy()
    mids = q["mol_id"].to_numpy()
    assert np.array_equal(keys[mids], q["key"].to_numpy())
    pools = np.array(q["pool"])
    formula = np.array(q["formula"])
    source = data / "tmp/aligned_20261116/agents/transductive/links_m4.parquet"
    links = pl.read_parquet(source).filter(pl.col("query") < pl.col("neighbour"))
    refmeta = pl.read_parquet(
        data / "library/spectra_store/meta.parquet",
        columns=["mol_id", "lib", "adduct", "precursor_mz", "high_res"],
    )
    refmeta = refmeta.with_row_index("row").filter(
        pl.col("adduct").is_in(["[M+H]+", "[M-H]-"]) & pl.col("lib").is_in(ALLOWED) & pl.col("high_res")
    )
    links = (
        links.join(refmeta.select(q_row="row", lib="lib", adduct="adduct", ma="mol_id"), on="q_row")
        .join(refmeta.select(l_row="row", other_adduct="adduct", mb="mol_id"), on="l_row")
        .filter(pl.col("adduct") == pl.col("other_adduct"))
    )
    assert np.array_equal(links["ma"], mids[links["query"].to_numpy()])
    assert np.array_equal(links["mb"], mids[links["neighbour"].to_numpy()])
    mirror = (
        links.filter((pl.col("score") >= 0.99) & (pl.col("delta").abs() <= 0.01))
        .select("query", "neighbour")
        .unique()
        .rows()
    )
    fp = arr(data / "e2s/isomers/anchors", "fp")
    test, groups = series_split(q, fp, mirror)
    evidence = Evidence(data)
    own = arr(data / "e2s/isomers/anchors", "own")
    flags = arr(data / "e2s/isomers", "flags")

    def popularity(m):
        return -1 if own[m] < 0 else int(bool(flags[own[m]] & 8))

    test_fp = fp[mids[test]]
    blocked = set()
    by_formula = defaultdict(list)
    needed = set(q["formula"])
    for m, _, f in mols.filter(pl.col("formula").is_in(sorted(needed))).iter_rows():
        if evidence.status[m] != 2 and fp[m].any():
            by_formula[f].append(m)
    # Only hash-prioritised options can enter an eight-key panel. Check additional options if the purge removes one.
    for opts in by_formula.values():
        opts.sort(key=lambda m: stable(keys[m]))

    @cache
    def forbidden(m):
        if m not in blocked and (tanimoto(fp[m : m + 1], test_fp) >= 0.9).any():
            blocked.add(m)
        return m in blocked

    def panel(i):
        m = mids[i]
        if evidence.status[m] == 2 or not fp[m].any():
            return []
        others = []
        for x in by_formula[formula[i]]:
            if keys[x] != keys[m] and (test[i] or not forbidden(x)):
                others.append(x)
                if len(others) == 7:
                    break
        return np.asarray([m, *others], int)

    panels = {i: panel(i) for i in range(len(q))}
    owners = {}
    for i, ids in panels.items():
        if len(ids) >= 2:
            assert len(set(keys[ids])) == len(ids)
            owners[i] = ids
    keep = sorted(owners)
    links = links.filter(
        pl.col("query").is_in(keep) & pl.col("neighbour").is_in(keep) & (pl.col("delta").abs() > 0.05)
    ).sort(
        ["score", "matched", "query", "neighbour", "q_row", "l_row"],
        descending=[True, True, False, False, False, False],
    )
    pmz = dict(refmeta.select("row", "precursor_mz").iter_rows())
    chosen, used = [], set()
    for a, b, rowa, rowb, adduct, orig, delta in links.select(
        "query", "neighbour", "q_row", "l_row", "adduct", "score", "delta"
    ).iter_rows():
        if pools[a] != pools[b] or test[a] != test[b] or a in used or b in used or formula[a] == formula[b]:
            continue
        if delta > 0:
            a, b, rowa, rowb = b, a, rowb, rowa
        left, right = (a, rowa, owners[a]), (b, rowb, owners[b])
        sign = 1 if adduct == "[M+H]+" else -1
        x, sim, score, matched = pair_features(left, right, fp, pmz, sign, evidence)
        if abs(score - orig) > 0.002:
            raise ValueError(f"cached alignment differs for {rowa} and {rowb}: {score}, {orig}")
        chosen.append(
            dict(
                left=left,
                right=right,
                sign=sign,
                delta=abs(delta),
                pool=pools[a],
                split="test" if test[a] else "train",
                x=x,
                sim=sim,
                score=orig,
                matched=matched,
            )
        )
        used.update([a, b])
    train = sorted(
        (e for e in chosen if e["split"] == "train"), key=lambda e: stable((e["left"][0], e["right"][0]))
    )
    outer = [e for e in chosen if e["split"] == "test"]
    bins = defaultdict(list)
    for e in outer:
        bins[e["pool"], e["sign"], np.digitize(e["delta"], [25, 75, 150])].append(e)
    for es in bins.values():
        es.sort(key=lambda e: pmz[e["right"][1]])
        for i in range(0, len(es) - 1, 2):
            u, v = es[i : i + 2]
            for j, mate in [(u, v), (v, u)]:
                x, _, _, _ = pair_features(j["left"], mate["right"], fp, pmz, j["sign"], evidence)
                j["swap_left"] = x
                x, _, _, _ = pair_features(mate["left"], j["right"], fp, pmz, j["sign"], evidence)
                j["swap_right"] = x
    ret = {"counts": {}, "fits": [], "coverage": [], "inputs": {}, "columns": COLS}
    for p in sorted(set(pools)):
        for split in (False, True):
            ids = np.flatnonzero((pools == p) & (test == split))
            ret["coverage"].append(
                {
                    "pool": str(p),
                    "split": "test" if split else "train",
                    "n": len(ids),
                    "sufficient_options": sum(i in owners for i in ids),
                    "matched": len(set(ids) & used),
                }
            )
    ret["counts"] = {
        "train_pairs": len(train),
        "test_pairs": len(outer),
        "excluded_train_options": len(blocked),
        "series_components": len(np.unique(groups)),
        "mirror_edges": len(mirror),
    }
    all_options = {side[0]: side[2] for e in outer for side in (e["left"], e["right"])}
    w1 = w1_scores(data / "eval_v2g/ranked_v3frag_g_s2.parquet", all_options, keys)
    results = []

    def add(e, width, name, fraction, metrics, complete=None, eligible=None):
        for i, (which, vals) in enumerate(zip(("left", "right"), metrics, strict=True)):
            qid, sid, ids = e[which]
            ids = ids[:width]
            if vals is None or eligible is not None and not eligible[i]:
                continue
            lit = [popularity(m) for m in ids]
            results.append(
                dict(
                    qid=qid,
                    spec=sid,
                    mate=e["right" if i == 0 else "left"][0],
                    pool=str(e["pool"]),
                    width=width,
                    actual=len(ids),
                    fraction=fraction,
                    model=name,
                    series=int(groups[qid]),
                    high=e["score"] >= 0.8 and e["matched"] >= 6,
                    lit_matched=lit[0] != -1 and all(flag == lit[0] for flag in lit),
                    w1_complete=complete[i] if complete else None,
                    rr=vals[0],
                    top1=vals[1],
                )
            )

    for width in SIZES:
        for e in outer:
            ids = [e[k][2][:width] for k in ("left", "right")]
            s = [
                np.array([w1[side[0]].get(keys[m], -np.inf) for m in ms])
                for side, ms in zip((e["left"], e["right"]), ids, strict=True)
            ]
            # An omitted truth receives zero in the incumbent's actual output.
            add(
                e,
                width,
                "W1",
                1.0,
                [metric(z) if np.isfinite(z[0]) else (0.0, 0.0) for z in s],
                [bool(np.isfinite(z).all()) for z in s],
            )
            sim = e["sim"][:width, :width]
            rel = np.digitize(sim, [0.2, 0.4, 0.6])
            oracle = np.where(rel == rel[0, 0], 0.0, -np.inf)
            add(e, width, "oracle_relation", 1.0, endpoints(oracle))
        for frac in (0.125, 0.25, 0.5, 1.0):
            for name, cols in [
                ("unary", np.arange(3)),
                ("graph_only", np.arange(3, 9)),
                ("unary_graph", np.arange(9)),
                ("joint", np.arange(len(COLS))),
            ]:
                beta, stats = fit(train[: max(1, round(frac * len(train)))], width, cols)
                ret["fits"].append(
                    dict(
                        width=width,
                        fraction=frac,
                        model=name,
                        n=max(1, round(frac * len(train))),
                        beta=beta.tolist(),
                        **stats,
                    )
                )
                for e in outer:
                    pair = e["x"][:width, :width, cols] @ beta
                    add(e, width, name, frac, endpoints(pair))
                    if name == "joint" and frac == 1 and "swap_left" in e:
                        add(
                            e,
                            width,
                            "swap",
                            frac,
                            [
                                endpoints(e["swap_left"][:width, :width, cols] @ beta)[0],
                                endpoints(e["swap_right"][:width, :width, cols] @ beta)[1],
                            ],
                        )
    pred = pl.DataFrame(results)
    pred.write_parquet(out / "relation_predictions.parquet")
    # A light common-pool replicate read. Hold references and all same-key measurements out of the model.
    # This is an empirical read of distinguishability only where every rival is independently measured.
    used_rows = {s[1] for e in chosen for s in (e["left"], e["right"])}
    refs = refmeta.filter(
        pl.col("mol_id").is_in(sorted({m for ids in all_options.values() for m in ids}))
        & ~pl.col("row").is_in(sorted(used_rows))
    )
    by_lib = dict(refmeta.select("row", "lib").iter_rows())
    refrows = defaultdict(list)
    for m, row, ad in refs.select("mol_id", "row", "adduct").iter_rows():
        refrows[(m, ad)].append(row)

    @cache
    def ref_score(row, m, sign):
        vals = []
        for r in refrows[(m, "[M+H]+" if sign > 0 else "[M-H]-")]:
            if by_lib[row] == by_lib[r]:
                continue
            p = np.searchsorted(evidence.rows, r)
            if p < len(evidence.rows) and evidence.rows[p] == r:
                # Different source for all candidates. Use the strongest non-mirror for each.
                score = align(evidence.peaks(row), evidence.peaks(r), 0.0)[0].sum()
                if score < 0.95:
                    vals.append(score)
        return max(vals, default=None)

    rep = []
    for e in outer:
        for side in ("left", "right"):
            qid, row, ids = e[side]
            scores = [ref_score(row, int(m), e["sign"]) for m in ids]
            for k in SIZES:
                z = scores[:k]
                if all(s is not None for s in z):
                    rr, t1 = metric(np.array(z))
                    rep.append(dict(qid=qid, width=k, rr=rr, top1=t1))
    rep_frame = pl.DataFrame(
        rep, schema={"qid": pl.Int64, "width": pl.Int64, "rr": pl.Float64, "top1": pl.Float64}
    )
    rep_frame.write_parquet(out / "relation_reference.parquet")
    split = q.select("qid", "key", "pool").with_columns(series=pl.Series(groups), test=pl.Series(test))
    split.write_parquet(out / "relation_split.parquet")
    panels_file = pl.DataFrame(
        [
            dict(
                qid=s[0],
                spectrum=s[1],
                mate=e["right" if which == "left" else "left"][0],
                candidates=keys[s[2]].tolist(),
                score=e["score"],
                matched=e["matched"],
                pool=str(e["pool"]),
                split=e["split"],
            )
            for e in chosen
            for which in ("left", "right")
            for s in [e[which]]
        ]
    )
    panels_file.write_parquet(out / "relation_panels.parquet")
    for path in (
        source,
        data / "splits/queries.parquet",
        out / "relation_split.parquet",
        out / "relation_panels.parquet",
    ):
        ret["inputs"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return ret


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    start = time.perf_counter()
    with Scope(0.1) as scope:
        report = run(args.data, args.out)
    report["resources"] = {
        "scope": scope.report(),
        "process": process(),
        "elapsed": time.perf_counter() - start,
    }
    (args.out / "relation_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["counts"], report["resources"])


if __name__ == "__main__":
    main()
