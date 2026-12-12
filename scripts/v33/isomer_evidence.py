"""Independent reference support for the archived v32 zero-shot DB mistakes.

Read only development acquisitions and the open reference store. Output
aggregates, never a training feature or a set of answers for fitting.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from casmi.retrieval.reflib_v2 import FRAG_MARGIN, Reflib, Scan, is_query_copy_mask, prepare
from casmi.spectra import LIB_ALIASES

DATA = Path("data")
BASE = DATA / "tmp/reach_vs_order_20261211"
SCORES = DATA / "tmp/v32_full_run_20261211/part5_v32_zeroshot_v13cond_f010/v32_zs_oof_scores.parquet"
OUT = DATA / "tmp/isomer_evidence_20261211/report.json"
ROWS_SHA = "d0e66bc4848222c3cf2f223e33f5c4597ed65a9316f49940b39351830d3ec8ee"
SCORES_SHA = "310deedf502d2c9266ecaf29adfefd74746cf65e1eb58bfbfcf85d8ce8d21c6f"
QUERIES_SHA = "28d45e3df1e434f293e58b2c51777d6841a1dffe3e23f1822efa5a43cf876e6f"
CONFLICTS_SHA = "a63beaee855fa943e7fefc223ac8ecb63a98a2227f8a2fd82401bb0da5e6adde"
EMBARGO_SHA = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"


def lost_to_db(rows: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Separate true source from the source of the winning candidate."""
    require(rows["score"].is_finite().all(), "undefined rank")
    above = rows.filter(pl.col("score") == pl.col("score").max().over("uid"))
    require(above["uid"].n_unique() == above.height, "ambiguous top candidate")
    true = (
        rows.filter(pl.col("mk") == pl.col("truth_key"))
        .sort("score", descending=True)
        .unique("uid", keep="first")
    )
    fields = ["formula", "is_c3", "ik14", "metric_key", "score"]
    joint = above.join(true.select("uid", *fields), on="uid", suffix="_t", validate="1:1")
    lost = joint.filter(pl.col("score") > pl.col("score_t"))
    db = lost.filter(pl.col("is_c3") == 0).with_columns(
        same_formula=((pl.col("formula") == pl.col("formula_t")) & (pl.col("formula") != "")).fill_null(False)
    )
    require((db["mk"] != db["truth_key"]).all(), "self-rival")
    member = db.filter(pl.col("is_c3_t") == 0)
    return db, dict(
        queries=above.height,
        reached=true.height,
        lost=lost.height,
        db_top=db.height,
        db_truth=member.height,
        db_isomers=member["same_formula"].sum(),
    )


def cases():
    panel, _ = roster(DATA)
    ids = pl.read_parquet(BASE / "panel.parquet", columns=["uid", "qid", "truth_ik14", "key"])
    panel = panel.join(ids, on="uid", validate="1:1")
    raw = pl.read_parquet(
        checked(BASE / "v32_rows.parquet", ROWS_SHA),
        columns=["uid", "metric_key", "mk", "score", "formula", "is_c3", "ik14"],
    ).join(panel.select("uid", "truth_key", "v13_cls"), on="uid", validate="m:1")
    drop, d = lost_to_db(raw.filter(pl.col("score").is_not_null()))
    scores = pl.read_parquet(checked(SCORES, SCORES_SHA), columns=["uid", "metric_key", "is_c3", "score"])
    full = raw.drop("score").join(
        scores.cast({"is_c3": pl.Int64}), on=["uid", "metric_key", "is_c3"], validate="1:1"
    )
    require(full.height == raw.height == scores.height, "nonidentical full score roster")
    db, f = lost_to_db(full)
    require(
        (f["lost"], f["db_top"], f["db_truth"], f["db_isomers"]) == (308, 259, 123, 90),
        "full attribution denominator changed",
    )
    require((d["db_truth"], d["db_isomers"]) == (117, 93), "drop-alt denominator changed")
    require(((db["v13_cls"] == "C3") == (db["is_c3_t"] == 1)).all(), "changed member definition")
    pairs = pl.concat(
        [
            db.with_columns(tape=pl.lit("full")),
            drop.filter((pl.col("is_c3_t") == 0) & pl.col("same_formula"))
            .select(db.columns)
            .with_columns(tape=pl.lit("drop")),
        ]
    ).join(ids, on="uid", validate="m:1")
    questions = (
        pl.scan_parquet(checked(DATA / "splits/queries.parquet", QUERIES_SHA))
        .with_row_index("qid")
        .filter(pl.col("qid").is_in(ids["qid"].implode()))
        .select("qid", "mol_id", "spectra", "key")
        .collect()
    )
    bound = ids.join(questions, on="qid", suffix="_q", validate="m:1")
    require(bound.height == ids.height and (bound["key"] == bound["key_q"]).all(), "wrong acquisition owner")
    return pairs, bound, {"full": f, "drop": d}


@dataclass(frozen=True)
class Acquisition:
    row: int
    adduct: str
    mode: str
    domain: str
    lib: str
    ce: tuple[float, ...]
    high_res: bool

    @property
    def source(self) -> str:
        source = LIB_ALIASES.get(self.lib, self.lib)
        return "" if source == "unknown" else source


def compatible(q: Acquisition, ref: Acquisition, view: str) -> bool:
    if (
        not q.high_res
        or not ref.high_res
        or not q.adduct
        or not q.mode
        or (q.adduct, q.mode) != (ref.adduct, ref.mode)
    ):
        return False
    if view == "same_adduct":
        return True
    if not q.domain or q.domain != ref.domain or not q.ce or not ref.ce:
        return False
    if view == "exact":
        return q.ce == ref.ce
    if view == "same_source_exact":
        return bool(q.source and q.source == ref.source and q.ce == ref.ce)
    if view == "cross_library" and (not ref.source or not q.source or q.source == ref.source):
        return False
    e = sum(q.ce) / len(q.ce)
    return (len(q.ce) > 1) == (len(ref.ce) > 1) and abs(e - sum(ref.ce) / len(ref.ce)) <= max(5, 0.20 * e)


class OpenPeaks(Reflib):
    """Use production copy and entropy kernels on open scans before reference subsampling."""

    def __init__(self, path: Path, rows: pl.DataFrame):
        self.peak_off, self.peak_mz, self.peak_in = (
            np.asarray(np.load(path / f"{name}.npy", mmap_mode="r"))
            for name in ("peak_off", "mz", "intensity")
        )
        n = len(self.peak_off) - 1
        self.precursor_mz = np.full(n, np.nan)
        self.is_neg = np.zeros(n, bool)
        idx = rows["row"].to_numpy()
        self.precursor_mz[idx] = rows["precursor_mz"].to_numpy()
        self.is_neg[idx] = (rows["mode"] == "negative").to_numpy()

    def scan(self, row: int) -> Scan:
        start, end = self.peak_off[row : row + 2]
        return Scan(
            self.peak_mz[start:end], self.peak_in[start:end], self.precursor_mz[row], self.is_neg[row]
        )

    def usable(self, row: int) -> bool:
        a, b = self.peak_off[row : row + 2]
        return a < b and self.peak_mz[a] < self.precursor_mz[row] - FRAG_MARGIN


def aliases_overlap(case: dict, aliases: dict[str, set[str]]) -> bool:
    a = {case[k] for k in ("truth_key", "key", "truth_ik14", "metric_key_t", "ik14_t")}
    b = {case[k] for k in ("mk", "metric_key", "ik14")}
    a.update(aliases.get(case["truth_key"], ()))
    b.update(aliases.get(case["mk"], ()))
    return bool((a & b) - {None, ""})


def reference_data(pairs: pl.DataFrame, bound: pl.DataFrame):
    base = DATA / "library_open_v2"
    path = base / "spectra_store"
    keys = set(pairs["mk"]) | set(pairs["truth_key"])
    st = (
        pl.scan_parquet(base / "structures.parquet")
        .filter(pl.col("key").is_in(sorted(keys)))
        .select("mol_id", "key", "train_ik14s")
        .collect()
    )
    require(st["key"].n_unique() == st.height, "ambiguous reference keys")
    aliases = {k: set(ids or ()) for k, ids in st.select("key", "train_ik14s").iter_rows()}
    embargo = np.load(
        checked(DATA / "splits/h2_embargo_mask_library_open_v2.npy", EMBARGO_SHA), mmap_mode="r"
    )
    require(embargo.dtype == np.bool_, "wrong embargo format")
    conflicts = set(
        pl.read_parquet(
            checked(DATA / "tmp/dup_scan_audit_20261209/contradictory_train_ids.parquet", CONFLICTS_SHA),
            columns=["scan_id"],
        )["scan_id"]
    )
    own = dict(bound.select("uid", "spectra").iter_rows())
    held = {row for rows in own.values() for row in rows}
    needed = {s for uid in pairs["uid"] for s in own[uid]}
    md = (
        pl.scan_parquet(path / "meta.parquet")
        .with_row_index("row")
        .filter(pl.col("mol_id").is_in(st["mol_id"].implode()) | pl.col("row").is_in(sorted(needed)))
        .select("row", "mol_id", "adduct", "mode", "domain", "lib", "high_res", "precursor_mz", "spec_id")
        .collect()
    )
    # A library store extension must preserve the original acquisition rows.
    corpus = (
        pl.scan_parquet(DATA / "corpus/spectra_store/meta.parquet")
        .with_row_index("row")
        .filter(pl.col("row").is_in(sorted(needed)))
        .select("row", "spec_id", "mol_id", "precursor_mz")
        .collect()
    )
    require(
        corpus.height == len(needed) and md.join(corpus, on=corpus.columns, how="semi").height == len(needed),
        "open reference rows no longer align with original development acquisitions",
    )
    lib = OpenPeaks(path, md)
    ce = np.load(path / "ce.npy", mmap_mode="r")
    by_mol = dict(st.select("mol_id", "key").iter_rows())
    scans = {}
    refs = defaultdict(list)
    for idx, mol, a, mode, domain, source, hi in md.select(
        "row", "mol_id", "adduct", "mode", "domain", "lib", "high_res"
    ).iter_rows():
        if idx not in needed and (
            not hi or idx in conflicts or idx in held or embargo[mol] or source == "gnps-multiplex_ext"
        ):
            continue
        energy = tuple(float(x) for x in ce[idx] if np.isfinite(x) and x > 0)
        scans[idx] = Acquisition(
            idx, a, mode, domain, source, energy, bool(hi and idx not in conflicts and lib.usable(idx))
        )
        if idx not in held and scans[idx].high_res:
            refs[by_mol[mol]].append(idx)
    return lib, own, scans, refs, aliases


VIEWS = ("strict", "exact", "same_source_exact", "cross_library", "same_adduct")


def reciprocal(lib, scans, truth, rival, q_scores, *, source=None):
    """Two observed decisions on the same reference pair.

    Return the first complete assignment by source row index, independent of
    scores. Both reference scans must be compatible with both query scans.
    Exclude same-acquisition copies on all four sides.
    """
    if len(rival) < 2:
        return None
    for y in rival:
        if source is not None and (not source or scans[y].source != source):
            continue
        candidates = [i for i in truth + rival if i != y and compatible(scans[y], scans[i], "strict")]
        if not candidates:
            continue
        p = prepare([lib.scan(y)])
        dup = is_query_copy_mask(lib, p, np.array(candidates))
        allowed = {i for i, bad in zip(candidates, dup, strict=True) if not bad}
        others = np.array([d for d in rival if d in allowed], dtype=np.int64)
        if not len(others):
            continue
        for a in truth:
            if a not in allowed:
                continue
            candidates_d = others
            if source is not None:
                ref = scans[a].source
                if not ref or ref == source:
                    continue
                candidates_d = np.array([d for d in others if scans[d].source == ref], dtype=np.int64)
            ok = candidates_d[~is_query_copy_mask(lib, prepare([lib.scan(a)]), candidates_d)]
            if len(ok):
                b = int(ok[0])
                _, vals, _ = lib._sims(p, np.array([0, 0]), np.array([a, b]))
                return q_scores[a] - q_scores[b], float(vals[1] - vals[0])
    return None


def measure(case, lib, own, scans, refs, aliases):
    t, d = case["truth_key"], case["mk"]
    if aliases_overlap(case, aliases):
        return {"alias_overlap": True}
    a, b = refs.get(t, []), refs.get(d, [])
    out = {"truth_ref": bool(a), "rival_ref": bool(b), "both_ref": bool(a and b)}
    if not b or not case["same_formula"]:
        return out
    qrows = own[case["uid"]]
    prepared = prepare([lib.scan(i) for i in qrows])
    candidates = a + b
    copy = is_query_copy_mask(lib, prepared, np.asarray(candidates))
    left = [i for i, x in zip(a, copy[: len(a)], strict=True) if not x]
    right = [i for i, x in zip(b, copy[len(a) :], strict=True) if not x]
    out.update(
        truth_copy=bool(copy[: len(a)].any()),
        rival_copy=bool(copy[len(a) :].any()),
        both_noncopy=bool(left and right),
        exact_rival=any(compatible(scans[q], scans[r], "same_source_exact") for q in qrows for r in right),
    )
    if not left or not right:
        return out
    margins = defaultdict(list)
    rev = None
    balanced = None
    for j, qid in enumerate(qrows):
        q = scans[qid]
        first = [i for i in left if compatible(q, scans[i], "same_adduct")]
        second = [i for i in right if compatible(q, scans[i], "same_adduct")]
        if not first or not second:
            continue
        _, sim, _ = lib._sims(prepared, np.full(len(first + second), j), np.array(first + second))
        require(np.isfinite(sim).all(), "nonfinite similarity")
        scores = dict(zip(first + second, sim.tolist(), strict=True))
        for view in VIEWS:
            aa = [i for i in first if compatible(q, scans[i], view)]
            bb = [i for i in second if compatible(q, scans[i], view)]
            if not aa or not bb:
                continue
            margins[view].append(max(scores[i] for i in aa) - max(scores[i] for i in bb))
            if view == "strict":
                margins["equal_count"].append(scores[aa[0]] - scores[bb[0]])
                if rev is None:
                    rev = reciprocal(lib, scans, aa, bb, scores)
                if balanced is None:
                    balanced = reciprocal(lib, scans, aa, bb, scores, source=q.source)
    if rev is not None:
        out["reverse"] = rev
    if balanced is not None:
        out["source_balanced"] = balanced
    out["margins"] = {k: float(np.median(vals)) for k, vals in margins.items()}
    return out


def summarize(values):
    """All coverage cells count pairs. Missing evidence never becomes a zero."""
    summary = {"n": len(values)}
    for key in [
        "alias_overlap",
        "truth_ref",
        "rival_ref",
        "both_ref",
        "truth_copy",
        "rival_copy",
        "both_noncopy",
        "exact_rival",
    ]:
        summary[key] = sum(int(v.get(key, False)) for v in values)
    for view in (*VIEWS, "equal_count"):
        m = np.asarray([v["margins"][view] for v in values if view in v.get("margins", {})])
        stats = {"n": len(m), "abstain": len(values) - len(m)}
        if len(m):
            stats.update(
                median=float(np.median(m)),
                mean=float(m.mean()),
                wrong=int((m < 0).sum()),
                ties=int((m == 0).sum()),
                **{f"gt_{threshold:.2f}": int((m > threshold).sum()) for threshold in [0, 0.05, 0.10, 0.20]},
            )
        summary[view] = stats
    for key, name in [("reverse", "reciprocal"), ("source_balanced", "source_balanced")]:
        rev = [v[key] for v in values if key in v]
        summary[name] = {
            "n": len(rev),
            "positive_exchange": sum(a + b > 0 for a, b in rev),
            "both_correct": sum(min(a, b) > 0 for a, b in rev),
            "both_gt_0.10": sum(min(a, b) > 0.1 for a, b in rev),
            "median_exchange": float(np.median([a + b for a, b in rev])) if rev else None,
            "median_weaker_margin": float(np.median([min(a, b) for a, b in rev])) if rev else None,
        }
    return summary


def main():
    pairs, bound, denom = cases()
    data = reference_data(pairs, bound)
    groups = defaultdict(list)
    seen = {}
    for c in pairs.iter_rows(named=True):
        key = (c["uid"], c["mk"], c["same_formula"])
        if key not in seen:
            seen[key] = measure(c, *data)
        evidence = seen[key]
        if c["tape"] == "drop":
            groups["drop_db_same_formula"].append(evidence)
            continue
        route = "generated" if c["is_c3_t"] else "db"
        groups["all_db_winners"].append(evidence)
        if c["same_formula"]:
            groups[f"{route}_same_formula"].append(evidence)
            groups["all_same_formula"].append(evidence)
            if route == "db":
                groups[c["v13_cls"]].append(evidence)
        else:
            groups[f"{route}_different_formula"].append(evidence)
    result = {"denominator": denom, "coverage": {g: summarize(v) for g, v in groups.items()}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(denom))
    for g, values in result["coverage"].items():
        print(
            g, values["n"], values["both_ref"], values["both_noncopy"], values["strict"], values["reciprocal"]
        )


if __name__ == "__main__":
    main()
