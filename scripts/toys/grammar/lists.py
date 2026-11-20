"""Toy T-D, G1 lists for scoring: per target, the closure's top K pairs by P4 (`closure.py`), built into distinct
products (metric key), plus the truth. A learned scorer (c2's q, F) then reorders the list that the
spectrum-free prior put first.

Per target: the K pairs with the highest P4 are kept while enumerating (bounded buffer, threshold raised as it
fills). Each pair is built (`couple`) and keyed; a product's scores are those of its best-P4 representation among the
kept pairs, and the truth is scored the same way, on its argmax-P4 cut (so P1 and P3 inside a list are re-ranks of
P4's list, not the standalone priors of closure.py). Products that fail to build are dropped and counted. A product
that is a world molecule under another cut stays, flagged `world`: it is a same-formula rival the database already
has. The truth is one row (`is_true`); `own_keys` holds every key that identifies it (closure.py's key, its
`standardise` metric key, the fast keys of its metric form and of its input SMILES). No rival carries one of them,
and `in_list` says whether a kept pair built the truth.

Populations: `full` (post-2017 temporal targets) or a truths.py directory; only reached targets, optionally a
sample (an int) or the ids of a parquet; `fast`: rival keys without tautomer canonicalisation (`fast_key`; truths
are always standardised). Writes OUT/rows.parquet (tid, key, smiles, s1..s4, is_true, world, own_keys, in_list) and OUT/targets.parquet.

    python lists.py G1_DIR CLOSURE_OUT_DIR OUT_DIR K [POP_DIR|-] [SAMPLE|IDS.parquet] [fast]
"""

from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from closure import EPS, HEAVY, K, MMP, ROOT, fkey, find, load, pair_scores, target_formulas, truth_side  # noqa: E402

from casmi.usage import Scope, Workers, process  # noqa: E402

SELECT = 3  # the prior the list is cut by: P4


@nb.njit(parallel=True, cache=True)
def top_pairs(tf, top, keys_sorted, keys_fid, fvec, heavy_mask, v_sid, v_fid, v_logv, v_q, core_start, core_cid,
              core_logm, cs_start, cs_sid, cs_m, r_start, r_b, r_rate, env_of, es_start, es_sid, es_n, env_n):
    """Per target: the `top` closure pairs with the highest prior SELECT (cid, sid, the K scores), unordered;
    rows past a target's pair count are -1."""
    n, ne = tf.shape
    oc = np.full((n, top), -1, np.int64)
    ob = np.full((n, top), -1, np.int64)
    osc = np.full((n, top, K), np.nan)
    cap = 4 * top
    for t in nb.prange(n):
        f = tf[t]
        hf = 0
        for e in range(ne):
            if heavy_mask[e]:
                hf += f[e]
        bc = np.empty(cap, np.int64)
        bb = np.empty(cap, np.int64)
        bs = np.empty((cap, K), np.float64)
        m = 0
        floor = -np.inf
        sc = np.empty(K, np.float64)
        h = np.empty(ne, np.int64)
        for k in range(v_sid.shape[0]):
            g = fvec[v_fid[k]]
            ok = True
            hg = 0
            for e in range(ne):
                h[e] = f[e] - g[e]
                if h[e] < 0:
                    ok = False
                    break
                if heavy_mask[e]:
                    hg += g[e]
            if not ok or hf - hg < hg or hf - hg == 0:
                continue
            key = fkey(h)
            i = np.searchsorted(keys_sorted, key)
            if i >= keys_sorted.shape[0] or keys_sorted[i] != key:
                continue
            fid = keys_fid[i]
            same = True
            for e in range(ne):
                if fvec[fid, e] != h[e]:
                    same = False
            if not same:
                continue
            b = v_sid[k]
            for j in range(core_start[fid], core_start[fid + 1]):
                c = core_cid[j]
                if find(cs_sid, cs_start[c], cs_start[c + 1], b) >= 0:
                    continue
                pair_scores(c, b, core_logm[j], v_logv[k], cs_start, cs_sid, cs_m, r_start, r_b, r_rate,
                            env_of, es_start, es_sid, es_n, env_n, v_q[k], sc)
                if sc[SELECT] < floor:
                    continue
                if m == cap:  # keep the best `top`, raise the floor to the worst kept
                    order = np.argsort(-bs[:m, SELECT])[:top]
                    bc[:top], bb[:top], bs[:top] = bc[order], bb[order], bs[order]
                    m = top
                    floor = bs[top - 1, SELECT]
                    if sc[SELECT] < floor:
                        continue
                bc[m], bb[m] = c, b
                bs[m] = sc
                m += 1
        order = np.argsort(-bs[:m, SELECT])[:top]
        r = order.shape[0]
        oc[t, :r], ob[t, :r] = bc[order], bb[order]
        osc[t, :r] = bs[order]
    return oc, ob, osc


def _init() -> None:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def fast_key(smiles: str) -> tuple[str, str] | None:
    """(stereo-free canonical SMILES, its InChIKey14): no tautomer canonicalisation (0.5 ms against 37 ms; equal to
    the metric key on .957 of closure products, NOTES)."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)[:14] or None
    except (ValueError, RuntimeError):
        return None


def _build(job: tuple[bool, list[tuple[str, tuple[str, ...]]]]) -> tuple[list[tuple[str, str] | None], dict]:
    """(SMILES, key) of each (core, (substituent,)) or (SMILES, ()) task: the metric form (`standardise`), or with
    `fast` the stereo-free form and its InChIKey14."""
    from casmi.generate.cuts import couple, standardise
    fast, tasks = job
    out = []
    for core, subs in tasks:
        smi = couple(core, subs) if subs else core
        r = None if smi is None else (fast_key(smi) if fast else standardise(smi))
        out.append(r if r and r[1] else None)
    return out, process()


def _truths(smiles: list[str]) -> tuple[list[tuple[str | None, str | None, list[str]]], dict]:
    """Per truth: its metric-form SMILES, its metric key, and every key a product equal to it can carry: the metric key, and the
    fast keys of its metric form (what a product built from its canonical-tautomer cuts gets) and of the input."""
    from casmi.generate.cuts import standardise
    out = []
    for smi in smiles:
        std = standardise(smi)
        keys = [std[1]] if std else []
        for form in ([std[0]] if std else []) + [smi]:
            fk = fast_key(form)
            if fk:
                keys.append(fk[1])
        out.append((std[0] if std else None, std[1] if std else None, sorted(set(keys))))
    return out, process()


def truths(pop: Path | None) -> pl.DataFrame:
    """id -> SMILES of the population's truths."""
    if pop is None:
        return pl.read_parquet(MMP / "sample.parquet", columns=["id", "smiles"])
    if pop.name == "m4":
        t = pl.read_parquet(ROOT / "data/tmp/reach_20261111/temporal_spectra_targets.parquet", columns=["mol_id", "smiles"])
        return t.select(id="mol_id", smiles="smiles")
    corpus = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    return corpus.select(id="mol_id", smiles="smiles")


if __name__ == "__main__":
    g1, res, out, top = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
    pop = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "-" else None
    sample = sys.argv[6] if len(sys.argv) > 6 else "0"
    fast = len(sys.argv) > 7 and sys.argv[7] == "fast"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with Scope() as scope:
        d = load(g1)
        t = pl.read_parquet(res / "targets.parquet").filter("reached")
        if sample.endswith(".parquet"):  # a chosen set of target ids
            t = t.join(pl.read_parquet(sample, columns=["id"]), on="id", how="semi")
        elif int(sample) and int(sample) < t.height:
            t = t.sample(int(sample), seed=0)
        t = t.sort("id").with_row_index("tid").join(truths(pop), on="id", how="left")
        assert t["smiles"].null_count() == 0
        tf = target_formulas(t)
        _, reps = truth_side(g1, d, pop, reps=True)
        # the truth is scored on one representation, its argmax-P4 cut, as each rival product is (its best-P4 pair)
        best = (reps.join(t.select("id"), on="id", how="semi").sort("s3", descending=True)
                .unique("id", keep="first").select("id", *[pl.col(f"s{k}").alias(f"t{k + 1}") for k in range(K)]))
        t = t.join(best, on="id", how="left")
        assert t["t4"].null_count() == 0
        oc, ob, osc = top_pairs(tf, top, d["keys_sorted"], d["keys_fid"], d["fvec"], HEAVY, d["v_sid"], d["v_fid"],
                                d["v_logv"], d["v_q"], d["core_start"], d["core_cid"], d["core_logm"], d["cs_start"],
                                d["cs_sid"], d["cs_m"], d["r_start"], d["r_b"], d["r_rate"], d["env_of"],
                                d["es_start"], d["es_sid"], d["es_n"], d["env_n"])
        t1 = time.time()
        del d
        cores = pl.read_parquet(g1 / "cores.parquet", columns=["cid", "core"]).sort("cid")["core"]
        subs = pl.read_parquet(g1 / "subs.parquet", columns=["sid", "sub"]).sort("sid")["sub"]
        tid, pos = np.nonzero(oc >= 0)
        tasks = [(cores[int(c)], (subs[int(b)],)) for c, b in zip(oc[tid, pos], ob[tid, pos])]
        del cores, subs
        workers, built, truth_built = Workers(), [], []
        chunks = [(fast, tasks[i:i + 256]) for i in range(0, len(tasks), 256)]
        smiles = t["smiles"].to_list()
        with mp.get_context("forkserver").Pool(8, initializer=_init) as pool:
            for r, usage in pool.imap(_build, chunks):
                built.extend(r)
                workers.add(usage)
            for r, usage in pool.imap(_truths, [smiles[i:i + 16] for i in range(0, len(smiles), 16)]):
                truth_built.extend(r)
                workers.add(usage)
        t2 = time.time()
        n_pairs = len(tid)
        prod = pl.DataFrame({"tid": tid.astype(np.uint32), "smiles": [b[0] if b else None for b in built[:n_pairs]],
                             "key": [b[1] if b else None for b in built[:n_pairs]],
                             **{f"s{k + 1}": osc[tid, pos, k] for k in range(K)}})
        tru = t.select("tid", "ik14", *[f"t{k + 1}" for k in range(K)]).with_columns(
            smiles=pl.Series([b[0] for b in truth_built], dtype=pl.String),
            metric=pl.Series([b[1] for b in truth_built], dtype=pl.String),
            own_keys=pl.Series([b[2] for b in truth_built], dtype=pl.List(pl.String)))
        # closure.py's key (mmp's) differs from a fresh `standardise` on some truths: both identify the truth
        tru = tru.with_columns(own_keys=pl.concat_list("own_keys", "ik14").list.unique().list.sort())
        own = tru.select("tid", key="own_keys").explode("key")
        metric_agree = float((tru["metric"] == tru["ik14"]).fill_null(False).mean())
        failed = prod["key"].null_count()
        prod = prod.drop_nulls("key")
        in_list = prod.join(own, on=["tid", "key"], how="semi").select("tid").unique()
        rivals = (prod.join(own, on=["tid", "key"], how="anti")
                  .sort("s4", descending=True).unique(["tid", "key"], keep="first"))
        world = pl.scan_parquet(MMP / "world/mols-*.parquet").select("key").unique().collect()
        rivals = rivals.with_columns(is_true=pl.lit(False), world=pl.col("key").is_in(world["key"].implode()))
        truth_rows = tru.select("tid", key="ik14", smiles="smiles", s1="t1", s2="t2", s3="t3", s4="t4",
                                is_true=pl.lit(True), world=pl.lit(False), own_keys="own_keys")
        rivals = rivals.with_columns(own_keys=pl.lit(None, pl.List(pl.String)))
        rows = pl.concat([truth_rows, rivals.select(truth_rows.columns)]).sort("tid", "is_true", descending=[False, True])
        rows = rows.join(in_list.with_columns(in_list=pl.lit(True)), on="tid", how="left").with_columns(
            pl.col("in_list").fill_null(False))
        rows.write_parquet(out / "rows.parquet")
        t.drop("smiles").join(in_list.with_columns(in_list=pl.lit(True)), on="tid", how="left").with_columns(
            pl.col("in_list").fill_null(False)).write_parquet(out / "targets.parquet")
    meta = {"targets": t.height, "top": top, "key": "fast" if fast else "metric", "pairs_kept": n_pairs, "build_failed": failed,
            "rivals": rivals.height, "world_rivals": int(rivals["world"].sum()), "in_list": in_list.height,
            "truth_unbuilt": int(tru["smiles"].null_count()),
            "truth_own_keys_mean": float(tru["own_keys"].list.len().mean()), "truth_first_key_is_ik14": metric_agree, "enumerate_s": t1 - t0, "build_s": t2 - t1,
            "scope": scope.report(), "main": process(), "workers": workers.report()}
    (out / "lists.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
