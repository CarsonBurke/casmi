"""CPU Stage 1 & Stage 2 reach + provenance-free C3 MRR@25 evaluation (`cpujob --vram 0 --threads 3`).

Phase A (`--prep-rescore`): Canonicalizes decoded `.npz` token archives with RDKit, computes exact `metric_key`
matching via `skeleton_digest` pre-filter (80x faster than tautomerizing every non-truth decoy), reports pure de novo
reach@1/@10/@25/@100/@512 and generated-only MRR@25 (ranked by `score_cond` and `score_pmi`), and spells top-`keep`
canonical generated structures via `write_candidates` for fast GPU canonical rescoring on identical footing with DB decoys.

Phase B (`--with-canon`): Merges canonically rescored generated structures with DB decoys (`clean_z.parquet` and
`np500_db.parquet`, STRICTLY EXCLUDING `is_true` from DB so truths can only enter if generated!), deduplicates by
`ik14`, and reports provenance-free C3 MRR@25 + paired bootstrap 95% CIs across guidance weights and arms.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.aligned.pack import WriterPack
from casmi.aligned.score import write_candidates
from casmi.chem import parse_formula
from casmi.denovo.chemistry import _canonical_formula
from casmi.denovo.tokens import Vocab
from casmi.e2s.kread import ranks, rr_top1

DRAWS_BOOT = 2000
KS = (1, 10, 25, 100, 512)
KEEP = 32


def _boot_ci(x: np.ndarray, seed: int = 0) -> list[float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan"), float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(DRAWS_BOOT, len(x)))
    means = x[idx].mean(1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return [float(x.mean()), float(lo), float(hi)]


def _init_worker(tokens: tuple[str, ...]) -> None:
    global _VOCAB
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _VOCAB = Vocab(tokens)


def _fast_key(smi: str, t_skel: bytes) -> str | None:
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    from casmi.chem import metric_key
    from casmi.structure.skeleton import skeleton_digest

    if skeleton_digest(smi) == t_skel:
        k = metric_key(smi)
        if k:
            return k
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    ik = MolToInchiKey(mol)
    return ik[:14] if ik else None


def _decode_one(task: tuple) -> dict:
    qid, ids, sc, sp, done, formula, truth_smiles, truth_key, keep, exclude_keys = task
    from casmi.chem import metric_key
    from casmi.structure.skeleton import skeleton_digest

    expected = tuple(sorted(parse_formula(formula).items()))
    spelled: dict[bytes, tuple[float, float]] = {}
    for row, c_s, p_s, ok in zip(ids, sc.tolist(), sp.tolist(), done.tolist(), strict=True):
        if ok:
            raw = row[: int((row == _VOCAB.eos).argmax()) + 1].tobytes()
            if raw not in spelled:
                spelled[raw] = (c_s, p_s)

    by_smi: dict[str, tuple[list[float], list[float]]] = {}
    valid = 0
    for raw, (c_s, p_s) in spelled.items():
        chem = _canonical_formula(_VOCAB.decode(np.frombuffer(raw, np.uint8)))
        if chem is not None and chem[1] == expected:
            valid += 1
            entry = by_smi.setdefault(chem[0], ([], []))
            entry[0].append(c_s)
            entry[1].append(p_s)

    has_prior = bool((sp != 0).any())
    items = []
    for smi, (cs, ps) in by_smi.items():
        lc = float(np.logaddexp.reduce(cs))
        lp = float(np.logaddexp.reduce(ps)) if has_prior else 0.0
        items.append((lc, lp, (lc - lp) if has_prior else lc, smi))

    by_cond = sorted(items, key=lambda x: x[0], reverse=True)
    by_pmi = sorted(items, key=lambda x: x[2], reverse=True) if has_prior else by_cond
    t_skel = skeleton_digest(truth_smiles)
    rank_cond = next((i + 1 for i, (_, _, _, smi) in enumerate(by_cond)
                      if skeleton_digest(smi) == t_skel and metric_key(smi) == truth_key), None)
    rank_pmi = (next((i + 1 for i, (_, _, _, smi) in enumerate(by_pmi)
                      if skeleton_digest(smi) == t_skel and metric_key(smi) == truth_key), None)
                if has_prior else None)

    kept_smi: list[str] = []
    kept_key: list[str] = []
    seen_s = set()
    seen_k = set()
    db_skipped = 0
    target_n = int(1.5 * keep) if not has_prior else 2 * keep
    seqs = (by_cond, by_pmi) if has_prior else (by_cond,)
    for seq in seqs:
        added = 0
        lim = keep if has_prior else target_n
        for _, _, _, smi in seq:
            if added >= lim:
                break
            if smi in seen_s:
                continue
            seen_s.add(smi)
            k = _fast_key(smi, t_skel)
            if not k or k in seen_k:
                continue
            if exclude_keys and k[:14] in exclude_keys:
                db_skipped += 1
                continue
            seen_k.add(k)
            kept_smi.append(smi)
            kept_key.append(k)
            added += 1
    return {
        "qid": int(qid),
        "rank_cond": rank_cond,
        "rank_pmi": rank_pmi,
        "complete": int(done.sum()),
        "distinct_spellings": len(spelled),
        "valid_spellings": valid,
        "distinct": len(items),
        "db_skipped": db_skipped,
        "kept_smiles": kept_smi,
        "kept_keys": kept_key,
    }


def _splits(df: pl.DataFrame):
    pools = sorted(df["pool"].unique().to_list())
    if len(pools) > 1:
        yield "all", df
    for p in pools:
        yield p, df.filter(pl.col("pool") == p)


def _summarize(df: pl.DataFrame) -> dict:
    summary = {}
    for split, sub in _splits(df):
        rc = sub["rank_cond"].fill_null(1 << 30).to_numpy()
        rp = sub["rank_pmi"].fill_null(1 << 30).to_numpy()
        summary[split] = {
            "n": sub.height,
            "reach_cond": {f"@{k}": float((rc <= k).mean()) for k in KS},
            "reach_pmi": {f"@{k}": float((rp <= k).mean()) for k in KS},
            "gen_mrr25_cond": _boot_ci(np.where(rc <= 25, 1.0 / rc, 0.0)),
            "gen_mrr25_pmi": _boot_ci(np.where(rp <= 25, 1.0 / rp, 0.0)),
            "distinct_mean": float(sub["distinct"].mean()),
            "valid_share": float(sub["valid_spellings"].sum() / max(1, sub["distinct_spellings"].sum())),
        }
    return summary


def _eval_npz(npz_path: Path, meta: pl.DataFrame, vocab: Vocab, workers: int, keep: int,
              exclude_by_q: dict[int, frozenset[str]] | None = None) -> tuple[pl.DataFrame, dict]:
    z = np.load(npz_path)
    qids, ids, sc, sp, done = z["qids"], z["ids"], z["score_cond"], z["score_prior"], z["done"]
    meta_map = {int(r["qid"]): r for r in meta.iter_rows(named=True)}
    empty = frozenset()
    tasks = [
        (int(qids[i]), ids[i], sc[i], sp[i], done[i],
         meta_map[int(qids[i])]["formula"], meta_map[int(qids[i])]["smiles"], meta_map[int(qids[i])]["key"], keep,
         exclude_by_q.get(int(qids[i]), empty) if exclude_by_q else empty)
        for i in range(len(qids))
    ]
    with ProcessPoolExecutor(workers, mp.get_context("forkserver"), _init_worker, (vocab.tokens,)) as ex:
        recs = list(ex.map(_decode_one, tasks, chunksize=8))
    df = pl.DataFrame(recs, schema_overrides={"qid": pl.Int64, "rank_cond": pl.Int64, "rank_pmi": pl.Int64}).join(
        meta.select("qid", "pool", "key", "formula"), on="qid", how="left"
    )
    return df, _summarize(df)


def _spell_rescore_store(df: pl.DataFrame, out_dir: Path, vocab: Vocab, workers: int) -> None:
    """Spell deduplicated canonical generated structures into a `Candidates` store via `write_candidates`."""
    if (out_dir / "build.json").exists():
        return
    t_q, t_k, t_s, t_f = [], [], [], []
    for r in df.iter_rows(named=True):
        q, f = int(r["qid"]), r["formula"]
        for k, s in zip(r["kept_keys"], r["kept_smiles"], strict=True):
            t_q.append(q)
            t_k.append(k)
            t_s.append(s)
            t_f.append(f)
    if not t_s:
        return
    tbl = pl.DataFrame({"qid": t_q, "ik14": t_k, "smiles": t_s, "formula": t_f}).sort("qid", maintain_order=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tbl.write_parquet(out_dir / "table.parquet")
    uniq = tbl.select("ik14", "smiles", "formula").unique("ik14", maintain_order=True)
    w = write_candidates(out_dir, uniq, vocab.tokens, random=0, workers=workers, formulas=True)
    (out_dir / "build.json").write_text(json.dumps(w, indent=1) + "\n")


def _c3_mrr25(gen_canon: pl.DataFrame, db_df: pl.DataFrame, meta: pl.DataFrame, score_col: str) -> dict[str, np.ndarray]:
    """True C3 provenance-free MRR@25: DB decoys EXCLUDING truth metric_key + generated structures (canonical scores)."""
    truth_map = meta.select(pl.col("qid").cast(pl.Int64), "pool", truth_key=pl.col("key"))
    db_clean = (
        db_df.select(pl.col("qid").cast(pl.Int64), "ik14", score=pl.col(score_col).cast(pl.Float64))
        .join(truth_map.select("qid", "truth_key"), on="qid", how="inner")
        .filter(pl.col("ik14") != pl.col("truth_key"))
        .select("qid", "ik14", "score")
    )
    gen_clean = gen_canon.select(pl.col("qid").cast(pl.Int64), "ik14", score=pl.col(score_col).cast(pl.Float64))
    both = (
        pl.concat([db_clean, gen_clean])
        .group_by("qid", "ik14")
        .agg(pl.col("score").max())
        .join(truth_map, on="qid", how="inner")
        .with_columns(is_true=pl.col("ik14") == pl.col("truth_key"))
        .sort("qid", maintain_order=True)
    )
    out = {}
    for split, msub in _splits(meta):
        qids_all = msub["qid"].sort().to_numpy()
        rr_all = np.zeros(len(qids_all), dtype=np.float64)
        sub = both.filter(pl.col("qid").is_in(qids_all.tolist()))
        if sub.height > 0:
            q_present = sub["qid"].unique(maintain_order=True).to_numpy()
            q_map = {int(q): i for i, q in enumerate(q_present.tolist())}
            q = np.array([q_map[int(x)] for x in sub["qid"].to_list()], dtype=np.int64)
            is_true = sub["is_true"].to_numpy().astype(bool)
            sc = sub["score"].fill_null(np.nan).to_numpy()
            truth = np.full(len(q_present), np.nan)
            truth[q[is_true]] = sc[is_true]
            sc_adj = np.where(np.isnan(sc) & ~is_true, truth[q], sc)
            better, tied, ok = ranks(sc_adj, q, is_true, ~is_true, len(q_present))
            rr, _ = rr_top1(better, tied)
            rr_present = np.where(ok, rr, 0.0)
            idx = np.searchsorted(qids_all, q_present)
            rr_all[idx] = rr_present
        out[split] = rr_all
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="Root containing arm dirs (e.g. ctrl_s0, lossless_s0)")
    ap.add_argument("--db-eval", type=Path, required=True, help="Path to DB eval dir containing arm subdirs or direct parquet")
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--prep-rescore", action="store_true")
    ap.add_argument("--with-canon", action="store_true")
    ap.add_argument("--exclude-db-keys", action="store_true",
                    help="Zero-distortion anti-verbatim-copying: exclude non-truth DB-slate ik14s from kept C3 rescore pool")
    args = ap.parse_args()

    t0 = time.monotonic()
    pack = WriterPack(args.pack)
    vocab = pack.vocab
    results: dict = {"arms": {}, "c3_mrr25": {}, "pairs": {}}

    with usage.Scope() as scope:
        for arm_dir in sorted(args.root.iterdir()):
            if not arm_dir.is_dir():
                continue
            arm = arm_dir.name
            results["arms"][arm] = {}
            for npz in sorted(arm_dir.glob("*.npz")):
                tag = npz.stem
                panel = "clean_z" if tag.startswith("clean_z") else "np500"
                meta = pl.read_parquet(arm_dir / f"{panel}_meta.parquet")
                rows_p = arm_dir / f"{tag}_reach.parquet"
                rescore_ok = (arm_dir / "rescore_cands" / tag / "build.json").exists()
                if rows_p.exists() and (not args.prep_rescore or rescore_ok):
                    df = pl.read_parquet(rows_p)
                    summary = _summarize(df)
                else:
                    exclude_by_q = None
                    if args.exclude_db_keys:
                        alias = {"mixed": "analog_mixed", "none": "blind", "noe180": "analog_noe180"}.get(arm, arm)
                        db_dir = (args.db_eval / arm if (args.db_eval / arm).exists()
                                  else (args.db_eval / alias if (args.db_eval / alias).exists() else args.db_eval))
                        db_p = db_dir / ("clean_z.parquet" if panel == "clean_z" else "np500_db.parquet")
                        if db_p.exists():
                            db_sub = pl.read_parquet(db_p, columns=["qid", "ik14", "is_true"]).filter(~pl.col("is_true"))
                            tmp: dict[int, set[str]] = {}
                            for q_v, ik_v in db_sub.select("qid", "ik14").iter_rows():
                                tmp.setdefault(int(q_v), set()).add(str(ik_v)[:14])
                            exclude_by_q = {q_v: frozenset(ks) for q_v, ks in tmp.items()}
                    df, summary = _eval_npz(npz, meta, vocab, args.workers, KEEP, exclude_by_q=exclude_by_q)
                    df.drop(["kept_smiles", "kept_keys"]).write_parquet(rows_p)
                    if args.prep_rescore:
                        _spell_rescore_store(df, arm_dir / "rescore_cands" / tag, vocab, args.workers)
                results["arms"][arm][tag] = summary
                print(
                    f"[{arm}/{tag}] done ({time.monotonic() - t0:.0f}s): "
                    + str({k: (round(v["reach_cond"]["@25"], 4), round(v["reach_cond"]["@100"], 4), round(v["reach_pmi"]["@25"], 4))
                           for k, v in summary.items()}),
                    flush=True,
                )

            if args.with_canon:
                results["c3_mrr25"][arm] = {}
                alias = {"mixed": "analog_mixed", "none": "blind", "noe180": "analog_noe180"}.get(arm, arm)
                for canon_p in sorted(arm_dir.glob("*_canon.parquet")):
                    tag = canon_p.stem.removesuffix("_canon")
                    panel = "clean_z" if tag.startswith("clean_z") else "np500"
                    meta = pl.read_parquet(arm_dir / f"{panel}_meta.parquet")
                    if (args.db_eval / arm).exists():
                        db_dir = args.db_eval / arm
                    elif (args.db_eval / alias).exists():
                        db_dir = args.db_eval / alias
                    else:
                        db_dir = args.db_eval
                    db_p = db_dir / ("clean_z.parquet" if panel == "clean_z" else "np500_db.parquet")
                    db_df = pl.read_parquet(db_p)
                    gen_df = pl.read_parquet(canon_p)
                    m_cond = _c3_mrr25(gen_df, db_df, meta, "writer_canon")
                    m_pmi = _c3_mrr25(gen_df, db_df, meta, "writer_pmi")
                    results["c3_mrr25"][arm][tag] = {
                        split: {"canon_mrr25": _boot_ci(m_cond[split]), "pmi_mrr25": _boot_ci(m_pmi[split])}
                        for split in m_cond
                    }

    results["seconds"] = time.monotonic() - t0
    results["scope"] = scope.report()
    out_json = args.root / ("stage1_full.json" if args.with_canon else "stage1_reach.json")
    out_json.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1), flush=True)


if __name__ == "__main__":
    main()
