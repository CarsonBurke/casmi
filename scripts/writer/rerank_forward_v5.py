"""Score top-K generated right-formula hypotheses per query with Forward-v5-Physics-v3 (`bilateral_ll`).

Measures exact `Forward-v5-Physics-v3` reranked MRR@25 and Top-1/Top-5/Top-25 on `z_np` (204q) and
`np500` (500q), comparing `none` (unmasked baseline) vs `constrained` (FormulaConstrainedGrammar)
and `constrained` union (`T=1.0` + `T=1.15`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from casmi import usage  # noqa: E402
from casmi.aligned.holdout import NOVEL_Z  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.chem import metric_key_mol  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.structure.skeleton import skeleton_digest  # noqa: E402
from casmi.v8_unify.serve_engines import score_forward_v5_live  # noqa: E402

DEFAULT_PACK = ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_FWD5 = ROOT / "runs/forward/v5-physics-v3/ema_fixed.pt"
NP500_DIR = ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = ROOT / "data/bench/np-series/input-v1/input/spectra_store"
MAIN_SPECTRA = ROOT / "data/cache/spectra_store"


def _extract_topk_candidates(npz_paths: list[Path], meta: pl.DataFrame, vocab, top_k: int) -> pl.DataFrame:
    """Deduplicate valid right-formula draws per query and keep top-K by best writer_cond score."""
    RDLogger.DisableLog("rdApp.*")
    tokens = vocab.tokens
    eos_id, pad_id, bos_id = vocab.eos, vocab.pad, vocab.bos
    specials = {pad_id, bos_id, eos_id}

    def decode_row(row: np.ndarray) -> str:
        out = []
        for idx in row:
            iv = int(idx)
            if iv == eos_id:
                break
            if iv not in specials:
                out.append(tokens[iv])
        return "".join(out)

    loaded = [np.load(p) for p in npz_paths]
    qids = meta["qid"].to_list()
    truth_smiles = meta["smiles"].to_list()
    truth_keys = meta["key"].to_list()
    formulas = meta["formula"].to_list()

    out_rows = []
    for qi in range(len(qids)):
        qid = int(qids[qi])
        f_tgt = formulas[qi]
        t_key = truth_keys[qi]
        t_skel = skeleton_digest(truth_smiles[qi])
        # Map ik14 -> (best_cond_score, smiles)
        best: dict[str, tuple[float, str]] = {}
        smi_cache: dict[str, tuple[str | None, str | None]] = {}
        for npz in loaded:
            ids_q = npz["ids"][qi]
            sc_q = npz["score_cond"][qi]
            done_q = npz["done"][qi]
            for di in range(len(done_q)):
                if not done_q[di]:
                    continue
                smi = decode_row(ids_q[di])
                cached = smi_cache.get(smi)
                if cached is None:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None and CalcMolFormula(mol) == f_tgt:
                        try:
                            if skeleton_digest(smi) == t_skel:
                                key = metric_key_mol(mol)
                            else:
                                ik = Chem.MolToInchiKey(mol)
                                key = ik[:14] if ik else None
                        except Exception:
                            key = None
                        cached = (key, smi) if key else (None, None)
                    else:
                        cached = (None, None)
                    smi_cache[smi] = cached
                key, valid_smi = cached
                if key is None or valid_smi is None:
                    continue
                s = float(sc_q[di])
                prev = best.get(key)
                if prev is None or s > prev[0]:
                    best[key] = (s, valid_smi)
        ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)[:top_k]
        for key, (s, valid_smi) in ranked:
            out_rows.append({
                "qid": qid,
                "ik14": key,
                "smiles": valid_smi,
                "formula": f_tgt,
                "writer_cond": s,
                "is_true": key == t_key,
            })
    return pl.DataFrame(out_rows)


def _eval_mrr(df: pl.DataFrame, n_queries: int, score_col: str) -> dict:
    hits_df = df.filter(pl.col("is_true"))
    if hits_df.is_empty():
        return {"reach": 0, "top1": 0, "top5": 0, "top25": 0, "mrr25": 0.0}
    # Compute rank within each query descending by score_col
    ranked = (
        df.sort(["qid", score_col], descending=[False, True], nulls_last=True)
        .with_columns(rank=pl.col(score_col).cum_count().over("qid"))
        .filter(pl.col("is_true"))
    )
    ranks = ranked["rank"].to_numpy()
    top1 = int((ranks <= 1).sum())
    top5 = int((ranks <= 5).sum())
    top25 = int((ranks <= 25).sum())
    mrr25 = float(np.sum(np.where(ranks <= 25, 1.0 / ranks, 0.0)) / max(n_queries, 1))
    return {
        "reach": int(len(ranks)),
        "top1": top1,
        "top5": top5,
        "top25": top25,
        "mrr25": round(mrr25, 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fwd5", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=48)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--arms", required=True, help="JSON dict mapping panel -> {arm_name: [npz_paths]}")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    arms_spec = json.loads(args.arms)
    pack = WriterPack(args.pack)
    device = torch.device("cuda")
    report: dict = {"fwd5": str(args.fwd5), "top_k": args.top_k, "panels": {}}

    with usage.Scope() as scope:
        for panel, arm_map in arms_spec.items():
            if panel == "z_np":
                hq = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool") == "z_np").sort("qid")
                sp_map = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
                q_to_sp = {int(q): [int(sp_map[int(x)]) for x in sp] for q, sp in hq.select("qid", "spectra").iter_rows()}
                sp_store = SpectrumStore()
                meta = pl.read_parquet(Path(next(iter(arm_map.values()))[0]).parents[1] / "z_np_meta.parquet")
            elif panel == "np500":
                np_q = pl.read_parquet(NP500_DIR / "queries.parquet").sort("qid")
                q_to_sp = {int(q): [int(x) for x in sp] for q, sp in np_q.select("qid", "spectra").iter_rows()}
                sp_store = SpectrumStore(NP500_SPECTRA)
                meta = pl.read_parquet(Path(next(iter(arm_map.values()))[0]).parents[1] / "np500_meta.parquet")
            else:
                raise ValueError(f"unsupported panel {panel!r}")

            n_q = meta.height
            report["panels"][panel] = {}
            for arm_name, npz_list in arm_map.items():
                cands = _extract_topk_candidates([Path(p) for p in npz_list], meta, pack.vocab, args.top_k)
                scores, stats = score_forward_v5_live(
                    args.fwd5, cands, q_to_sp, sp_store, device, torch.bfloat16, args.workers
                )
                cands = cands.with_columns(fwd5=pl.Series(scores, dtype=pl.Float32))
                cands.write_parquet(args.out / f"{panel}_{arm_name}_fwd5.parquet")
                report["panels"][panel][arm_name] = {
                    "rows": cands.height,
                    "writer_cond": _eval_mrr(cands, n_q, "writer_cond"),
                    "fwd5": _eval_mrr(cands, n_q, "fwd5"),
                    "score_stats": stats,
                }
                print(
                    f"[{panel} {arm_name}] rows={cands.height} "
                    f"cond_mrr25={report['panels'][panel][arm_name]['writer_cond']['mrr25']:.5f} -> "
                    f"fwd5_mrr25={report['panels'][panel][arm_name]['fwd5']['mrr25']:.5f} "
                    f"(top1={report['panels'][panel][arm_name]['fwd5']['top1']}, "
                    f"reach@{args.top_k}={report['panels'][panel][arm_name]['fwd5']['reach']})",
                    flush=True,
                )

    report["seconds"] = time.monotonic() - t0
    report["scope"] = scope.report()
    (args.out / "fwd5_rerank_summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
