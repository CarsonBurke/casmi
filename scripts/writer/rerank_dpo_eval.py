"""Score `C3-Writer-DPO` top-48 right-formula rollouts with `SpecUni v3` and `Forward-v5-Physics-v3`.

Also evaluates the `analog_v5_24k (constrained_v2) U dpo_v4_ls` ensemble union (measuring true
complementarity / orthogonality of the rollout-calibrated DPO checkpoint).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA_ROOT = ROOT if (ROOT / "data/corpus/spectra_store").exists() else ROOT.parents[1]

from casmi import usage  # noqa: E402
from casmi.aligned.holdout import queries as holdout_queries  # noqa: E402
from casmi.aligned.pack import WriterPack  # noqa: E402
from casmi.cuda_graph import use_expandable_segments  # noqa: E402
from casmi.spectra import SpectrumStore  # noqa: E402
from casmi.v8_unify.serve_engines import score_forward_v5_live  # noqa: E402
from casmi.writer.specuni_score import (  # noqa: E402
    DEFAULT_SPECUNI_V3,
    eval_rerank_metrics,
    score_cands_with_specuni,
)
from scripts.writer.rerank_forward_v5 import _extract_topk_candidates  # noqa: E402

DEFAULT_PACK = DATA_ROOT / "data/tmp/writer_analog_20261124/wpack2_p128_guarded"
DEFAULT_FWD5 = DATA_ROOT / "runs/forward/v5-physics-v3/ema_fixed.pt"
NP500_DIR = DATA_ROOT / "data/tmp/verifier_20261122/np500"
NP500_SPECTRA = DATA_ROOT / "data/bench/np-series/input-v1/input/spectra_store"


def _z_blend(df: pl.DataFrame, col_a: str, col_b: str, w_a: float = 0.6) -> pl.Series:
    def _z(c: str) -> pl.Expr:
        v = pl.col(c).cast(pl.Float64).fill_nan(None)
        return (v - v.mean().over("qid")) / v.std(ddof=0).over("qid").fill_null(1.0).replace(0.0, 1.0)

    return df.select((w_a * _z(col_a) + (1.0 - w_a) * _z(col_b)).alias("z_blend"))["z_blend"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--specuni", type=Path, default=DATA_ROOT / DEFAULT_SPECUNI_V3)
    ap.add_argument("--fwd5", type=Path, default=DEFAULT_FWD5)
    ap.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=48)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arms", required=True, help="JSON dict mapping panel -> {arm_name: [npz_paths]}")
    args = ap.parse_args()

    t0 = time.monotonic()
    use_expandable_segments()
    args.out.mkdir(parents=True, exist_ok=True)
    tmp_root = args.out / "_tmp_pack"
    arms_spec = json.loads(args.arms)
    pack = WriterPack(args.pack)
    device = torch.device("cuda")
    report: dict = {"specuni": str(args.specuni), "fwd5": str(args.fwd5), "top_k": args.top_k, "panels": {}}

    with usage.Scope() as scope:
        for panel, arm_map in arms_spec.items():
            if panel == "z_np":
                hq = holdout_queries(pack, DATA_ROOT / "data/aligned/holdouts/novel_z.parquet").filter(pl.col("pool") == "z_np").sort("qid")
                sp_map = pl.read_parquet(pack.path / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
                q_to_sp = {int(q): [int(sp_map[int(x)]) for x in sp] for q, sp in hq.select("qid", "spectra").iter_rows()}
                sp_store = SpectrumStore(DATA_ROOT / "data/corpus/spectra_store")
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
                wdir = tmp_root / f"{panel}_{arm_name}"
                try:
                    su_sc, su_fw, su_pa, su_tel = score_cands_with_specuni(
                        cands, q_to_sp, sp_store, args.specuni, device, workers=args.workers, work_dir=wdir
                    )
                finally:
                    shutil.rmtree(wdir, ignore_errors=True)
                fwd_sc, fwd_tel = score_forward_v5_live(
                    args.fwd5, cands, q_to_sp, sp_store, device, torch.bfloat16, args.workers
                )
                scored = cands.with_columns(
                    specuni_v3=pl.Series(su_sc, dtype=pl.Float32),
                    specuni_v3_fwd=pl.Series(su_fw, dtype=pl.Float32),
                    specuni_v3_pabs=pl.Series(su_pa, dtype=pl.Float32),
                    fwd5=pl.Series(fwd_sc, dtype=pl.Float32),
                )
                scored = scored.with_columns(su_fwd5_blend=_z_blend(scored, "specuni_v3", "fwd5", 0.6))
                scored.write_parquet(args.out / f"{panel}_{arm_name}_scored.parquet")

                res = {
                    "rows": scored.height,
                    "writer_cond": eval_rerank_metrics(scored, n_q, "writer_cond"),
                    "fwd5": eval_rerank_metrics(scored, n_q, "fwd5"),
                    "specuni_v3": eval_rerank_metrics(scored, n_q, "specuni_v3"),
                    "su_fwd5_blend": eval_rerank_metrics(scored, n_q, "su_fwd5_blend"),
                    "specuni_tel": su_tel,
                    "fwd5_tel": fwd_tel,
                }
                report["panels"][panel][arm_name] = res
                print(
                    f"[{panel} {arm_name}] reach@{args.top_k}={res['specuni_v3']['reach']} | "
                    f"cond={res['writer_cond']['mrr25']:.5f} | "
                    f"fwd5={res['fwd5']['mrr25']:.5f} (t1={res['fwd5']['top1']}, t5={res['fwd5']['top5']}) | "
                    f"specuni_v3={res['specuni_v3']['mrr25']:.5f} (t1={res['specuni_v3']['top1']}, t5={res['specuni_v3']['top5']}) | "
                    f"blend={res['su_fwd5_blend']['mrr25']:.5f}",
                    flush=True,
                )

    shutil.rmtree(tmp_root, ignore_errors=True)
    report["seconds"] = round(time.monotonic() - t0, 2)
    report["scope"] = scope.report()
    (args.out / "dpo_rerank_summary.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
