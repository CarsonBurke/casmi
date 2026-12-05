"""100% Zero-LightGBM Native SpecWorld Arm Serving Entry Point (`ProposalTape` -> `PurePhysicsJudge` -> `OpenSupportKeyPosterior`).

Runs completely cold with `lightgbm` absent or blocked (`sys.modules['lightgbm'] = None`).
Supports zero-friction plug-in judges (`--specuni-v30-parquet`, `--ura-v21-parquet`).
Strictly ZERO LightGBM, ZERO legacy `s2`/`Arm1`/`Arm2`, ZERO `pc_sids`, ZERO sealed H2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

_WT_ROOT = Path(__file__).resolve().parents[2]
if str(_WT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_WT_ROOT / "src"))

from casmi.specworld.data import check_unsealed  # noqa: E402
from casmi.specworld.native_arm import (  # noqa: E402
    PLUGIN_SLOT_SPECUNI_V30,
    PLUGIN_SLOT_URA_V21,
    JudgeRegistry,
    OpenSupportKeyPosterior,
    ProposalTape,
    assert_no_lightgbm_loaded,
)


def run_native_zero_lgbm_serve(
    offers_parquet: Path,
    model_json: Path,
    out_dir: Path,
    *,
    specuni_v30_parquet: Path | None = None,
    ura_v21_parquet: Path | None = None,
    c3_prior_shift: float = 0.0,
    top_k: int = 25,
    workers: int = 1,
) -> dict[str, object]:
    """Execute the complete 100% Zero-LightGBM Native SpecWorld Arm and emit Top-25 canonical keys."""
    assert_no_lightgbm_loaded("serve_native_zero_lgbm")
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = OpenSupportKeyPosterior.load(check_unsealed(model_json))
    reg = JudgeRegistry(model.engines)
    raw = pl.read_parquet(check_unsealed(offers_parquet))

    if specuni_v30_parquet is not None:
        raw = reg.attach_plugin_parquet(raw, specuni_v30_parquet, PLUGIN_SLOT_SPECUNI_V30)
    if ura_v21_parquet is not None:
        raw = reg.attach_plugin_parquet(raw, ura_v21_parquet, PLUGIN_SLOT_URA_V21)

    tape = ProposalTape.from_raw_offers(raw, workers=workers)
    issued, q_states, probs = model.issue_top25(
        tape,
        registry=reg,
        k=top_k,
        c3_prior_shift=c3_prior_shift,
        enforce_no_lightgbm=True,
    )

    # Hard fail-closed verification
    assert_no_lightgbm_loaded("serve_native_zero_lgbm:post")
    nan_count = int(np.sum(~np.isfinite(probs)))
    if nan_count > 0:
        raise RuntimeError(f"Non-finite posterior probabilities detected: {nan_count}")
    dup_qids = 0
    for sml in issued["smiles"].to_list():
        if len(sml) != len(set(sml)):
            dup_qids += 1
    if dup_qids > 0:
        raise RuntimeError(f"Duplicate SMILES detected in {dup_qids} issued lists")

    sub_p = out_dir / "issued_top25.parquet"
    qs_p = out_dir / "query_states.parquet"
    issued.write_parquet(sub_p)
    q_states.write_parquet(qs_p)

    receipt: dict[str, object] = {
        "version": model.version,
        "lightgbm_in_sys_modules": sys.modules.get("lightgbm") is not None,
        "n_queries": int(issued.height),
        "n_canonical_rows": int(tape.rows.height),
        "nan_count": nan_count,
        "dup_qids": dup_qids,
        "active_engines": [e.name for e in reg.engines],
        "mean_p_in_db": round(float(q_states["p_in_db"].mean()), 5) if q_states.height > 0 else 0.0,
        "mean_p_omitted_mass": round(float(q_states["p_omitted_mass"].mean()), 5) if q_states.height > 0 else 0.0,
        "mean_p_absent_cov": round(float(q_states["p_absent_cov"].mean()), 5) if q_states.height > 0 else 0.0,
        "mean_p_absent_unwritten": round(float(q_states["p_absent_unwritten"].mean()), 5) if q_states.height > 0 else 0.0,
        "wall_s": round(time.monotonic() - t0, 3),
        "outputs": {"issued_top25": str(sub_p), "query_states": str(qs_p)},
    }
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offers", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--specuni-v30-parquet", type=Path, default=None)
    ap.add_argument("--ura-v21-parquet", type=Path, default=None)
    ap.add_argument("--c3-prior-shift", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    rec = run_native_zero_lgbm_serve(
        args.offers,
        args.model,
        args.out_dir,
        specuni_v30_parquet=args.specuni_v30_parquet,
        ura_v21_parquet=args.ura_v21_parquet,
        c3_prior_shift=args.c3_prior_shift,
        top_k=args.top_k,
        workers=args.workers,
    )
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
