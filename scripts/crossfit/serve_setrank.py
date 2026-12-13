from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import rankeval
from casmi.pipeline.crossfit.setrank_serve import (
    load_schema,
    rank_top_k_predictions,
    score_panel_ensemble,
    score_panel_oof,
    write_offline_keys,
    write_serve_csv,
)


def _csv_ints(raw: str | None) -> tuple[int, ...] | None:
    if not raw:
        return None
    vals = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    return vals or None


def run(args: argparse.Namespace) -> int:
    _, schema = load_schema(args.schema)
    folds_subset = _csv_ints(args.folds)
    if args.mode == "oof":
        work_df, scores, _ = score_panel_oof(
            args.run_dir,
            args.panel,
            args.schema,
            device=args.device,
            fp_dir=args.fp_dir,
            batch_size=args.batch_size,
            folds_subset=folds_subset,
        )
    else:
        work_df, scores, _ = score_panel_ensemble(
            args.run_dir,
            args.panel,
            args.schema,
            device=args.device,
            fp_dir=args.fp_dir,
            batch_size=args.batch_size,
            folds_subset=folds_subset,
            calibrate_temperature=args.calibrate_temperature,
        )

    eff_key_col = schema.key_col if args.key_col is None else args.key_col
    top_smiles, top_keys = rank_top_k_predictions(
        work_df,
        scores,
        id_col=args.id_col,
        smiles_col=args.smiles_col,
        key_col=eff_key_col,
        max_rank=args.max_rank,
    )
    write_serve_csv(top_smiles, args.out_csv, max_rank=args.max_rank)
    if args.out_offline_keys is not None:
        write_offline_keys(top_keys, args.out_offline_keys)

    if args.verify:
        offline_keys = (
            json.loads(args.out_offline_keys.read_text(encoding="utf-8"))
            if args.out_offline_keys is not None
            else top_keys
        )
        parity = rankeval.verify_serve_parity(offline_keys, args.out_csv, max_rank=args.max_rank)
        print(json.dumps(parity, indent=2), flush=True)
        return 0 if parity["pass"] else 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="serve_setrank")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--schema", type=Path, required=True)
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-offline-keys", type=Path, default=None)
    ap.add_argument("--mode", choices=("oof", "ensemble"), default="ensemble")
    ap.add_argument("--id-col", default="bag")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--key-col", default=None)
    ap.add_argument("--max-rank", type=int, default=MAX_RANK)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fp-dir", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--calibrate-temperature", action="store_true")
    ap.add_argument("--verify", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
