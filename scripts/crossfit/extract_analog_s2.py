from __future__ import annotations

import argparse
from pathlib import Path

from casmi.pipeline.crossfit import analog_engine, panel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=panel.RUNS / "analog_s2")
    ap.add_argument("--max-reps", type=int, default=4)
    ap.add_argument("--ext-gnps-dir", type=Path, default=None)
    ap.add_argument("--ext-mb-path", type=Path, default=None)
    ap.add_argument("--ext-max-reps", type=int, default=2)
    ap.add_argument("--mask-mode", choices=("batch", "no_absent", "fold_disjoint"), default="batch")
    ap.add_argument("--held-fold", type=int, default=None)
    ap.add_argument("--analog-win", type=float, default=200.0)
    ap.add_argument("--k-prefilter", type=int, default=300)
    ap.add_argument("--k-channel", type=int, default=150)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    df_cls, df_all = analog_engine.extract_panel_analogs(
        args.out_dir,
        max_reps=args.max_reps,
        ext_gnps_dir=args.ext_gnps_dir,
        ext_mb_path=args.ext_mb_path,
        ext_max_reps=args.ext_max_reps,
        mask_mode=args.mask_mode,
        held_fold=args.held_fold,
        analog_win=args.analog_win,
        k_prefilter=args.k_prefilter,
        k_channel=args.k_channel,
        top_k=args.top_k,
        force=args.force,
    )
    print(f"extracted class={df_cls.height:,} all={df_all.height:,} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
