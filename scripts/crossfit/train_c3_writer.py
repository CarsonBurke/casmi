from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from casmi.models.writer.model import WriterConfig
from casmi.models.writer.train import TrainRecipe, train_writer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--held", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--muon-lr", type=float, default=0.005)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--decay", type=int, default=3_000)
    ap.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--use-synth", action="store_true")
    ap.add_argument("--use-np-prior", action="store_true")
    ap.add_argument("--use-struct-nbrs", action="store_true")
    ap.add_argument("--alone-ctx-p", type=float, default=0.65)
    ap.add_argument("--fp-cond", action="store_true")
    ap.add_argument("--fp-tokens", type=int, default=16)
    ap.add_argument("--fp-bit-dropout", type=float, default=None)
    ap.add_argument("--fp-gate-init", type=float, default=None)
    ap.add_argument("--fp-mask-invalid", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp-noise-mode", choices=("correlated", "iid"), default="correlated")
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--hard-analog-curriculum", action="store_true")
    ap.add_argument("--fp-drop-p", type=float, default=0.50)
    ap.add_argument("--alone-fp-drop-p", type=float, default=0.25)
    ap.add_argument("--alone-weight", type=float, default=-1.0)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--val-bag-ckpt", default="")
    ap.add_argument("--val-real-fp-npz", default="")
    ap.add_argument("--oof-fp-path", default="")
    ap.add_argument("--early-stop-patience", type=int, default=0)
    ap.add_argument("--analog-idx-dir", default="")
    ap.add_argument("--analog-nbrs-dir", default="")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--config-json", default="")
    ap.add_argument("--recipe-json", default="")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_dict = asdict(WriterConfig())
    cfg_dict["fp_cond"] = bool(args.fp_cond)
    cfg_dict["fp_tokens"] = int(args.fp_tokens)
    cfg_dict["fp_bit_dropout"] = (
        float(args.fp_bit_dropout) if args.fp_bit_dropout is not None else (0.25 if args.fp_cond else 0.0)
    )
    cfg_dict["fp_gate_init"] = (
        float(args.fp_gate_init)
        if args.fp_gate_init is not None
        else (0.0 if (args.fp_cond and args.init_ckpt) else None)
    )
    cfg_dict["fp_mask_invalid"] = (
        bool(args.fp_mask_invalid) if args.fp_mask_invalid is not None else bool(args.fp_cond)
    )
    cfg_dict["dropout"] = float(args.dropout) if args.dropout is not None else (0.05 if args.fp_cond else 0.0)
    if args.config_json:
        cfg_dict.update(json.loads(args.config_json))
    cfg = WriterConfig(**cfg_dict)

    rec_dict = asdict(
        TrainRecipe(
            held=tuple(int(x) for x in args.held),
            steps=args.steps,
            minutes=args.minutes,
            lr=args.lr,
            muon_lr=args.muon_lr,
            warmup=args.warmup,
            decay=args.decay,
            schedule=args.schedule,
            seed=args.seed,
            workers=args.workers,
            eval_every=args.eval_every,
            log_every=args.log_every,
            use_synth=args.use_synth,
            use_np_prior=args.use_np_prior,
            use_struct_nbrs=args.use_struct_nbrs,
            alone_ctx_p=args.alone_ctx_p,
            hard_analog_curriculum=args.hard_analog_curriculum,
            fp_drop_p=args.fp_drop_p,
            alone_fp_drop_p=args.alone_fp_drop_p,
            alone_weight=args.alone_weight,
            fp_noise_mode=args.fp_noise_mode,
            init_ckpt=args.init_ckpt,
            val_bag_ckpt=args.val_bag_ckpt,
            val_real_fp_npz=args.val_real_fp_npz,
            oof_fp_path=args.oof_fp_path,
            early_stop_patience=args.early_stop_patience,
            analog_idx_dir=args.analog_idx_dir,
            analog_nbrs_dir=args.analog_nbrs_dir,
            compile_model=not args.no_compile,
        )
    )
    if args.recipe_json:
        rec_dict.update(json.loads(args.recipe_json))
        if isinstance(rec_dict.get("held"), list):
            rec_dict["held"] = tuple(int(x) for x in rec_dict["held"])
    recipe = TrainRecipe(**rec_dict)
    summary = train_writer(args.out, cfg, recipe, device=args.device)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
