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
