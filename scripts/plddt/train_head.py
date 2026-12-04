"""CLI to train `AtomPLDDTHead` on frozen `SpecUni v29` via `mlq` + `gpuscope`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import usage
from casmi.plddt.model import AtomPLDDTConfig
from casmi.plddt.train import DEFAULT_SPECUNI_CKPT, TrainPLDDTConfig, train_atom_plddt


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train Atom-pLDDT head on frozen SpecUni v29")
    p.add_argument("--specuni-ckpt", type=str, default=str(DEFAULT_SPECUNI_CKPT))
    p.add_argument("--dataset-dir", type=str, default="data/tmp/atom_plddt_20261203/mcs_dataset")
    p.add_argument("--out-dir", type=str, default="runs/plddt/atom_plddt_v1")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-pairs", type=int, default=12)
    p.add_argument("--s-max", type=int, default=4)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--d-head", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-graph-layers", type=int, default=2)
    p.add_argument("--w-shuf-var", type=float, default=1.50)
    p.add_argument("--w-shuf-null", type=float, default=0.40)
    p.add_argument("--seed", type=int, default=20261203)
    args = p.parse_args(argv)

    tcfg = TrainPLDDTConfig(
        specuni_ckpt=args.specuni_ckpt,
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_pairs=args.batch_pairs,
        s_max=args.s_max,
        lr=args.lr,
        w_shuf_var=args.w_shuf_var,
        w_shuf_null=args.w_shuf_null,
        seed=args.seed,
    )
    hcfg = AtomPLDDTConfig(
        d_head=args.d_head,
        n_heads=args.n_heads,
        n_graph_layers=args.n_graph_layers,
    )

    with usage.Scope(whole=True) as scope:
        summary = train_atom_plddt(tcfg, hcfg)
    summary["scope"] = scope.report()
    out_p = Path(args.out_dir) / "train_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    print("[train_head] DONE:", json.dumps(summary["best_val"], indent=2), flush=True)


if __name__ == "__main__":
    main()
