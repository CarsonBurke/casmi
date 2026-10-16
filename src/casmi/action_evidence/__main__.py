"""All compute-bearing commands must be queued by the experiment owner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi.action_evidence.data import produce
from casmi.action_evidence.export import export, export_estimate
from casmi.action_evidence.materialize import materialize, observation_estimate
from casmi.action_evidence.preparation import prepare_chemistry
from casmi.action_evidence.price import price
from casmi.action_evidence.proof import prove, prove_residual
from casmi.action_evidence.repair import independent_evaluate, propose
from casmi.action_evidence.runtime import compare, score, score_baseline, train


def main():
    ap = argparse.ArgumentParser(__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("produce")
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--splits", type=Path, default=Path("data/splits"))
    p.add_argument("--source-attestation", type=Path, required=True,
                   help="existing audited measured-alignment prepared/manifest.json")
    p.add_argument("--negatives", type=int, default=8)
    p.add_argument("--max-acquisitions", type=int, default=4)
    p.add_argument("--train-identity-budget", type=int, default=24000)
    p.add_argument("--normalization-workers", type=int, default=4)
    p = sub.add_parser("estimate")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--fragments", type=int, default=128)
    p.add_argument("--frozen-dim", type=int, default=256)
    p = sub.add_parser("export")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--spectra", type=Path, default=Path("data/corpus/spectra_store"))
    p.add_argument("--fragments", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--molecules-per-batch", type=int, default=256)
    p.add_argument("--allow-conditional", action="store_true")
    p = sub.add_parser("materialize")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--spectra", type=Path, default=Path("data/corpus/spectra_store"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--chunk-rows", type=int, default=64)
    p.add_argument("--session-seconds", type=float)
    p = sub.add_parser("prepare-chemistry")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--reuse-cache", type=Path)
    p.add_argument("--shard-size", type=int, default=256)
    p.add_argument("--session-seconds", type=float)
    p = sub.add_parser("train")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--spectra", type=Path, default=Path("data/corpus/spectra_store"))
    p.add_argument("--config", type=Path, default=Path("configs/action_evidence/relational_v1.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variant", choices=["relational", "no-pairwise-bias", "correspondence-broken", "structure-only",
                                        "residual-full", "residual-summary-only"],
                   default="relational")
    p.add_argument("--session-minutes", type=float, default=0.)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--training-view", type=Path,
                   help="Explicit source-bound training rival view; never changes evaluation candidates.")
    p = sub.add_parser("score")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--spectra", type=Path, default=Path("data/corpus/spectra_store"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline", type=Path)
    p = sub.add_parser("score-baseline")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("prove")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--spectra", type=Path, default=Path("data/corpus/spectra_store"))
    p.add_argument("--config", type=Path, default=Path("configs/action_evidence/relational_v1.json"))
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("prove-residual")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--spectra", type=Path, default=Path("data/corpus/spectra_store"))
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("--treatment", type=Path, required=True)
    p.add_argument("--control", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("price")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--spectra", type=Path, default=Path("data/corpus/spectra_store"))
    p.add_argument("--config", type=Path, default=Path("configs/action_evidence/relational_v1.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[4, 8, 16])
    p.add_argument("--timed-batches", type=int, default=16)
    p = sub.add_parser("propose")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--scored", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parents", type=int, default=3)
    p.add_argument("--budget", type=int, default=32)
    p = sub.add_parser("independent-evaluate")
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--scorer-receipt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "produce":
        produce(args.root, args.out, args.candidates, args.splits, args.negatives,
                args.max_acquisitions, args.train_identity_budget, args.source_attestation, args.normalization_workers)
    elif args.command == "estimate":
        molecules = pl.scan_parquet(args.packet / "molecules.parquet").select(pl.len()).collect().item()
        print(json.dumps({"frozen": export_estimate(molecules, args.fragments, args.frozen_dim),
                          "observations": observation_estimate(args.packet, args.fragments)}, indent=2))
    elif args.command == "export":
        export(args.packet, args.checkpoint, args.provenance, args.spectra, args.fragments,
               args.workers, args.allow_conditional, args.molecules_per_batch)
    elif args.command == "materialize":
        result = materialize(args.packet, args.spectra, workers=args.workers,
                             chunk_rows=args.chunk_rows, session_seconds=args.session_seconds)
        print(json.dumps(result))
        if result["status"] == "resume":
            raise SystemExit(75)
    elif args.command == "prepare-chemistry":
        result = prepare_chemistry(args.packet, args.workers, args.reuse_cache, args.shard_size, args.session_seconds)
        if result.get("status") == "resume":
            print(json.dumps(result))
            raise SystemExit(75)
        print(json.dumps({"status": "complete", "molecules": result["molecules"]}))
    elif args.command == "train":
        train(args.packet, args.spectra, args.config, args.out, args.variant, args.session_minutes, args.baseline,
              args.training_view)
    elif args.command == "score":
        score(args.packet, args.spectra, args.checkpoint, args.out, args.baseline)
    elif args.command == "score-baseline":
        score_baseline(args.packet, args.out, args.baseline)
    elif args.command == "propose":
        propose(args.packet, args.scored, args.out, args.parents, args.budget)
    elif args.command == "independent-evaluate":
        independent_evaluate(args.packet, args.scores, args.scorer_receipt, args.out)
    elif args.command == "compare":
        compare(args.treatment, args.control, args.out)
    elif args.command == "prove":
        prove(args.packet, args.spectra, args.config, args.out)
    elif args.command == "prove-residual":
        prove_residual(args.packet, args.spectra, args.config, args.baseline, args.out)
    elif args.command == "price":
        price(args.packet, args.spectra, args.config, args.out, tuple(args.batch_sizes), args.timed_batches)


if __name__ == "__main__":
    main()
