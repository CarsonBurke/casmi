"""The forward model on the inverse model's validation (shared-model plan, stages 0b and 0c).

Each held-out validation spectrum (`casmi.inverse.train.isomer_candidates`: at most `--per-mol` per
structure) ranks its true structure against the same candidate sets as the inverse validation
(`ISOMER_SETS`: same-formula decoys, plus hard decoys, plus near-mass decoys), by the forward model's
log-likelihood of the spectrum (`fwd_ll`) and its explained intensity. Candidates the forward model
cannot featurise rank last. With `--inverse`, the inverse checkpoint scores the same candidates
(retrieval plus cross head, as `val_sum_mrr`) and the report adds complementarity: the Spearman
correlation of the two models' per-spectrum reciprocal ranks, the MRR of their rank average, and the
oracle (the better of the two per spectrum).

Both models must have been kept from the held-out data of these splits (`casmi.holdout.require_kept_from`), so
the validation structures are new to them (checked).

    uv run python -m casmi.studies.fwd_isomer --forward runs/forward/v2/best.pt \
        --inverse runs/inverse/v3_frag/best.pt --out reports/fwd_isomer_v2.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.config import apply_overrides
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.score import forward_scores
from casmi.holdout import require_kept_from
from casmi.inverse.collate import HostCollator
from casmi.inverse.data import InverseShape
from casmi.inverse.model import InverseConfig, InverseModel
from casmi.inverse.train import (
    ISOMER_SETS,
    OWNER,
    InverseTrainConfig,
    IsomerEval,
    MoleculeData,
    candidate_smiles,
    isomer_candidates,
    kept_from,
    rank_true,
    trained_negatives,
    validation_spectra,
)
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[4]


def rank_average(a: np.ndarray, b: np.ndarray, among: np.ndarray, cand_spec: np.ndarray) -> np.ndarray:
    """Minus the sum of each candidate's ranks by `a` and by `b` within its spectrum's candidates in
    `among` (ties averaged): a score that ranks by the rank average (-inf outside `among`)."""
    ranks = (pl.DataFrame({"spec": cand_spec, "a": a, "b": b}).with_row_index("i").filter(pl.Series(among))
             .select("i", -(pl.col("a").rank("average", descending=True).over("spec")
                            + pl.col("b").rank("average", descending=True).over("spec"))))
    out = np.full(len(a), -np.inf)
    out[ranks["i"].to_numpy()] = ranks[:, 1].to_numpy()
    return out


def to_device(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forward", type=Path, default=ROOT / "runs/forward/v2/best.pt")
    ap.add_argument("--inverse", type=Path, help="inverse checkpoint scored on the same candidates")
    ap.add_argument("--per-mol", type=int, default=4)  # as `val_spectra_per_mol`
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    use_expandable_segments()
    device = torch.device("cuda")

    splits = ROOT / args.splits
    held_out = np.load(splits / "train_excluded_mols.npy")
    spectra = SpectrumStore()
    mols = MoleculeData(held_out, graphs=args.inverse is not None)
    # The inverse run's spectrum selection, so its metrics reproduce the run's validation; defaults otherwise.
    inv_cfg = InverseTrainConfig(splits=args.splits)
    if args.inverse is not None:
        apply_overrides(inv_cfg, json.loads((args.inverse.parent / "config.json").read_text()), ignore_unknown=True)
    assert inv_cfg.splits == args.splits
    binding = kept_from(inv_cfg, selection=False)
    # Evaluated, not trained from: how their weights were picked is not inherited.
    require_kept_from(args.forward, torch.load(args.forward, map_location="cpu", weights_only=False), binding,
                      args.splits, legacy_negatives=None, selection=False)
    val = validation_spectra(spectra, mols, inv_cfg)

    if args.inverse is not None:
        state = torch.load(args.inverse, map_location=device, weights_only=False)
        require_kept_from(args.inverse, state, binding, args.splits,
                          legacy_negatives=trained_negatives(args.inverse, state["config"]), selection=False)
        model = InverseModel(InverseConfig(**state["config"]["model"])).to(device)
        model.load_state_dict(state["model"])
        run_cfg = json.loads((args.inverse.parent / "config.json").read_text())
        shape = InverseShape(**run_cfg["shape"])
        ev = IsomerEval(val, spectra.mol_id, mols, HostCollator(shape, spectra, mols), args.per_mol,
                        workers=args.workers)
        specs, cand_src, cand_row = ev.specs, ev.cand_src, ev.cand_row
        forward = GraphedForward(model, compile_static(model, run_cfg["compile_mode"]), StaticBatch(shape, device),
                                 torch.bfloat16)
        bi, cross = ev.scores(forward, model.scale().item(), device)
        inverse = bi + cross if cross is not None else bi
        del forward, model
        torch.cuda.empty_cache()
    else:
        specs, cand_src, cand_row = isomer_candidates(val, spectra.mol_id, mols, args.per_mol)
        inverse = None

    cand_spec_np = np.cumsum(cand_src == OWNER) - 1
    print(f"{len(specs)} spectra, {len(cand_src)} candidates", flush=True)
    cands = pl.DataFrame({"qid": cand_spec_np, "ik14": np.arange(len(cand_src)).astype(str),
                          "smiles": candidate_smiles(cand_src, cand_row)})
    scored = forward_scores(args.forward, cands, {k: [int(s)] for k, s in enumerate(specs)}, spectra, args.workers)
    unscored = scored["fwd_ll"].is_null().to_numpy()
    fwd_ll = to_device(scored["fwd_ll"].fill_null(-np.inf).to_numpy().astype(np.float32), device)
    fwd_ex = to_device(scored["fwd_explained"].fill_null(-np.inf).to_numpy().astype(np.float32), device)
    cand_spec, is_true = to_device(cand_spec_np, device), to_device(cand_src == OWNER, device)
    first = to_device(np.nonzero(cand_src == OWNER)[0], device)

    report = {"forward": str(args.forward), "inverse": str(args.inverse) if args.inverse else None,
              "spectra": len(specs), "candidates": len(cand_src), "unscored": int(unscored.sum()),
              "unscored_true": int(unscored[cand_src == OWNER].sum())}
    for prefix, sources in ISOMER_SETS.items():
        among = to_device(np.isin(cand_src, sources), device)
        rr_fwd, ce_fwd = rank_true(fwd_ll, among, cand_spec, first, is_true)
        report[f"fwd_{prefix}_mrr"] = rr_fwd.mean().item()
        report[f"fwd_{prefix}_ce"] = ce_fwd.mean().item()
        report[f"fwd_{prefix}_explained_mrr"] = rank_true(fwd_ex, among, cand_spec, first, is_true)[0].mean().item()
        report[f"{prefix}_candidates"] = float(among.sum().item() / len(specs))
        if inverse is not None:
            rr_inv = rank_true(inverse, among, cand_spec, first, is_true)[0]
            avg = rank_average(fwd_ll.cpu().numpy(), inverse.cpu().numpy(), among.cpu().numpy(), cand_spec_np)
            rr_avg = rank_true(to_device(avg.astype(np.float32), device), among, cand_spec, first, is_true)[0]
            a, b = rr_fwd.cpu().numpy(), rr_inv.cpu().numpy()
            report |= {f"inv_{prefix}_mrr": float(b.mean()), f"rankavg_{prefix}_mrr": rr_avg.mean().item(),
                       f"oracle_{prefix}_mrr": float(np.maximum(a, b).mean()),
                       f"spearman_{prefix}_rr": float(pl.DataFrame({"a": a, "b": b}).select(
                           pl.corr("a", "b", method="spearman")).item())}
    for k, v in report.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
