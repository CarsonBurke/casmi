"""Frozen-head logit-gradient mass diagnostic; no optimization or quality claims."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi.cuda_graph import GraphedForward, StaticBatch, use_expandable_segments
from casmi.forward.reductions import require_native_bf16
from casmi.inverse.objectives import (
    adjusted_logits,
    negative_probability_mass,
    owned_formula_mask,
    retrieval_masks,
)
from casmi.studies import sigreg_infonce_probe as probe

NAMES = [
    "positive",
    "owned_same_formula",
    "other_owner_same_formula",
    "different_formula",
    "negative_total",
    "global_ce",
    "owned_formula_ce",
    "global_minus_owned_ce",
    "owned_fraction_of_negative_mass",
    "same_formula_fraction_of_negative_mass",
    "counted_rows",
    "owned_discriminative_rows",
    "mean_owned_negative_count",
    "mean_other_same_formula_negative_count",
    "mean_different_formula_negative_count",
]


def loss_diagnostic(logits, batch):
    """Exact masks/softmax masses; negative logit CE gradients equal probabilities."""
    B, M = logits.shape
    C, target, positive, counted, eligible = retrieval_masks(batch, B, M)
    weights = counted.to(logits.dtype) / counted.sum().clamp_min(1)
    global_safe = torch.where(counted[:, None], logits.masked_fill(~eligible, -torch.inf), 0)
    global_ce = (weights * F.cross_entropy(global_safe, target, reduction="none")).sum()
    own = owned_formula_mask(batch, B, C)
    own_idx = target[:, None] + torch.arange(C, device=logits.device)[None, :]
    own_logits = logits.gather(1, own_idx)
    own_safe = torch.where(counted[:, None], own_logits.masked_fill(~own, -torch.inf), 0)
    own_ce = (weights * F.cross_entropy(own_safe, torch.zeros_like(target), reduction="none")).sum()
    mass = negative_probability_mass(logits, batch)
    negative = eligible & ~positive
    same = (batch["mol_formula"][None] == batch["mol_formula"][target, None]).all(-1)
    owned = torch.arange(M, device=logits.device)[None] // C == torch.arange(B, device=logits.device)[:, None]
    denominator = mass["negative_total"].clamp_min(torch.finfo(logits.dtype).tiny)

    def count(mask):
        return (weights * mask.sum(1)).sum()

    return torch.stack(
        [
            *(mass[name] for name in NAMES[:5]),
            global_ce,
            own_ce,
            global_ce - own_ce,
            mass["owned_same_formula"] / denominator,
            (mass["owned_same_formula"] + mass["other_owner_same_formula"]) / denominator,
            counted.sum().to(logits.dtype),
            (counted & (own.sum(1) >= 2)).sum().to(logits.dtype),
            count(negative & owned & same),
            count(negative & ~owned & same),
            count(negative & ~same),
        ]
    )


class Audit(nn.Module):
    def __init__(self, heads, features, plan):
        super().__init__()
        self.heads, self.features, self.plan = heads, features, plan

    def forward(self, views):
        sr, owner = views["spec_row"], views["owner_row"]
        roster = self.plan["train_candidates"][owner].flatten()
        mr = torch.cat([roster, roster.new_full((1,), -1)])
        batch = {
            "spec_valid": sr >= 0,
            "mol_valid": (mr >= 0) & self.plan["mol_usable"][mr.clamp_min(0)],
            "mol_hash": self.plan["mol_hash"][mr.clamp_min(0)],
            "target_hash": self.plan["spec_hash"][sr],
            "mol_formula": self.plan["mol_formula"][mr.clamp_min(0)],
        }
        out = self.heads(self.features[0][sr], self.features[1][mr.clamp_min(0)])
        with torch.autocast("cuda", enabled=False):
            logits = self.heads.scale() * out["spec"].float() @ out["mol"].float().T
            corrected, rows, references = adjusted_logits(logits, batch, 1.0, 32)
            return {
                "raw": loss_diagnostic(logits, batch),
                "corrected": loss_diagnostic(corrected, batch),
                "raw_logits": logits,
                "scale": self.heads.scale(),
                "correction_coverage": rows.float().mean(),
                "minimum_valid_column_references": references.masked_fill(~batch["mol_valid"], len(sr)).min(),
                **batch,
            }


@torch.inference_mode()
def run(args):
    started = time.monotonic()
    use_expandable_segments()
    require_native_bf16()
    plan, manifest = probe.read_plan(args.out)
    bindings = {}
    for kind in ("spec", "mol"):
        path = args.out / f"{kind}_features.json"
        record = json.loads(path.read_text())
        if not record["complete"] or record["binding"] != probe.extraction_binding(args, manifest, kind):
            raise ValueError("raw feature cache incomplete or stale")
        if probe.digest(args.out / f"{kind}_features.npy") != record["sha256"]:
            raise ValueError("raw feature payload changed")
        bindings[kind] = probe.digest(path)
    device = torch.device("cuda")
    features = tuple(
        torch.tensor(np.load(args.out / f"{kind}_features.npy", mmap_mode="r"), device=device)
        for kind in ("spec", "mol")
    )
    tensors = {
        name: torch.tensor(plan[name], device=device)
        for name in ("train_candidates", "mol_usable", "mol_hash", "spec_hash", "mol_formula")
    }
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)["model"]
    heads = probe.Heads(state).to(device).eval().requires_grad_(False)
    shape = probe.ProbeShape(256)
    identities = plan["spec_hash"][plan["train_spec_rows"]]
    declared = [rows for rows in probe.epoch_batches(identities, 256, 0) if len(rows) == 256][:4]
    if len(declared) != 4:
        raise ValueError("audit requires four complete training batches")
    module = Audit(heads, features, tensors).eval()
    forward = GraphedForward(
        module,
        torch.compile(module, fullgraph=True, dynamic=False),
        StaticBatch(shape, device),
        torch.bfloat16,
    )
    reports, payload = [], {}
    for i, rows in enumerate(declared):
        spec_rows, owner_rows = plan["train_spec_rows"][rows], plan["train_owner_idx"][rows]
        values = forward(shape.collate(spec_rows, owner_rows))
        report = {name: dict(zip(NAMES, values[name].tolist(), strict=True)) for name in ("raw", "corrected")}
        report.update(
            {
                name: float(values[name].item())
                for name in ("scale", "correction_coverage", "minimum_valid_column_references")
            }
        )
        if not all(np.isfinite(list(report[name].values())).all() for name in ("raw", "corrected")):
            raise ValueError("nonfinite diagnostic")
        reports.append(report)
        for name in ("raw_logits", "spec_valid", "mol_valid", "mol_hash", "target_hash", "mol_formula"):
            payload[f"batch_{i}_{name}"] = values[name].cpu().numpy()
        payload[f"batch_{i}_spec_rows"], payload[f"batch_{i}_owner_rows"] = spec_rows, owner_rows
    destination = args.out.parent / "sigreg_probe_loss_audit_batches.npz"
    np.savez_compressed(destination, **payload)
    report = {
        "binding": {
            "plan": probe.digest(args.out / "plan.json"),
            "features": bindings,
            "checkpoint": probe.digest(args.ckpt),
            "code": probe.digest(Path(__file__)),
            "probe_heads_and_batch_stream": probe.digest(Path(probe.__file__)),
            "objectives": probe.digest(probe.ROOT / "src/casmi/inverse/objectives.py"),
        },
        "selection": "first four complete256-row batches of fixed epoch0 probe stream; original checkpoint heads",
        "scope": "negative CE logit-gradient probability mass; not parameter-gradient attribution or training efficacy",
        "loss_support": "global_ce and owned_formula_ce use identical all-counted-row weights; singleton owned sets contribute zero owned CE. Training iso_loss instead averages only owned-discriminative rows, whose count is reported separately.",
        "correction": {
            "alpha": 1.0,
            "topk": 32,
            "references": "exact counted off-owner non-equivalent batch rows",
        },
        "no_optimizer_or_updates": True,
        "cuda_graph_captured": forward.graph is not None,
        "payload": {"path": str(destination), "sha256": probe.digest(destination)},
        "batches": reports,
        "mean": {
            name: {key: float(np.mean([row[name][key] for row in reports])) for key in NAMES}
            for name in ("raw", "corrected")
        },
        "seconds": time.monotonic() - started,
    }
    probe.atomic_json(args.out.parent / "sigreg_probe_loss_audit.json", report)
    print(json.dumps({key: report[key] for key in ("mean", "seconds")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=probe.DEFAULT.parent / "sigreg_probe_v2")
    parser.add_argument("--ckpt", type=Path, default=probe.CKPT)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
