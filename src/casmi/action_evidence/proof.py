"""Queued production-shape execution proof; explicitly no scientific-quality claim."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import default_collate

from casmi.action_evidence.data import sha256, write_json
from casmi.action_evidence.device import require_cuda_bf16
from casmi.action_evidence.model import ActionEvidence, EvidenceConfig
from casmi.action_evidence.runtime import Episodes, candidate_scores


def prove(packet: Path, spectra_path: Path, config_path: Path, out: Path):
    require_cuda_bf16()
    if out.exists():
        raise FileExistsError(out)
    config = json.loads(config_path.read_text())
    dataset = Episodes(packet, spectra_path, False)
    dataset.store.verify()
    dataset.observations.verify()
    b = config["query_windows_per_batch"]
    if b != 4 or dataset.k != 9 or dataset.r != 4 or dataset.store.fragments != 128:
        raise ValueError("proof requires actual production B4/K9/R4/F128/P256 contract")
    # Different actual identities on each step, all fully padded production shape.
    selected, seen = [], set()
    for i, episode in enumerate(dataset.episodes):
        if episode[0] not in seen:
            selected.append(i)
            seen.add(episode[0])
        if len(selected) == 3 * b:
            break
    if len(selected) != 3 * b:
        raise ValueError("need twelve actual eligible identities for production proof")
    torch.manual_seed(0)
    model = ActionEvidence(EvidenceConfig(frozen_dim=dataset.store.dimension, **config["model"])).cuda()
    compiled = torch.compile(lambda batch: candidate_scores(model, batch), mode="reduce-overhead", fullgraph=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"], fused=True)
    events = []
    for step in range(3):
        raw = default_collate([dataset[i] for i in selected[step * b:(step + 1) * b]])
        batch = {name: value.cuda() for name, value in raw.items()}
        optimizer.zero_grad(set_to_none=True)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores, local = compiled(batch)
            per_window = F.cross_entropy(scores, batch["target"], reduction="none")
            loss = (per_window * batch["weight"]).mean() * (len(dataset) / dataset.identities)
        loss.backward()
        with torch.no_grad():
            if not torch.isfinite(loss).item():
                raise ValueError("nonfinite production proof loss")
            if not torch.isfinite(scores.masked_fill(~batch["candidate_valid"], 0)).all().item():
                raise ValueError("nonfinite supported production scores")
            if not torch.isfinite(local).all().item():
                raise ValueError("nonfinite production local evidence")
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            norms = torch.stack(torch._foreach_norm(gradients))
            if not torch.isfinite(norms).all().item() or norms.square().sum().item() == 0:
                raise ValueError("nonfinite or entirely zero production gradients")
            gradient_groups = {}
            prefixes = {"chemistry": ("chemistry.",), "observation": ("observation.",),
                        "bipartite": ("peak_", "fragment_to_peak", "ion_bias", "error_scale", "bipartite_output"),
                        "relations": ("blocks.", "relation_summary."), "readout": ("local.", "interaction.")}
            for name, starts in prefixes.items():
                group = [p.grad for key, p in model.named_parameters() if key.startswith(starts) and p.grad is not None]
                gradient_groups[name] = float(torch.stack(torch._foreach_norm(group)).square().sum().sqrt().item())
        optimizer.step()
        if not torch.isfinite(torch.stack(torch._foreach_norm(list(model.parameters())))).all().item():
            raise ValueError("nonfinite parameters after fused optimizer")
        events.append({"step": step + 1, "seconds_including_compile_if_first": time.perf_counter() - started,
                       "loss_for_numerics_only": loss.item(), "gradient_l2": float(norms.square().sum().sqrt().item()),
                       "gradient_l2_by_branch": gradient_groups,
                       "input_shapes": {name: list(value.shape) for name, value in raw.items()}})
    out.mkdir(parents=True)
    write_json(out / "proof.json", {"quality_evidence": False, "scope": "production-shape execution/numerics only",
                                    "compiled": True, "autocast": "cuda-bfloat16", "model": asdict(model.cfg),
                                    "population_sha256": sha256(packet / "manifest.json"),
                                    "frozen_sha256": sha256(packet / "frozen/manifest.json"),
                                    "observations_sha256": sha256(packet / "observations/manifest.json"),
                                    "frozen_encoder_checkpoint_sha256": dataset.store.manifest["checkpoint_sha256"],
                                    "config_sha256": sha256(config_path),
                                    "actual_query_ids": [dataset.episodes[i][0] for i in selected],
                                    "code": {str(p): sha256(p) for p in Path(__file__).parent.glob("*.py")},
                                    "steps": events,
                                    "post_first_step_seconds_mean": float(np.mean([e["seconds_including_compile_if_first"]
                                                                                   for e in events[1:]]))})
