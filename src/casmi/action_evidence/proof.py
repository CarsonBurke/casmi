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


def prove_residual(packet: Path, spectra_path: Path, config_path: Path, baseline_path: Path, out: Path):
    """Native execution evidence for both anchored variants; no quality selection."""
    require_cuda_bf16()
    if out.exists():
        raise FileExistsError(out)
    config = json.loads(config_path.read_text())
    dataset = Episodes(packet, spectra_path, False, baseline_path)
    dataset.store.verify()
    dataset.observations.verify()
    b = config["query_windows_per_batch"]
    if b != 4 or dataset.k != 9 or dataset.r != 4 or dataset.store.fragments != 128:
        raise ValueError("residual proof requires B4/K9/R4/F128/P256")
    selected, seen = [], set()
    for i, episode in enumerate(dataset.episodes):
        if episode[0] not in seen:
            selected.append(i)
            seen.add(episode[0])
        if len(selected) == 3 * b:
            break
    if len(selected) != 3 * b:
        raise ValueError("twelve eligible identities required")
    batches = [default_collate([dataset[i] for i in selected[s:s + b]])
               for s in range(0, len(selected), b)]
    bindings = {str(path.resolve()): sha256(path) for path in
                (packet / "manifest.json", packet / "frozen/manifest.json",
                 packet / "observations/manifest.json", config_path, dataset.baseline.manifest_path)}
    code = {str(p.resolve()): sha256(p) for p in Path(__file__).parent.glob("*.py")}
    if bindings[str(dataset.baseline.manifest_path)] != dataset.baseline.manifest_sha256:
        raise ValueError("baseline changed after loading")
    baseline = torch.compile(lambda batch: candidate_scores(None, batch),
                             mode="reduce-overhead", fullgraph=True)
    results = {}
    for variant in ("residual-full", "residual-summary-only"):
        torch.manual_seed(0)
        model = ActionEvidence(EvidenceConfig(frozen_dim=dataset.store.dimension,
            residual=True, peak_messages=variant == "residual-full", **config["model"])).cuda()
        compiled = torch.compile(lambda batch, selected_model=model: candidate_scores(selected_model, batch),
                                 mode="reduce-overhead", fullgraph=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"], fused=True)
        events = []
        for step, raw in enumerate(batches):
            batch = {name: value.cuda() for name, value in raw.items()}
            batch["baseline_ll"].requires_grad_(True)
            torch.compiler.cudagraph_mark_step_begin()
            optimizer.zero_grad(set_to_none=True)
            started = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if step == 0:
                    reference = baseline(batch)[0].clone()
                scores, local = compiled(batch)
                if step == 0:
                    if not torch.equal(scores, reference) or torch.count_nonzero(local).item():
                        raise ValueError("zero residual does not exactly reproduce the baseline")
                    del reference
                loss = (F.cross_entropy(scores, batch["target"], reduction="none") * batch["weight"]).mean()
                loss = loss * (len(dataset) / dataset.identities)
            loss.backward()
            if batch["baseline_ll"].grad is not None:
                raise ValueError("gradient escaped into the frozen baseline")
            with torch.no_grad():
                if (not torch.isfinite(loss).item()
                        or not torch.isfinite(scores.masked_fill(~batch["candidate_valid"], 0)).all().item()
                        or not torch.isfinite(local).all().item()):
                    raise ValueError("nonfinite anchored execution")
                groups = {}
                prefixes = {"chemistry": ("chemistry.",), "observation": ("observation.",),
                    "bipartite": ("peak_", "fragment_to_peak", "ion_bias", "error_scale", "bipartite_output"),
                    "relations": ("blocks.", "relation_summary."), "readout": ("local.",)}
                for name, starts in prefixes.items():
                    gradients = [p.grad for key, p in model.named_parameters()
                                 if key.startswith(starts) and p.grad is not None]
                    groups[name] = (float(torch.stack(torch._foreach_norm(gradients)).square().sum().sqrt().item())
                                    if gradients else 0.)
                if not np.isfinite(list(groups.values())).all() or groups["readout"] == 0:
                    raise ValueError("nonfinite or zero residual head gradients")
                expected = ["chemistry", "observation", "relations"]
                if variant == "residual-full":
                    expected.append("bipartite")
                if step > 0 and any(groups[name] == 0 for name in expected):
                    raise ValueError("residual upstream branch did not become learnable after an update")
            optimizer.step()
            if not torch.isfinite(torch.stack(torch._foreach_norm(list(model.parameters())))).all().item():
                raise ValueError("nonfinite residual parameters after update")
            events.append({"step": step + 1, "gradient_l2_by_branch": groups,
                "loss_for_numerics_only": loss.item(), "seconds_including_compile_if_first": time.perf_counter() - started})
        results[variant] = {"exact_initial_baseline_parity": True, "steps": events}
        del compiled, optimizer, model
    if any(sha256(Path(p)) != expected for p, expected in {**bindings, **code}.items()):
        raise ValueError("residual proof source or input changed")
    out.mkdir(parents=True)
    write_json(out / "proof.json", {"quality_evidence": False, "compiled": True,
        "autocast": "cuda-bfloat16", "bindings": bindings, "code": code,
        "actual_query_ids": [dataset.episodes[i][0] for i in selected], "variants": results,
        "scope": "initial parity, detached baseline, finite updates and branch learnability; no quality evidence"})
