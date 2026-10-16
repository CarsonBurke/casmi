"""Actual-recipe adapter throughput pricing, never scientific-quality evidence."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler

from casmi.action_evidence.data import sha256, write_json
from casmi.action_evidence.device import require_cuda_bf16
from casmi.action_evidence.model import ActionEvidence, EvidenceConfig
from casmi.action_evidence.runtime import Episodes, candidate_scores


def price(packet: Path, spectra_path: Path, config_path: Path, out: Path,
          batch_sizes: tuple[int, ...] = (4, 8, 16), timed_batches: int = 16):
    require_cuda_bf16()
    if out.exists():
        raise FileExistsError(out)
    if timed_batches < 1 or not batch_sizes or min(batch_sizes) < 1:
        raise ValueError("positive timing and batch sizes required")
    config = json.loads(config_path.read_text())
    dataset = Episodes(packet, spectra_path, False)
    dataset.store.verify()
    dataset.observations.verify()
    out.mkdir(parents=True)
    source = {"population_sha256": sha256(packet / "manifest.json"),
              "frozen_sha256": sha256(packet / "frozen/manifest.json"),
              "observations_sha256": sha256(packet / "observations/manifest.json"),
              "config_sha256": sha256(config_path),
              "code": {str(p): sha256(p) for p in Path(__file__).parent.glob("*.py")}}
    results = []
    for batch_size in batch_sizes:
        torch.manual_seed(0)
        model = ActionEvidence(EvidenceConfig(frozen_dim=dataset.store.dimension, **config["model"])).cuda()
        compiled = torch.compile(lambda batch, selected_model=model: candidate_scores(selected_model, batch),
                                 mode="reduce-overhead", fullgraph=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"], fused=True)
        sampler = RandomSampler(dataset, generator=torch.Generator().manual_seed(0))
        loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=config["workers"],
                            pin_memory=True, persistent_workers=config["workers"] > 0, drop_last=True,
                            generator=torch.Generator().manual_seed(1))
        batches = iter(loader)
        if len(loader) < timed_batches + 3:
            raise ValueError("insufficient actual-data batches for complete pricing measurement")

        def step(raw, selected_optimizer=optimizer, selected_compiled=compiled):
            batch = {key: value.cuda(non_blocking=True) for key, value in raw.items()}
            torch.compiler.cudagraph_mark_step_begin()
            selected_optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores, _ = selected_compiled(batch)
                loss = (F.cross_entropy(scores, batch["target"], reduction="none") * batch["weight"]).mean()
                loss = loss * (len(dataset) / dataset.identities)
            torch._assert_async(torch.isfinite(loss), "nonfinite pricing loss")
            loss.backward()
            selected_optimizer.step()
            return loss.detach()

        # Warmup compiles the exact production shape. No quality result is read.
        for _ in range(3):
            step(next(batches))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        actual_candidate_acquisitions, batch_bytes = 0, 0
        for _ in range(timed_batches):
            raw = next(batches)
            actual_candidate_acquisitions += int((raw["candidate_valid"].sum(1) * raw["acquisition_valid"].sum(1)).sum())
            batch_bytes = sum(value.numel() * value.element_size() for value in raw.values())
            final_loss = step(raw)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if not torch.isfinite(final_loss).item():
            raise ValueError("nonfinite pricing result")
        seconds_per_batch = elapsed / timed_batches
        steps = math.ceil(len(dataset) / batch_size) * config["epochs"]
        results.append({"query_windows_per_batch": batch_size, "timed_batches": timed_batches,
                        "wall_seconds_including_host_loader": elapsed,
                        "seconds_per_batch": seconds_per_batch,
                        "actual_candidate_acquisitions_per_second": actual_candidate_acquisitions / elapsed,
                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "host_batch_tensor_bytes": batch_bytes,
                        "pinned_prefetch_tensor_bytes_planning": batch_bytes * config["workers"] * 2,
                        "full_recipe_steps": steps, "full_recipe_projected_training_seconds": steps * seconds_per_batch,
                        "projection_excludes": "first compilation, chemistry/export/materialization, epoch publication",
                        "projection_uncertainty": "finite timing window; long-run host cache pressure may differ"})
        write_json(out / "progress.json", {"quality_evidence": False, "complete": False,
                                           **source, "completed_trials": results, "planned_batch_sizes": batch_sizes})
        del step, batches, loader, optimizer, compiled, model
    write_json(out / "price.json", {"quality_evidence": False,
                                    "scope": "actual fixed-recipe shape performance, not training ablation outcomes",
                                    **source, "epochs": config["epochs"],
                                    "metric_identities": dataset.identities, "query_windows_per_epoch": len(dataset),
                                    "skipped_training": dataset.skipped, "results": results,
                                    "selection": "owner freezes common batch/LR for every contrast before quality training"})
