"""Frozen real-shortlist development ranking, independent of likelihood validation.

Preparation is CPU work queued through mlq. Evaluation always uses the live CUDA
model in BF16, compiled and captured; it never loads a separate checkpoint.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
from casmi.forward.data import BatchShape

ROOT = Path(__file__).resolve().parents[3]
CELLS = ("npC2", "npC3", "pubC2", "pubC3")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def ranking_metrics(queries: pl.DataFrame, candidates: pl.DataFrame, scores: np.ndarray) -> dict[str, float]:
    """All-query metrics; absent/invalid truths contribute zero, ties use frozen order.

    Candidates are the frozen same-formula subset of the actual W1 shortlist.
    Metric-equivalent duplicates are collapsed after sorting; no truth insertion.
    Nonfinite predictions are unusable and excluded; their truths get zero.
    """
    if len(scores) != candidates.height:
        raise ValueError("score/candidate length mismatch")
    grouped: dict[int, list[tuple[str | None, float]]] = {}
    for (qid, key), score in zip(candidates.select("qid", "metric_key").iter_rows(), scores, strict=True):
        grouped.setdefault(qid, []).append((key, float(score)))
    cells: dict[str, list[tuple[float, float, bool, bool, bool]]] = {cell: [] for cell in CELLS}
    for qid, cell, truth in queries.select("qid", "cell", "metric_key").iter_rows():
        rows = grouped.get(qid, [])
        present = any(key == truth for key, _ in rows) if truth is not None else False
        supported = any(key == truth and np.isfinite(score) for key, score in rows) if truth else False
        ranked = sorted(((key, score) for key, score in rows if key is not None and np.isfinite(score)),
                        key=lambda row: -row[1])
        seen, keys = set(), []
        for key, _ in ranked:
            if key not in seen:
                seen.add(key)
                keys.append(key)
        rank = keys.index(truth) + 1 if truth in keys else None
        rr = 1 / rank if rank is not None and rank <= 25 else 0.0
        cells[cell].append((rr, float(rank == 1), not present, present and not supported, truth is None))
    out: dict[str, float] = {}
    for cell, values in cells.items():
        if not values:
            raise ValueError(f"frozen development cell {cell} is empty")
        array = np.asarray(values, dtype=float)
        out[f"ranking/{cell}/n"] = float(len(values))
        for i, metric in enumerate(("mrr25", "top1", "missing_truth", "unusable_truth", "invalid_truth")):
            out[f"ranking/{cell}/{metric}"] = float(array[:, i].mean() if i < 2 else array[:, i].sum())
    out["ranking_macro_mrr25"] = float(np.mean([out[f"ranking/{c}/mrr25"] for c in CELLS]))
    out["ranking_macro_top1"] = float(np.mean([out[f"ranking/{c}/top1"] for c in CELLS]))
    out["ranking/nonfinite_candidates"] = float((~np.isfinite(scores)).sum())
    return out


class RankingEvaluator:
    """Reusable graph and prepared disk batches with bounded host memory.

    Parameter storage must stay stable across evaluations, including EMA swaps.
    Trainer owns EMA copying; this evaluator changes neither weights nor gradients.
    Preparation includes exact collated buffers, avoiding worker startup each eval.
    """

    def __init__(self, manifest_path: Path, train_cfg, spectra=None, device=None):
        self.manifest_path = resolve(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest["status"] != "ready":
            raise ValueError("ranking manifest preparation incomplete")
        self.cfg = train_cfg
        self.device = torch.device("cuda") if device is None else torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("RankingEvaluator requires CUDA")
        for name, frozen in self.manifest["collation_config"].items():
            if getattr(train_cfg, name) != frozen:
                raise ValueError(f"ranking collation mismatch: {name}")
        # Verify prepared inputs, not multi-GB immutable source files at every session.
        for name in ("dev_queries", "dev_candidates", "batches_index"):
            entry = self.manifest["inputs"][name]
            if sha256(resolve(entry["path"])) != entry["sha256"]:
                raise ValueError(f"frozen input changed: {name}")
        self.queries = pl.read_parquet(resolve(self.manifest["inputs"]["dev_queries"]["path"]))
        self.candidates = pl.read_parquet(resolve(self.manifest["inputs"]["dev_candidates"]["path"]))
        self.prepared = json.loads(resolve(self.manifest["inputs"]["batches_index"]["path"]).read_text())
        self.shape = BatchShape(**self.prepared["shape"])
        self.forward = None
        self.model = None
        self.parameter_storage = None

    @torch.no_grad()
    def evaluate(self, model) -> dict[str, float]:
        import time
        start = time.monotonic()
        if next(model.parameters()).device.type != "cuda":
            raise ValueError("RankingEvaluator model must be on CUDA")
        modes = [(module, module.training) for module in model.modules()]
        python_state, numpy_state = random.getstate(), np.random.get_state()
        storage = tuple(parameter.data_ptr() for parameter in model.parameters())
        try:
            with torch.random.fork_rng(devices=[next(model.parameters()).device]):
                model.eval()
                if self.forward is None:
                    self.model, self.parameter_storage = model, storage
                    self.forward = GraphedForward(model, compile_static(model, self.cfg.compile_mode),
                                                  StaticBatch(self.shape, self.device), torch.bfloat16)
                elif model is not self.model or storage != self.parameter_storage:
                    raise ValueError("ranking graph's model/parameter storage changed")
                ll = torch.zeros(self.prepared["n_items"], device=self.device, dtype=torch.float64)
                for record in self.prepared["batches"]:
                    # mmap is disk-backed; copy to writable pageable tensor before the staged CUDA copy.
                    batch = torch.from_numpy(np.load(resolve(record["buffer"])).copy())
                    owner = torch.from_numpy(np.load(resolve(record["owner"]))).to(self.device)
                    out = self.forward(batch)
                    ll.index_add_(0, owner, out["spec_ll"][:record["n_spectra"]].double())
                scores = np.full(len(self.candidates), np.nan)
                scores[np.asarray(self.prepared["candidate_indices"], dtype=int)] = ll.cpu().numpy()
                result = ranking_metrics(self.queries, self.candidates, scores)
                result["ranking_seconds"] = time.monotonic() - start
                result["ranking_candidates_per_second"] = self.prepared["n_items"] / result["ranking_seconds"]
                return result
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            for module, training in modes:
                module.training = training
