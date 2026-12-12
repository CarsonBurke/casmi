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

from casmi import _moved
from casmi.cuda_graph import GraphedForward, StaticBatch, compile_static
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.rag import shape_from

ROOT = Path(__file__).resolve().parents[4]
CELLS = ("npC2", "npC3", "pubC2", "pubC3")  # a manifest's default cells; it may list its own (`"cells"`)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def query_ranks(queries: pl.DataFrame, candidates: pl.DataFrame, scores: np.ndarray) -> pl.DataFrame:
    """Per-query ranks including every frozen query, with explicit failure reasons."""
    if len(scores) != candidates.height:
        raise ValueError("score/candidate length mismatch")
    grouped: dict[int, list[tuple[str | None, float]]] = {}
    for (qid, key), score in zip(candidates.select("qid", "metric_key").iter_rows(), scores, strict=True):
        grouped.setdefault(qid, []).append((key, float(score)))
    records = []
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
        records.append({"qid": qid, "cell": cell, "rank": rank,
                        "rr25": 1 / rank if rank is not None and rank <= 25 else 0.0,
                        "top1": float(rank == 1), "missing_truth": not present,
                        "unusable_truth": present and not supported, "invalid_truth": truth is None})
    return pl.DataFrame(records, schema_overrides={"qid": pl.UInt32, "rank": pl.Int64})


def ranking_metrics(queries: pl.DataFrame, candidates: pl.DataFrame, scores: np.ndarray,
                    cells: tuple[str, ...] = CELLS) -> dict[str, float]:
    """Equal-cell all-query metrics over `cells`. Same-formula candidates come from actual W1.

    Missing/unusable truths contribute zero, ties use frozen order, and metric-key
    duplicates collapse after sorting. No truth insertion. Nonfinite predictions
    are excluded and tracked explicitly.
    """
    ranks = query_ranks(queries, candidates, scores)
    out: dict[str, float] = {}
    for cell in cells:
        rows = ranks.filter(pl.col("cell") == cell)
        if rows.is_empty():
            raise ValueError(f"frozen development cell {cell} is empty")
        out[f"ranking/{cell}/n"] = float(rows.height)
        for metric in ("rr25", "top1", "missing_truth", "unusable_truth", "invalid_truth"):
            name = "mrr25" if metric == "rr25" else metric
            out[f"ranking/{cell}/{name}"] = float(rows[metric].mean() if metric in ("rr25", "top1")
                                                else rows[metric].sum())
    out["ranking_macro_mrr25"] = float(np.mean([out[f"ranking/{c}/mrr25"] for c in cells]))
    out["ranking_macro_top1"] = float(np.mean([out[f"ranking/{c}/top1"] for c in cells]))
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
        self.cells = tuple(self.manifest.get("cells", CELLS))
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
        for name in ("dev_queries", "dev_candidates", "batches_index", "metric_implementation"):
            entry = self.manifest["inputs"][name]
            if sha256(resolve(entry["path"])) != entry["sha256"]:
                raise ValueError(f"frozen input changed: {name}")
        self.queries = pl.read_parquet(resolve(self.manifest["inputs"]["dev_queries"]["path"]))
        self.candidates = pl.read_parquet(resolve(self.manifest["inputs"]["dev_candidates"]["path"]))
        self.prepared = json.loads(resolve(self.manifest["inputs"]["batches_index"]["path"]).read_text())
        for record in self.prepared["batches"]:
            for name in ("buffer", "owner"):
                if sha256(resolve(record[name])) != record[f"{name}_sha256"]:
                    raise ValueError(f"frozen replay file changed: {record[name]}")
        self.shape = shape_from(self.prepared["shape"])
        per_peak = getattr(getattr(train_cfg, "model", None), "noise_gate", "molecule") == "peak"
        if per_peak and self.shape.peak_feats != N_PEAK_FEATURES:  # models without the gate ignore the field
            raise ValueError("ranking batches were collated without the per-peak spectrum features the model reads")
        # Batches collated with references hold one reference recipe; only the training-time dropout may differ.
        reference = self.manifest.get("reference")
        if (reference is not None) != (getattr(train_cfg, "architecture", "graph") == "rag"):
            raise ValueError("ranking manifest and model disagree on reference conditioning")
        if reference is not None:
            frozen = {k: v for k, v in reference["rag"].items() if k != "ref_dropout"}
            current = {k: v for k, v in asdict(train_cfg.rag).items() if k != "ref_dropout"}
            if frozen != current:
                raise ValueError(f"ranking reference recipe mismatch: {frozen} != {current}")
            for path, digest in reference["files"].items():  # neighbours, pool, structure keys
                if sha256(resolve(path)) != digest:
                    raise ValueError(f"frozen reference input changed: {path}")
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
                self.last_scores = scores
                result = ranking_metrics(self.queries, self.candidates, scores, self.cells)
                result["ranking_seconds"] = time.monotonic() - start
                result["ranking_candidates_per_second"] = self.prepared["n_items"] / result["ranking_seconds"]
                return result
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            for module, training in modes:
                module.training = training


def main() -> None:
    """Score a frozen development protocol and export evidence (GPU job via mlq)."""
    import argparse

    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.score import load_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    use_expandable_segments()
    model, cfg = load_model(resolve(args.ckpt), torch.device("cuda"))
    evaluator = RankingEvaluator(args.manifest, cfg)
    metrics = evaluator.evaluate(model)
    args.out.mkdir(parents=True, exist_ok=True)
    evaluator.candidates.with_columns(pl.Series("fwd_ll", evaluator.last_scores)).write_parquet(
        args.out / "scores.parquet")
    query_ranks(evaluator.queries, evaluator.candidates, evaluator.last_scores).write_parquet(
        args.out / "query_ranks.parquet")
    # Metadata is read on CPU; the model itself was scored only on CUDA above.
    checkpoint = torch.load(resolve(args.ckpt), map_location="cpu", weights_only=False)
    history_path = resolve(args.ckpt).parent / "evaluations.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else []
    config = checkpoint["config"]
    metrics["provenance"] = {
        "checkpoint_path": str(resolve(args.ckpt)), "configuration": config,
        "configuration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
        "selected_step": checkpoint.get("step"), "selected_weights": checkpoint.get("weights"),
        "selection_metric": checkpoint.get("selection_metric"),
        "selection_value": checkpoint.get("selection_value"),
        "selection_evaluations": len(history), "selection_history": history,
        "selection_history_sha256": sha256(history_path) if history_path.exists() else None,
        "protocol_audit_source_hashes": {name: entry["sha256"] for name, entry in evaluator.manifest["inputs"].items()
                                         if entry["path"].endswith(".py")},
        "source_hashes": {f"src/casmi/{name}": sha256(_moved.package_file(name, ROOT / "src/casmi"))
                          for name in (
                              "forward/model.py", "forward/local.py", "forward/pooling.py", "forward/ranking.py", "forward/train.py",
                              "forward/data.py", "forward/graph.py", "forward/score.py", "cuda_graph.py", "chem.py")},
    }
    metrics["checkpoint_sha256"] = sha256(resolve(args.ckpt))
    metrics["protocol_sha256"] = sha256(resolve(args.manifest))
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
