"""Matched forward-v4 continuations with durable training/evaluation session cursors.

Preparation is ``python -m casmi.forward.v4_data``. Run this module through mlq
with a <=15-minute lease; a session budget is an operational boundary, never the
scientific exposure budget. Shared Phase-1 producer modules are unchanged.
Every neural tensor body requires fullgraph compilation; graph breaks or backend
failures must raise rather than executing implicit eager segments. Actual CUDA
qualification remains required before scientific training.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from casmi.checkpoint import Checkpointer, save_atomic
from casmi.cuda_graph import GraphedForward, GraphedStep, StaticBatch, compile_static, use_expandable_segments
from casmi.forward.train import Progress, hidden_matrices, preserve_rng
from casmi.metric import expected_rr
from casmi.receipt import file_digest
from casmi.training import EMA, device_lrs, ema_decay, lr_at, make_optimizers, set_lr_scale

ROOT = Path(__file__).resolve().parents[3]


@dataclass
class V4TrainConfig:
    manifest: str = "data/tmp/forward_v4_20261107/manifest.json"
    parent: str = "runs/forward/v3_set/best.pt"
    arm: str = "A"
    run_dir: str = "runs/forward/v4_A"
    ranking_manifest: str = "data/tmp/fcp/protocol.json"
    session_minutes: float = 12.0
    checkpoint_minutes: float = 2.0
    evaluation_chunk_batches: int = 8
    rank_weight: float = 1.0
    rank_temperature: float = 1.0
    # fp_penalty is already the frozen weighted sum supplied by v4.py.
    bidirectional_weight: float = 1.0
    rank_readout: str = "ll"
    seed: int = 0
    workers: int = 8
    # Optimizer fields are taken from the parent recipe unless explicitly
    # overridden in a frozen manifest, not independently tuned per arm.
    lr: float = 4e-4
    weight_decay: float = 0.05
    optimizer: str = "normuon"
    muon_lr: float = 0.005
    muon_wd: float = 0.05
    ema_epochs: float = 0.5
    min_lr_frac: float = 0.05
    compile_mode: str = "default"


@dataclass
class SessionProgress:
    """Next operation, including an unfinished evaluation before another update."""

    train: Progress = field(default_factory=Progress)
    epoch: int = 0
    positive_exposure: int = 0
    phase: str = "train"
    evaluation_cursor: int = 0
    evaluations: list[dict] = field(default_factory=list)
    best: float = -math.inf


def require_train_phase(progress: SessionProgress) -> None:
    if progress.phase != "train":
        raise RuntimeError(f"finish pending {progress.phase} before another training update")


def schedule_evaluation(progress: SessionProgress) -> None:
    require_train_phase(progress)
    progress.phase = "evaluate"
    progress.evaluation_cursor = 0


def session_due(start: float, minutes: float, now: float | None = None) -> bool:
    return (time.monotonic() if now is None else now) - start >= 60 * minutes


def positive_losses(out: dict, batch: dict, denominator: float, bidirectional_weight: float) -> tuple:
    """Negatives supply ranking only; their spectra never become generative targets."""
    positive = batch["positive_spec"] & batch["spec_valid"]
    nll = -torch.where(positive, out["spec_ll"], 0.0).sum() / denominator
    fp = torch.where(positive, out["fp_penalty"], 0.0).sum() / denominator
    return nll + bidirectional_weight * fp, nll, fp, positive.sum()


def rank_loss(out: dict, batch: dict, denominator: float, temperature: float,
              bidirectional_weight: float = 0.0) -> torch.Tensor:
    """Atomic 1+3 lists; invalid groups have benign finite CE before masking."""
    groups = batch["group_valid"].shape[0]
    score = out["spec_ll"] - bidirectional_weight * out["fp_penalty"]
    score = torch.where(batch["spec_valid"], score, 0.0)
    index = batch["spec_group"].long() * 4 + batch["spec_slot"].long()
    logits = score.new_zeros(groups * 4).index_add(0, index, score).view(groups, 4)
    loss = F.cross_entropy(temperature * logits, torch.zeros(groups, device=score.device, dtype=torch.long),
                           reduction="none")
    return torch.where(batch["group_valid"], loss, 0.0).sum() / denominator


def module_gradient_statistics(groups: list[tuple[str, list]], before: dict[int, torch.Tensor]) -> torch.Tensor:
    values = []
    for _, parameters in groups:
        old = [before[id(p)] for p in parameters]
        change = [p.grad - g for p, g in zip(parameters, old, strict=True)]
        gen2 = sum(g.float().square().sum() for g in old)
        rank2 = sum(g.float().square().sum() for g in change)
        dot = sum(g.float().mul(r.float()).sum() for g, r in zip(old, change, strict=True))
        product = torch.sqrt(gen2 * rank2)
        cosine = torch.where(product > 0, dot / torch.where(product > 0, product, 1.0), 0.0)
        values.extend((torch.sqrt(gen2), torch.sqrt(rank2), cosine))
    return torch.stack(values)


def expected_ranking_metrics(queries: pl.DataFrame, candidates: pl.DataFrame, scores: np.ndarray) -> dict:
    """Expected-tie RR@25 after metric-key collapse, on every frozen dev query."""
    by_query = {}
    for (qid, key), value in zip(candidates.select("qid", "metric_key").iter_rows(), scores, strict=True):
        if key is not None and np.isfinite(value):
            by_query.setdefault(qid, {})[key] = max(float(value), by_query.get(qid, {}).get(key, -math.inf))
    rows = []
    for qid, cell, truth in queries.select("qid", "cell", "metric_key").iter_rows():
        values = by_query.get(qid, {})
        if truth in values:
            truth_score = values[truth]
            negatives = np.array([score for key, score in values.items() if key != truth])
            better, tied = int((negatives > truth_score).sum()), int((negatives == truth_score).sum())
            rr = float(expected_rr(np.array([better]), np.array([tied]))[0])
            top1 = 1.0 / (tied + 1) if better == 0 else 0.0
        else:
            rr = top1 = 0.0
        rows.append((cell, rr, top1))
    output = {}
    cells = ("npC2", "npC3", "pubC2", "pubC3")
    for cell in cells:
        selected = [r for r in rows if r[0] == cell]
        if not selected:
            raise ValueError(f"empty development cell {cell}")
        output[f"ranking/{cell}/expected_mrr25"] = float(np.mean([r[1] for r in selected]))
        output[f"ranking/{cell}/expected_top1"] = float(np.mean([r[2] for r in selected]))
    output["ranking_macro_expected_mrr25"] = float(np.mean([output[f"ranking/{c}/expected_mrr25"] for c in cells]))
    output["ranking_macro_expected_top1"] = float(np.mean([output[f"ranking/{c}/expected_top1"] for c in cells]))
    if "spectra" in queries.columns:
        ll = [by_query[qid][truth] / len(spectra)
              for qid, truth, spectra in queries.select("qid", "metric_key", "spectra").iter_rows()
              if spectra and truth in by_query.get(qid, {})]
        output["ranking_supported_truth_best_ll_per_spectrum"] = float(np.mean(ll)) if ll else math.nan
        output["ranking_supported_truth_best_ll_queries"] = len(ll)
    return output


class V4TrainStep(GraphedStep):
    """Compiled BF16 forward plus captured positive/rank backward and optimizer update."""

    def __init__(self, model, cfg: V4TrainConfig, shape, denominator: float, opts, ema):
        super().__init__(StaticBatch(shape, torch.device("cuda")), warmup=3)
        self.model, self.cfg, self.denominator = model, cfg, denominator
        self.opts, self.ema = opts, ema
        self.forward = compile_static(model, cfg.compile_mode, fullgraph=True)
        self.rank_forward = compile_static(model.rank_view(), cfg.compile_mode, fullgraph=True) if cfg.arm == "D" else None
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.rank_params = list(model.rank_parameters())
        ids = {id(p) for p in self.rank_params}
        self.groups = [(name, [p for p in module.parameters() if id(p) in ids])
                       for name, module in model.named_children()]
        self.groups = [(name, ps) for name, ps in self.groups if ps]
        self.diagnostic_names = [f"gradient/{name}/{kind}" for name, _ in self.groups
                                 for kind in ("generative_norm", "rank_norm", "cosine")]
        self.diagnostics = torch.zeros(len(self.diagnostic_names), device="cuda")
        self.totals = torch.zeros(4, device="cuda", dtype=torch.float64)

    def _prepare(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self):
        weight = self.cfg.bidirectional_weight if self.cfg.arm in ("C", "D") else 0.0
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.forward(self.batch.views)
        loss, nll, fp, count = positive_losses(out, self.batch.views, self.denominator, weight)
        loss.backward()
        # Save only head gradients. The ranking forward is built AFTER the full
        # generative backward releases its tower activations, bounding graph RSS.
        before = {id(p): p.grad.clone() if p.grad is not None else torch.zeros_like(p) for p in self.rank_params}
        rank = nll.new_zeros(())
        if self.rank_forward is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                ranked = self.rank_forward(self.batch.views)
            rank = rank_loss(ranked, self.batch.views, self.denominator, self.cfg.rank_temperature)
            torch.autograd.backward(self.cfg.rank_weight * rank, inputs=self.rank_params)
        with torch.no_grad():
            # Unused parameters remain explicit zeros for norm/cosine summaries.
            for p in self.rank_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            self.diagnostics.copy_(module_gradient_statistics(self.groups, before))
            torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
            for opt in self.opts:
                opt.step()
            self.ema.update()
            self.totals += torch.stack((nll * self.denominator, fp * self.denominator,
                                        rank * self.denominator, count)).double()


def immutable_config(cfg: V4TrainConfig) -> dict:
    return {k: v for k, v in asdict(cfg).items()
            if k not in {"session_minutes", "checkpoint_minutes", "workers", "evaluation_chunk_batches"}}


def rng_state() -> dict:
    return {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(),
            "numpy": np.random.get_state(), "python": random.getstate()}


def restore_rng(state: dict) -> None:
    # Resume records may be loaded directly onto CUDA with model/optimizer state.
    torch.set_rng_state(state["cpu"].cpu())
    torch.cuda.set_rng_state(state["cuda"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def numerical_policy() -> dict:
    return {"compile_fullgraph": True, "compile_dynamic": False,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def gradient_audit(model, cfg: V4TrainConfig, batch: dict, denominator: float) -> dict:
    """One fixed-batch, compiled CUDA diagnostic; no optimizer update or efficacy claim."""
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    groups = {}
    for index, (name, _) in enumerate(parameters):
        groups.setdefault(name.split(".")[0], []).append(index)
    forward = compile_static(model, cfg.compile_mode, fullgraph=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        out = forward(batch)
    positive = batch["positive_spec"] & batch["spec_valid"]
    losses = {"nll": -torch.where(positive, out["spec_ll"], 0.0).sum() / denominator}
    for key in ("fp_js", "fp_unobserved_hurdle"):
        if key in out:
            losses[key] = torch.where(positive, out[key], 0.0).sum() / denominator
    if cfg.arm == "D":
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            ranked = compile_static(model.rank_view(), cfg.compile_mode, fullgraph=True)(batch)
        losses["rank"] = rank_loss(ranked, batch, denominator, cfg.rank_temperature)
    gradients = {}
    for name, loss in losses.items():
        gradients[name] = torch.autograd.grad(loss, [p for _, p in parameters], retain_graph=True,
                                               allow_unused=True) if loss.requires_grad else (None,) * len(parameters)
    report = {"losses": {name: float(value.detach()) for name, value in losses.items()},
              "component_units": "unweighted module VJPs; actual frozen loss weights are in v4_policy",
              "modules": {}}
    for module, indices in groups.items():
        entry = {"norms": {}, "cosines": {}}
        for name, grads in gradients.items():
            values = [grads[i] for i in indices if grads[i] is not None]
            norm2 = sum(g.float().square().sum() for g in values) if values else torch.zeros((), device="cuda")
            entry["norms"][name] = float(torch.sqrt(norm2))
        for left_index, left in enumerate(gradients):
            for right in list(gradients)[left_index + 1:]:
                dot = sum(gradients[left][i].float().mul(gradients[right][i].float()).sum()
                          for i in indices if gradients[left][i] is not None and gradients[right][i] is not None)
                product = entry["norms"][left] * entry["norms"][right]
                entry["cosines"][f"{left}/{right}"] = float(dot) / product if product else None
        report["modules"][module] = entry
    if cfg.arm == "D" and report["modules"].get("mol", {}).get("norms", {}).get("rank", 0.0) != 0.0:
        raise AssertionError("rank loss leaked into molecule encoder")
    if cfg.arm == "D":
        allowed = {id(p) for p in model.rank_parameters()}
        forbidden = [name for (name, parameter), gradient in zip(parameters, gradients["rank"], strict=True)
                     if id(parameter) not in allowed and gradient is not None and bool((gradient != 0).any())]
        if forbidden:
            raise AssertionError(f"rank loss escaped strict head allowlist: {forbidden}")
    return report


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=V4TrainConfig.manifest)
    parser.add_argument("--parent", default=V4TrainConfig.parent)
    parser.add_argument("--arm", choices=("A", "B", "C", "D"), required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--session-minutes", type=float, default=12.0)
    parser.add_argument("--checkpoint-minutes", type=float, default=2.0)
    parser.add_argument("--ranking-manifest", default=V4TrainConfig.ranking_manifest)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--gradient-audit-only", action="store_true")
    parser.add_argument("--qualify-only", action="store_true", help="five functional updates, discard weights; no efficacy evidence")
    parser.add_argument("--resume-audit-only", action="store_true", help="8 versus3+5 update functional boundary audit")
    args = parser.parse_args(argv)
    cfg = V4TrainConfig(**{k: v for k, v in vars(args).items()
                           if k not in {"eval_only", "gradient_audit_only", "qualify_only", "resume_audit_only"}})
    if not 0 < cfg.session_minutes <= 13 or not 0 < cfg.checkpoint_minutes <= 2:
        raise ValueError("sessions require <=13-minute cooperative budget and <=2-minute checkpoints")
    use_expandable_segments()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("forward-v4 requires native CUDA BF16; no CPU/fp32 fallback")
    started = time.monotonic()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    run = resolve(cfg.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    manifest_path = resolve(cfg.manifest)
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("exposure", {}).get("frozen", False) and not (args.qualify_only or args.gradient_audit_only or args.resume_audit_only):
        raise ValueError("scientific exposure must be frozen after the data/packing and GPU-cost audit")
    from casmi.forward.ranking import RankingEvaluator, ranking_metrics
    from casmi.forward.v4 import load_warmstart
    from casmi.forward.v4_data import training_components

    components = training_components(manifest_path)
    model, parent_cfg = load_warmstart(resolve(cfg.parent), cfg.arm, components["seen_libraries"], torch.device("cuda"))
    torch.manual_seed(cfg.seed)  # different gate shapes must not change later random draws
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    for name in ("lr", "weight_decay", "optimizer", "muon_lr", "muon_wd", "ema_epochs", "min_lr_frac", "compile_mode"):
        setattr(cfg, name, manifest.get("optimizer", {}).get(name, getattr(parent_cfg, name)))
    for name in ("rank_weight", "rank_temperature", "rank_readout"):
        setattr(cfg, name, manifest.get("objective", {}).get(name, getattr(cfg, name)))
    if cfg.rank_readout != "ll":
        raise ValueError("this v4 recipe qualifies LL rank readout only; rank view omits auxiliary objectives")
    total = int(manifest["exposure"]["total_positive_exposure"])
    steps_per_epoch = int(manifest["exposure"]["batches_per_epoch"])
    denominator = float(manifest["exposure"]["positive_spectra_per_batch"])
    owners = int(manifest["exposure"]["eligible_owners"])
    if total <= 0 or owners <= 0 or total % owners:
        raise ValueError("freeze a positive exposure budget of complete eligible-owner passes")
    eval_every = int(manifest["exposure"].get("eval_every_positive", owners))
    warmup = int(manifest["exposure"].get("warmup_positive", owners))
    opts = make_optimizers(model, [p for p in hidden_matrices(model) if p.requires_grad], cfg)
    ema = EMA(list(model.parameters()), ema_decay(cfg, steps_per_epoch))
    progress = SessionProgress()
    evaluation_ll = None
    sources = ("forward/v4.py", "forward/v4_data.py", "forward/v4_train.py", "forward/v4_resume_audit.py", "forward/model.py",
               "forward/data.py", "forward/train.py", "forward/graph.py", "training.py", "cuda_graph.py", "metric.py")
    binding = {"manifest": file_digest(manifest_path), "parent": file_digest(resolve(cfg.parent)),
               "ranking_manifest": file_digest(resolve(cfg.ranking_manifest)),
               "sources": {name: file_digest(ROOT / "src/casmi" / name) for name in sources},
               "numerical_policy": numerical_policy()}
    last = run / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cuda", weights_only=False)
        if state["binding"] != binding or state["config"] != immutable_config(cfg):
            raise ValueError("v4 resume config/data/parent binding changed")
        model.load_state_dict(state["model"], strict=True)
        for opt, saved in zip(opts, state["opt"], strict=True):
            opt.load_state_dict(saved)
        device_lrs(opts)
        ema.load_state_dict(state["ema"])
        saved = state["progress"]
        progress = SessionProgress(**{k: v for k, v in saved.items() if k != "train"}, train=Progress(**saved["train"]))
        evaluation_ll = state.get("evaluation_ll")
        restore_rng(state["rng"])
    (run / "config.json").write_text(json.dumps(asdict(cfg) | {"v4_policy": asdict(model.v4_cfg),
                                                               "binding": binding,
                                                               "selection": "endpoint_ema"}, indent=2) + "\n")
    if progress.phase == "completed" and not (args.gradient_audit_only or args.qualify_only or args.resume_audit_only):
        print("forward-v4 exposure and endpoint evaluation already complete", flush=True)
        return
    if args.gradient_audit_only:
        fixed = next(iter(components["batches"](0, 0)))
        with preserve_rng(), ema.applied():
            model.train()
            device_batch = components["shape"].views(fixed["buf"].cuda())
            audit = gradient_audit(model, cfg, device_batch, denominator)
        audit.update(arm=cfg.arm, step=progress.train.step, v4_policy=asdict(model.v4_cfg),
                     fixed_epoch=0, fixed_batch=0, optimizer_updates=0, weights="ema")
        (run / "gradient_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit), flush=True)
        return
    if args.qualify_only:
        fixed = next(iter(components["batches"](0, 0)))
        model.train()
        torch.cuda.reset_peak_memory_stats()
        qualification = V4TrainStep(model, cfg, components["shape"], denominator, opts, ema)
        for _ in range(5):
            qualification(fixed["buf"])
        torch.cuda.synchronize()
        totals = qualification.totals.tolist()
        if not all(math.isfinite(value) for value in totals):
            raise AssertionError("nonfinite functional training totals")
        report = {"scope": "functional compile/capture/optimizer replay only; weights discarded",
                  "updates": 5, "captured": qualification.graph is not None, "totals": totals,
                  "allocated_peak_bytes": torch.cuda.max_memory_allocated(),
                  "reserved_peak_bytes": torch.cuda.max_memory_reserved(), "elapsed_seconds": time.monotonic() - started,
                  "diagnostics": dict(zip(qualification.diagnostic_names, qualification.diagnostics.tolist(), strict=True))}
        (run / "qualification.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return
    if args.resume_audit_only:
        from casmi.forward.v4_resume_audit import audit
        report = audit(model, cfg, components, denominator, manifest["exposure"], run, binding)
        (run / "resume_audit.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        if not report.get("pending", False) and not report["passed"]:
            raise AssertionError("v4 resume qualification exceeds the frozen numerical/state envelope")
        return

    def record():
        return {"version": 4, "config": immutable_config(cfg), "binding": binding,
                "model": model.state_dict(), "opt": [opt.state_dict() for opt in opts],
                "ema": ema.state_dict(), "progress": asdict(progress), "rng": rng_state(),
                "evaluation_ll": evaluation_ll, "parent_config": asdict(parent_cfg),
                "shape": asdict(components["shape"]), "selection": "endpoint_ema",
                "v4_policy": asdict(model.v4_cfg)}

    def publish(state):
        temporary = run / "run_state.json.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(run / "run_state.json")

    saved_signature = None

    def checkpoint(force=False):
        nonlocal saved_signature
        # Capture publication values NOW, not on the writer thread after the
        # live cursor may have advanced past the durable checkpoint snapshot.
        state = {"phase": progress.phase, "step": progress.train.step, "batches": progress.train.batches,
                 "total_positive_exposure": total, "epoch": progress.epoch, "in_epoch": progress.train.in_epoch,
                 "positive_exposure": progress.positive_exposure, "evaluation_cursor": progress.evaluation_cursor}
        signature = tuple(state.values())
        if force and signature == saved_signature:
            return False
        written = checkpointer.maybe_save(force=force, then=lambda: publish(state))
        if written:
            saved_signature = signature
        return written

    checkpointer = Checkpointer(last, record, cfg.checkpoint_minutes)
    step = None
    evaluator = None
    evaluation_lease = progress.phase == "evaluate"
    collate_seconds = prefetch_wait_seconds = 0.0
    try:
        while progress.phase != "completed":
            if session_due(started, cfg.session_minutes):
                checkpoint(force=True)
                break
            if progress.phase == "evaluate":
                if not evaluation_lease:
                    # No evaluator construction/first capture near a training
                    # lease's deadline. The next invocation owns evaluation only.
                    checkpoint(force=True)
                    break
                # Pending evaluation is committed before allocating/capturing any
                # evaluator, and resumes its exact next record before training.
                if evaluator is None:
                    evaluator = RankingEvaluator(resolve(cfg.ranking_manifest), parent_cfg, device=torch.device("cuda"))
                if evaluation_ll is None:
                    evaluation_ll = torch.zeros(evaluator.prepared["n_items"], device="cuda", dtype=torch.float64)
                elif evaluation_ll.device.type != "cuda":
                    evaluation_ll = evaluation_ll.cuda()
                with preserve_rng(), ema.applied():
                    model.eval()
                    if evaluator.forward is None:
                        evaluator.forward = GraphedForward(model, compile_static(model, cfg.compile_mode, fullgraph=True),
                                                           StaticBatch(evaluator.shape, torch.device("cuda")), torch.bfloat16)
                    records = evaluator.prepared["batches"]
                    stop = min(len(records), progress.evaluation_cursor + cfg.evaluation_chunk_batches)
                    for index in range(progress.evaluation_cursor, stop):
                        if session_due(started, cfg.session_minutes):
                            break
                        item = records[index]
                        buffer = torch.from_numpy(np.load(resolve(item["buffer"])).copy())
                        owner = torch.from_numpy(np.load(resolve(item["owner"]))).cuda()
                        out = evaluator.forward(buffer)
                        evaluation_ll.index_add_(0, owner, out["spec_ll"][:item["n_spectra"]].double())
                        progress.evaluation_cursor = index + 1
                if progress.evaluation_cursor == len(records):
                    scores = np.full(len(evaluator.candidates), np.nan)
                    scores[np.asarray(evaluator.prepared["candidate_indices"], int)] = evaluation_ll.cpu().numpy()
                    metrics = ranking_metrics(evaluator.queries, evaluator.candidates, scores)
                    metrics |= expected_ranking_metrics(evaluator.queries, evaluator.candidates, scores)
                    metrics.update(step=progress.train.step, batches=progress.train.batches,
                                   positive_exposure=progress.positive_exposure, weights="ema")
                    progress.evaluations.append(metrics)
                    progress.best = max(progress.best, metrics["ranking_macro_expected_mrr25"])
                    progress.phase = "completed" if progress.positive_exposure >= total else "train"
                    progress.evaluation_cursor = 0
                    evaluation_ll = None
                    if progress.phase == "completed":
                        with ema.applied():
                            save_atomic({"version": 4, "model": model.state_dict(), "config": immutable_config(cfg),
                                         "parent_config": asdict(parent_cfg), "binding": binding,
                                         "progress": asdict(progress), "weights": "ema", "selection": "endpoint_ema",
                                         "v4_policy": asdict(model.v4_cfg)},
                                        run / "best.pt")
                    (run / "evaluations.json").write_text(json.dumps(progress.evaluations, indent=2) + "\n")
                    print(json.dumps(metrics), flush=True)
                checkpoint(force=True)
                if progress.phase != "evaluate":
                    # Do not start a fresh training capture after a potentially
                    # long evaluation. It gets its own next admission lease.
                    break
                continue
            if args.eval_only:
                print("no pending evaluation", flush=True)
                break
            require_train_phase(progress)
            model.train()
            if step is None:
                step = V4TrainStep(model, cfg, components["shape"], denominator, opts, ema)
            loader = components["batches"](progress.epoch, progress.train.in_epoch)
            for batch in loader:
                if session_due(started, cfg.session_minutes):
                    break
                set_lr_scale(opts, lr_at(progress.positive_exposure, total, warmup, cfg) / cfg.lr)
                step(batch["buf"])
                collate_seconds += float(batch.get("collate_seconds", 0.0))
                prefetch_wait_seconds += float(batch.get("prefetch_wait_seconds", 0.0))
                progress.train.step += 1
                progress.train.batches += 1
                progress.train.in_epoch += 1
                progress.positive_exposure += int(batch["n_groups"])
                if progress.train.batches % 100 == 0:
                    diagnostic = dict(zip(step.diagnostic_names, step.diagnostics.tolist(), strict=True))
                    print(json.dumps({"step": progress.train.step, "positive_exposure": progress.positive_exposure,
                                      "totals": step.totals.tolist(), "collate_seconds": collate_seconds,
                                      "prefetch_wait_seconds": prefetch_wait_seconds, **diagnostic}), flush=True)
                    step.totals.zero_()
                    collate_seconds = prefetch_wait_seconds = 0.0
                crossed_evaluation = (progress.positive_exposure - int(batch["n_groups"])) // eval_every < progress.positive_exposure // eval_every
                if crossed_evaluation or progress.positive_exposure >= total:
                    schedule_evaluation(progress)
                    break
                checkpoint()
            else:
                progress.epoch += 1
                progress.train.in_epoch = 0
                continue
            if hasattr(loader, "close"):
                loader.close()  # release current+lookahead before any next lease/evaluator
            checkpoint(force=True)
    finally:
        checkpointer.close()
    print(f"session ended phase={progress.phase} step={progress.train.step} positive_exposure={progress.positive_exposure}", flush=True)


if __name__ == "__main__":
    main()
