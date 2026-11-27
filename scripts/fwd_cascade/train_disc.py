"""Stage 2B: Warm-start Forward-v4-cascade with corpus-wide donor-centered discriminative contrast + full NLL anchor.

Uses the sealed zero-exposure V4 copy-closed artifacts:
  - Warm-start parent: runs/forward/v4-cascade-normuon/ema_fixed.pt (verified zero-exposure Forward-v4-cascade)
  - Corpus-wide same-formula donor stream: data/tmp/omni_np_v4_20261125/joint-startup/.../steps-0
    (5,176 pre-packed steps, 50,118 donor units, 181,954 members, 12.86M candidate-scan cells, 638,639 NLL scans;
    zero_exposure=true, copy_scans=0, positive_keys=0, negative_keys=0)
  - Full-corpus positive NLL anchor: data/tmp/path_ion_full_20261126/epoch
    (812 steps, 1,601,698 scans, 240,400 owners, preserving full heavy/Na/Cl/minor-adduct generative coverage)

Objective:
  - Joint donor steps: L = NLL / NLL_AVG + alpha * (donor_centred_CE + qce_weight * query_QCE) / UNITS_AVG
    via `casmi.omni.objective.matching` on `Scores(ll, w, r=None)` so any structure-only term f(c) and any
    query-only scale term a(i) cancel identically.
  - Interleaved positive anchor steps (1 every 6 joint steps): L = NLL / POS_AVG across all 1.60M positive scans.
  - Both streams keep candidate-blind `PeakNoise`, `library=False`, `ce_missing=0.35`, and restored `NorMuon + AdamW`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic, to_cpu
from casmi.compile_cache import grant
from casmi.cuda_graph import (
    GraphedStep,
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.e2s.gpumatch import RaggedModel, expand
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.kinetics import peak_features as gpu_peak_features
from casmi.forward.model import INDEX_FIELDS, NOISE_GATE_BOUND, ForwardConfig, ForwardModel
from casmi.forward.train import hidden_matrices
from casmi.kernels.gather import gather
from casmi.kernels.match_lik import match_likelihood
from casmi.omni import objective
from casmi.omni.contracts import OmniShape, Scores, cell_sum, units
from casmi.omni.startup import Steps
from casmi.training import EMA, lr_at, make_optimizers, set_lr_scale
from scripts.forward_v3.train import (
    CE_MISSING,
    SEED,
    WINDOW,
    AugmentedForward,
    check_admission,
)
from scripts.forward_v3.train import (
    replay as replay_pos,
)
from scripts.fwd_cascade.train import checked_endpoint as checked_v4_parent
from scripts.fwd_cascade.train import verify_optimizers

FORMAT = "casmi-forward-v41-disc-v1"
DEFAULT_PARENT = Path("runs/forward/v4-cascade-normuon")
DEFAULT_JOINT_AUDIT = Path("data/tmp/omni_np_v4_20261125/joint-plan-audit.json")
DEFAULT_JOINT_DIR = Path(
    "data/tmp/omni_np_v4_20261125/joint-startup/d3059f2411c7be1c589e4e5086aff67bf0a2b4980738c6032a10aea31e5d81e9"
)
DEFAULT_AUDIT = Path("data/tmp/path_ion_full_20261126/audit.json")
DEFAULT_EPOCH = Path("data/tmp/path_ion_full_20261126/epoch")
DEFAULT_FEATURES = Path("data/tmp/forward_v3_20261126/fit-peak-features")
DEFAULT_ADMISSION = Path("data/tmp/forward_v3_20261126/admission/receipt.json")

# Warm-start joint-stage recipe (matching Omni Kin2's 0.2x loaded LR discipline).
DISC_LR = 8e-5
DISC_MUON_LR = 1e-3
DISC_WD = 0.05
DISC_MUON_WD = 0.05
DISC_MIN_LR_FRAC = 0.05
DISC_EMA_DECAY = 0.996
DISC_ALPHA = 0.5
DISC_QCE_WEIGHT = 1.0
DISC_WARMUP_FRAC = 0.05
JOINT_HITS = 17


@dataclass
class DiscOptCfg:
    optimizer: str = "normuon"
    lr: float = DISC_LR
    muon_lr: float = DISC_MUON_LR
    weight_decay: float = DISC_WD
    muon_wd: float = DISC_MUON_WD
    min_lr_frac: float = DISC_MIN_LR_FRAC
    schedule: str = "cosine"


def distinct_peak_noise(model: ForwardModel, matching: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute candidate-blind `PeakNoise` once per distinct spectrum slot using `expand`'s masked distinct fields."""
    with torch.autocast(matching["up_mz"].device.type, enabled=False):
        feat = gpu_peak_features(
            matching["up_mz"],
            matching["up_w"],
            matching["up_spec"],
            matching["u_pmz"],
            matching["u_peaks"],
        )
        u_mode = (matching["u_charge"] > 0).long()
        cond = model.cond(
            matching["u_adduct"],
            None,
            matching["u_domain"],
            u_mode,
            matching["u_ce"],
            matching["u_pmz"].float(),
        )
        cond = torch.cat((cond, cond.new_zeros(1, cond.shape[1])), dim=0)  # sentinel slot Su for padding peaks
        raw = model.peak_noise(feat, matching["up_spec"], cond)
        return NOISE_GATE_BOUND * torch.tanh(raw / NOISE_GATE_BOUND)


class JointDonorForward(RaggedModel):
    """ForwardModel + distinct-spectrum PeakNoise + monoisotopic match_likelihood + donor-centered matching."""

    def __init__(self, model: ForwardModel, shape: OmniShape, hits: int = JOINT_HITS):
        super().__init__(model, shape, hits)

    def _forward_tensor(self, v: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.training and "ce_drop" in v:
            mask = (v["ce_drop"] > 0)[:, None]
            v = v | {"s_ce": v["s_ce"].masked_fill(mask, torch.nan)}
        batch, matching = expand(v, self.shape)
        model = self.model
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        # Run molecule trunk + cascade + FiLM + item_out once per batch.
        rows, _, _, _ = model._ion_logits(indexed)
        # Compute candidate-blind PeakNoise once per distinct peak (upeaks=16k) and gather to instance peaks (327k).
        u_gate = distinct_peak_noise(model, matching)
        t = gather(u_gate[:, None], matching["peak_u"])[:, 0].float()
        out = match_likelihood(
            batch | matching,
            rows,
            t,
            model.offset_ppm,
            model.log_sigma_ppm,
            model.log_sigma_abs,
            edges=self.shape.edges,
            hits=self.hits,
            per_peak=True,
        )
        spec_ll = out["spec_ll"]
        valid = batch["spec_valid"]
        nll_mask = valid & (v["i_nll"] == 1)
        nll = -(spec_ll * nll_mask.float()).sum()
        nll_n = nll_mask.sum().float()

        u = units(v, self.shape)
        U, K, C = self.shape.units, self.shape.members, self.shape.cands
        ll_cell = cell_sum(torch.where(valid, spec_ll, 0.0), v["i_cell"], self.shape.cells).view(U, K, C)
        w_cell = cell_sum(valid.float(), v["i_cell"], self.shape.cells).view(U, K, C)
        match = objective.matching(Scores(ll=ll_cell, w=w_cell, r=None), u)
        return {
            "nll": nll,
            "nll_n": nll_n,
            "explained": (out["explained"] * nll_mask.float()).sum(),
            "ce": match["ce"],
            "qce": match["qce"],
            "units": match["units"].float(),
            "top1": match["top1"].float(),
            "raw_ce": match["raw_ce"],
            "raw_top1": match["raw_top1"].float(),
            "edge_overflow": out["edge_overflow"],
            "hit_overflow": out["hit_overflow"],
        }


class JointDonorUpdate(GraphedStep):
    """CUDA-graphed joint donor-centered contrast + NLL step."""

    def __init__(
        self,
        model: ForwardModel,
        kernel,
        opts,
        ema: EMA,
        batch: StaticBatch,
        shape: OmniShape,
        nll_avg: float,
        units_avg: float,
        alpha: float,
        qce_weight: float,
        pool,
    ):
        super().__init__(batch, 3, pool)
        self.model, self.kernel, self.opts, self.ema = model, kernel, opts, ema
        self.params = ema.params
        self.nll_avg, self.units_avg = nll_avg, units_avg
        self.alpha, self.qce_weight = alpha, qce_weight
        self.ce_drop = torch.empty(shape.uspectra, device=batch.buf.device)
        self.inputs = batch.views | {"ce_drop": self.ce_drop}
        self.totals = torch.zeros(11, device=batch.buf.device, dtype=torch.float64)

    def _prepare(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.kernel(self.inputs)
        loss = out["nll"] / self.nll_avg + self.alpha * (out["ce"] + self.qce_weight * out["qce"]) / self.units_avg
        loss.backward()
        with torch.no_grad():
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
            for opt in self.opts:
                opt.step()
            self.ema.update()
            self.totals.add_(torch.stack((
                out["nll"].detach(),
                out["nll_n"].detach(),
                out["explained"].detach(),
                out["ce"].detach(),
                out["qce"].detach(),
                out["units"].detach(),
                out["top1"].detach(),
                out["raw_top1"].detach(),
                out["edge_overflow"].float(),
                out["hit_overflow"].float(),
                (~torch.isfinite(norm)).float(),
            )).double())

    def load_and_step(self, buf, ce_drop):
        self.ce_drop.copy_(ce_drop, non_blocking=True)
        self(buf)


class PositiveAnchorUpdate(GraphedStep):
    """CUDA-graphed full-corpus positive NLL anchor step sharing the same optimizer, EMA, and graph pool."""

    def __init__(self, model: ForwardModel, kernel, opts, ema: EMA, batch: StaticBatch, shape, pos_avg: float, pool):
        super().__init__(batch, 3, pool)
        self.model, self.kernel, self.opts, self.ema = model, kernel, opts, ema
        self.params = ema.params
        self.pos_avg = pos_avg
        self.peak = torch.empty((shape.upeaks, N_PEAK_FEATURES), device=batch.buf.device)
        self.ce_drop = torch.empty(shape.uspectra, device=batch.buf.device)
        self.inputs = batch.views | {"p_feat": self.peak, "ce_drop": self.ce_drop}
        self.totals = torch.zeros(6, device=batch.buf.device, dtype=torch.float64)

    def _prepare(self):
        for opt in self.opts:
            opt.zero_grad(set_to_none=True)

    def _body(self):
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out = self.kernel(self.inputs)
        valid = self.inputs["n"][1]
        loss = -out["spec_ll"].sum()
        (loss / self.pos_avg).backward()
        with torch.no_grad():
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, foreach=True)
            for opt in self.opts:
                opt.step()
            self.ema.update()
            self.totals.add_(torch.stack((
                loss.detach(),
                valid.float(),
                out["explained"].sum().detach(),
                out["edge_overflow"].float(),
                out["hit_overflow"].float(),
                (~torch.isfinite(norm)).float(),
            )).double())

    def load_and_step(self, buf, peak, ce_drop):
        self.peak.copy_(peak, non_blocking=True)
        self.ce_drop.copy_(ce_drop, non_blocking=True)
        self(buf)


def open_joint_stream(joint_audit_path: Path, joint_dir: Path, expected_corpus: dict):
    """Bind the sealed V4 zero-exposure joint-donor startup archive strictly against the V4 corpus guard."""
    audit = json.loads(joint_audit_path.read_text())
    if audit["format"] != "omni-v4-joint-plan-v1":
        raise ValueError("unexpected joint donor plan audit format")
    if any(audit["overlap"].values()):
        raise ValueError(f"joint donor plan has nonzero holdout overlap: {audit['overlap']}")
    if audit["parent_corpus"] != expected_corpus:
        raise ValueError("joint donor plan corpus manifest differs from the audited V4 positive corpus")
    manifest = json.loads((joint_dir / "manifest.json").read_text())
    if receipt.file_digest(joint_dir / "manifest.json") != audit["archive"]:
        raise ValueError("joint startup manifest digest differs from its zero-exposure audit")
    shapes = tuple(OmniShape(**s) for s in audit["shapes"])
    with np.load(joint_dir / "steps-0/index.npz", allow_pickle=False) as ix:
        steps = Steps(joint_dir / "steps-0", 0, len(ix["bucket"]), ix["offsets"], ix["bucket"], ix["nbytes"])
    if len(steps.bucket) != sum(audit["shape_counts"]):
        raise ValueError("joint startup step count differs from audited shape counts")
    return audit, manifest, shapes, steps


def bucketed_order(buckets: np.ndarray, n_shapes: int, seed: int) -> np.ndarray:
    """Place 3 prewarm steps per shape first, then 2 capture+replay steps per shape, then shuffle the rest."""
    order = np.random.default_rng(seed).permutation(len(buckets))
    per_bucket = [order[buckets[order] == b] for b in range(n_shapes)]
    if any(len(arr) < 5 for arr in per_bucket):
        raise ValueError("each shape requires at least 5 physical steps for prewarm + capture + replay")
    prewarm = np.concatenate([arr[:3] for arr in per_bucket])
    capture = np.concatenate([arr[3:5] for arr in per_bucket])
    head = np.r_[prewarm, capture]
    return np.r_[head, order[~np.isin(order, head)]]


def replay_joint(steps: Steps, shapes: tuple[OmniShape, ...], order: np.ndarray, workers: int, seed: int):
    """Decompress pre-packed joint donor steps asynchronously with deterministic CE dropout masks."""

    def load(idx: int):
        bucket = int(steps.bucket[idx])
        shape = shapes[bucket]
        buf = steps.load(idx, int(steps.nbytes[idx]))
        rng = np.random.default_rng(seed * 1_000_003 + idx)
        ce_drop = torch.from_numpy((rng.random(shape.uspectra) < CE_MISSING).astype(np.float32)).pin_memory()
        return idx, bucket, buf.pin_memory(), ce_drop

    jobs = iter(map(int, order))
    width = min(2, workers, grant())
    with ThreadPoolExecutor(max_workers=width) as pool:
        pending = deque()
        for _ in range(width):
            if (idx := next(jobs, None)) is not None:
                pending.append(pool.submit(load, idx))
        while pending:
            item = pending.popleft().result()
            if (idx := next(jobs, None)) is not None:
                pending.append(pool.submit(load, idx))
            yield item


def build_interleaved_plan(
    n_joint: int,
    n_pos: int,
    pos_every: int,
    n_joint_shapes: int = 3,
    n_pos_shapes: int = 2,
    *,
    profile: bool = False,
) -> list[tuple[str, int]]:
    """Build deterministic interleaved schedule:
    1. Prewarm ALL shapes (3 eager steps/shape across joint and pos) before ANY graph captures.
    2. Capture + replay ALL shapes (2 steps/shape across joint and pos).
    3. Interleave remaining joint & pos steps at ratio `pos_every:1` (or timed replay window in profile mode)."""
    jw, pw = 3 * n_joint_shapes, 3 * n_pos_shapes
    jc, pc = 2 * n_joint_shapes, 2 * n_pos_shapes
    plan: list[tuple[str, int]] = (
        [("joint", i) for i in range(jw)]
        + [("pos", i) for i in range(pw)]
        + [("joint", i) for i in range(jw, jw + jc)]
        + [("pos", i) for i in range(pw, pw + pc)]
    )
    ji, pi = jw + jc, pw + pc
    if profile:
        plan += [("joint", i) for i in range(ji, min(n_joint, ji + 15))]
        plan += [("pos", i) for i in range(pi, min(n_pos, pi + 6))]
        return plan
    since_pos = 0
    while ji < n_joint or pi < n_pos:
        if ji < n_joint and (since_pos < pos_every or pi >= n_pos):
            plan.append(("joint", ji))
            ji += 1
            since_pos += 1
        elif pi < n_pos:
            plan.append(("pos", pi))
            pi += 1
            since_pos = 0
    return plan


def run(
    parent_dir: Path,
    audit_path: Path,
    epoch_path: Path,
    features_path: Path,
    admission_path: Path,
    joint_audit_path: Path,
    joint_dir: Path,
    out: Path,
    workers: int,
    *,
    alpha: float = DISC_ALPHA,
    qce_weight: float = DISC_QCE_WEIGHT,
    lr: float = DISC_LR,
    muon_lr: float = DISC_MUON_LR,
    ema_decay: float = DISC_EMA_DECAY,
    profile: bool = False,
) -> dict:
    # 1. Verify zero-exposure parent, positive epoch, and joint donor archive share the EXACT same V4 corpus manifest.
    saved, parent_finish = checked_v4_parent(parent_dir, audit_path)
    epoch, per_epoch, pos_scans, sidecar = check_admission(audit_path, epoch_path, features_path, admission_path)
    pos_corpus_manifest = epoch.source["corpus"]["corpus"]
    joint_audit, _, joint_shapes, joint_steps = open_joint_stream(joint_audit_path, joint_dir, pos_corpus_manifest)

    n_joint = len(joint_steps.bucket)
    n_pos = per_epoch
    pos_every = max(1, n_joint // n_pos)  # ~6 joint steps per 1 full-corpus positive anchor step
    plan = build_interleaved_plan(
        n_joint, n_pos, pos_every, len(joint_shapes), len(epoch.shapes), profile=profile
    )
    max_updates = len(plan) if not profile else (n_joint + n_pos)
    warmup = max(1, round(DISC_WARMUP_FRAC * max_updates))
    opt_cfg = DiscOptCfg(lr=lr, muon_lr=muon_lr)

    nll_avg = float(joint_audit["likelihood_scans"]) / float(n_joint)
    units_avg = float(joint_audit["rank_members"]) / float(n_joint)
    pos_avg = float(pos_scans) / float(n_pos)

    cfg = ForwardConfig(**saved["config"]["model"])
    j_order = bucketed_order(joint_steps.bucket, len(joint_shapes), SEED + 41)
    p_order = bucketed_order(epoch.steps.bucket, len(epoch.shapes), SEED + 53)

    config = {
        "format": FORMAT,
        "model": asdict(cfg),
        "optimizer": asdict(opt_cfg),
        "initializer": {
            "run": str(parent_dir.resolve()),
            "checkpoint": parent_finish["checkpoint"],
            "result": receipt.file_digest(parent_dir / "result.json"),
            "prior_updates": saved["step"],
        },
        "adducts": list(epoch.adducts),
        "guard": receipt.file_digest(audit_path),
        "endpoint_admission": receipt.file_digest(admission_path),
        "epoch_tape": epoch.receipt,
        "fit_peak_features": sidecar.digest,
        "joint_audit": receipt.file_digest(joint_audit_path),
        "joint_manifest": joint_audit["archive"],
        "joint_steps": n_joint,
        "joint_units": int(joint_audit["ordinary_units"]) + int(joint_audit["matched_units"]),
        "joint_members": int(joint_audit["rank_members"]),
        "joint_nll_scans": int(joint_audit["likelihood_scans"]),
        "fit_scans": pos_scans,
        "steps_per_epoch": per_epoch,
        "epochs": 1,
        "fixed_steps": n_joint + n_pos,
        "warmup_steps": warmup,
        "ema_decay": ema_decay,
        "alpha": alpha,
        "qce_weight": qce_weight,
        "pos_every": pos_every,
        "seed": SEED + 41,
        "ce_missing": CE_MISSING,
        "peak_features": "native14",
    }

    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "config.json", config)
    use_expandable_segments()
    use_blocking_sync()
    torch.manual_seed(SEED + 41)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 is required")

    net = ForwardModel(cfg).to(device).train()
    net.load_state_dict(saved["weights"], strict=True)
    del saved

    params = [p for p in net.parameters() if p.requires_grad]
    hidden = [p for p in hidden_matrices(net) if p.requires_grad]
    opts = make_optimizers(net, hidden, opt_cfg, stacked=False)
    ema = EMA(params, decay=ema_decay, fused=True)

    pool_handle = torch.cuda.graph_pool_handle()
    joint_calls = []
    for base in joint_shapes:
        kernel = JointDonorForward(net, base, JOINT_HITS)
        joint_calls.append(JointDonorUpdate(
            net,
            compile_static(kernel, variants=len(joint_shapes), fullgraph=True),
            opts,
            ema,
            StaticBatch(base, device),
            base,
            nll_avg,
            units_avg,
            alpha,
            qce_weight,
            lambda: pool_handle,
        ))
    pos_calls = []
    for base in epoch.shapes:
        shape = replace(base, peak_feats=N_PEAK_FEATURES)
        kernel = AugmentedForward(net, shape, epoch.hits)
        pos_calls.append(PositiveAnchorUpdate(
            net,
            compile_static(kernel, variants=len(epoch.shapes), fullgraph=True),
            opts,
            ema,
            StaticBatch(base, device),
            shape,
            pos_avg,
            lambda: pool_handle,
        ))

    plan_arr = np.array([[0 if k == "joint" else 1, idx] for k, idx in plan], dtype=np.int64)
    np.save(out / "schedule.npy", plan_arr, allow_pickle=False)

    joint_sub_order = j_order[: sum(1 for k, _ in plan if k == "joint")]
    pos_sub_order = p_order[: sum(1 for k, _ in plan if k == "pos")]
    unit_weights = np.ones(pos_scans, dtype=np.float32)

    joint_iter = iter(replay_joint(joint_steps, joint_shapes, joint_sub_order, workers, SEED + 41))
    pos_iter = iter(replay_pos(epoch, sidecar, pos_sub_order, workers, scan_weights=unit_weights, epoch_id=12))

    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(WINDOW)]
    step, warm_j, warm_p, waits = 0, [], [], []
    total_pos_draws, total_joint_nll, total_joint_units = 0, 0, 0
    start = window_start = time.monotonic()
    window_wait = 0.0
    flags_kind: list[tuple[str, bool]] = []

    prewarm_end = 3 * (len(joint_shapes) + len(epoch.shapes))
    with usage.Scope() as scope, (out / "steps.jsonl").open("w") as log:
        for idx_in_plan, (kind, _) in enumerate(plan):
            before = time.monotonic()
            scale = lr_at(step, max_updates, warmup, opt_cfg) / opt_cfg.lr
            set_lr_scale(opts, scale)
            begin, end = events[len(flags_kind)]
            if kind == "joint":
                _, bucket, buf, ce_drop = next(joint_iter)
                window_wait += time.monotonic() - before
                runner = joint_calls[bucket]
                reused = runner.graph is not None
                if runner.calls == 0:
                    print(f"compile joint shape {bucket} at update {step}", flush=True)
                first_compile = runner.calls == 0
                begin.record()
                runner.load_and_step(buf, ce_drop)
                end.record()
                if first_compile:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            else:
                _, bucket, buf, peak, obs = next(pos_iter)
                window_wait += time.monotonic() - before
                runner = pos_calls[bucket]
                reused = runner.graph is not None
                if runner.calls == 0:
                    print(f"compile pos shape {bucket} at update {step}", flush=True)
                first_compile = runner.calls == 0
                ce_drop = obs[epoch.shapes[bucket].spectra :]
                begin.record()
                runner.load_and_step(buf, peak, ce_drop)
                end.record()
                if first_compile:
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()

            flags_kind.append((kind, reused))
            step += 1
            if step == prewarm_end:
                # Release eager warmup activations before any graph captures into the shared pool.
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            if len(flags_kind) < WINDOW and idx_in_plan + 1 < len(plan):
                continue

            j_stats = sum((c.totals for c in joint_calls[1:]), joint_calls[0].totals).tolist()
            p_stats = sum((c.totals for c in pos_calls[1:]), pos_calls[0].totals).tolist()
            jnll, jn, jexp, ce, qce, junits, top1, raw_top1, jeo, jho, jbad = j_stats
            pnll, pn, pexp, peo, pho, pbad = p_stats
            if (
                not math.isfinite(jnll)
                or not math.isfinite(ce)
                or not math.isfinite(qce)
                or not math.isfinite(pnll)
                or jeo
                or jho
                or jbad
                or peo
                or pho
                or pbad
            ):
                raise RuntimeError(f"nonfinite loss or overflow at update {step}: j={j_stats}, p={p_stats}")

            total_joint_nll += int(round(jn))
            total_joint_units += int(round(junits))
            total_pos_draws += int(round(pn))
            jt = [a.elapsed_time(b) for (a, b), (k, r) in zip(events, flags_kind, strict=False) if k == "joint" and r]
            pt = [a.elapsed_time(b) for (a, b), (k, r) in zip(events, flags_kind, strict=False) if k == "pos" and r]
            warm_j.extend(jt)
            warm_p.extend(pt)
            wall = time.monotonic() - window_start
            msg = {
                "step": step,
                "lr_scale": scale,
                "joint_nll": jnll / max(jn, 1.0),
                "joint_ce": ce / max(junits, 1.0),
                "joint_qce": qce / max(junits, 1.0),
                "centred_top1": top1 / max(junits, 1.0),
                "raw_top1": raw_top1 / max(junits, 1.0),
                "pos_nll": pnll / max(pn, 1.0) if pn > 0 else None,
                "pos_explained": pexp / max(pn, 1.0) if pn > 0 else None,
                "joint_p50_ms": float(np.median(jt)) if jt else None,
                "pos_p50_ms": float(np.median(pt)) if pt else None,
                "wall_s": wall,
                "loader_wait_s": window_wait,
                "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            print(json.dumps(msg), flush=True)
            log.write(json.dumps(msg) + "\n")
            log.flush()
            waits.append(window_wait)
            for c in joint_calls:
                c.totals.zero_()
            for c in pos_calls:
                c.totals.zero_()
            flags_kind, window_wait = [], 0.0
            window_start = time.monotonic()

        updated = verify_optimizers(opts, ema, step)
        if not warm_j or not warm_p or not all(c.graph is not None for c in (*joint_calls, *pos_calls)):
            raise RuntimeError("all joint and positive shapes must execute a captured update")
        final = {
            "format": FORMAT,
            "step": step,
            "guard": config["guard"],
            "epoch_tape": epoch.receipt,
            "joint_audit": config["joint_audit"],
            "epoch_draws": [total_pos_draws],
            "distinct_scans": total_pos_draws,
            "joint_nll_draws": total_joint_nll,
            "joint_member_terms": total_joint_units,
            "schedule": receipt.file_digest(out / "schedule.npy"),
            "wall_s": time.monotonic() - start,
            "joint_cuda_p50_ms": float(np.median(warm_j)),
            "joint_cuda_p90_ms": float(np.quantile(warm_j, 0.9)),
            "pos_cuda_p50_ms": float(np.median(warm_p)),
            "allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "loader_wait_s": sum(waits),
            "profile": profile,
            "updates": updated,
            "n_params": sum(p.numel() for p in params),
        }
        if not profile:
            if step != n_joint + n_pos or total_pos_draws != pos_scans:
                raise RuntimeError(f"incomplete disc fit: step={step}/{n_joint + n_pos}, pos={total_pos_draws}/{pos_scans}")
            with ema.applied():
                save_atomic({"config": config, "step": step, "weights": to_cpu(net.state_dict())}, out / "ema_fixed.pt")
            final["checkpoint"] = receipt.file_digest(out / "ema_fixed.pt")
    final["usage"] = scope.report()
    receipt.write(out / "result.json", final)
    print(json.dumps(final), flush=True)
    return final


def checked_disc_endpoint(run_dir: Path, audit: Path) -> tuple[dict, dict]:
    """Verify a completed Stage 2B Forward-v4.1-disc endpoint bound to the V4 zero-exposure audit."""
    from scripts.path_ion_full.audit import open_audit

    finish = json.loads((run_dir / "result.json").read_text())
    ckpt_path = run_dir / "ema_fixed.pt"
    if (
        finish["format"] != FORMAT
        or finish["profile"]
        or finish["checkpoint"] != receipt.file_digest(ckpt_path)
        or finish["guard"] != receipt.file_digest(audit)
        or finish["schedule"] != receipt.file_digest(run_dir / "schedule.npy")
    ):
        raise ValueError("Forward-v4.1-disc checkpoint lacks complete sealed receipt")
    guard = open_audit(audit)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = saved["config"]
    scans = int(guard["fit_binding"]["inventory_scans"])
    if (
        config["format"] != FORMAT
        or config["guard"] != finish["guard"]
        or config["fit_scans"] != scans
        or finish["distinct_scans"] != scans
        or finish["epoch_draws"] != [scans]
        or not (saved["step"] == finish["step"] == config["fixed_steps"])
        or not (config["epoch_tape"] == finish["epoch_tape"] == guard["epoch"]["manifest"])
        or finish.get("updates", {}).get("adamw_step") != finish["step"]
        or finish.get("updates", {}).get("ema") != finish["step"]
    ):
        raise ValueError("Forward-v4.1-disc endpoint failed zero-exposure coverage check")
    c = ForwardConfig(**config["model"])
    if c.library or c.noise_gate != "peak" or c.n_adducts != len(config["adducts"]):
        raise ValueError("Forward-v4.1-disc violates candidate-blind peak-gate or library=False contract")
    return saved, finish


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, default=DEFAULT_PARENT)
    p.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    p.add_argument("--epoch", type=Path, default=DEFAULT_EPOCH)
    p.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    p.add_argument("--admission", type=Path, default=DEFAULT_ADMISSION)
    p.add_argument("--joint-audit", type=Path, default=DEFAULT_JOINT_AUDIT)
    p.add_argument("--joint-dir", type=Path, default=DEFAULT_JOINT_DIR)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--alpha", type=float, default=DISC_ALPHA)
    p.add_argument("--qce-weight", type=float, default=DISC_QCE_WEIGHT)
    p.add_argument("--lr", type=float, default=DISC_LR)
    p.add_argument("--muon-lr", type=float, default=DISC_MUON_LR)
    p.add_argument("--ema-decay", type=float, default=DISC_EMA_DECAY)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    run(
        args.parent,
        args.audit,
        args.epoch,
        args.features,
        args.admission,
        args.joint_audit,
        args.joint_dir,
        args.out,
        args.workers,
        alpha=args.alpha,
        qce_weight=args.qce_weight,
        lr=args.lr,
        muon_lr=args.muon_lr,
        ema_decay=args.ema_decay,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()
