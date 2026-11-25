"""Fit a new spectral head on one pass through the sealed V4 positive tape."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from casmi import receipt, usage
from casmi.checkpoint import save_atomic
from casmi.compile_cache import grant
from casmi.cuda_graph import StaticBatch, compile_static, use_blocking_sync, use_expandable_segments
from casmi.e2s import ktrain
from casmi.omni import startup
from casmi.omni.contracts import OmniShape
from casmi.omni.model import OmniConfig, OmniLoss, OmniModel
from casmi.omni.train import _Bypasses
from casmi.training import EMA, Waited, lr_at
from scripts.omni_np import fresh
from scripts.omni_np import v4_likelihood as mle

FORMAT = "omni-v5-intensity-v1"
V4_DATA = Path("data/tmp/omni_np_v4_20261125")
V4_RUNS = Path("runs/omni/omni-np")
A_STEPS, B_STEPS = 2048, 1024
UPDATES = A_STEPS + B_STEPS
WARMUP, LR, MIN_LR = 64, .001, .0001
BETAS, WEIGHT_DECAY, EMA_DECAY = (.9, .98), .01, .995
LOG_EVERY = 100
PROFILE_UPDATES = 304
MARK = ("intensity.",)
PATHWAYS = ("emission.price.",)
REMOVED = ("query.", "readout.")
GATE = ("emission.cond.", "emission.peak_noise.")
CORPUS_OUTPUTS = ("blocked-copy-scans.npy", "blocked-keys.parquet", "blocked-owners.npy",
                  "copy-components.npz", "donor-members.parquet", "members.parquet")


def require_digest(path: Path, expected: dict) -> None:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"signed V4 input changed: {path}")


def tape_inputs(plan: Path, stamp: dict) -> tuple[dict, startup.Steps, dict, np.ndarray]:
    """Reopen the terminal precursor's archive with its original role proof and current file identities."""
    manifest = plan / "manifest.json"
    require_digest(manifest, stamp["plan"])
    meta = mle.read_json(manifest)
    record = meta["payload"]["record"]
    if (meta["format"] != mle.PLAN_FORMAT or (meta["a_steps"], meta["b_steps"]) != (A_STEPS, B_STEPS)
            or meta["phase_boundary"] != stamp["phase_boundary"] or meta["steps"] != stamp["steps"]
            or meta["fit_binding"]["overlap"] != fresh.POSITIVE_OVERLAP or meta["neutral_domain"] is not True
            or meta["hits"] != mle.HITS or record["nll"] != "Stream" or record["rank"] is not None
            or record["units_per_batch"] != 0 or record["comb_shapes"] or record["nll_shape"] != meta["shape"]):
        raise ValueError("the terminal V4 plan is not the registered positive-only tape")
    shape = OmniShape(**meta["shape"])
    if shape.units or shape.queries or shape.edits or shape.lattice or shape.prior_inputs or not shape.raw_peaks:
        raise ValueError("the positive tape's shape exposes unexpected model inputs")
    corpus = Path(meta["corpus"])
    require_digest(corpus / "manifest.json", stamp["corpus"])
    if mle.corpus_binding(corpus) != meta["fit_binding"]:
        raise ValueError("the immutable MLE plan does not bind this signed positive corpus")
    corpus_outputs = mle.read_json(corpus / "manifest.json")["outputs"]
    for name in CORPUS_OUTPUTS:
        require_digest(corpus / name, corpus_outputs[name])
    for filename, identity in meta["input_files"].items():
        if startup.file_identity(Path(filename)) != identity:
            raise ValueError(f"the original tape source changed: {filename}")
    require_digest(plan / "plan.npz", meta["payload"]["plan"])
    require_digest(plan / "prefix.npy", meta["prefix"])
    steps, tm = mle.tape(plan, meta)
    if (tm["plan"] != stamp["plan"] or tm["payload"] != stamp["tape"]
            or set(tm["identity"]) != {"steps.bin", "index.npz"}
            or tm["identity"]["steps.bin"][2] != tm["payload"]["bytes"]):
        raise ValueError("the tape or index differs from the terminal precursor's signed archive")
    prefix = np.load(plan / "prefix.npy", allow_pickle=False)
    if (prefix.dtype != np.int64 or prefix.shape != (UPDATES + 1, len(mle.COUNTS)) or prefix[0].any()
            or (np.diff(prefix, axis=0) < 0).any() or (np.diff(prefix[:, 0]) <= 0).any()
            or mle.summary(prefix[A_STEPS]) != meta["audit"]["archive"]["A"]
            or mle.summary(prefix[-1] - prefix[A_STEPS]) != meta["audit"]["archive"]["B"]):
        raise ValueError("the exact opportunity ledger does not match the A and B tape doses")
    return meta, steps, tm, prefix


def ancestors(data: Path, runs: Path) -> tuple[dict, dict, dict, np.ndarray, startup.Steps, dict]:
    """Bind the full exported V4 weights to their completed joint stage, clean precursor, and signed tape."""
    frozen_path = data / "frozen-backbone.json"
    frozen = mle.read_json(frozen_path)
    joint = runs / "v4-joint"
    checkpoint = joint / f"ema_{frozen['steps']}.pt"
    require_digest(checkpoint, frozen["checkpoint"])
    require_digest(joint / "log.jsonl", frozen["log"])
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    stamp = ck["fresh"]
    result = mle.read_json(joint / "result.json")
    if (ck["weights"] != "ema" or ck["step"] != frozen["steps"] or ck["step"] != stamp["schedule_steps"]
            or ck["step"] != result["step"] or result["status"] != "done" or ck["fit_binding"] != stamp["fit_binding"]
            or stamp != mle.read_json(joint / "fresh.json") or any(result[k] != v for k, v in stamp.items())
            or frozen["neutral_domain"] is not True or ck["omni"]["neutral_domain"] is not True
            or sum(v.numel() for v in ck["model"].values()) != frozen["frozen_parameters"]):
        raise ValueError("V4 checkpoint is not the frozen, completed joint fit")

    fit = data / "joint/manifest.json"
    closure = fit.with_name("copy-closure.json")
    audit = data / "joint-plan-audit.json"
    require_digest(fit, stamp["fit_binding"])
    require_digest(closure, stamp["new_acquisition_components"])
    require_digest(audit, frozen["joint_plan"])
    proof = mle.read_json(audit)
    require_digest(Path(proof["archive_path"]), stamp["archive"])
    fit_meta = mle.read_json(fit)
    if (fit_meta["zero_exposure"] is not True
            or fit_meta["new_acquisition_components"] != stamp["new_acquisition_components"]):
        raise ValueError("the joint fit has no signed held-out closure")
    copy_proof = mle.read_json(closure)
    require_digest(fit.with_name("blocked-copy-scans.npy"), copy_proof["blocked"])
    require_digest(fit.with_name("copy-components.npz"), copy_proof["components"])
    for proof_inputs in (proof["inputs"], copy_proof["inputs"]):
        for name, expected in proof_inputs.items():
            require_digest(Path(name), expected)
    if fresh.validate_joint_plan(audit, stamp["archive"], stamp["fit_binding"],
                                 fit_meta["likelihood_parent"]["corpus"], stamp["cycle_steps"]) != stamp["joint_plan_proof"]:
        raise ValueError("the joint archive differs from the frozen backbone's role proof")

    parent_proof = runs / "v4-mle/likelihood-ancestry.json"
    parent_doc = mle.read_json(parent_proof)
    parent_ck = parent_proof.with_name(parent_doc["checkpoint_name"])
    plan = data / "mle-plan"
    if fresh.validate_parent(parent_ck, parent_proof, plan / "manifest.json", fit_meta) != stamp["parent"]:
        raise ValueError("the terminal precursor differs from the frozen backbone's initializer")
    parent = torch.load(parent_ck, map_location="cpu", mmap=True, weights_only=True)
    meta, steps, tm, prefix = tape_inputs(plan, parent["fit_binding"])
    binding = {"format": FORMAT, "updates": UPDATES, "frozen": receipt.file_digest(frozen_path),
               "checkpoint": frozen["checkpoint"], "joint_plan": frozen["joint_plan"], "joint_fit": ck["fit_binding"],
               "parent": stamp["parent"], "precursor_corpus": meta["fit_binding"],
               "tape": tm, "tape_manifest": receipt.file_digest(plan / "tape/manifest.json")}
    return ck, parent, meta, prefix, steps, binding


def projected_model(ck: dict, parent: dict, device: torch.device, *, pathways: str = "") -> OmniModel:
    """Project whole named modules, freezing V4 S/E as well as the precursor's unused Q-off peak gate."""
    cfg = OmniConfig(ck["model_config"], **ck["omni"])
    if (cfg.emission != "kinetics" or not (cfg.query and cfg.readout and cfg.neutral_domain)
            or cfg.lattice or cfg.edit or cfg.inverse or cfg.prior != "none" or cfg.intensity_scale
            or cfg.bilateral_scale or cfg.fragment_pathways):
        raise ValueError("expected the unmodified full V4 kinetic readout")
    full_state = ck["model"]
    with torch.device("meta"):
        full = OmniModel(cfg)
    check_tensors(full.state_dict(), full_state)
    fit_cfg = replace(cfg, query=False, readout=False, readout_list=False, matching="list",
                      intensity_scale=0.0 if pathways else 1.0, fragment_pathways=pathways)
    net = OmniModel(fit_cfg)
    auxiliary = net.state_dict()
    shared = {k: v for k, v in full_state.items() if not k.startswith(REMOVED)}
    gate = {k: parent["model"]["f." + k.removeprefix("emission.")] for k in auxiliary if k.startswith(GATE)}
    mark = {k: v for k, v in auxiliary.items() if k.startswith(PATHWAYS if pathways else MARK)}
    if not gate or not mark or not shared or any(not k.startswith(("structure.", "emission.")) for k in shared):
        raise ValueError("unexpected V4 projection roles")
    projected = shared | gate | mark
    if len(projected) != len(shared) + len(gate) + len(mark):
        raise ValueError("two V4 projection roles supply the same tensor")
    check_tensors(auxiliary, projected)
    net.load_state_dict(projected)
    net.requires_grad_(False)
    head = net.emission.price if pathways else net.intensity
    head.requires_grad_(True)
    if {k for k, v in net.named_parameters() if v.requires_grad} != set(mark):
        raise ValueError("only the complete new spectral head may update")
    return net.to(device)


def check_tensors(expected: dict, actual: dict) -> None:
    if expected.keys() != actual.keys():
        raise ValueError(f"V4 state projection differs at {sorted(expected.keys() ^ actual.keys())}")
    for k, want in expected.items():
        got = actual[k]
        if want.shape != got.shape or want.dtype != got.dtype:
            raise ValueError(f"V4 state tensor shape or dtype differs: {k}")


def export(out: Path, source: dict, net: OmniModel, ema: EMA, fit: dict) -> Path:
    if ema.n.item() != UPDATES:
        raise ValueError("cannot export an incomplete spectral head fit")
    pathways = net.cfg.fragment_pathways
    head = net.emission.price if pathways else net.intensity
    prefix, = PATHWAYS if pathways else MARK
    with ema.applied():
        marked = {prefix + k: v.detach().to("cpu", copy=True) for k, v in head.state_dict().items()}
    if not all(torch.isfinite(v).all() for v in marked.values()):
        raise ValueError("the completed spectral head contains nonfinite weights")
    config = source["omni"] | ({"fragment_pathways": pathways} if pathways else {"intensity_scale": 1.0})
    model = source["model"] | marked
    with torch.device("meta"):
        full = OmniModel(OmniConfig(source["model_config"], **config))
    check_tensors(full.state_dict(), model)
    path = out / f"ema_{UPDATES}.pt"
    role = "pathways_fit" if pathways else "intensity_fit"
    save_atomic(source | {"model": model, "omni": config, "format": fit.get("format", FORMAT), "step": UPDATES,
                          "parent_step": source["step"], role: fit}, path)
    return path


def fit_head(args, source: dict, net: OmniModel, meta: dict, prefix: np.ndarray,
             steps: startup.Steps, binding: dict, scope: usage.Scope) -> None:
    out = args.run_dir
    pathways = net.cfg.fragment_pathways
    params = [p for p in net.parameters() if p.requires_grad]
    metric, sign = ("nll", 1) if pathways else ("mark_gain", -1)
    schedule = SimpleNamespace(lr=LR, min_lr_frac=MIN_LR / LR)
    lr = torch.tensor(lr_at(0, UPDATES - 1, WARMUP, schedule), device="cuda")
    opt = torch.optim.AdamW(params, lr=lr, betas=BETAS, weight_decay=WEIGHT_DECAY, fused=True, capturable=True)
    ema = EMA(params, EMA_DECAY)
    shape = OmniShape(**meta["shape"])
    nll_per = float(prefix[-1, 0]) / UPDATES
    loss = OmniLoss(net, shape, meta["hits"], intensity_only=not pathways)
    step = ktrain.KStep(SimpleNamespace(f=net), compile_static(loss),
                        ([opt], []), [ema], StaticBatch(shape, lr.device), nll_per, 0, torch.zeros_like(lr))
    workers = min(args.workers, grant())
    stop = PROFILE_UPDATES if args.profile else UPDATES
    batches = Waited(DataLoader(mle.Replay(steps, 0, stop, A_STEPS, A_STEPS, shape.layout()[1]), batch_size=None,
                                num_workers=workers, pin_memory=True, prefetch_factor=2 if workers else None))
    marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(LOG_EVERY)]
    wall_sum = gpu_sum = nll_sum = 0.0
    done = window = steady_steps = 0
    begun = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "fit.json", binding)
    with (out / "log.jsonl").open("w") as log:
        for cursor, buffer in batches:
            if cursor != done:
                raise ValueError(f"step {cursor} arrived where {done} was due")
            rate = lr_at(cursor, UPDATES - 1, WARMUP, schedule)
            lr.fill_(rate)
            marks[window][0].record()
            step(buffer)
            marks[window][1].record()
            done, window = done + 1, window + 1
            if window < LOG_EVERY and done not in (step.warmup + 1, A_STEPS, stop):
                continue
            totals = dict(zip(ktrain.TOTALS, step.totals.tolist(), strict=True))
            step.totals.zero_()
            gpu = sum(a.elapsed_time(b) for a, b in marks[:window]) / 1e3
            wall, waiting = time.monotonic() - begun, batches.take()
            begin = done - window
            dose = mle.summary(prefix[done] - prefix[begin])
            if (totals["nonfinite"] or totals["edge_overflow"] or totals["hit_overflow"]
                    or totals["n_nll"] != dose["scans"] or totals["steps"] != window):
                raise ValueError(f"invalid spectral head fit step {done}: {totals}, signed window {dose}")
            record = {"step": done, "window": window, "startup": begin == 0, "counts": dose,
                      "lr": rate, metric: sign * totals["nll"] / totals["n_nll"],
                      "grad_norm": totals["grad_norm"] / window, "gpu_seconds": gpu, "wall_seconds": wall,
                      "gpu_busy": min(1.0, gpu / wall), "loader_wait_seconds": waiting}
            print(line := json.dumps(record), flush=True)
            log.write(line + "\n")
            log.flush()
            nll_sum += totals["nll"]
            if begin:
                wall_sum += wall
                gpu_sum += gpu
                steady_steps += window
            window, begun = 0, time.monotonic()
        if done != stop or int(ema.n.item()) != stop:
            raise ValueError(f"the spectral head lease ended at {done}, expected {stop} independent EMA updates")
        tape_dir = steps.path
        require_digest(tape_dir / "manifest.json", binding["tape_manifest"])
        for name, identity in binding["tape"]["identity"].items():
            if startup.file_identity(tape_dir / name) != identity:
                raise ValueError(f"the tape changed during fitting: {name}")
    result = {"format": binding["format"], "step": done, "counts": mle.summary(prefix[done]),
              metric: sign * nll_sum / int(prefix[done, 0]), "fit": binding,
              "peak_vram_gib": torch.cuda.max_memory_reserved() / 1024**3, "usage": scope.report(),
              "steady_wall_seconds": wall_sum, "steady_gpu_seconds": gpu_sum, "steady_steps": steady_steps,
              "steady_gpu_busy": gpu_sum / wall_sum}
    if not args.profile:
        path = export(out, source, net, ema, binding)
        result |= {"checkpoint": receipt.file_digest(path), "checkpoint_name": path.name}
    receipt.write(out / ("profile.json" if args.profile else "result.json"), result)
    print(json.dumps(result), flush=True)


def run(args, scope: usage.Scope) -> None:
    if not args.check and args.run_dir.exists():
        raise FileExistsError(args.run_dir)
    source, parent, meta, prefix, steps, binding = ancestors(args.v4_data, args.v4_runs)
    pathways = "" if args.head == "intensity" else args.head
    if pathways:
        binding["format"] = "omni-fragment-pathways-v1"
        binding["pathways"] = pathways
    binding |= {"optimization": {"algorithm": "AdamW", "seed": meta["seed"], "peak_lr": LR,
                                  "min_lr": MIN_LR, "warmup_updates": WARMUP, "betas": list(BETAS),
                                  "weight_decay": WEIGHT_DECAY, "ema_decay": EMA_DECAY},
                "source": receipt.source_digests(), "counts": mle.summary(prefix[-1])}
    torch.manual_seed(meta["seed"])
    device = torch.device("cpu" if args.check else "cuda")
    if device.type == "cuda":
        use_expandable_segments()
        use_blocking_sync()
        _Bypasses.installed()
    net = projected_model(source, parent, device, pathways=pathways)
    del parent
    if args.check:
        print(json.dumps({"checkpoint": binding["checkpoint"], "updates": UPDATES,
                          "counts": binding["counts"], "params": sum(p.numel() for p in net.parameters()
                                                                       if p.requires_grad)}),
              flush=True)
        return
    fit_head(args, source, net, meta, prefix, steps, binding, scope)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--v4-data", type=Path, default=V4_DATA)
    ap.add_argument("--v4-runs", type=Path, default=V4_RUNS)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--head", choices=("intensity", "early", "late"), default="intensity")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify all input roles and the named projection on CPU.")
    mode.add_argument("--profile", action="store_true", help=f"Profile the first {PROFILE_UPDATES} signed updates.")
    args = ap.parse_args()
    if args.workers < 0:
        ap.error("--workers must be nonnegative")
    with usage.Scope() as scope:
        run(args, scope)


if __name__ == "__main__":
    main()
