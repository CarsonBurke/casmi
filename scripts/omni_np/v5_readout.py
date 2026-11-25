"""Compare two isolated Omni readout continuations on the signed V4 archive."""

from __future__ import annotations

import argparse
import json
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from casmi import receipt
from casmi.compile_cache import grant
from casmi.cuda_graph import use_blocking_sync, use_expandable_segments
from casmi.omni import startup, train
from casmi.omni.model import OmniLoss, OmniModel
from scripts.omni_np.assemble import recipe
from scripts.omni_np.fresh import profile, validate_joint_plan

V4_DATA = Path("data/tmp/omni_np_v4_20261125")
V4_MODEL = Path("runs/omni/omni-np/v4-joint/ema_15528.pt")
READOUT_GROUPS = ("q_state", "readout")
UPDATES = 5176
PACK_PAIRS = 1_350_000


class ReadoutModel(OmniModel):
    def param_sets(self):
        sets = super().param_sets()
        return {name: sets[name] for name in READOUT_GROUPS}

    def freeze_except_readout(self) -> tuple[str, ...]:
        trainable = {id(p) for group in self.param_sets().values() for p in group.params}
        names = []
        for name, parameter in self.named_parameters():
            active = id(parameter) in trainable
            parameter.requires_grad_(active)
            if active:
                names.append(name)
        return tuple(names)


class ReadoutRun(train.Run):
    def __init__(self, cfg, inp, net, held, arm):
        self.arm = arm
        super().__init__(cfg, inp, torch.device("cuda"), held, verified_network=net)

    def loss(self, shape):
        return OmniLoss(self.net, shape, self.inp.hits, self.cfg.donor_readout_weight,
                        self.cfg.blocker_readout_weight, broader_challengers=self.arm == "challengers")


def verified_inputs(data: Path, checkpoint: Path):
    proof_path = data / "frozen-backbone.json"
    proof = json.loads(proof_path.read_text())
    joint_path = data / "joint-plan-audit.json"
    config_path = data / "joint-donors/recipe.json"
    cfg = recipe(config_path, workers=min(4, grant()))
    cfg = replace(cfg, unit_pair_budget=cfg.unit_pair_budget or cfg.rank_pairs, rank_pairs=PACK_PAIRS)
    root = data / "joint-startup"
    cache = startup.Cache(root, cfg)
    archive_path = Path(json.loads(joint_path.read_text())["archive_path"])
    if archive_path.parent.parent.resolve() != root.resolve() or archive_path.name != "manifest.json":
        raise ValueError("the joint proof names a foreign step archive")
    archive = receipt.file_digest(archive_path)
    fit_id = train.fit_binding(cfg)
    fit = json.loads(Path(cfg.sealed_fit).read_text())
    parent_corpus = fit["likelihood_parent"]["corpus"]
    plan_id = validate_joint_plan(joint_path, archive, fit_id, parent_corpus, UPDATES)
    checkpoint_id = receipt.file_digest(checkpoint)
    log = checkpoint.with_name("log.jsonl")
    if (proof["checkpoint"] != checkpoint_id or proof["joint_plan"] != plan_id or proof["steps"] != 15528
            or proof["neutral_domain"] is not True or proof["log"] != receipt.file_digest(log)):
        raise ValueError("the readout parent does not bind the exact guarded V4 backbone")
    ck = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    stamp = ck["fresh"]
    if (ck["weights"] != "ema" or ck["step"] != 15528 or ck["fit_binding"] != fit_id
            or stamp["archive"] != archive or stamp["joint_plan_proof"] != plan_id
            or stamp["schedule_steps"] != 15528 or ck["omni"].get("intensity_scale", 0)):
        raise ValueError("the readout parent is a different optimization stream or model")
    archived_binding = json.loads(archive_path.read_text())["binding"]
    if any(archived_binding[k] != cache.binding[k] for k in ("format", "config", "data")):
        raise ValueError("the signed archive uses different input identities, recipe or format")
    # This operation only replays immutable buffers. Bind the historical plan builder rather than repacking from
    # the newer worktree's planner. Live byte lengths and physical identities are checked again below.
    cache.path, cache.binding = archive_path.parent, archived_binding
    inp = train.inputs(cfg, cache=cache)
    held = cache.open_steps(0)
    held.check(inp.plan, inp.cfg)
    layouts = np.array([shape.layout()[1] for shape in inp.plan.comb_shapes])
    if not np.array_equal(held.nbytes, layouts[held.bucket]):
        raise ValueError("the signed replay's buffer lengths differ from the live native layouts")
    if inp.cfg.steps != UPDATES or train.recorded_omni(ck["omni"]) != train._omni_record(inp.omni_cfg):
        raise ValueError("the V4 archive and inherited reader configuration differ")
    blocked_path = Path(cfg.sealed_fit).with_name("blocked-copy-scans.npy")
    closure_path = blocked_path.with_name("copy-closure.json")
    if receipt.file_digest(closure_path) != fit["new_acquisition_components"]:
        raise ValueError("the joint acquisition-closure receipt changed")
    if receipt.file_digest(blocked_path) != json.loads(closure_path.read_text())["blocked"]:
        raise ValueError("the joint scan exclusion changed")
    blocked = np.load(blocked_path, allow_pickle=False)
    if any(np.isin(spec, blocked).any() for spec in (inp.plan.nll.spec, inp.plan.rank.spec)):
        raise ValueError("the archived readout schedule has a blocked positive")
    with log.open() as saved:
        gauge = float(json.loads(saved.readline())["gauge_weight"])
    if not math.isfinite(gauge) or gauge <= 0:
        raise ValueError("the frozen schedule requires the V4 gauge coefficient")
    stamp = {"archive": archive, "joint_plan": plan_id, "fit": fit_id, "checkpoint": checkpoint_id,
             "backbone_proof": receipt.file_digest(proof_path), "steps": UPDATES, "gauge": gauge}
    return inp, held, ck["model"], stamp


def run(args: argparse.Namespace) -> None:
    inp, held, weights, stamp = verified_inputs(args.data, args.parent)
    cfg = replace(inp.cfg, warm_lr_mult=0, gauge_weight=stamp["gauge"])
    inp = replace(inp, cfg=cfg, tcfg=replace(inp.tcfg, lr=inp.tcfg.lr * .5, muon_lr=inp.tcfg.muon_lr * .5))
    torch.manual_seed(cfg.seed)
    net = ReadoutModel(inp.omni_cfg)
    net.load_state_dict(weights, strict=True)
    active = net.freeze_except_readout()
    stamp |= {"arm": args.arm, "trainable": list(active), "lr": inp.tcfg.lr, "muon_lr": inp.tcfg.muon_lr}
    print(json.dumps(stamp), flush=True)
    if args.check:
        return
    use_expandable_segments()
    use_blocking_sync()
    train._Bypasses.installed()
    start = time.monotonic()
    state = ReadoutRun(cfg, inp, net, held, args.arm)
    if args.profile:
        print(json.dumps({"prewarm": state.prewarm(state.phases()) | {"compile": train.compile_record()}}), flush=True)
        profile(state, 0)
        return
    args.run_dir.mkdir(parents=True, exist_ok=False)
    receipt.write(args.run_dir / "fresh.json", stamp)
    with (args.run_dir / "log.jsonl").open("w") as log:
        def window(_, rec, totals, _wait, _norms):
            if totals["nonfinite"] or totals["edge_overflow"] or totals["hit_overflow"]:
                raise ValueError("the readout continuation encountered a numerical error or overflow")
            log.write(json.dumps(rec) + "\n")
            log.flush()

        print(json.dumps({"prewarm": state.prewarm(state.phases()) | {"compile": train.compile_record()}}), flush=True)
        state.steps("A", 0, UPDATES, True, window)
    out = args.run_dir / f"ema_{UPDATES}.pt"
    with ExitStack() as applied:
        for ema in state.emas.values():
            applied.enter_context(ema.applied())
        trained = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
    edited = set(active)
    if any(not torch.equal(value, weights[key]) for key, value in trained.items() if key not in edited):
        raise ValueError("a frozen likelihood or shared query tensor changed")
    if not any(not torch.equal(trained[key], weights[key]) for key in active):
        raise ValueError("the readout continuation changed no trainable weights")
    train.save_atomic({"model": trained, "weights": "ema", "step": UPDATES, "config": asdict(cfg),
                       "model_config": asdict(inp.model_cfg), "omni": train._omni_record(inp.omni_cfg),
                       "fit_binding": inp.fit, "v5": stamp}, out)
    receipt.write(args.run_dir / "result.json", stamp | {"checkpoint": receipt.file_digest(out),
                  "frozen_tensors_verified": len(trained) - len(active), "seconds": time.monotonic() - start})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=("control", "challengers"))
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=V4_DATA)
    ap.add_argument("--parent", type=Path, default=V4_MODEL)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--profile", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
