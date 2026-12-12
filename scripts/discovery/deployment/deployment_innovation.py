"""Production-only joint update on raw FIT and authorized supplemental measurements."""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from time import perf_counter

import torch

from casmi import usage
from scripts.discovery import (
    angular_training,
    cleavage_fit,
    deployment_repeat,
    path_context_deploy,
    refit_model,
    rel_issue,
)
from scripts.discovery import conditional_innovation_fit as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_hybrid as mixed
from scripts.discovery import trajectory_site_hybrid_slope as slope
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_innovation_20261212")
ARMS = ("scalar", "dual")
BATCH, EPOCHS = base.BATCH, base.EPOCHS
METRICS = ("objective", "physical_nll", "top1", "reached")
TRIAL = sys.modules[__name__]


def binding():
    modules = (
        mixed,
        *mixed.DEPENDENCIES,
        path_context_deploy,
        *path_context_deploy.DEPENDENCIES,
        slope,
        *slope.DEPENDENCIES,
        deployment_repeat,
        base,
        rel_issue,
    )
    return dict(
        schema="casmi.discovery.deployment.innovation.v1",
        trainer=data.digest(__file__),
        physical=base.contract(),
        manifest=mixed.PIN,
        authority=mixed.REFERENCE,
        assignment=path_context_deploy.PIN,
        slopes=slope.SLOPES,
        supplement=slope.BASE,
        code={m.__name__: data.digest(m.__file__) for m in modules},
        arms=list(ARMS),
        **deployment_repeat.POLICY,
    )


def make(arm):
    require(arm in ARMS, "unknown objective")
    return base.make("scalar")


def objective(arm, logits, physical, targets, active):
    require(arm in ARMS, "unknown active objective")
    raw = physical.masked_fill(~torch.isfinite(logits), -torch.inf)
    joint, first, kept = cleavage_fit.objective(logits, targets, active).unbind()
    likelihood = cleavage_fit.objective(raw, targets, active)[0]
    loss = joint if arm == "scalar" else 0.5 * (joint + likelihood)
    return torch.stack((loss, likelihood, first, kept))


def measure(net, arm, table, ids, cap, target, active):
    physical, rows = table.batch(ids, cap)
    args = base.parent.features(table, rows, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    restored = rows.restore(delta)
    scores = net.price(table.prior[ids], table.native[ids], restored, table.groups[ids])
    return objective(arm, scores, restored, target, active), base.parent.invalid(args)


def authorize(profile_doc=None):
    cfg = binding()
    proof = mixed.reference()["proof"]
    require(
        proof["selected"] == [70902, 63190]
        and proof["n"] == 134092
        and proof["reached"] == 129150
        and all(proof[k] == v for k, v in deployment_repeat.POLICY.items()),
        "outside approved deployment exposure",
    )
    if profile_doc is not None:
        require(
            profile_doc["profile"] is True
            and profile_doc["binding"] == cfg
            and profile_doc["inputs"] == proof
            and all(profile_doc["reports"][k]["steps"] == 96 for k in ARMS),
            "changed profile inputs",
        )
    return cfg, proof


def run(profile_doc):
    profile = profile_doc is None
    cfg, proof = authorize(profile_doc)
    refit_model.configure()
    start = perf_counter()
    scales = base.slopes()
    prepared = mixed.prepare()
    stats = dict(prepare_s=perf_counter() - start)
    table = mixed.Table(prepared, stats=stats)
    path_context_deploy.attach(table, prepared, stats=stats)
    del prepared
    table.native = slope.weighted(table, scales)
    order, valid, cap = table.schedule()
    require(order.shape == (EPOCHS, 1048, BATCH), "wrong production schedule")
    dev = angular_training.schedule(order, valid, profile=profile)
    torch.cuda.synchronize()
    upload = perf_counter() - start
    print("Resident", stats, torch.cuda.memory_allocated() / 2**30, flush=True)
    reports, states = {}, {}
    for arm in ARMS:
        states[arm], reports[arm] = angular_training.train(
            TRIAL, table, table.targets, dev, cap, arm, profile
        )
        require(all(torch.isfinite(v).all().item() for v in states[arm].values()), "nonfinite state")
        if not profile:
            # Reproduce the deployed probabilities exactly on the CPU. GPU sigmoid
            # may round one ulp differently. Keep both sets of measurements.
            cpu = make(arm)
            cpu.load_state_dict(states[arm])
            r = reports[arm]
            r["gpu_calibration"] = r["calibration"]
            r["calibration"] = cpu.calibration()
            torch.testing.assert_close(r["gpu_calibration"], r["calibration"], atol=2e-7, rtol=0)
    require(binding() == cfg, "training sources changed")
    doc = dict(
        binding=cfg,
        inputs=proof,
        reports=reports,
        profile=profile,
        elapsed_s=perf_counter() - start,
        upload_s=upload,
        staging=stats,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    return states, doc


def load(pin, device="cpu"):
    root = ROOT / "fit"
    doc = deployment_repeat.read(root, pin)
    profile = deployment_repeat.read(ROOT / "profile", doc["profile_pin"])
    cfg, proof = authorize(profile)
    require(
        doc["profile"] is False and doc["binding"] == cfg and doc["inputs"] == proof,
        "untrusted production reader",
    )
    raw = rel_issue._read(root / "weights.pt", doc["weights"], 8 << 20)
    states = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    require(tuple(states) == ARMS, "different deployment objectives")
    nets = {}
    for arm in ARMS:
        report = doc["reports"][arm]
        net = make(arm)
        net.load_state_dict(states[arm])
        require(
            report["steps"] == 1048 * EPOCHS
            and report["reached"] == [proof["reached"]] * EPOCHS
            and report["calibration"] == net.calibration()
            and all(torch.isfinite(v).all().item() for v in net.state_dict().values()),
            "inconsistent deployment receipt",
        )
        nets[arm] = net.eval().to(device)
    return nets


def models(pin):
    return load(pin, "cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("profile", "fit"))
    parser.add_argument("--profile-pin")
    args = parser.parse_args()
    profile = args.mode == "profile"
    require(profile == (args.profile_pin is None), "fit requires a profile receipt")
    doc = None if profile else deployment_repeat.read(ROOT / "profile", args.profile_pin)
    with usage.Scope() as scope:
        states, report = run(doc)
    report.update(profile_pin=args.profile_pin, scope=scope.report(), process=usage.process())
    print("Measurement", report["elapsed_s"], report["reserved_gib"], report["scope"], flush=True)
    deployment_repeat.save(ROOT / args.mode, states, report)


if __name__ == "__main__":
    main()
