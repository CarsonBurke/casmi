"""Seal matched aligned and sign-control prices without opening the answer ledger."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import isomer, refit
from scripts.discovery import isomer_grade_issue as original
from scripts.discovery import isomer_support, panel_ancestry, panel_nested, panel_spectra, refit_spectra
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_energy_grade_20261211")
ISSUE = ROOT / "issue"
ARMS = ("aligned", "flipped")
WIDTH = 69632
SUPPORT = "051f5810cd5e4b4c9ac1ff97534977357de1b8cbe3e67307376103fc319a1fb1"
KERNEL = "1961f516a1095c8f05327467d9592a0f1245ccf10890fe582e558b49060ae9b8"
ENCODER = "fe9e4a0a355ea818c55c8d5efa8f2c74fdc794621964d86ac27218b9b3ac8ee6"


def load_models(payload, pin, device):
    require(hashlib.sha256(payload).hexdigest() == pin, "changed checkpoint")
    states = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    require(type(states) is dict and tuple(states) == ARMS, "wrong model registry")
    models = {}
    for name, state in states.items():
        with torch.device("meta"):
            model = isomer.Isomer("catalogue", width=WIDTH)
        spec = model.state_dict()
        require(
            state.keys() == spec.keys()
            and all(
                type(v) is torch.Tensor
                and v.shape == spec[k].shape
                and v.dtype == torch.float32
                and torch.isfinite(v).all()
                for k, v in state.items()
            ),
            "wrong encoder parameters",
        )
        model.load_state_dict(state, strict=True, assign=True)
        models[name] = model.eval().requires_grad_(False).to(device)
    return models


def check_recipe(doc, expected_binding):
    config = doc["contract"]
    require(
        config["base"]["support"] == SUPPORT
        and config["base"]["model"] == ENCODER
        and config["width"] == WIDTH
        and config["arms"] == list(ARMS)
        and doc["binding"] == expected_binding
        and all(doc[name]["steps"] == 1680 for name in ARMS),
        "wrong sampling, training steps or physical binding",
    )


def load(plan, fit):
    from scripts.discovery import energy_fit as trainer

    root = trainer.ROOT / "fit"
    raw = (root / "fit.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == fit, "untrusted energy fit")
    doc = json.loads(raw)
    decl = trainer.declaration(root)
    parent = panel_ancestry.Parent(**doc["parent"])
    check_recipe(doc, trainer.fit_projection._binding())
    require(
        trainer.ARMS == ARMS
        and trainer.contract() == doc["contract"]
        and doc["trainer"] == data.digest(trainer.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and all(doc["binding"][k] == v for k, v in data.contract().items())
        and doc["binding"]["n"] == 70902
        and doc["binding"]["scans"] == 424020
        and doc["allow_promotion"] is False
        and Path(parent.artifact) == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and not decl["parents"]
        and decl["schedule"] == ("fit",),
        "changed role, recipe or ancestry",
    )
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(
        doc["weights"] == digest and doc["weight_bytes"] == Path(parent.artifact).stat().st_size,
        "unverified checkpoint",
    )
    return load_models(Path(parent.artifact).read_bytes(), digest, "cuda")


def receiver(moment, owners):
    require(
        np.array_equal(moment.owners, owners)
        and moment.indptr.shape == (len(owners) + 1,)
        and moment.indptr[0] == 0
        and moment.indptr[-1] == len(moment.indices) == len(moment.values)
        and (np.diff(moment.indptr) >= 0).all()
        and moment.sign.shape == owners.shape
        and np.isin(moment.sign, (-1, 1)).all()
        and np.isfinite(moment.values).all()
        and (moment.values != 0).all()
        and (moment.indices >= 0).all()
        and (moment.indices < WIDTH - refit.WIDTH).all(),
        "wrong signed receiver projection",
    )
    return np.diff(moment.indptr) > 0


def binding(fit, bank, layout, moments):
    from scripts.discovery import energy_inputs, energy_moments

    eligible = receiver(moments, bank.owners)
    require(
        data.digest(original.__file__) == KERNEL
        and data.digest(isomer.__file__) == ENCODER
        and isomer_support.RECEIPT_SHA == SUPPORT
        and moments.sha256 == energy_moments.RECEIVER
        and energy_moments.RECEIVER != energy_moments.FIT
        and energy_moments.WIDTH + refit.WIDTH == WIDTH,
        "changed physical scorer or projection width",
    )
    shared = original.binding(fit, bank, layout)
    return dict(
        **{k: v for k, v in shared.items() if k not in ("arms", "issuer")},
        arms=list(ARMS),
        issuer=data.digest(__file__),
        architecture="catalogue",
        width=WIDTH,
        support=SUPPORT,
        kernel=KERNEL,
        energy=dict(
            adapter=data.digest(energy_inputs.__file__),
            reader=data.digest(energy_moments.__file__),
            receiver=moments.sha256,
            signs=data.sha(moments.sign),
            eligible=data.sha(eligible),
            n=int(eligible.sum()),
            indptr=data.sha(moments.indptr),
            indices=data.sha(moments.indices),
            values=data.sha(moments.values),
        ),
    )


def queries(models, table, moments, owners, order, *, adapter):
    """Explicitly allocate a distinct projection per arm. Reuse only the physical base table."""
    require(
        tuple(models) == ARMS and all(m.policy == "catalogue" for m in models.values()),
        "wrong paired structure models",
    )
    device = table.indices.device
    ids = torch.as_tensor(order, device=device)
    base_model = models["aligned"]
    width = base_model.log_odds.out_features + base_model.query.out_features
    out = torch.empty((2, len(order), width), device=device)
    for j, arm in enumerate(ARMS):
        rows = adapter(table, moments, owners, flipped=(arm == "flipped"))
        for lo in range(0, len(order), data.BATCH):
            block = slice(lo, lo + data.BATCH)
            index, value = rows.observations(ids[block])
            out[j, block] = models[arm].spectrum(index, value.float())[0]
        del rows
    require(torch.isfinite(out).all().item(), "nonfinite spectrum encoding")
    return out


def project(rows, bank, moments, models, order):
    from scripts.discovery import energy_inputs

    spectra = refit_spectra.load().for_fit(rows)
    require(np.array_equal(spectra.owners, bank.owners), "changed spectra owner axis")
    n = len(bank.owners)
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {}))
    return queries(models, table, moments, spectra.owners, order, adapter=energy_inputs.observations)


def compare(q, models, reader, layout, windows, n):
    """Use the exact historical FP32 kernel and the packed layout on every measured tile."""
    slots = dict(zip(original.ARMS, models.values(), strict=True))
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    prices = torch.full((2, n), torch.nan, device=q.device)
    times = []
    for lo, hi in windows:
        if q.is_cuda:
            torch.cuda.synchronize()
        begin = perf_counter()
        reads = reader.read_seconds
        rectangles = tiles = 0
        for a, b, span, packed in reader.read(lo, hi):
            block = original.compare(q[:, span], slots, packed, shifts)
            layout.store(prices, block, a, b, span)
            rectangles += block.numel() // 2
            tiles += 1
        if q.is_cuda:
            torch.cuda.synchronize()
        times.append(
            dict(
                rows=int(hi - lo),
                seconds=perf_counter() - begin,
                reads=reader.read_seconds - reads,
                tiles=tiles,
                rectangle=rectangles,
            )
        )
    return prices, times


@torch.inference_mode()
def score(rows, bank, layout, moments, models, *, profile):
    q = project(rows, bank, moments, models, layout.order)
    end = len(bank.bits)
    windows = (
        [(0, end)]
        if not profile
        else [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
    )
    prices, times = compare(q, models, stream.Stream(bank, layout), layout, windows, stream.COMPARISONS)
    if profile:
        volume = sum(
            np.maximum(0, np.minimum(layout.ends, b) - np.maximum(layout.starts, a)).sum() for a, b in windows
        )
        require(torch.isfinite(prices).sum(dtype=torch.int32).item() == 2 * volume, "profile coverage")
        return None, times
    scores = prices.cpu().numpy()
    require(all(np.isfinite(s).all() for s in scores), "partial issue")
    return scores, times


def write(scores, report):
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT, prefix=".issue-") as path:
        stage = Path(path)
        with (stage / "scores.f32").open("xb") as fp:
            fp.write(scores)
        report["sha256"] = data.sha(scores)
        (stage / "scores.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(ISSUE)
    return data.digest(ISSUE / "scores.json")


def open_prices(root, pin, expected):
    raw = (root / "scores.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed issue receipt")
    doc = json.loads(raw)
    path = root / "scores.f32"
    shape = tuple(expected["shape"])
    require(
        doc["binding"] == expected
        and not path.is_symlink()
        and path.is_file()
        and path.stat().st_size == 4 * np.prod(shape),
        "wrong price tape",
    )
    z = np.memmap(path, mode="r", dtype="<f4", shape=shape)
    require(data.sha(z) == doc["sha256"], "changed issued prices")
    return z


def tape(pin, fit):
    from scripts.discovery import energy_moments

    plan = panel_nested.Plan()
    require(plan.sha256 == data.PLAN, "wrong fold plan")
    bank, layout = stream.open_bank(original.BANK)
    moments = energy_moments.load().for_fit(plan.rows(0))
    proof = binding(fit, bank, layout, moments)
    return open_prices(ISSUE, pin, proof), receiver(moments, bank.owners), proof


def main():
    from scripts.discovery import energy_moments

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "already issued")
    base.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = load(plan, args.fit)
        bank, layout = stream.open_bank(original.BANK)
        rows = plan.rows(0)
        moments = energy_moments.load().for_fit(rows)
        proof = binding(args.fit, bank, layout, moments)
        scores, times = score(rows, bank, layout, moments, models, profile=args.command == "profile")
        require(proof == binding(args.fit, *stream.open_bank(original.BANK), moments), "changed issue inputs")
    report = dict(
        binding=proof,
        timings=times,
        usage=usage.process(),
        scope=scope.report(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    if scores is not None:
        print("Frozen", write(scores, report), flush=True)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
