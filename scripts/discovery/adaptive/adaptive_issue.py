"""Check distinct input projections and output widths for independent inverse fits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    challenge_issue,
    fit_projection,
    isomer_fit,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    recurrence_spectra,
    refit_spectra,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import round_grade_issue as kernel
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_adaptive_grade_20261212")
ISSUE = ROOT / "issue"
CHALLENGE_FIT = "1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a"
CHALLENGE_ISSUE = "cf9d87eb2f8a6cc5aa8b97713b2b6331f2748d22aed6e317b2b2e5a661910d2c"
CHALLENGE_CODE = "c3d38706feddeb7df758b4aef26d0f6499dbdc7391af2508d963ee559c63893c"
NAMES = ("recurrence", "replay", "wide", "structure", "adaptive")
PROJECTIONS = {k: "recurrence" if k in ("recurrence", "adaptive") else "original" for k in NAMES}
LATENT = {k: 1024 if k in ("structure", "adaptive") else 256 for k in NAMES}
open_bank = kernel.open_bank


def arms():
    from scripts.discovery import adaptive_fit

    require(
        tuple(adaptive_fit.ARMS) == NAMES and adaptive_fit.PROJECTIONS == PROJECTIONS, "different treatments"
    )
    return NAMES


def control(bank, layout):
    require(data.digest(challenge_issue.__file__) == CHALLENGE_CODE, "changed control issuer")
    expected = challenge_issue.binding(CHALLENGE_FIT, bank, layout)
    doc = read_receipt(challenge_issue.ISSUE / "scores.json", CHALLENGE_ISSUE)
    require(
        doc["binding"] == expected
        and expected["observations"] == "original"
        and expected["shape"] == [5, kernel.stream.COMPARISONS]
        and expected["allow_promotion"] is False,
        "changed control release or physical axes",
    )
    return expected


def binding(fit, bank, layout):
    from scripts.discovery import adaptive_fit as trainer

    old = control(bank, layout)
    names = arms()
    cfg = trainer.contract()
    inputs = dict(
        fit=recurrence_spectra.FIT,
        receiver=recurrence_spectra.RECEIVER,
        width=recurrence_spectra.WIDTH,
        reader=data.digest(recurrence_spectra.__file__),
    )
    require(
        cfg["base"] == isomer_fit.contract()
        and cfg["arms"] == list(names)
        and cfg["rotation"] == old["rotation"]
        and cfg["trainer"] == data.digest(trainer.DRIVER)
        and cfg["recurrence_fit"] == inputs["fit"]
        and cfg["recurrence_receiver"] == inputs["receiver"]
        and len(inputs["fit"]) == len(inputs["receiver"]) == 64
        and inputs["width"] == 69632
        and cfg["code"][recurrence_spectra.__name__] == inputs["reader"]
        and cfg["projections"] == PROJECTIONS,
        "unexpected projection, trainer or catalogue policy",
    )
    return dict(
        old,
        fit=fit,
        challenge_fit=CHALLENGE_FIT,
        challenge_issue=CHALLENGE_ISSUE,
        challenge_contract=old["contract"],
        arms=list(names),
        shape=[len(names), old["shape"][1]],
        model=cfg["trainer"],
        issuer=data.digest(__file__),
        contract=isomer_fit.contract_digest(cfg),
        observations=inputs,
        projections=PROJECTIONS,
        latent=LATENT,
    )


def validate_models(models):
    require(tuple(models) == NAMES, "different model order")
    for name, model in models.items():
        width = recurrence_spectra.WIDTH if PROJECTIONS[name] == "recurrence" else refit_spectra.WIDTH
        require(
            model.mass.shape[0] == width
            and model.log_odds.out_features == refit.BITS
            and model.query.out_features == LATENT[name]
            and kernel.can_share(model),
            f"incompatible model projection for {name}",
        )


def load(plan, pin):
    from scripts.discovery import adaptive_fit as trainer

    root = trainer.ROOT / "fit"
    decl = trainer.declaration(root)
    doc = read_receipt(root / "fit.json", pin)
    names = arms()
    kernel.check_recipe(doc, fit_projection._binding(), names)
    parent = panel_ancestry.Parent(**doc["parent"])
    path = Path(parent.artifact)
    require(
        doc["contract"] == trainer.contract()
        and doc["trainer"] == data.digest(trainer.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["binding"]["n"] == 70902
        and doc["binding"]["scans"] == 424020
        and doc["allow_promotion"] is False
        and path == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and not decl["parents"]
        and decl["schedule"] == ("fit",),
        "incorrect inverse ancestry or fit population",
    )
    identity = panel_ancestry._identity(path)
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == identity[2], "unverified checkpoint")
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    models = kernel.restore(states, names, trainer.make, "cuda")
    require(panel_ancestry._identity(path) == identity, "checkpoint changed during load")
    validate_models(models)
    return models


def tape(pin, fit):
    proof = binding(fit, *open_bank())
    return kernel.open_prices(ISSUE, pin, proof), proof


def receiver(plain):
    """Require the widened input to extend the original measurement without dropping an ion."""
    extended = recurrence_spectra.load_receiver()
    require(
        extended.sha256 == recurrence_spectra.RECEIVER
        and extended.width == recurrence_spectra.WIDTH
        and plain.width == refit_spectra.WIDTH,
        "wrong recurrence representation",
    )
    result = kernel._observations(plain, extended)
    old, new = plain.indptr, extended.indptr
    require((np.diff(old) <= np.diff(new)).all(), "lost physical observation")
    src, val = plain.indices, plain.values
    dst, widened = extended.indices, extended.values
    for i in range(len(old) - 1):
        a, b = old[i : i + 2]
        c, d = new[i : i + 2]
        selected = c + np.searchsorted(dst[c:d], src[a:b])
        require(
            selected[-1] < d
            and np.array_equal(dst[selected], src[a:b])
            and np.array_equal(widened[selected], val[a:b]),
            "changed original observation",
        )
    return result


def encode(models, physical, order, *, device="cuda"):
    """Hold just one uploaded sparse table at a time and retain independent query widths."""
    require(
        order.shape == physical.owners.shape and np.array_equal(np.sort(order), np.arange(len(order))),
        "invalid physical query permutation",
    )
    rows = torch.as_tensor(order, device=device)
    queries = {}
    for mode in ("original", "recurrence"):
        inputs = kernel._observations(physical, physical) if mode == "original" else receiver(physical)
        table = data.Device(inputs, device=device)
        subset = [k for k in models if PROJECTIONS[k] == mode]
        for k in subset:
            queries[k] = torch.empty((len(rows), models[k].log_odds.out_features + LATENT[k]), device=device)
        for lo in range(0, len(rows), data.BATCH):
            sl = slice(lo, lo + data.BATCH)
            index, weight = table.observations(rows[sl])
            weight = weight.float()
            for k in subset:
                q, _ = models[k].spectrum(index, weight, kernel=kernel.base.KERNEL)
                require(q.dtype == torch.float32 and q.shape == queries[k][sl].shape, "wrong query width")
                queries[k][sl] = q
        del table, inputs
    require(torch.stack([q.isfinite().all() for q in queries.values()]).all().item(), "nonfinite query")
    return tuple(queries[k] for k in models)


def compare(queries, models, packed, shifts, *, verify=False):
    """Share only normalized fixed bits. Distinct widths get contiguous GEMM inputs."""
    bits = refit.unpack(packed, shifts).float()
    prefix = None
    codes = {}
    scores = []
    for q, model in zip(queries, models, strict=True):
        width = q.shape[1]
        if width not in codes:
            codes[width] = bits.new_empty((len(bits), width))
            fixed = codes[width][:, : bits.shape[1]]
            if prefix is None:
                prefix = F.normalize(bits, dim=1, out=fixed)
            else:
                fixed.copy_(prefix)
        code = codes[width]
        F.normalize(model.structure(bits).float(), dim=1, out=code[:, bits.shape[1] :])
        price = q @ code.T
        if verify:
            require(torch.equal(price, q @ model.candidate(bits).T), "shared score differs from native")
        scores.append(price)
    return torch.stack(scores, dim=1)


def sweep(queries, models, reader, layout, windows):
    active = tuple(models.values())
    device = queries[0].device
    shifts = torch.arange(7, -1, -1, device=device).byte()
    prices = torch.full((len(active), int(layout.scores[-1])), torch.nan, device=device)
    timings = []
    expected = 0
    for start, stop in windows:
        if device.type == "cuda":
            torch.cuda.synchronize()
        begin = perf_counter()
        reads = reader.read_seconds
        tiles = rectangles = 0
        for a, b, span, packed in reader.read(start, stop):
            block = compare((q[span] for q in queries), active, packed, shifts, verify=tiles == 0)
            layout.store(prices, block, a, b, span)
            rectangles += block.numel() // len(active)
            tiles += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append(
            dict(
                rows=stop - start,
                seconds=perf_counter() - begin,
                reads=reader.read_seconds - reads,
                tiles=tiles,
                rectangle=rectangles,
            )
        )
        expected += np.maximum(0, np.minimum(layout.ends, stop) - np.maximum(layout.starts, start)).sum()
    valid = torch.stack([row.isfinite().sum(dtype=torch.int32) for row in prices])
    require((valid == int(expected)).all().item(), "incomplete score coverage")
    return prices, timings


@torch.inference_mode()
def score(models, pairs, bank, layout, *, profile):
    physical = refit_spectra.load().for_fit(pairs)
    require(
        np.array_equal(physical.owners, bank.owners)
        and len(physical.scan) == 106004
        and layout.scores[-1] == kernel.stream.COMPARISONS,
        "changed measurement or candidate population",
    )
    queries = encode(models, physical, layout.order)
    del physical
    end = len(bank.bits)
    stream = kernel.stream
    windows = (
        [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)] if profile else [(0, end)]
    )
    prices, timings = sweep(queries, models, stream.Stream(bank, layout), layout, windows)
    return None if profile else prices, timings


def write(scores, report, scope):
    proof = report["binding"]
    require(
        tuple(proof["arms"]) == NAMES
        and tuple(scores.shape) == tuple(proof["shape"])
        and len(scores) == len(NAMES)
        and scores.dtype == torch.float32
        and scores.is_contiguous(),
        "wrong score layout",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with TemporaryDirectory(dir=ROOT, prefix=".issue-") as tmp:
        stage = Path(tmp)
        with (stage / "scores.f32").open("xb") as f:
            buf = torch.empty(min(2**24, scores.numel()), dtype=scores.dtype, pin_memory=scores.is_cuda)
            for piece in scores.view(-1).split(len(buf)):
                host = buf[: len(piece)].copy_(piece).numpy()
                require(f.write(host) == host.nbytes, "short score write")
                h.update(host)
        report.update(sha256=h.hexdigest(), usage=usage.process(), scope=scope.report())
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ISSUE)
    return data.digest(ISSUE / "scores.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "already issued")
    kernel.base.configure()
    with usage.Scope() as scope:
        bank, layout = open_bank()
        proof = binding(opts.fit, bank, layout)
        plan = panel_nested.Plan()
        models = load(plan, opts.fit)
        prices, timings = score(models, plan.rows(0), bank, layout, profile=opts.command == "profile")
        require(proof == binding(opts.fit, *open_bank()), "changed scoring inputs")
        report = dict(
            binding=proof,
            timings=timings,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        if prices is not None:
            print("Frozen", write(prices, report, scope), flush=True)
    report.update(usage=usage.process(), scope=scope.report())
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
