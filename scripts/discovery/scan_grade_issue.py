"""Issue scan-covariance and diagonal-control scores before reading any answers."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from casmi.inverse import isomer
from scripts.discovery import energy_grade_issue as stream_pair
from scripts.discovery import isomer_grade_issue as original
from scripts.discovery import isomer_support, panel_ancestry, panel_nested, panel_spectra, refit_spectra
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_scan_grade_20261211")
ISSUE = ROOT / "issue"
ARMS = ("paired", "diagonal")
WIDTH = 2048
PAIR_KERNEL = "2c4ed0042929a91a8d6b5385faef300eb044fe0dc06ae0383720cd3b1788e415"
FIT = "21e57120f2f7f62168377e6868dde86ccb18b5d7c4ae55700fc6c074e8bf423e"
RECEIVER = "4a049a3116da025c279a278ad14e18997f9010db784140baebe2701b4e327021"
READER = "8afb7d1cb7077648508cc9e7786aa1153469b91637ecb5eda0439f7556979ca7"


def load_models(payload, pin, device, *, factory):
    require(hashlib.sha256(payload).hexdigest() == pin, "changed scan checkpoint")
    states = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    require(type(states) is dict and tuple(states) == ARMS, "wrong model registry")
    models = {}
    for arm, state in states.items():
        with torch.device("meta"):
            model = factory(arm)
        spec = model.state_dict()
        require(
            model.policy == "catalogue"
            and model.scan_arm == arm
            and isinstance(state, dict)
            and state.keys() == spec.keys()
            and all(
                type(v) is torch.Tensor
                and v.shape == spec[k].shape
                and v.dtype == spec[k].dtype
                and torch.isfinite(v).all()
                for k, v in state.items()
            ),
            "unexpected scan encoder",
        )
        model.load_state_dict(state, strict=True, assign=True)
        models[arm] = model.eval().requires_grad_(False).to(device)
    return models


def check_recipe(doc, input_binding, fit_release):
    cfg = doc["contract"]
    require(
        cfg["base"]["support"] == stream_pair.SUPPORT
        and cfg["base"]["model"] == stream_pair.ENCODER
        and cfg["width"] == WIDTH
        and cfg["arms"] == list(ARMS)
        and cfg["scans"] == fit_release == FIT
        and doc["binding"] == input_binding
        and all(doc[arm]["steps"] == 1680 for arm in ARMS),
        "wrong sampling, projection or training steps",
    )


def load(plan, fit):
    from casmi.inverse import scan_pair
    from scripts.discovery import scan_fit as trainer
    from scripts.discovery import scan_rows

    root = trainer.ROOT / "fit"
    raw = (root / "fit.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == fit, "changed scan fit")
    doc = json.loads(raw)
    decl = trainer.declaration(root)
    parent = panel_ancestry.Parent(**doc["parent"])
    check_recipe(doc, trainer.fit_projection._binding(), scan_rows.FIT)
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
        "wrong roles, code, schedule or ancestors",
    )
    sha = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(
        doc["weights"] == sha and doc["weight_bytes"] == Path(parent.artifact).stat().st_size,
        "unverified scan weights",
    )
    return load_models(Path(parent.artifact).read_bytes(), sha, "cuda", factory=scan_pair.ScanPair)


def receiver(x, owners, n):
    """Use only signed physical multiplicity. scan_rows verifies each token and acquisition."""
    require(
        np.array_equal(x.owners, owners)
        and x.width == WIDTH
        and x.owner_offsets.shape == (len(owners) + 1,)
        and x.owner_offsets[0] == 0
        and x.owner_offsets[-1] == n == len(x.indptr) - 1
        and (np.diff(x.owner_offsets) > 0).all()
        and x.indptr[0] == 0
        and (np.diff(x.indptr) > 0).all()
        and x.indptr[-1] == len(x.indices) == len(x.values),
        "changed scan or owner axis",
    )
    return np.diff(x.owner_offsets) >= 2


def binding(fit, bank, layout, x):
    from casmi.inverse import scan_pair
    from scripts.discovery import scan_inputs, scan_rows

    active = receiver(x, bank.owners, 106004)
    require(
        data.digest(stream_pair.__file__) == PAIR_KERNEL
        and data.digest(original.__file__) == stream_pair.KERNEL
        and data.digest(isomer.__file__) == stream_pair.ENCODER
        and isomer_support.RECEIPT_SHA == stream_pair.SUPPORT
        and data.digest(scan_rows.__file__) == READER
        and x.sha256 == scan_rows.RECEIVER == RECEIVER
        and scan_rows.FIT == FIT
        and active.sum() == 17532
        and len(x.values) == 14486508
        and base.KERNEL == "dense",
        "wrong kernel, sampled support or projection",
    )
    result = original.binding(fit, bank, layout)
    result.update(
        arms=list(ARMS),
        issuer=data.digest(__file__),
        architecture="catalogue",
        support=stream_pair.SUPPORT,
        kernel=stream_pair.KERNEL,
        stream_pair=PAIR_KERNEL,
        scans=dict(
            model=data.digest(scan_pair.__file__),
            adapter=data.digest(scan_inputs.__file__),
            reader=data.digest(scan_rows.__file__),
            projection=base.KERNEL,
            width=WIDTH,
            fit=scan_rows.FIT,
            receiver=x.sha256,
            owners=data.sha(x.owners),
            offsets=data.sha(x.owner_offsets),
            indptr=data.sha(x.indptr),
            indices=data.sha(x.indices),
            values=data.sha(x.values),
            eligible=data.sha(active),
            n=int(active.sum()),
            rows=len(x.indptr) - 1,
            nnz=len(x.values),
        ),
    )
    return result


def queries(models, table, rows, order, counts):
    """Feed the arm-specific scan projection under the same owner permutation as the base."""
    require(
        tuple(models) == ARMS
        and all(m.policy == "catalogue" and m.scan_arm == a for a, m in models.items())
        and counts.shape == order.shape
        and (counts > 0).all()
        and len(order) == len(table.indices)
        and np.array_equal(np.sort(order), np.arange(len(order))),
        "changed projection order or model registry",
    )
    device = table.indices.device
    ids = torch.as_tensor(order, device=device)
    first = models[ARMS[0]]
    width = first.log_odds.out_features + first.query.out_features
    out = torch.empty((len(ARMS), len(ids), width), dtype=torch.float32, device=device)
    ordered = counts[order]
    for lo in range(0, len(ids), data.BATCH):
        block = slice(lo, lo + data.BATCH)
        batch = ids[block]
        index, value = table.observations(batch)
        # Exact per-block sizes avoid an accelerator synchronization for every transfer.
        capacity = int(ordered[block].sum())
        for j, name in enumerate(ARMS):
            aux = rows.batch(batch, capacity, arm=name)
            encoded, _ = models[name].spectrum(index, value.float(), *aux, kernel=base.KERNEL)
            require(
                encoded.shape == out[j, block].shape and encoded.dtype == out.dtype, "wrong scan features"
            )
            out[j, block] = encoded
    require(torch.isfinite(out).all().item(), "nonfinite scan query")
    return out


def project(models, pairs, bank, x, order):
    from scripts.discovery import scan_inputs

    spectra = refit_spectra.load().for_fit(pairs)
    require(np.array_equal(spectra.owners, bank.owners), "changed receiver base order")
    n = len(bank.owners)
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {}))
    rows = scan_inputs.Rows(x, spectra.owners, table.indices.device)
    return queries(models, table, rows, order, np.diff(x.owner_offsets))


@torch.inference_mode()
def score(models, pairs, bank, x, layout, *, profile):
    q = project(models, pairs, bank, x, layout.order)
    end = len(bank.bits)
    windows = (
        [(0, end)]
        if not profile
        else [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
    )
    prices, timings = stream_pair.compare(
        q, models, stream.Stream(bank, layout), layout, windows, stream.COMPARISONS
    )
    if profile:
        volume = sum(
            np.maximum(0, np.minimum(layout.ends, b) - np.maximum(layout.starts, a)).sum() for a, b in windows
        )
        require(torch.isfinite(prices).sum(dtype=torch.int32).item() == 2 * volume, "profile coverage")
        return None, timings
    scores = prices.cpu().numpy()
    require(all(np.isfinite(s).all() for s in scores), "partial issue")
    return scores, timings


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


def tape(pin, fit):
    from scripts.discovery import scan_rows

    plan = panel_nested.Plan()
    require(plan.sha256 == data.PLAN, "wrong fold plan")
    x = scan_rows.load().for_fit(plan.rows(0))
    bank, layout = stream.open_bank(original.BANK)
    proof = binding(fit, bank, layout, x)
    return stream_pair.open_prices(ISSUE, pin, proof), receiver(x, bank.owners, 106004), proof


def main():
    from scripts.discovery import scan_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "already issued")
    base.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = load(plan, opts.fit)
        bank, layout = stream.open_bank(original.BANK)
        pairs = plan.rows(0)
        x = scan_rows.load().for_fit(pairs)
        proof = binding(opts.fit, bank, layout, x)
        scores, timings = score(models, pairs, bank, x, layout, profile=opts.command == "profile")
        require(proof == binding(opts.fit, *stream.open_bank(original.BANK), x), "changed score inputs")
    report = dict(
        binding=proof,
        timings=timings,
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
