"""One TRAIN catalogue sweep for multiple independent spectrum-to-structure fits.

The issuer takes only physical observations, the supplied-formula catalogue and
authenticated fits. There is no target or answer lookup. All scores survive to
the independent judge, including every tie, query with a miss and last tile.
"""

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
from casmi.inverse import isomer, refit
from scripts.discovery import (
    catalogue_replay,
    continuous_spectra,
    fit_projection,
    isomer_fit,
    isomer_support,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    refit_catalogue,
    refit_spectra,
)
from scripts.discovery import isomer_grade_issue as historical
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_round_grade_20261211")
ISSUE = ROOT / "issue"
CONTROL = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
SUPPORT = "051f5810cd5e4b4c9ac1ff97534977357de1b8cbe3e67307376103fc319a1fb1"
ENCODER = "2c36e167b937a74d721c5c0d66b2a3532c7775970b9af851a599dc79868a98b6"
KERNEL = "a14c66f0a74094f2eb0f5108f9411559472a984b286a53cd7062b16b5c967c3e"


REPLAY = "33268276a66df33b98e283f19b29999506d3af3554f9ca21d461ed12c0fdf1b4"
LOADER = "3df68dc8db9c8bdfec195a75c2cbc1c72cacf030a86bb32c0f25735fef8f0e55"


def arms():
    from scripts.discovery import round_fit

    names = ("catalogue", *round_fit.ARMS)
    require(
        len(names) > 1 and len(set(names)) == len(names) and all(type(k) is str and k for k in names),
        "invalid or colliding arm names",
    )
    return names


def open_bank():
    require(
        data.digest(catalogue_replay.__file__) == LOADER
        and data.digest(stream.__file__) == historical.READER
        and data.digest(refit_catalogue.__file__) == stream.CONSUMER
        and data.digest(historical.__file__) == KERNEL
        and refit_catalogue.RECEIPT_SHA == historical.BANK,
        "changed catalogue lineage",
    )
    return catalogue_replay.open_bank(REPLAY)


def binding(fit, bank, layout):
    from scripts.discovery import round_fit, round_models

    names = arms()
    require(
        data.digest(isomer.__file__) == ENCODER
        and isomer_support.RECEIPT_SHA == SUPPORT
        and base.KERNEL == "dense"
        and data.BATCH == 1024,
        "changed support, projection or encoder",
    )
    return dict(
        fit=fit,
        control=CONTROL,
        catalogue=bank.sha256,
        original=historical.BANK,
        reader=data.digest(catalogue_replay.__file__),
        previous_reader=historical.READER,
        issuer=data.digest(__file__),
        model=data.digest(round_models.__file__),
        continuous=dict(
            fit=continuous_spectra.FIT,
            receiver=continuous_spectra.RECEIVER,
            reader=data.digest(continuous_spectra.__file__),
        ),
        contract=isomer_fit.contract_digest(round_fit.contract()),
        encoder=ENCODER,
        support=SUPPORT,
        sources=data.contract(),
        arms=list(names),
        owners=data.sha(bank.owners),
        groups=data.sha(bank.group),
        representatives=data.sha(bank.rep_start),
        formula=data.sha(bank.formula),
        candidates=data.sha(bank.off),
        offsets=data.sha(layout.scores),
        n_candidates=int(bank.off[-1]),
        shape=[len(names), int(layout.scores[-1])],
        allow_promotion=False,
    )


def check_recipe(doc, expected, names):
    cfg = doc["contract"]
    require(
        cfg["base"] == isomer_fit.contract()
        and cfg["arms"] == list(names)
        and doc["binding"] == expected
        and all(doc[k]["steps"] == 1680 for k in names),
        "changed fitting role, support, arm registry or step count",
    )


def restore(states, names, factory, device):
    require(type(states) is dict and tuple(states) == tuple(names), "wrong checkpoint registry")
    models = {}
    for name, state in states.items():
        with torch.device("meta"):
            model = factory(name)
        expected = model.state_dict()
        require(
            isinstance(state, dict)
            and state.keys() == expected.keys()
            and all(
                type(v) is torch.Tensor
                and v.shape == expected[k].shape
                and v.dtype == expected[k].dtype
                and v.layout == torch.strided
                for k, v in state.items()
            ),
            "invalid checkpoint tensors",
        )
        model.load_state_dict(state, strict=True, assign=True)
        models[name] = model.eval().requires_grad_(False).to(device)
    # One synchronization covers all parameters. Check after upload so CPU
    # validation never creates a second dense parameter working set.
    ok = [torch.isfinite(v).all() for m in models.values() for v in m.state_dict().values()]
    require(ok and torch.stack(ok).all().item(), "nonfinite weights")
    return models


def load(plan, fit):
    from scripts.discovery import round_fit, round_models

    root = round_fit.ROOT / "fit"
    decl = round_fit.declaration(root)
    raw = (root / "fit.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == fit, "untrusted fit receipt")
    doc = json.loads(raw)
    names = arms()[1:]
    check_recipe(doc, fit_projection._binding(), names)
    parent = panel_ancestry.Parent(**doc["parent"])
    artifact = Path(parent.artifact)
    require(
        doc["contract"] == round_fit.contract()
        and doc["trainer"] == data.digest(round_fit.DRIVER)
        and tuple(doc["teacher"]) == data.TEACHER
        and plan.sha256 == data.PLAN
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["binding"]["n"] == 70902
        and doc["binding"]["scans"] == 424020
        and doc["allow_promotion"] is False
        and artifact == decl["output"] == root / "weights.pt"
        and Path(parent.receipt) == decl["receipt"]
        and not decl["parents"]
        and decl["schedule"] == ("fit",),
        "wrong model recipe, ancestry or physical population",
    )
    identity = panel_ancestry._identity(artifact)
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(doc["weights"] == digest and doc["weight_bytes"] == identity[2], "unverified checkpoint")
    baseline = historical.load(plan, CONTROL)["catalogue"]
    states = torch.load(artifact, weights_only=True, mmap=True, map_location="cpu")
    models = restore(states, names, round_models.make, "cuda")
    require(panel_ancestry._identity(artifact) == identity, "checkpoint changed while loading")
    return {"catalogue": baseline, **models}


def _observations(axis, x):
    # Distinct feature representations may change CSR tokens, never the
    # physical acquisition axis. Only .spectra crosses the scoring boundary.
    require(
        np.array_equal(axis.owners, x.owners)
        and np.array_equal(axis.owner_offsets, x.owner_offsets)
        and np.array_equal(axis.scan, x.scan),
        "changed owner, scan or offset",
    )
    n = len(axis.owners)
    return data.Inputs(x, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {})


def queries(models, physical, order, *, adapter, device="cuda", width=refit.BITS + refit.HIDDEN):
    require(
        order.shape == physical.owners.shape and np.array_equal(np.sort(order), np.arange(len(order))),
        "wrong query order",
    )
    ids = torch.as_tensor(order, device=device)
    out = torch.empty((len(models), len(ids), width), dtype=torch.float32, device=device)
    plain = _observations(physical, physical)
    tables = {id(physical): (physical, data.Device(plain, device=device))}
    for j, (name, model) in enumerate(models.items()):
        spectra = physical if name == "catalogue" else adapter(name, plain).spectra
        if id(spectra) not in tables:
            tables[id(spectra)] = (spectra, data.Device(_observations(physical, spectra), device=device))
        table = tables[id(spectra)][1]
        for lo in range(0, len(ids), data.BATCH):
            sl = slice(lo, lo + data.BATCH)
            index, w = table.observations(ids[sl])
            query, _ = model.spectrum(index, w.float(), kernel=base.KERNEL)
            require(
                query.shape == out[j, sl].shape and query.dtype == out.dtype,
                "unexpected query shape or dtype",
            )
            out[j, sl] = query
        del table, spectra
    require(torch.stack([torch.isfinite(q).all() for q in out]).all().item(), "incomplete queries")
    return out


def can_share(model):
    """The historical catalogue arm has an identical, frozen normalized prefix."""
    return (
        isinstance(model, isomer.Isomer)
        and model.policy == "catalogue"
        and getattr(model.candidate, "__func__", None) is isomer.Isomer.candidate
        and getattr(model._structure_parts, "__func__", None) is isomer.Isomer._structure_parts
    )


def compare(q, models, packed, shifts, share, *, verify=False):
    bits = refit.unpack(packed, shifts).float()
    code = None
    if any(share):
        code = bits.new_empty((len(bits), q.shape[2]))
        F.normalize(bits, dim=1, out=code[:, : bits.shape[1]])
    rows = []
    for query, model, shared in zip(q, models, share, strict=True):
        if shared:
            latent = model.structure(bits).float()
            F.normalize(latent, dim=1, out=code[:, bits.shape[1] :])
            price = query @ code.T
            if verify:
                reference = query @ model.candidate(bits).T
                require(torch.equal(price, reference), "non-identical historical FP32 scores")
        else:
            price = query @ model.candidate(bits).T
        rows.append(price)
    return torch.stack(rows, dim=1)


def sweep(q, models, reader, layout, windows, n, *, verify=False):
    """Single packed read for all arms. Keep the same row boundaries as 38066."""
    active = tuple(models.values())
    share = tuple(map(can_share, active))
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    prices = torch.full((len(active), n), torch.nan, device=q.device)
    stats = []
    for start, stop in windows:
        if q.is_cuda:
            torch.cuda.synchronize()
        begin = perf_counter()
        reads = reader.read_seconds
        tiles = rectangles = 0
        for a, b, span, packed in reader.read(start, stop):
            block = compare(q[:, span], active, packed, shifts, share, verify=verify and tiles == 0)
            layout.store(prices, block, a, b, span)
            rectangles += block.numel() // len(active)
            tiles += 1
        if q.is_cuda:
            torch.cuda.synchronize()
        stats.append(
            dict(
                rows=int(stop - start),
                seconds=perf_counter() - begin,
                reads=reader.read_seconds - reads,
                tiles=tiles,
                rectangle=rectangles,
                shared=sum(share),
            )
        )
    return prices, stats


@torch.inference_mode()
def score(models, pairs, bank, layout, *, profile):
    from scripts.discovery import round_models

    x = refit_spectra.load().for_fit(pairs)
    require(
        np.array_equal(x.owners, bank.owners) and len(x.scan) == 106004, "changed physical receiver order"
    )
    # Both smooth-input arms use this same authenticated column set. Cache
    # only for the current physical projection, never across separate sweeps.
    smooth = None

    def adapter(name, plain):
        nonlocal smooth
        if name in round_models.SMOOTH:
            if smooth is None:
                smooth = round_models.receiver(name, plain)
                require(smooth.spectra.sha256 == continuous_spectra.RECEIVER, "wrong continuous release")
            return smooth
        out = round_models.receiver(name, plain)
        require(out.spectra is plain.spectra, "unexpected change to base observations")
        return out

    q = queries(models, x, layout.order, adapter=adapter)
    del x, smooth
    end = len(bank.bits)
    windows = (
        [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)] if profile else [(0, end)]
    )
    z, times = sweep(q, models, stream.Stream(bank, layout), layout, windows, stream.COMPARISONS, verify=True)
    expected = sum(
        np.maximum(0, np.minimum(layout.ends, b) - np.maximum(layout.starts, a)).sum() for a, b in windows
    )
    require(
        all(torch.isfinite(row).sum(dtype=torch.int32).item() == expected for row in z),
        "incomplete or nonfinite scores",
    )
    return None if profile else z, times


def write(scores, report, *, scope=None):
    """Single dense row staged per arm. The rolling digest covers every byte in arm order."""
    shape = tuple(report["binding"]["shape"])
    require(
        tuple(scores.shape) == shape and scores.dtype == torch.float32 and scores.is_contiguous(),
        "wrong tape",
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with TemporaryDirectory(dir=ROOT, prefix=".issue-") as tmp:
        stage = Path(tmp)
        with (stage / "scores.f32").open("xb") as fp:
            buf = torch.empty(shape[1], dtype=torch.float32, pin_memory=scores.is_cuda)
            host = buf.numpy()
            for row in scores:
                buf.copy_(row)
                require(fp.write(host) == host.nbytes, "short score write")
                h.update(host)
        report["sha256"] = h.hexdigest()
        report.update(usage=usage.process())
        if scope is not None:
            report["scope"] = scope.report()
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ISSUE)
    return data.digest(ISSUE / "scores.json")


def open_prices(root, pin, expected):
    raw = (root / "scores.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "untrusted issue receipt")
    doc = json.loads(raw)
    shape = tuple(expected["shape"])
    path = root / "scores.f32"
    require(
        doc["binding"] == expected
        and path.is_file()
        and not path.is_symlink()
        and path.stat().st_nlink == 1
        and path.stat().st_size == 4 * np.prod(shape),
        "wrong receipt or tape layout",
    )
    z = np.memmap(path, mode="r", dtype="<f4", shape=shape)
    h = hashlib.sha256()
    for row in z:
        h.update(row)
        stream.release_pages(z)
    require(h.hexdigest() == doc["sha256"], "issued score mismatch")
    return z


def tape(pin, fit):
    proof = binding(fit, *open_bank())
    return open_prices(ISSUE, pin, proof), proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    require(not ISSUE.exists() and not ISSUE.is_symlink(), "already issued")
    base.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        bank, layout = open_bank()
        proof = binding(args.fit, bank, layout)
        models = load(plan, args.fit)
        require(tuple(models) == arms(), "changed arm order")
        z, times = score(models, plan.rows(0), bank, layout, profile=args.command == "profile")
        require(proof == binding(args.fit, *open_bank()), "changed issue inputs")
        report = dict(
            binding=proof,
            timings=times,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        if z is not None:
            print("Frozen", write(z, report, scope=scope), flush=True)
    report.update(usage=usage.process(), scope=scope.report())
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
