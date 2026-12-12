"""One signed chemical-affinity reader with full raw acquisition and exact native geometry."""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi.compile_cache import grant
from casmi.inverse import cooperative_cleavage, selection_production
from scripts.discovery import observed_geometry as geometry
from scripts.discovery import observed_geometry_novel as physical
from scripts.discovery import observed_physical_runtime as catalog
from scripts.discovery import observed_upgrade_reader as prior
from scripts.discovery.observed_bundle import Certificates, read_smiles, require, verified


def contract(pins, policy, arm, mode):
    c = pins["contract"]
    require(
        c
        == dict(
            arm=arm,
            mode=mode,
            inverse="balanced",
            density="fixed" if "density" in pins else "none",
            compact="compact" in pins,
        )
        and policy == "products"
        and mode == "absolute"
        and arm in cooperative_cleavage.ARMS
        and "inverse" in pins
        and "structure" not in pins,
        "ambiguous physical release",
    )
    return c


def network(state, arm):
    model = cooperative_cleavage.Reader(arm)
    model.load_state_dict(state, strict=True)
    return model.eval()


def fixed(root, pins, grid, bank, chosen):
    """Leave membership and order unchanged. Each correction enters once in FP64."""
    raw = bank.search
    density = None
    if "density" in pins:
        require(pins["density"] == selection_production.RECEIPT, "wrong inventory policy")
        density = selection_production.read(root / "density", grid, raw.banned).dense()
    base = prior.shift(chosen.scores, chosen.groups, density)
    coefficients = None
    if "compact" in pins:
        payload = verified(root / "compact.npy", pins["compact"])
        coefficients = np.load(io.BytesIO(payload), allow_pickle=False)
        require(
            coefficients.shape == (22,)
            and coefficients.dtype == np.float64
            and np.isfinite(coefficients).all(),
            "wrong signed acquisition head",
        )
    return geometry.precursor(base, chosen.groups, raw.batch, raw.observed, grid, coefficients)


def energies(base, absolute):
    require(
        base.shape == absolute.shape
        and base.dtype == np.float64
        and absolute.dtype == np.float32
        and np.isfinite(base).all()
        and np.isfinite(absolute).all(),
        "invalid physical likelihood",
    )
    return base + absolute


def exposure(root, pins, sid, values, stats):
    # The sealed deployment module fuses topology with the ordered K1/K2 scan.
    from scripts.discovery import observed_geometry_paths

    return observed_geometry_paths.build(root / "graph", sid, pins["graph"], values, stats=stats)


def run(root, pins, test, output, policy, arm, transport, sample=None):
    declared = contract(pins, policy, arm, transport)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    grid, bank = catalog.measurements(root, pins, test)
    raw = bank.search
    cert = Certificates(root / "identity", pins["identity"])
    prepared = perf_counter()
    with torch.inference_mode():
        chosen, audit = catalog.search(root, pins, grid, bank, cert, policy)
    ranked = perf_counter()
    torch.use_deterministic_algorithms(True)
    model = network(catalog.weight(root, pins, "reader"), arm).cuda()
    base = fixed(root, pins, grid, bank, chosen)
    stats = {}
    chemistry = exposure(root, pins, chosen.sid, raw.ions.values, stats)
    projected = perf_counter()
    with ThreadPoolExecutor(min(grant(), 4)) as pool:
        scan = geometry.scans(raw.batch, raw.observed, raw.ions.values, pool=pool)
        absolute = physical.infer(chemistry, model, "combined", scan, pool=pool)
    price = energies(base, absolute)
    selected = catalog.submission.select(chosen, price)
    emitted = perf_counter()
    fallback = catalog.submission.fill_short(root, test, bank, cert, selected)
    strings = read_smiles(root / "identity", selected, pins["identity"])
    catalog.submission.submit(output, bank.ids, strings, sample)
    summary = dict(
        policy=policy,
        contract=declared,
        owners=len(bank.ids),
        physical=len(bank.sid),
        profiles=len(chemistry[0].owner),
        graph=stats,
        fallback=fallback,
        resolved=cert.resolved,
        audit=audit,
        seconds=dict(
            measure=prepared - start,
            search=ranked - prepared,
            exposure=projected - ranked,
            physical=emitted - projected,
            emit=perf_counter() - emitted,
        ),
    )
    print(json.dumps(summary, allow_nan=False), flush=True)
    return summary
