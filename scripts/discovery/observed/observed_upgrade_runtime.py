"""Run one pinned products search and one physical likelihood, directly from measured scans."""

from __future__ import annotations

import json
from time import perf_counter

import torch

from casmi.inverse import selection_production
from scripts.discovery import observed_path_runtime as paths
from scripts.discovery import observed_physical_runtime as catalog
from scripts.discovery import observed_upgrade_reader as reader
from scripts.discovery.observed_bundle import Certificates, read_smiles, require


def density(root, pins, grid, bank, placement):
    if placement == "none":
        require("density" not in pins, "unused composition table")
        return None
    require(pins["density"] == selection_production.RECEIPT, "wrong composition policy")
    return selection_production.read(root / "density", grid, bank.search.banned).dense()


def posterior(root, pins, chosen, exposure, contract, dense):
    network = reader.network(catalog.weight(root, pins, "reader"), contract.arm).cuda()
    absolute = reader.read(exposure, network)
    base = reader.shift(chosen.scores, chosen.groups, dense if contract.density == "fixed" else None)
    return reader.prices(chosen.groups, base, absolute, contract.mode)


def run(root, pins, test, output, policy, arm, transport, sample=None):
    contract = reader.Contract(**pins["contract"])
    require(
        policy == "products" and arm == contract.arm and transport == contract.mode,
        "command does not match the pinned decision rule",
    )
    torch.set_float32_matmul_precision("highest")
    begin = perf_counter()
    grid, bank = catalog.measurements(root, pins, test)
    cert = Certificates(root / "identity", pins["identity"])
    dense = density(root, pins, grid, bank, contract.density)
    prepared = perf_counter()
    with torch.inference_mode():
        chosen, audit = catalog.search(
            root, pins, grid, bank, cert, policy, density=dense if contract.density == "early" else None
        )
    ranked = perf_counter()
    torch.use_deterministic_algorithms(True)
    exposure = paths.physical(root, pins, chosen.sid, bank.search.ions.values)
    projected = perf_counter()
    score = posterior(root, pins, chosen, exposure, contract, dense)
    selected = catalog.submission.select(chosen, score)
    readout = perf_counter()
    fallback = catalog.submission.fill_short(root, test, bank, cert, selected)
    text = read_smiles(root / "identity", selected, pins["identity"])
    catalog.submission.submit(output, bank.ids, text, sample)
    summary = dict(
        policy=policy,
        contract=pins["contract"],
        owners=len(bank.ids),
        physical=len(bank.sid),
        events=len(exposure[0].hits),
        secondary=len(exposure[1].hits),
        fallback=fallback,
        resolved=cert.resolved,
        audit=audit,
        seconds=dict(
            measure=prepared - begin,
            search=ranked - prepared,
            exposure=projected - ranked,
            physical=readout - projected,
            emit=perf_counter() - readout,
        ),
    )
    print(json.dumps(summary, allow_nan=False), flush=True)
    return summary
