"""Run catalogue, completion and public-parent reconstruction on the same measured inputs."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from casmi.compile_cache import grant
from scripts.discovery import observed_product_runtime as scalar
from scripts.discovery import observed_writer_c as completion
from scripts.discovery import observed_writer_inventory as inventory
from scripts.discovery import observed_writer_joint as joint
from scripts.discovery import observed_writer_w as parent
from scripts.discovery.observed_bundle import Certificates, read_smiles, require


def physical(drawn, values, model, scan, pool, *, native_bf16=None):
    out = []
    for sl in (slice(0, 128), slice(128, 256)):
        block = joint.drawings.subset(drawn, sl)
        pack = scalar.physical.prepare(block.columns, block.index, values)
        out.append(scalar.physical.infer(pack, model, "combined", scan, pool=pool, native_bf16=native_bf16))
        del block, pack
    return np.column_stack(out)


def assemble(root, pins, test, bank, cert, menu, price, names):
    def fill(extra, rows):
        # Keep complete rows out of the helper's fallback measurement set.
        extra[~np.isin(np.arange(len(extra)), rows)] = 0
        scalar.catalog.submission.fill_short(root, test, bank, cert, extra)

    def read(ids):
        return read_smiles(root / "identity", ids, pins["identity"])

    return joint.select(price, menu, names, fill, read)


def run(root, pins, test, output, policy, arm, transport, sample=None):
    start = perf_counter()
    declared = scalar.contract(pins, policy, arm, transport)
    require(pins["writer"] == "external", "unknown generation policy")
    torch.set_float32_matmul_precision("highest")
    workers = min(grant(), 4)
    grid, bank = scalar.catalog.measurements(root, pins, test)
    raw = bank.search
    cert = Certificates(root / "identity", pins["identity"])
    prepared = perf_counter()
    with torch.inference_mode():
        menu, audit, sweep, scorer = scalar.catalog.search(root, pins, grid, bank, cert, policy)
    ranked = perf_counter()
    table = inventory.Table.read(
        root / "drawn", pins["drawn"], grid, raw.banned, root / "graph", pins["graph"]
    )
    c = completion.propose(root, pins, grid, sweep, scorer, table, workers)
    del sweep
    completed = perf_counter()
    w = parent.propose(root, pins, grid, raw, scorer, table, workers)
    del scorer, table
    proposed = perf_counter()
    drawn = joint.drawings.render(*joint.merge(c, w), workers=workers)
    spelled = perf_counter()
    torch.use_deterministic_algorithms(True)
    model = scalar.network(scalar.catalog.weight(root, pins, "reader"), arm).cuda()
    base = scalar.fixed(root, pins, grid, bank, menu)
    stats = {}
    chemistry = scalar.exposure(root, pins, menu.sid, raw.ions.values, stats)
    db_skeleton = stats.pop("skeleton")
    profiles = len(chemistry[0].owner)
    with ThreadPoolExecutor(workers) as pool:
        scan = scalar.geometry.scans(raw.batch, raw.observed, raw.ions.values, pool=pool)
        absolute = scalar.physical.infer(chemistry, model, "combined", scan, pool=pool)
        del chemistry
        measured = perf_counter()
        effects = physical(drawn, raw.ions.values, model, scan, pool)
    projected = perf_counter()
    alias, report = joint.aliases(menu.sid, db_skeleton, drawn, cert.resolve, workers)
    posterior = joint.posterior(
        grid, menu, base, absolute, c, w, drawn, alias, effects, declared["decision"]["settings"]
    )
    price = posterior.price(pins["writer"])
    text, order, fallback = assemble(root, pins, test, bank, cert, menu, price, drawn.names)
    scalar.catalog.submission.submit(output, bank.ids, text, sample)
    result = dict(
        owners=len(bank.ids),
        contract=declared,
        writer=pins["writer"],
        profiles=profiles,
        catalogue=audit,
        graph=stats,
        aliases=report,
        fallback=fallback,
        offers=np.isfinite(price).reshape(len(price), 3, 128).sum((0, 2)).tolist(),
        firsts=np.bincount(order[:, 0] // 128, minlength=3).tolist(),
        selected=np.bincount(order.ravel() // 128, minlength=3).tolist(),
        seconds=dict(
            measure=prepared - start,
            search=ranked - prepared,
            completion=completed - ranked,
            parent=proposed - completed,
            spell=spelled - proposed,
            catalogue=measured - spelled,
            physical=projected - measured,
            emit=perf_counter() - projected,
        ),
    )
    print(json.dumps(result, allow_nan=False), flush=True)
    return result
