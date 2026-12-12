"""Read deployment-packed generated structures on the frozen 40469 scalar network."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_geometry_device as device
from scripts.discovery import observed_scalar_reference as reader
from scripts.discovery import path_scan_table as scans
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha


def prepare(role, key, doc):
    t = perf_counter()
    root = io.ROOT / role
    v, pair, transitions, graph = inputs.unpack(root, key, doc["tiles"][key])
    if not len(v.hits):
        v = replace(v, hits=np.empty((1, 8), np.uint8)[:0])
    return v, pair, transitions, graph, perf_counter() - t


def run(pins):
    start = perf_counter()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "wrong CUDA workspace")
    reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    docs = {role: inputs.read(role, "geometry", pin) for role, pin in pins.items()}
    require(all(d["physical"] == digest(inputs.novel.__file__) for d in docs.values()), "changed acquisition")
    tiles = iter((role, key) for role in io.ROLES for key in inputs.STAGES)
    reports, effects = {}, {}
    with ThreadPoolExecutor(max_workers=1) as pool:

        def future():
            task = next(tiles, None)
            return None if not task else pool.submit(prepare, *task, docs[task[0]])

        pending = future()
        net, settings = reader.state()
        net.cuda()
        require(net.calibration() == settings, "changed scalar calibration")
        ready = perf_counter()
        for role in io.ROLES:
            record, fields = scans.columns(role)
            scan = fields["features"].read()[0]
            db, params = inputs.catalogue(role)
            require(sha(db.owners) == record["roster"] and settings == params, "different owner or settings")
            for key in inputs.STAGES:
                t = perf_counter()
                v, pair, marks, graph, elapsed = pending.result()
                wait = perf_counter() - t
                pending = future()
                require(np.array_equal(v.source.values, db.values), "wrong ion table")
                label = role + "_" + key
                made = perf_counter()
                packed = device.Pack(v, pair, scan, marks, graph)
                staged = perf_counter()
                effects[label] = packed.read(net, "combined", native_bf16=True)
                reports[label] = dict(
                    load=elapsed,
                    wait=wait,
                    pack=staged - made,
                    infer=perf_counter() - staged,
                    allocated=torch.cuda.max_memory_allocated() / 2**30,
                    reserved=torch.cuda.max_memory_reserved() / 2**30,
                )
                print(label, reports[label], flush=True)
                del packed, v, pair, marks, graph
    return dict(
        pins=pins,
        settings=settings,
        fit=reader.FIT,
        model=digest(reader.__file__),
        device=digest(device.__file__),
        program=digest(__file__),
        reports=reports,
        payload=io.save(io.ROOT / "effects.npz", **effects),
        startup=ready - start,
        elapsed=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pins", nargs=len(io.ROLES))
    with usage.Scope() as scope:
        io.publish(
            io.ROOT / "effects.json", scope, **run(dict(zip(io.ROLES, parser.parse_args().pins, strict=True)))
        )
