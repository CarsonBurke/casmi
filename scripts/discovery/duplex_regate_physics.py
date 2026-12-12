"""Use deployment graph columns once across roles, restoring separate physical carrier assignments."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate as sweep
from scripts.discovery import observed_geometry_device as device
from scripts.discovery import observed_scalar_reference as reader
from scripts.discovery import observed_writer_control as graph
from scripts.discovery import path_scan_table as scans
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = sweep.ROOT


def prepare(pin):
    menus = {r: sweep.load(r, pin)["products"] for r in io.ROLES}
    union = np.unique(np.concatenate([m.sid[m.valid] for m in menus.values()]))
    native = inputs.novel.physical.native
    start = perf_counter()
    columns = graph.reader.join(native.ordered(graph.mount.CATALOGUE / "graph", union, graph.GRAPH))
    elapsed = perf_counter() - start
    require(len(columns["status"]) == len(union), "missing graph rows")
    print("graph", len(union), elapsed, flush=True)
    tiles = {}
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        for role, m in menus.items():
            t = perf_counter()
            db, _ = inputs.catalogue(role)
            unique = np.unique(m.sid[m.valid])
            local = inputs.joint.drawings.gather(columns, np.searchsorted(union, unique))
            index = np.where(m.valid, np.searchsorted(unique, m.sid) + 1, 0).astype(np.int32)
            geometry = inputs.novel.prepare(local, index, db.values)
            tiles[role] = inputs.pack(ROOT / role, "db", geometry, pool)
            tiles[role].update(sid=sha(m.sid), elapsed=perf_counter() - t)
            print(role, tiles[role], flush=True)
            del geometry, local
    return dict(
        gate=pin, graph=graph.GRAPH, tiles=tiles, unique=len(union), load_s=elapsed, program=digest(__file__)
    )


def infer(tasks):
    """Prefetch one local pack while scoring a different one."""
    import torch

    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "wrong CUDA workspace")
    reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    reports, effects = {}, {}
    with ThreadPoolExecutor(max_workers=1) as pool:
        stream = iter(tasks.items())

        def prefetch():
            item = next(stream, None)
            if item:
                (role, key), ref = item
                return pool.submit(inputs.unpack, ROOT / role, key, ref)

        pending = prefetch()
        net, settings = reader.state()
        net.cuda()
        require(net.calibration() == settings, "changed calibration")
        last = None
        for role, key in tasks:
            if last != role:
                db, params = inputs.catalogue(role)
                record, fields = scans.columns(role)
                scan = fields["features"].read()[0]
                require(
                    settings == params
                    and sha(db.owners) == record["roster"]
                    and sha(db.values) == record["values"],
                    "wrong scan layout",
                )
                last = role
            t = perf_counter()
            v, pair, marks, g = pending.result()
            pending = prefetch()
            loaded = perf_counter()
            require(np.array_equal(v.source.values, db.values), "different observations")
            packed = device.Pack(v, pair, scan, marks, g)
            staged = perf_counter()
            label = role + "_" + key
            effects[label] = packed.read(net, "combined", native_bf16=True)
            reports[label] = dict(
                wait=loaded - t,
                pack=staged - loaded,
                infer=perf_counter() - staged,
                allocated=torch.cuda.max_memory_allocated() / 2**30,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
            print(label, reports[label], flush=True)
            del v, pair, marks, g, packed
    return effects, dict(
        reports=reports,
        fit=reader.FIT,
        model=digest(reader.__file__),
        settings=settings,
        device=digest(device.__file__),
        program=digest(__file__),
    )


def project(pin):
    doc = json.loads(checked(ROOT / "geometry.json", pin).read_bytes())
    require(doc["program"] == digest(__file__) and doc["graph"] == graph.GRAPH, "wrong geometry")
    tasks = {(r, "db"): doc["tiles"][r] for r in io.ROLES}
    effects, metadata = infer(tasks)
    return dict(**metadata, geometry=pin, gate=doc["gate"], payload=io.save(ROOT / "effects.npz", **effects))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "effects"))
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        fn = prepare if args.stage == "geometry" else project
        io.publish(ROOT / (args.stage + ".json"), scope, **fn(args.pin))
