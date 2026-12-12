"""Authenticate the original two Structure checkpoints and score every unique product exposure."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import guided_fit_evidence as ev
from scripts.discovery import rel_completion_placement_price as teacher
from scripts.discovery.refit_model_data import digest, require

bits = ev.bits
ROOT = bits.ROOT
io = bits.io


@torch.inference_mode()
def run(scope, pin):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    t = perf_counter()
    d = json.loads(checked(ROOT / "bits.json", pin).read_bytes())
    require(
        d["program"] == digest(bits.__file__)
        and d["products"] == bits.PIN
        and d["projection"] == digest(bits.features.__file__)
        and not d["promotion"],
        "changed bits",
    )
    x = bits.products()
    ptr, rows = ev.incidence(x)
    axis = ev.p.geo.near.plan.blind
    plan = axis.load(ev.p.geo.near.plan.PLAN)
    owner, route, models = teacher.fit_structure.load(teacher.OOF)
    require(
        np.array_equal(owner, plan.owner) and not any(m.training for m in models) and d["n"] == len(x.keys),
        "changed fit",
    )
    del x
    ids = np.arange(len(owner))
    t1 = perf_counter()
    q = teacher.fit_routes_sweep.encode(owner, route, ids, models)
    t2 = perf_counter()
    req = dict(owners=ids, ptr=ptr[::2], rows=rows)
    order, schedule, arrays = teacher.axis(req, route, ids, 0, d["n"])
    torch.cuda.synchronize()
    t3 = perf_counter()
    result = teacher.price(
        q,
        models,
        ROOT / "bits.u8",
        dict(low=0, high=d["n"], fingerprints=d["fingerprints"]),
        schedule,
        arrays,
    )
    t4 = perf_counter()
    scores = np.empty(len(rows), np.float32)
    scores[order] = result[:, 0]
    drift = float(abs(result[:, 0] - result[:, 1:].sum(1)).max())
    require(len(rows) == len(order) and np.isfinite(scores).all() and drift < 0.0002, "invalid prices")
    stats = dict(
        drift=drift,
        load=t1 - t,
        query=t2 - t1,
        schedule=t3 - t2,
        price=t4 - t3,
        exposures=len(rows),
        evaluated=len(arrays[1]),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )
    print(stats, flush=True)
    payload = io.save(ROOT / "prices.npz", scores=scores, rows=rows, ptr=ptr)
    io.publish(
        ROOT / "prices.json",
        scope,
        program=digest(__file__),
        teacher=digest(teacher.__file__),
        fit=teacher.OOF,
        bits=pin,
        stats=stats,
        payload=payload,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        run(scope, parser.parse_args().pin)
