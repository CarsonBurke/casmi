"""Exact OOF native prices with a positive control for every physical seed."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import rel_completion_placement_price as price
from scripts.discovery import rival_mask_bits as bits
from scripts.discovery import rival_mask_exception as witness
from scripts.discovery.refit_model_data import digest, require

p = bits.p
ROOT = p.ROOT
blind = p.blind


def plan(x):
    ids = x.index.ravel()
    n = np.diff(x.ptr)[ids]
    offsets = np.r_[0, n.cumsum()]
    at = np.repeat((x.ptr[ids] - offsets[:-1]).astype(np.int32), n) + np.arange(offsets[-1], dtype=np.int32)
    return dict(
        rows=x.mapping[at],
        ptr=offsets,
        owners=np.repeat(np.arange(len(x.index), dtype=np.int32), x.index.shape[1]),
    )


def read(pin):
    doc = json.loads(checked(ROOT / "bits.json", pin).read_bytes())
    require(
        doc["program"] == digest(bits.__file__)
        and doc["products"] == bits.PRODUCTS
        and doc["projection"] == digest(bits.prep.encode.__file__)
        and not doc["promotion"],
        "foreign projection",
    )
    return doc


def load(pin):
    doc = json.loads(checked(ROOT / "prices.json", pin).read_bytes())
    require(
        doc["program"] == digest(__file__)
        and doc["products"] == bits.PRODUCTS
        and doc["fit"] == price.OOF
        and not doc["promotion"],
        "foreign price",
    )
    return blind.io.load(ROOT / "prices.npz", doc["payload"])


@torch.inference_mode()
def issue(scope, pin):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    t = perf_counter()
    doc = read(pin)
    x = p.load(bits.PRODUCTS)
    menu = blind.menus.load(blind.MENU)
    owner, route, models = price.fit_structure.load(price.OOF)
    require(
        np.array_equal(owner, menu.owners)
        and np.array_equal(menu.sid[:, :3], x.sid[x.index])
        and not any(m.training for m in models),
        "changed OOF assignment",
    )
    rows = np.arange(len(owner))
    t1 = perf_counter()
    q = price.fit_routes_sweep.encode(owner, route, rows, models)
    t2 = perf_counter()
    info = {}

    def evaluate(request, n, path, checksum):
        t3 = perf_counter()
        order, schedule, arrays = price.axis(request, route, rows, 0, n)
        torch.cuda.synchronize()
        t4 = perf_counter()
        result = price.price(
            q, models, ROOT / path, dict(low=0, high=n, fingerprints=checksum), schedule, arrays
        )
        t5 = perf_counter()
        scores = np.empty(len(order), np.float32)
        scores[order] = result[:, 0]
        info[path] = dict(
            processing=t4 - t3,
            price=t5 - t4,
            instances=len(scores),
            evaluated=len(arrays[1]),
            residual=float(np.abs(result[:, 0] - result[:, 1:].sum(1)).max()),
        )
        print(path, info[path], flush=True)
        return scores

    controls = evaluate(
        dict(rows=x.index.ravel(), owners=rows, ptr=np.arange(len(rows) + 1) * 3),
        len(x.sid),
        "parents.u8",
        doc["controls"],
    )
    delta = np.abs(controls.reshape(-1, 3) - menu.native[:, :3])
    check = dict(max=float(delta.max()), above=int((delta > 3e-5).sum()), median=float(np.median(delta)))
    print("native", check, flush=True)
    gap = np.argwhere(delta > 3e-5)
    for i, j in gap[:16]:
        print(
            "exception",
            i,
            j,
            menu.sid[i, j],
            menu.groups[i, j],
            menu.positions[i, j],
            controls[i * 3 + j],
            menu.native[i, j],
            flush=True,
        )
    require(np.array_equal(gap, [[29192, 2]]) and menu.sid[29192, 2] == 54805639, "unexpected exception")
    raw = witness.source()
    packed = torch.as_tensor(raw[None].copy(), device="cuda")
    tensor = price.refit.unpack(packed, torch.arange(7, -1, -1, device="cuda").byte()).float()
    value = float((q[29192:29193] @ models[route[29192]].candidate(tensor).T).item())
    check.update(bank_value=value, exception_sid=54805639, bank_program=digest(witness.__file__))
    check["corrected_max"] = float(
        max(np.partition(delta.ravel(), -2)[-2], abs(value - float(menu.native[29192, 2])))
    )
    print("verified", check, flush=True)
    require(check["corrected_max"] < 3e-5, "public projection drift")
    request = plan(x)
    scores = evaluate(request, len(x.physical), "bits.u8", doc["bits"])
    require(np.isfinite(scores).all(), "non-finite prices")
    payload = blind.io.save(ROOT / "prices.npz", ptr=request["ptr"], scores=scores, controls=controls)
    blind.io.publish(
        ROOT / "prices.json",
        scope,
        program=digest(__file__),
        fit=price.OOF,
        products=bits.PRODUCTS,
        bits=pin,
        payload=payload,
        setup=t1 - t,
        encode=t2 - t1,
        paired=check,
        timings=info,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    with usage.Scope() as scope:
        issue(scope, parser.parse_args().pin)
