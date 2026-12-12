"""Isolate public metadata relative to local natural-product flags, freezing omissions."""

import argparse
import json

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import reference_supply_overlap as contacts
from scripts.discovery.refit_model_data import digest, require

ROOT = contacts.ROOT
old = contacts.old
PIN = "ac3df18d683abb8e5b3d477e140d63b5fe75d4de440aa0635cacf0ecef1e8b36"
ARMS = ("base", "external", "local", "added", "shared", "local_both")
PAIRS = tuple((k, "base") for k in ARMS[1:]) + (("external", "local"),)


def local():
    pieces = []
    both = []
    p = pq.ParquetFile("data/db/structures.parquet")
    require(p.metadata.num_rows == 91048415, "changed primary database")
    for t in p.iter_batches(batch_size=2**18, columns=["ik14", "in_coconut", "in_lotus"], use_threads=False):
        c, lotus = t.column(1), t.column(2)
        keep = pc.or_(c, lotus)
        if pc.any(keep).as_py():
            pieces.append(t.column(0).filter(keep).to_numpy(zero_copy_only=False).astype("S14"))
            both.append(pc.and_(c, lotus).filter(keep).to_numpy(zero_copy_only=False))
    keys = np.concatenate(pieces)
    mask = np.concatenate(both)
    require(len(np.unique(keys)) == len(keys), "aliased source")
    return keys, keys[mask]


def release():
    evidence = json.loads(old.checked(ROOT / "contacts.json", PIN).read_bytes())
    ext = old.io.load(ROOT / "contacts.npz", evidence["payload"])
    baseline = json.loads(old.checked(old.ROOT / "release.json", contacts.PIN).read_bytes())
    z = old.io.load(old.ROOT / "offers.npz", baseline["payload"])
    base, keys = old.offers(z.owners)
    require(np.array_equal(keys, z.keys), "offers changed")
    union, both = local()
    active = np.isin(keys, union)
    dual = np.isin(keys, both)
    require(not (dual & ~active).any(), "unexplained joint flag")
    values = (0, ext.seen, active, ext.seen & ~active, ext.seen & active, dual)
    orders = []
    for delta in values:
        idx = np.argsort(-(base + 0.5 * delta), kind="stable", axis=1)[:, :25]
        orders.append(np.take_along_axis(keys, idx, axis=1))
    require(np.array_equal(orders[:2], ext.order[:2]), "control drift")
    payload = old.io.save(ROOT / "local.npz", owners=z.owners, order=np.stack(orders), union=union, both=both)
    print(len(union), len(both), flush=True)
    return dict(payload=payload, program=digest(__file__), contacts=PIN, arms=ARMS)


def grade(pin):
    doc = json.loads(old.checked(ROOT / "local.json", pin).read_bytes())
    require(
        doc["program"] == digest(__file__) and doc["contacts"] == PIN and tuple(doc["arms"]) == ARMS,
        "different issue",
    )
    z = old.io.load(ROOT / "local.npz", doc["payload"])
    evidence = json.loads(old.checked(ROOT / "contacts.json", PIN).read_bytes())
    ext = old.io.load(ROOT / "contacts.npz", evidence["payload"])
    d = old.audit.align(z.owners)
    masks = old.audit.cells(d)
    same = masks["c3"]
    truth = d["truth_key"].to_numpy().astype("S14")
    z.order[:, same] = z.order[0, same]
    rr = dict(zip(ARMS, old.rr(z.order == truth[None, :, None]), strict=True))
    require(np.array_equal(rr["base"], d["v13_raw_window"].to_numpy()), "different control")
    points, ci = old.common.intervals("history", d["merged_family"].to_numpy(), masks, rr, PAIRS)
    ext_flag = np.isin(truth, ext.inventory)
    in_db = np.isin(truth, z.union)
    multiple = np.isin(truth, z.both)
    scope = {k: masks[k] for k in ("v13_C1C2", "C1", "C2", "C2_truth_in_np_db", "C2_without_truth_in_np_db")}
    for key in d["pool"].unique():
        scope["origin_" + str(key)] = (d["pool"].to_numpy() == key) & ~same
    result = {}
    for name, m in scope.items():
        if not m.any():
            continue
        require(not (same & m).any(), "excluded owner")
        result[name] = dict(
            n=int(m.sum()),
            local=int((m & in_db).sum()),
            dual=int((m & multiple).sum()),
            external=int((m & ext_flag).sum()),
            new=int((m & ext_flag & ~in_db).sum()),
            scores={k: float(x[m].mean()) for k, x in rr.items()},
            actions={
                k: [int((x[m] > rr["base"][m]).sum()), int((x[m] < rr["base"][m]).sum())]
                for k, x in rr.items()
            },
        )
    print(points, result["v13_C1C2"], flush=True)
    return dict(lock=pin, detail=result, scores=points, ci=ci)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            old.io.publish(ROOT / "local_grade.json", scope, **grade(args.pin))
        else:
            old.io.publish(ROOT / "local.json", scope, **release())
