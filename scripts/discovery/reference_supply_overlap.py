"""Can recognition by independent public structure resources improve the v13 order?"""

import argparse
import io
import json
import mmap

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import reference_supply as source
from scripts.discovery import reference_veto as old
from scripts.discovery.refit_model_data import digest, require

ROOT = source.ROOT
PIN = "9f921a10ebc019e1375a153ede1d04751c9febc3d067e7817725491ca3a9adaf"
FOOT = "0d437822834faf3ac2cae98f2357d39314a72219162e0bd673021b3a95bb4659"
SOURCES = ("COCONUT", "LOTUS", "NPAtlas")
LICENSES = ("CC BY 4.0", "CC0", "CC BY-NC 4.0")
FIELDS = ("inchikey", "source_db", "license_tier", "all_sources")
GROUPS = (1, 3, 5, 8, 10, 12, 14, 17, 19, 21)
ARMS = ("base", "present", "multiple", "repeated", "down")
PAIRS = tuple((k, "base") for k in ARMS[1:])


def clean(frame):
    names = pl.col("all_sources").str.split("|")
    safe = names.list.eval(pl.element().is_in(SOURCES)).list.all()
    primary = pl.col("source_db")
    mask = (
        primary.is_in(SOURCES) & names.list.contains(primary) & safe & pl.col("license_tier").is_in(LICENSES)
    )
    return frame.filter(mask & pl.col("inchikey").str.contains("^[A-Z]{14}-[A-Z]{10}-[A-Z]$")).select(
        key=pl.col("inchikey").str.head(14), multiple=names.list.n_unique() > 1
    )


def project():
    record = []
    lo = source.SIZE - source.FOOTER
    tail = source.fetch(lo, source.SIZE, record)
    require(record[0]["sha"] == FOOT, "changed remote footer")
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + tail))
    count = source.FOOTER
    parts = []
    for g in GROUPS:
        receipts = []
        with mmap.mmap(-1, source.SIZE) as sparse:
            sparse[lo:] = tail
            for k in FIELDS:
                col = meta.row_group(g).column(meta.schema.names.index(k))
                count += col.total_compressed_size
                require(count <= 10_000_000 and col.path_in_schema == k, "transfer cap or column order")
                off = col.dictionary_page_offset if col.has_dictionary_page else col.data_page_offset
                chunk = source.fetch(off, off + col.total_compressed_size, receipts)
                sparse[off : off + len(chunk)] = chunk
            reader = pq.ParquetFile(sparse, metadata=meta)
            f = pl.from_arrow(reader.read_row_group(g, columns=list(FIELDS), use_threads=False))
            parts.append(clean(f))
            reader.close()
            del f
        record.extend(receipts)
        print("metadata", g, count, parts[-1].height, flush=True)
    z = (
        pl.concat(parts)
        .group_by("key")
        .agg(multiple=pl.col("multiple").any(), repeated=pl.len() > 1)
        .sort("key")
    )
    return dict(receipts=record, bytes=count, approved=sum(x.height for x in parts)), z


def release():
    audit, approved = project()
    proof = json.loads(checked(old.ROOT / "release.json", PIN).read_bytes())
    roster = old.io.load(old.ROOT / "offers.npz", proof["payload"])
    base, keys = old.offers(roster.owners)
    require(np.array_equal(keys, roster.keys), "different v13 archive")
    inventory = approved["key"].to_numpy().astype("S14")
    j = np.searchsorted(inventory, keys)
    j = np.minimum(j, len(inventory) - 1)
    seen = inventory[j] == keys
    dual = seen & approved["multiple"].to_numpy()[j]
    repeated = seen & approved["repeated"].to_numpy()[j]
    orders = []
    for delta in (0, seen, dual, repeated, -seen.astype(float)):
        indices = np.argsort(-(base + 0.5 * delta), axis=1, kind="stable")[:, :25]
        orders.append(np.take_along_axis(keys, indices, axis=1))
    require(np.array_equal(orders[0], roster.order[0]), "v13 leader drift")
    print("coverage", len(inventory), int(seen.sum()), int(dual.sum()), int(repeated.sum()), flush=True)
    payload = old.io.save(
        ROOT / "contacts.npz",
        inventory=inventory,
        seen=seen,
        dual=dual,
        repeated=repeated,
        order=np.stack(orders),
    )
    return dict(
        profile=audit,
        payload=payload,
        program=digest(__file__),
        prior=PIN,
        revision=source.REV,
        sources=SOURCES,
        groups=GROUPS,
        arms=ARMS,
        unique=len(inventory),
    )


def grade(pin):
    doc = json.loads(checked(ROOT / "contacts.json", pin).read_bytes())
    require(
        doc["program"] == digest(__file__) and doc["prior"] == PIN and tuple(doc["arms"]) == ARMS,
        "different issue",
    )
    z = old.io.load(ROOT / "contacts.npz", doc["payload"])
    proof = json.loads(checked(old.ROOT / "release.json", PIN).read_bytes())
    roster = old.io.load(old.ROOT / "offers.npz", proof["payload"])
    d = old.audit.align(roster.owners)
    truth = d["truth_key"].to_numpy().astype("S14")
    rr = dict(zip(ARMS, old.rr(z.order == truth[None, :, None]), strict=True))
    require(np.array_equal(rr["base"], d["v13_raw_window"].to_numpy()), "wrong control")
    cells = old.audit.cells(d)
    points, ci = old.common.intervals("history", d["merged_family"].to_numpy(), cells, rr, PAIRS)
    target = roster.keys == truth[:, None]
    present = np.isin(truth, z.inventory)
    np_pool = d["pool"].to_numpy() == "np"
    panels = {
        k: cells[k] for k in ("all", "C1", "C2", "c3", "C2_truth_in_np_db", "C2_without_truth_in_np_db")
    }
    panels.update(
        np=np_pool, other=~np_pool, np_members=np_pool & ~cells["c3"], np_masked=np_pool & cells["c3"]
    )
    detail = {}
    for name, mask in panels.items():
        if not mask.any():
            continue
        detail[name] = dict(
            n=int(mask.sum()),
            truth=int(present[mask].sum()),
            not_offered=int((mask & present & ~target.any(1)).sum()),
            scores={k: float(v[mask].mean()) for k, v in rr.items()},
            valid=int((roster.keys[mask] != b"").sum()),
            cols={
                k: dict(
                    total=int(x[mask].sum()),
                    leader=int(x[mask, 0].sum()),
                    right=int((target[mask] & x[mask]).sum()),
                    top25=int(x[mask, :25].sum()),
                )
                for k, x in (("present", z.seen), ("multiple", z.dual), ("repeated", z.repeated))
            },
        )
    print(points, detail["all"], detail["np"], flush=True)
    return dict(lock=pin, scores=points, ci=ci, detail=detail)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        if args.pin:
            old.io.publish(ROOT / "contact_grade.json", scope, **grade(args.pin))
        else:
            old.io.publish(ROOT / "contacts.json", scope, **release())
