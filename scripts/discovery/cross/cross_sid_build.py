"""Stream exact v13 drawings and raw-key controls against the complete physical store."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import atom_menu_inputs as inputs
from scripts.discovery import cross_sid as io
from scripts.discovery import observed_search as search
from scripts.discovery import refit_catalogue_build as catalog
from scripts.discovery import writer_balanced as archive
from scripts.discovery import writer_balanced_inputs as balanced
from scripts.discovery.refit_model_data import digest, require, sha

PINS = {
    "smiles_heap": "ef5e11685fc7608713e14aa2cb0ecb16c713567b9ace48d7fbbfc386ebbb3c09",
    "smiles_off": "bad4f91c570defb34f7ad273506552e5fc42631497521f51c36d493035b72bd1",
    "ik14": "d9d07a5bb8f6f3d26c253647f7ab7405618e12509df278008e81fbf2d8568741",
}
SOURCE = io.ROOT.parent / "discovery_cross_v13_20261212" / "slots.parquet"
SIZE = 90821723


@njit(cache=True, inline="always")
def bucket(x, a, b, mask):
    h = 2166136261
    for i in range(a, b):
        h = ((h ^ x[i]) * 16777619) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & mask


@njit(cache=True, nogil=True)
def index(names, offsets):
    size = 1
    while size < 4 * (len(offsets) - 1):
        size *= 2
    table = np.full(size, -1, np.int32)
    for i in range(len(offsets) - 1):
        j = bucket(names, offsets[i], offsets[i + 1], size - 1)
        while table[j] >= 0:
            j = (j + 1) & (size - 1)
        table[j] = i
    return table


@njit(cache=True, nogil=True)
def match(x, off, names, ptr, table):
    out = np.full(len(off) - 1, -1, np.int32)
    mask = len(table) - 1
    for i in range(len(out)):
        a, b = off[i], off[i + 1]
        j = bucket(x, a, b, mask)
        while table[j] >= 0:
            q = table[j]
            if b - a == ptr[q + 1] - ptr[q]:
                for t in range(b - a):
                    if x[a + t] != names[ptr[q] + t]:
                        break
                else:
                    out[i] = q
                    break
            j = (j + 1) & mask
    return out


def scan(values, raw):
    start = perf_counter()
    unique = values.unique(maintain_order=True)
    require(unique.null_count() == 0 and unique.str.len_bytes().min() > 0, "missing drawing")
    ix = (
        values.to_frame()
        .join(
            unique.to_frame().with_row_index("idx"),
            on=values.name,
            how="left",
            maintain_order="left",
            validate="m:1",
        )["idx"]
        .to_numpy()
    )
    ptr = np.r_[np.int64(0), unique.str.len_bytes().to_numpy().cumsum(dtype=np.int64)]
    names = np.frombuffer(unique.str.join("").item().encode("ascii"), np.uint8)
    table = index(names, ptr)
    # Each dictionary appears once in the scan, even for repeated input slots.
    key = "ik14" if raw else "smiles_heap"
    path = catalog.ISO / f"{key}.npy"
    src = np.load(path, allow_pickle=False, mmap_mode="r")
    if raw:
        require(src.shape == (SIZE,) and src.dtype == "S14", "raw key layout")
    else:
        require(src.ndim == 1 and src.dtype == np.uint8, "drawing layout")
        offsets = np.load(
            checked(catalog.ISO / "smiles_off.npy", PINS["smiles_off"]), allow_pickle=False, mmap_mode="r"
        )
        require(offsets.shape == (SIZE + 1,) and offsets[0] == 0 and offsets[-1] == len(src), "offsets")
    parts = []
    with path.open("rb") as f:
        digestor = hashlib.sha256(f.read(src.offset))
        for lo in range(0, SIZE, 1 << 20):
            hi = min(lo + (1 << 20), SIZE)
            off = (
                np.arange(0, (hi - lo + 1) * 14, 14, dtype=np.int64)
                if raw
                else offsets[lo : hi + 1] - offsets[lo]
            )
            require(np.all(np.diff(off) > 0), "bad source string")
            block = np.fromfile(f, dtype=np.uint8, count=int(off[-1]))
            require(len(block) == off[-1], "truncated source")
            digestor.update(block)
            found = match(block, off, names, ptr, table)
            hit = np.flatnonzero(found >= 0)
            parts.append((found[hit], (hit + lo).astype(np.int32)))
            if lo == 0:
                print(key, "first block", perf_counter() - start, usage.process(), flush=True)
        require(f.read(1) == b"" and digestor.hexdigest() == PINS[key], "changed catalogue")
    print(key, len(unique), perf_counter() - start, usage.process(), flush=True)
    return ix, len(unique), *(np.concatenate(group) for group in zip(*parts, strict=True))


def project(result, off, rep, banned, raw):
    ix, n, hit, rows = result
    group = np.searchsorted(off, rows, side="right") - 1
    first = rows < off[group] + rep[group]
    allow = first & ~np.isin(rows, banned)
    live = allow if raw else np.ones(len(rows), bool)
    counts = np.bincount(hit[live], minlength=n)
    found = np.flatnonzero(live & (counts[hit] == 1))
    k = hit[found]

    def scatter(values, default):
        arr = np.full(n, default, values.dtype)
        arr[k] = values[found]
        return arr[ix]

    return dict(
        sid=scatter(rows, -1),
        group=scatter(group.astype(np.int32), -1),
        representative=scatter(first, False),
        allowed=scatter(allow, False),
        count=counts[ix].astype(np.int32),
    )


def guided(rows):
    """Validate native S1g order and database provenance without changing rows."""
    qid = rows["qid"].to_numpy()
    score = rows["score"].to_numpy()
    slots = rows["slot"].to_numpy()
    start = np.r_[True, qid[1:] != qid[:-1]]
    support = rows.select(pl.any_horizontal("in_pubchem", "in_lotus", "in_coconut"))[:, 0]
    require(
        len(rows) > 0
        and np.isfinite(score).all()
        and np.all(qid[1:] >= qid[:-1])
        and np.all(slots[start] == 0)
        and np.all(slots < 500)
        and np.all(start[1:] | ((slots[1:] == slots[:-1] + 1) & (score[1:] <= score[:-1])))
        and rows["member"].equals(support)
        and not rows["written"].any(),
        "invalid guided slots",
    )


def offers(role, pin):
    original = "history" if role == "w1" else "prospective"
    owners = balanced.catalogue(original)[0].owners
    require(len(np.unique(owners)) == len(owners), "duplicate owner")
    if role == "w1":
        ids, x, _, (owner, slot), _ = inputs.literal(("smiles", "member", "written"))
        require(np.array_equal(ids, owners) and len(x) == 421417, "foreign W1 axis")
        pin = inputs.PACK
    else:
        root = SOURCE.parent / ("masked" if role == "exclusion" else ".")
        seal = json.loads(checked(root / "seal.json", pin).read_bytes())
        x = pl.read_parquet(
            checked(root / "slots.parquet", seal["slots"]),
            columns=[
                "molecule_id",
                "qid",
                "slot",
                "smiles",
                "ik14",
                "member",
                "written",
                "in_pubchem",
                "in_lotus",
                "in_coconut",
                "score",
            ],
        )
        guided(x)
        order = np.argsort(owners)
        query = x["molecule_id"].to_numpy()
        owner = order[np.searchsorted(owners[order], query)]
        slot = x["slot"].to_numpy()
        source_pin = "4efc02e9c5a28cb98d2451c04aabe29d4a1da9dc59b03bcb8b24c31125b30dd6"
        require(
            seal["source"] == source_pin
            and seal["owners"] == 730
            and seal["rows"] == len(x)
            and seal["members"] == int(x["member"].sum())
            and ("comparison" in seal) == (role == "exclusion"),
            "wrong prospective seal",
        )
        doc = json.loads(checked(SOURCE.parent / "source.json", source_pin).read_bytes())
        query_axis = pl.read_parquet(
            checked(SOURCE.parent / "query.parquet", doc["queries"]), columns=["qid", "molecule_id"]
        )
        require(
            len(query_axis) == 730
            and query_axis["qid"].n_unique() == query_axis["molecule_id"].n_unique() == 730
            and query_axis["molecule_id"].is_in(pl.Series(owners).implode()).all(),
            "foreign readable query",
        )
        pairs = x.select("qid", "molecule_id").unique()
        require(
            np.array_equal(owners[owner], query)
            and pairs.join(query_axis, on=["qid", "molecule_id"], how="anti").is_empty()
            and len(pairs) == len(np.unique(owner)) == 730,
            "foreign E180 axis",
        )
        print("readable", len(query_axis), "present", len(pairs), "abstentions", 738 - len(pairs), flush=True)
    member = (x["member"] & ~x["written"]).to_numpy()
    require(
        not any(x.null_count().row(0))
        and slot.min() >= 0
        and slot.max() < 2**31
        and len(np.unique((owner.astype(np.int64) << 32) + slot)) == len(x),
        "bad slot",
    )
    return (
        x,
        dict(
            owners=owners,
            owner=owner.astype(np.int32),
            slot=slot.astype(np.int32),
            member=member,
            qid=x["qid"].to_numpy(),
        ),
        pin,
        original,
    )


def previous(pin, banned):
    prior = io.load("prospective")
    release = json.loads(checked(io.ROOT / "prospective.json", io.PINS["prospective"]).read_bytes())
    masked = json.loads(checked(SOURCE.parent / "masked" / "seal.json", pin).read_bytes())
    require(
        masked["comparison"] == release["source"]
        and release["banned"] == sha(banned)
        and release["pins"] == PINS,
        "wrong replay control",
    )
    seed = json.loads(checked(SOURCE.parent / "seal.json", release["source"]).read_bytes())
    rows = pl.read_parquet(checked(SOURCE, seed["slots"]), columns=["qid", "slot", "smiles", "ik14"])
    require(
        np.array_equal(rows["qid"].to_numpy(), prior.qid)
        and np.array_equal(rows["slot"].to_numpy(), prior.slot),
        "prior slots changed",
    )
    return rows, prior


def resolve(values, raw, off, rep, banned, prev):
    if prev is None:
        return project(scan(values, raw), off, rep, banned, raw), 0
    rows, prior = prev
    key = values.name
    # The exact and raw-key joins are independently keyed. An arbitrary
    # spelling can have a different raw key, and conversely.
    unique = rows.select(key).with_row_index("row").unique(key, keep="first")
    index = values.to_frame().join(unique, on=key, how="left", maintain_order="left", validate="m:1")["row"]
    new = np.flatnonzero(index.is_null().to_numpy())
    old = index.fill_null(0).to_numpy()
    prefix = "alias_" if raw else ""
    fields = ("sid", "group", "count") if raw else ("sid", "group", "count", "representative", "allowed")
    out = {k: getattr(prior, prefix + k)[old] for k in fields}
    if len(new):
        updates = project(scan(values.gather(new), raw), off, rep, banned, raw)
        for name in fields:
            out[name][new] = updates[name]
    return out, len(values) - len(new)


def run(role, pin, scope):
    x, axis, pin, original = offers(role, pin)
    banned = search.exclusions(original)
    off, rep = map(catalog._read, ("group_off", "group_rep"))
    require(off[-1] == SIZE and len(off) == len(rep) + 1, "bad inventory")
    print(role, len(x), int(axis["member"].sum()), usage.process(), flush=True)
    prior = previous(pin, banned) if role == "exclusion" else None
    with ThreadPoolExecutor(2) as pool:
        literal = pool.submit(resolve, x["smiles"], False, off, rep, banned, prior)
        raw = pool.submit(resolve, x["ik14"], True, off, rep, banned, prior)
        d, reused = literal.result()
        alias, raw_reused = raw.result()
    masks = dict(
        missing=d["count"] == 0,
        ambiguous=d["count"] > 1,
        exact=d["sid"] >= 0,
        representative=d["representative"],
        allowed=d["allowed"],
        raw_ambiguous=alias["count"] > 1,
        raw_only=(alias["sid"] >= 0) & ~d["allowed"],
        raw_different=(alias["sid"] >= 0) & d["allowed"] & (d["sid"] != alias["sid"]),
    )
    reports = {}
    for label, keep in (("all", np.ones(len(x), bool)), ("member", axis["member"])):
        reports[label] = {
            k: [int((keep & m).sum()), len(np.unique(axis["owner"][keep & m]))]
            for k, m in dict(total=keep, **masks).items()
        }
    print(reports, usage.process(), flush=True)
    io.ROOT.mkdir(exist_ok=True)
    payload = archive.save(
        io.ROOT / f"{role}.npz",
        **axis,
        **d,
        alias_sid=alias["sid"],
        alias_group=alias["group"],
        alias_count=alias["count"],
    )
    archive.publish(
        io.ROOT / f"{role}.json",
        scope,
        role=role,
        payload=payload,
        source=pin,
        operator=digest(__file__),
        catalogue=balanced.CATALOGUE,
        owners=sha(axis["owners"]),
        banned=sha(banned),
        pins=PINS,
        groups={k: catalog.PINS[k] for k in ("group_off", "group_rep")},
        reports=reports,
        reused=reused,
        raw_reused=raw_reused,
        prior=io.PINS["prospective"] if prior is not None else None,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=tuple(io.PINS))
    parser.add_argument("--pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.role, args.pin, scope)
