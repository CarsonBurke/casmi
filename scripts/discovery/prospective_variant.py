"""Alternative-drawing contacts before assigning a hard transport stress."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO

import numpy as np
import polars as pl
from numba import njit

from casmi import usage
from casmi.fingerprint_bits import _popcount
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_contacts as contacts
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_families as families
from scripts.discovery import prospective_inventory as inventory
from scripts.discovery import prospective_judge as judge
from scripts.discovery import prospective_transport as transport
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.prospective_frame import require, sha
from scripts.v33.masked_policy import skeleton_candidates

SOURCE = "2b0503e87f04d2acab940f3a4ea0f61dc8c5cdfc2a8bdd865309136191ce1ea6"
OUT = capacity.ROOT / "variant.json"
AXIS = capacity.ROOT / "controls.npz"


def population():
    doc = json.loads(custody.bound(contacts.OUT, SOURCE))
    require(doc["producer"] == sha(contacts.__file__), "different physical checks")
    base = contacts.pool()
    with np.load(BytesIO(custody.bound(contacts.AXIS, doc["axis"]))) as bundle:
        data = {**base, **dict(bundle)}
    return {k: v[~data["veto"]] for k, v in data.items() if k != "veto"}


def variants(data):
    frame, skeleton, rev = inventory.identity(data)
    ids = np.unique(data["parent"])
    require(len(frame) == len(ids) and np.array_equal(ids[rev], data["parent"]), "wrong transport keys")
    grid = catalogue._read("skel")
    rows = skeleton_candidates(grid, np.unique(skeleton))
    keys, _, _ = catalogue._keys(rows)
    candidate = pl.DataFrame({"sid": rows, "skel": grid[rows], "key": keys})
    possible = (
        pl.DataFrame({"parent": ids, "literal": frame["key"].to_numpy().astype("S14"), "skel": skeleton})
        .join(candidate, on="skel", how="inner")
        .filter((pl.col("key") == pl.col("literal")) | (pl.col("key") == b""))
        .sort("parent", "sid")
    )
    present = possible.filter(pl.col("key") != b"")
    require(
        np.array_equal(np.isin(data["parent"], present["parent"].to_numpy()), data["indexed"]),
        "different candidate keys",
    )
    physical = possible["sid"].to_numpy()
    fp = catalogue.ISO / "fp.npy"
    table = np.load(fp, mmap_mode="r", allow_pickle=False)
    require(
        table.shape == (90821723, 32) and table.dtype == np.uint64 and not fp.is_symlink(),
        "wrong fingerprint index",
    )
    bits = table[physical]
    digest = hashlib.sha256(physical.tobytes() + bits.tobytes()).hexdigest()
    return possible["parent"].to_numpy(), bits, digest


@njit(cache=True)
def contacts_at_threshold(query, family, reference, other, low, high, counts, freq, checksum, test):
    rejected = np.zeros(len(query), np.bool_)
    linked = np.zeros(len(reference), np.bool_)
    for i in range(len(query)):
        for j in range(low[i], high[i]):
            if family[i] == other[j]:
                continue
            budget = 7 * (counts[i] + freq[j])
            h = 0
            for b in range(4):
                h += np.int64(_popcount(checksum[i, b] ^ test[j, b]))
            if 33 * h > budget:
                continue
            h = 0
            for b in range(32):
                h += np.int64(_popcount(query[i, b] ^ reference[j, b]))
            if 33 * h <= budget:
                rejected[i] = True
                linked[j] = True
    return rejected, linked


def adjacent(query, label, reference, other):
    counts = np.bitwise_count(query).sum(axis=1, dtype=np.int64)
    freq = np.bitwise_count(reference).sum(axis=1, dtype=np.int64)
    order = np.argsort(freq)
    freq = freq[order]
    reference = reference[order]
    low = np.searchsorted(freq, (13 * counts + 19) // 20)
    high = np.searchsorted(freq, (20 * counts) // 13, side="right")

    def checksums(x):
        return np.bitwise_xor.reduce(x.reshape(-1, 8, 4), axis=1)

    hit, linked = contacts_at_threshold(
        query, label, reference, other[order], low, high, counts, freq, checksums(query), checksums(reference)
    )
    return np.union1d(label[hit], other[order[linked]])


def drawing_guard(data):
    rows, bits, digest = variants(data)
    source = issuer.roles()
    families = source["family"]
    require(sha(custody.STRUCTURES) == custody.PINS[custody.STRUCTURES], "wrong structures")
    table = pl.read_parquet(custody.STRUCTURES, columns=["mol_id", "smiles", "key", "train_ik14s"]).sort(
        "mol_id"
    )
    history = capacity.history(table)
    issued, _ = judge.private(judge.PIN)
    deny = (
        ~source["eligible"]
        | source["historical_family"]
        | np.isin(families, families[history])
        | np.isin(families, issued["family"].to_numpy())
        | np.isin(families, data["family"])
    )
    positions = np.flatnonzero(deny)
    literal = custody.cohort._bits(table["smiles"].gather(positions))
    altered = (literal[np.searchsorted(positions, rows)] != bits).any(axis=1)
    projected = bits[altered]
    parent = families[rows[altered]]
    print("Drawing profile", len(rows), len(projected), len(literal), usage.process(), flush=True)
    seen = adjacent(projected, parent, literal, families[positions])
    peers = adjacent(projected, parent, projected, parent)
    veto = np.isin(data["family"], np.union1d(seen, peers))
    return veto, dict(
        views=len(rows),
        different=int(altered.sum()),
        versus_literal=int(np.isin(data["family"], seen).sum()),
        versus_alternative=int(np.isin(data["family"], peers).sum()),
        excluded=int(veto.sum()),
        rows_sha256=digest,
    )


def components(data):
    rows = np.arange(len(data["parent"]))
    return families.closure(
        len(rows), [families.links(rows, data["family"]), families.links(rows, data["formula"])]
    )


def bias(data):
    def count(x):
        return int(np.count_nonzero(x))

    names, nums = np.unique(data["instrument"], return_counts=True)
    return dict(
        instruments=dict(zip(names.tolist(), nums.tolist(), strict=True)),
        positive_only=count((data["positive"] > 0) & (data["negative"] == 0)),
        negative_only=count((data["negative"] > 0) & (data["positive"] == 0)),
        mixed=count((data["positive"] > 0) & (data["negative"] > 0)),
        sodium=count(data["sodium"] > 0),
        proton=count(data["proton"] > 0),
        no_ce=count(data["missing_ce"] == data["n_scans"]),
        has_measured_support=count(data["supported"] > 0),
        alternate_reference=count(data["extra"][:, 1] > 0),
        same_adduct_reference=count(data["extra"][:, 3] > 0),
        minmax_mass=[float(data["mass"].min()), float(data["mass"].max())],
        median_mass=float(np.median(data["mass"])),
        within_mass=count((data["mass"] >= 157) & (data["mass"] <= 1159)),
        mean_scans=float(np.mean(data["n_scans"])),
        median_scans=float(np.median(data["n_scans"])),
        over_16=count(data["n_scans"] > 16),
        below_base=count(data["base_lt_1000"] > 0),
    )


def run(scope):
    require(not OUT.exists() and not AXIS.exists(), "existing stress closure")
    data = population()
    veto, audit = drawing_guard(data)
    data = {k: v[~veto] for k, v in data.items()}
    strongest = components(data)
    data["unit"] = strongest
    summary = transport.summarize(data, np.ones(len(strongest), bool))
    for source, stratum, ix in transport.strata(data, np.ones(len(strongest), bool)):
        summary[source][stratum]["components"] = len(np.unique(strongest[ix]))
    qualifiers = {
        k: bias({name: x[ix] for name, x in data.items()}) for k, ix in capacity.scopes(data) if ix.any()
    }
    np.savez(AXIS, **data)
    doc = dict(
        schema="casmi.raw.controls.v1",
        source=SOURCE,
        producer=sha(__file__),
        axis=sha(AXIS),
        summary=summary,
        audit=audit,
        qualifiers=qualifiers,
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    OUT.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print("Variant", sha(OUT), audit, summary["all"]["all"], qualifiers["any_source"], flush=True)


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
