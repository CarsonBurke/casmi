"""Late judge for applying the deployed alternative menu to one additional blind center."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi.cache import KeyIndex
from casmi.chem import MetricKeys, formula_mass, formula_vector, parse_formula
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.retrieval.precursor_hypotheses import generate_precursor_hypotheses
from casmi.usage import Scope, process
from scripts.discovery.precursor_rescue import (
    OUT,
    OWNER_SHA,
    OWNERS,
    Catalogue,
    Target,
    hypotheses,
    issue,
    opaque,
)
from scripts.discovery.upstream_loss_physics import window

STORE = Path("data/e2s/isomers")
PROPOSALS = "ce812fbf40c587a709089cf439b44f33f103fbcbbe419bc0490a3823ef55d2d6"
REPORT = "14129d943443e0eb2942eae7efb709f66afcf11d3a5533fa27ca5fef6f32a549"


def extended(bag, p, reflected=False):
    if p is None:
        return []
    scan = bag.scans[p.scan]
    shift = -p.change if reflected else p.change
    return generate_precursor_hypotheses(
        neutral_mass=p.mirror if reflected else p.center,
        precursor_mz=scan.precursor_mz + shift,
        adduct=scan.adduct,
    )


def nominations(index, atoms, keys, *, aliases=False):
    """Locate only the observed formula group. Sparse resolved keys take priority over source spelling."""
    mass = formula_mass(atoms)
    a, b = np.searchsorted(index.group_mass, [mass - 1e-6, mass + 1e-6])
    groups = np.flatnonzero((index.group_formula[a:b] == formula_vector(atoms)).all(axis=1)) + a
    require(len(groups) == 1, "missing or ambiguous formula position")
    start, stop = index.group_off[groups[0] : groups[0] + 2]
    left, right = np.searchsorted(index.key_rows, [start, stop])
    sparse = index.key_rows[left:right]
    exact = sparse[index.key[left:right] == keys[0]]
    direct = (
        np.arange(start, stop) if aliases else np.flatnonzero(np.isin(index.ik14[start:stop], keys)) + start
    )
    return int(stop - start), exact.tolist(), np.setdiff1d(direct, sparse).tolist()


def witnesses(owners, index, excluded, *, aliases=False):
    """Resolve just nominated positions via the immutable indexed prefix, with no fallback."""
    arrays = {
        name: np.load(STORE / f"{name}.npy", mmap_mode="r")
        for name in ("key", "key_rows", "ik14", "smiles_off", "smiles_heap")
    }
    st = SimpleNamespace(**vars(index), **arrays)
    store = MetricKeys()
    finder = KeyIndex(store.root)
    n, table = finder.open(store.generation())
    require(table is not None and n, "no immutable key index")
    values = np.memmap(store.root / "key.bin", store.DTYPE, "r", shape=(n,))
    out = {}
    for owner in owners:
        k = owner["truth_key"].encode()
        group_size, sparse, direct = nominations(
            st, parse_formula(owner["formula"]), [k, owner["truth_ik14"].encode()], aliases=aliases
        )
        source = [i for i in direct if i not in excluded]
        exact = [i for i in sparse if i not in excluded]
        cached = []
        if source:
            strings = [
                st.smiles_heap[st.smiles_off[i] : st.smiles_off[i + 1]].tobytes().decode() for i in source
            ]
            query, pos = finder.lookup(table, strings)
            cached = [source[i] for i in query[values[pos] == k]]
        out[owner["uid"]] = dict(
            group_size=group_size, sparse=exact, direct=source, cached=cached, canonical=bool(cached or exact)
        )
        if aliases:
            details = out[owner["uid"]]
            details["unresolved_source_rows"] = len(details.pop("direct"))
            details["indexed"] = len(query) if source else 0
    return out


def alias_audit():
    previous = json.loads(
        checked(
            OUT / "keys.json", "b10ab03da85e055e7ab4d54348ab73272dcd1ae9a05a5fb90c8d21862368b8fd"
        ).read_bytes()
    )
    remaining = [uid for uid, entry in previous["witnesses"].items() if not entry["canonical"]]
    owners = pl.read_parquet(
        checked(OWNERS, OWNER_SHA), columns=["uid", "formula", "truth_key", "truth_ik14"]
    ).filter(pl.col("uid").is_in(remaining))
    require(len(owners) == len(remaining) == 1, "unexpected unresolved cohort")
    base = Catalogue.load()
    index = SimpleNamespace(
        group_mass=base.mass,
        group_off=base.offsets,
        group_formula=np.load(STORE / "group_formula.npy", mmap_mode="r"),
    )
    return witnesses(owners.iter_rows(named=True), index, set(base.removed), aliases=True)


def audit():
    bags, issued, digest = issue()
    require(digest == PROPOSALS, "different calibration arm")
    previous = json.loads(checked(OUT / "report.json", REPORT).read_bytes())
    require(previous["inputs"]["proposal_sha256"] == digest, "changed proposal digest")
    cohort = set(previous["recovery"]["joint_oracle"])
    proposals = {
        b.molecule_id: (
            hypotheses(b),
            extended(b, issued[b.molecule_id]),
            extended(b, issued[b.molecule_id], True),
        )
        for b in bags
    }
    owners = pl.read_parquet(
        checked(OWNERS, OWNER_SHA),
        columns=[
            "uid",
            "cell",
            "truth_key",
            "truth_ik14",
            "formula",
            "rows_alt",
            "declared_formula",
            "alt_formula",
            "final_hit",
        ],
    ).filter(pl.col("cell") != "extra")
    require(
        len(owners) == len(proposals) == 845 and {opaque(u) for u in owners["uid"]} == proposals.keys(),
        "wrong roster",
    )
    base = Catalogue.load()
    index = SimpleNamespace(
        group_mass=base.mass,
        group_off=base.offsets,
        group_formula=np.load(STORE / "group_formula.npy", mmap_mode="r"),
    )
    result = {
        "prior_proposal_sha256": digest,
        "existing_union": 0,
        "sensor_extra": 0,
        "mirror_extra": 0,
        "sensor_new": {},
        "mirror_new": {},
    }
    for row in owners.iter_rows(named=True):
        original, new, mirrored = proposals[opaque(row["uid"])]
        ref = window(index, original, 20, base.removed)[0]
        result["existing_union"] += ref
        alt = [x for x in original if x.is_alt]
        require(window(index, alt, 20, base.removed)[0] == row["rows_alt"], "changed alternate exposure")
        atoms = parse_formula(row["formula"])
        formula = Target([(formula_mass(atoms), formula_vector(atoms))], [])
        for name, extra in (("sensor", new), ("mirror", mirrored)):
            if not extra:
                continue
            result[name + "_extra"] += window(index, [*original, *extra], 20, base.removed)[0] - ref
            if row["declared_formula"] or row["alt_formula"]:
                continue
            hits = [h.hyp_type for h in extra if formula.eligible(h)]
            if hits:
                result[name + "_new"][row["uid"]] = hits
    targeted = owners.filter(pl.col("uid").is_in(sorted(cohort)))
    require(len(targeted) == len(cohort) and not targeted["final_hit"].any(), "wrong oracle subset")
    result["witnesses"] = witnesses(targeted.iter_rows(named=True), index, set(base.removed))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aliases", action="store_true")
    args = parser.parse_args()
    with Scope() as scope:
        report = alias_audit() if args.aliases else audit()
        with (OUT / ("aliases.json" if args.aliases else "keys.json")).open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))
    print(process(), scope.report())
