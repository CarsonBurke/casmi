"""Answer-side control availability. No fresh receiver assignment or inferred candidate lists."""

from __future__ import annotations

import json
from io import BytesIO

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.e2s.isomers import formula_keys
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from casmi.structure.skeleton import check_skeleton
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery.prospective_frame import require, sha
from scripts.v33.masked_policy import skeleton_candidates

CAPACITY = "faac7bc0520cba98f7786bb9bf96c7a41573932aa0f059f8a986141d2ed8164c"
PINS = {
    "flags": "c73c5272175a52d0c54cd4ef1e6ff79a2b324b8e2c691e314b09fc081cebe495",
    "key": "d204ca11b00ae1a9c3cc28bc83a15c5fffaa2189909c7d75df723ce31465fbab",
    "key_rows": "cd28c334c66aaee5fda2f214fc7b3b32fee6853fecd2b747e1bf54a097952685",
}
OUT = capacity.ROOT / "inventory.json"
PROJECTION = capacity.ROOT / "inventory.npz"


def remaining():
    doc = json.loads(custody.bound(capacity.OUT, CAPACITY))
    require(doc["producer"] == sha(capacity.__file__), "different control eligibility")
    with np.load(BytesIO(custody.bound(capacity.PROJECTION, doc["projection"]))) as x:
        data = dict(x)
    take = capacity.remaining(data)
    return {name: value[take] for name, value in data.items()}


def identity(data):
    owners, rev = np.unique(data["parent"], return_inverse=True)
    require(sha(custody.STRUCTURES) == custody.PINS[custody.STRUCTURES], "unknown identity source")
    selected = (
        pl.scan_parquet(custody.STRUCTURES)
        .filter(pl.col("mol_id").is_in(pl.Series(owners).implode()))
        .select("mol_id", "key", "smiles", "formula", "mass")
        .collect()
        .sort("mol_id")
    )
    require(np.array_equal(owners, selected["mol_id"].to_numpy()), "wrong eligible axis")
    store = DigestStore()
    store.check()
    graph = selected.join(
        graph_cache().found(selected["smiles"]),
        on="smiles",
        how="left",
        maintain_order="left",
        validate="m:1",
    )
    ids = graph["row"].cast(pl.Int64).fill_null(-1).to_numpy()
    require((ids >= 0).all() and (ids < len(store)).all(), "unresolved structure")
    skeleton = store.skeleton[ids]
    require((skeleton > 0).all(), "unresolved skeleton")
    return graph.select("key", "formula", "mass"), skeleton, rev


def group_ids(formulas):
    words, slots = np.unique(formulas, return_inverse=True)
    values = np.stack([chem.formula_vector(chem.parse_formula(word)) for word in words])
    key, index, table = map(catalogue._read, ["formula_key", "formula_group", "group_formula"])
    code = formula_keys(values)
    where = np.minimum(np.searchsorted(key, code), len(key) - 1)
    g = index[where].astype(np.int64)
    hit = (key[where] == code) & (values == table[g]).all(axis=1)
    return np.where(hit, g, -1)[slots]


def witnesses(
    keys, groups, query_skeleton, physical_keys, physical_groups, physical_skeleton, representative, flags
):
    """Conserve possible misses whenever an unkeyed skeleton relative remains."""
    n = len(keys)
    require(len(np.unique(keys)) == n and (keys != b"").all(), "duplicate or unknown metric identity")
    order = np.argsort(keys)
    ix = order[np.minimum(np.searchsorted(keys[order], physical_keys), n - 1)]
    hit = (keys[ix] == physical_keys) & (physical_keys != b"")
    require(np.array_equal(query_skeleton[ix[hit]], physical_skeleton[hit]), "non-congruent key")
    where = ix[hit]
    where_rep = ix[hit & representative]
    where_exact_group = ix[hit & representative & (groups[ix] == physical_groups)]
    support = np.bincount(where, minlength=n) > 0
    no_key = physical_keys == b""
    unresolved = np.isin(query_skeleton, np.unique(physical_skeleton[no_key]))
    clear_absent = ~(support | unresolved)
    labels = np.zeros(n, dtype=np.uint8)
    np.bitwise_or.at(labels, where, flags[hit])
    return dict(
        indexed=support,
        represented=np.bincount(where_rep, minlength=n) > 0,
        own_formula_rep=np.bincount(where_exact_group, minlength=n) > 0,
        formula=groups >= 0,
        absent=clear_absent,
        unresolved=unresolved & ~support,
        unknown_alias=unresolved,
        np_member=(labels & 6) > 0,
        pubchem=(labels & 1) > 0,
        literature=(labels & 8) > 0,
    )


def lookup(data):
    require(sha(catalogue.ISO / "meta.json") == catalogue.META, "wrong catalogue")
    check_skeleton(json.loads((catalogue.ISO / "meta.json").read_bytes())["skeleton"], "isomers")
    for name, pin in PINS.items():
        require(sha(catalogue.ISO / (name + ".npy")) == pin, "wrong isomer flags")
    selected, skeleton, rev = identity(data)
    groups = group_ids(selected["formula"].to_numpy())
    db = catalogue._read("skel")
    rows = skeleton_candidates(db, np.unique(skeleton))
    narrow = db[rows]
    del db
    require(np.array_equal(narrow, DigestStore().skeleton[rows]), "wrong catalogue skeleton axis")
    off, rep = map(catalogue._read, ["group_off", "group_rep"])
    rg = off.searchsorted(rows, side="right") - 1
    representative = rows < off[rg] + rep[rg]
    chunks = []
    cold = sparse = 0
    for i, part in enumerate(np.array_split(rows, 8)):
        keys, stored, unknown = catalogue._keys(part)
        chunks.append(keys)
        cold += unknown
        sparse += stored
        if i == 0:
            print("Metric profile", len(part), stored, unknown, usage.process(), flush=True)
    words = np.concatenate(chunks)
    labels = witnesses(
        selected["key"].to_numpy().astype("S14"),
        groups,
        skeleton,
        words,
        rg,
        narrow,
        representative,
        catalogue._read("flags")[rows],
    )
    labels["mass"] = selected["mass"].to_numpy()
    return {k: v[rev] for k, v in labels.items()}, dict(
        owners=len(skeleton),
        physical_candidates=len(rows),
        sparse=sparse,
        cold=cold,
        empty=int((words == b"").sum()),
    )


def strata(data, fields):
    def count(mask):
        def support(z):
            return dict(
                groups=int(z.sum()),
                families=len(np.unique(data["family"][z])),
                independent=capacity.matching(data["family"][z], data["formula"][z]),
            )

        return {
            "all": support(mask),
            **{k: support(mask & v) for k, v in fields.items() if k != "mass"},
            "heavy": support(mask & (fields["mass"] >= 550)),
            "novel_absent": support(mask & fields["absent"] & data["novel_exposed"]),
            "novel_np_member": support(mask & fields["np_member"] & data["novel_exposed"]),
            "supported_np_member": support(mask & fields["np_member"] & (data["supported"] > 0)),
            "other_source_np_member": support(mask & fields["np_member"] & data["supported_extra"]),
        }

    return {
        label: dict(
            all=count(ix),
            np_like=count(ix & (data["np_score"] > 0)),
            np_high=count(ix & (data["np_score"] >= 1)),
        )
        for label, ix in capacity.scopes(data)
    }


def run(scope):
    require(not OUT.exists() and not PROJECTION.exists(), "inventory exists")
    data = remaining()
    labels, stats = lookup(data)
    report = strata(data, labels)
    np.savez(PROJECTION, **labels)
    doc = dict(
        schema="casmi.raw.inventory.v1",
        producer=sha(__file__),
        source=CAPACITY,
        physical=sha(PROJECTION),
        pins=PINS,
        method=sha(catalogue.__file__),
        summary=report,
        stats=stats,
        process=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    OUT.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
    print("Inventory", sha(OUT), stats, flush=True)
    for name, cells in report.items():
        print(name, {k: v["families"] for k, v in cells["np_like"].items()})


if __name__ == "__main__":
    with usage.Scope() as scope:
        run(scope)
    print(usage.process(), scope.report())
