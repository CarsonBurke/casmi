"""Join the exact answer only after authenticating the already-frozen menus."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem, usage
from casmi.structure.graph import graph_cache
from scripts.discovery import deployment_answers as labels
from scripts.discovery import deployment_catalogue as catalogue
from scripts.discovery import deployment_census as census
from scripts.discovery import deployment_eligible as release
from scripts.discovery import deployment_inputs as reader
from scripts.discovery import deployment_issue as issue
from scripts.discovery import deployment_menu as menu
from scripts.discovery import deployment_menu_projection as menu_input
from scripts.discovery import deployment_pack as pack
from scripts.discovery import external_prior as base
from scripts.discovery.prospective_frame import require, sha

MEASUREMENTS = "be6359094405c27af3418b9dc54881430590cbd4d17a34b97422ad6c486497a3"
PROVENANCE = "19fa555b3bf58f1601cccbb7df326f947a6dd3da9f078b2b2217a9fad3320769"
MENU = "aa8197f345cb8ff3d6c4d142c5d3a51ba0090b3d161f625d1cf1996498b231fe"
PERMITTED_COLD = 3570


def begin():
    require(
        all(type(x) is str and len(x) == 64 for x in (MEASUREMENTS, PROVENANCE, MENU)),
        "no frozen deployment issue",
    )
    source = json.loads(reader.read(reader.ROOT / "receipt.json", MEASUREMENTS))
    check = json.loads(reader.read(menu.ROOT / "receipt.json", MENU))
    n, scans, _ = source["geometry"]
    roster = reader.OFFSET + np.arange(n, dtype=np.uint32)
    binding = check["binding"]
    pin = binding["observations"]
    sample = json.loads(reader.read(menu_input.ROOT / "receipt.json", pin))
    require(
        source["policy"] == reader.ROLE
        and source["capacity"] == issue.CAPACITY
        and source["issue"] == sha(issue.__file__)
        and source["reader"] == sha(reader.__file__)
        and sample["binding"] == menu_input.binding(MEASUREMENTS)
        and sample["files"]["owners"] == base.digest(roster)
        and binding == menu.binding(pin, binding["tape"], roster)
        and sha(menu.ROOT / "menu.npz") == check["sha256"],
        "different anonymous decisions",
    )
    path = reader.ROOT.parent / "provenance"
    trace = json.loads(reader.read(path / "receipt.json", PROVENANCE))
    require(
        trace["role"] == "custody"
        and not trace["allow_training"]
        and trace["capacity"] == issue.CAPACITY
        and trace["measurements"] == MEASUREMENTS
        and trace["producer"] == sha(pack.__file__),
        "wrong source proof",
    )
    origin = pl.read_parquet(census.cap.multiplex.file(path / "origin.parquet", trace["origin"]))
    selected, table, keys, vectors, groups, proof = release.stage()
    require(
        proof == trace["binding"]
        and source["extra"] == release.EXTENDED
        and source["polarity"] == release.SIGN,
        "changed approved identity or origin",
    )
    order, offsets, parent, formula = pack.layout(
        selected["scan"].to_numpy(), selected["mol_id"].to_numpy(), keys, vectors, groups
    )
    require(
        len(origin) == scans
        and len(parent) == n
        and base.digest(parent) == trace["owners"]
        and selected[order].equals(origin.select(selected.columns))
        and source["files"]["formula"] == base.digest(formula)
        and source["files"]["owner_offsets"] == base.digest(offsets),
        "changed physical projection",
    )
    return roster, table[parent], origin, offsets, formula, groups[parent]


def drawings(selected):
    names = selected["smiles"]
    key = chem._held_keys(names)
    require((key != b"").all() and len(np.unique(key)) == len(names), "invalid owner identity")
    skel, missing = census.cap.family.skeleton.certificates(names)
    require(not len(missing) and (skel > 0).all(), "missing physical certificate")
    graph = graph_cache()
    found = names.to_frame().join(
        graph.found(names), on="smiles", how="left", maintain_order="left", validate="m:1"
    )["row"]
    require(found.null_count() == 0, "unavailable graph row")
    row = found.to_numpy().astype(np.int64)
    cache = base.ValueStore(base.CACHE / "np_score_rdkit", {"np_score": pl.Float64})
    natural = (
        names.to_frame()
        .join(cache.get(names), on="smiles", how="left", maintain_order="left", validate="m:1")["np_score"]
        .to_numpy()
    )
    return key, row, skel, names.to_numpy().astype("S"), natural


def prepare(scope):
    ids, table, origin, starts, formula, component = begin()
    labels_key, row, skel, text, natural = drawings(table)
    sid, offsets, addresses, stats = catalogue.resolve(labels_key, skel, formula, PERMITTED_COLD)
    require(
        np.array_equal(
            formula, census.cap.eligible_formula(table["formula"].to_numpy(), table["charge"].to_numpy())[0]
        ),
        "changed declared formula",
    )
    _, groups = np.unique(component, return_inverse=True)
    arrays = dict(
        owners=ids,
        keys=labels_key,
        smiles=text,
        sid=sid,
        graph=row,
        skeleton=skel,
        component=groups.astype(np.int32),
        np_score=natural,
        formula=formula,
        alias_offsets=offsets,
        alias_sid=addresses,
        owner_offsets=starts,
        scan=origin["scan"].to_numpy(),
        source_owner=origin["mol_id"].to_numpy(),
        spec_id=origin["spec_id"].to_numpy(),
        lib_id=origin["lib_id"].to_numpy(),
        domain_id=origin["domain_id"].to_numpy(),
    )
    shape = len(ids), len(origin), len(addresses), text.dtype.itemsize
    vocab = labels.layout(*shape)
    require(vocab.keys() == arrays.keys(), "missing provenance")
    for k, (t, dim) in vocab.items():
        require(arrays[k].dtype == np.dtype(t) and arrays[k].shape == dim, "unexpected column " + k)
    proof = dict(
        policy=labels.ROLE,
        schema=labels.SCHEMA,
        measurements=MEASUREMENTS,
        provenance=PROVENANCE,
        menu=MENU,
        capacity=issue.CAPACITY,
        reader=sha(labels.__file__),
        issuer=sha(__file__),
        catalogue=sha(catalogue.__file__),
        keys=catalogue.KEYS,
        axes=catalogue.catalogue.PINS,
        graph=graph_cache().root.name,
        available_np=int(np.isfinite(natural).sum()),
        geometry=shape,
        witnesses=stats,
        process=usage.process(),
        cost=scope.report(),
    )
    return arrays, proof


def publish(scope):
    root = labels.ROOT
    require(not root.exists() and not root.is_symlink(), "already released")
    arrays, proof = prepare(scope)
    with TemporaryDirectory(dir=root.parent) as d:
        path = Path(d).resolve().relative_to(Path.cwd()) / "issue"
        path.mkdir()
        proof["files"] = {name: pack.write(path / name, data) for name, data in arrays.items()}
        pin = pack.record(path, proof)
        labels._open(path, pin, MEASUREMENTS, MENU)
        path.rename(root)
    print(pin, proof["witnesses"], proof["geometry"], usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as budget:
        publish(budget)
    print(budget.report())
