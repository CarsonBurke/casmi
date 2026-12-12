"""Opaque custody glue and aggregate opportunity in the public acquisition store."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.structure.graph import graph_cache
from scripts.discovery import deployment_capacity as cap
from scripts.discovery import deployment_recordings as recordings
from scripts.discovery import external_prior as base
from scripts.discovery.prospective_frame import require, sha

OUTPUT = cap.ROOT / "capacity.json"
GUARD = Path("data/tmp/discovery_prospective_b4_guard_20261212")
CONTROL = "697eb791f518c695c9c74f45829adccccd25c85b27f56ba09d16a6ee6e7e897b"
RECORDS = "9f75b4b90b1af7f335684bb2f2a1a2df8e47ffb5737b4e78f844c2cadcd9d6f6"


def check_recordings():
    root = recordings.ROOT
    proof = json.loads(cap.multiplex.file(root / "receipt.json", RECORDS).read_text())
    require(
        proof["schema"] == "casmi.public.recordings.v1"
        and proof["role"] == "custody"
        and not proof["allow_training"]
        and proof["scans"] == base.N
        and proof["owners"] == base.SIZE
        and proof["producer"] == sha(recordings.__file__)
        and proof["code"][cap.__name__] == sha(cap.__file__)
        and proof["rules"] == recordings.RULES,
        "incompatible recording closure",
    )
    return np.load(cap.multiplex.file(root / "components.npy", proof["output"]), allow_pickle=False)


def custody():
    root = GUARD / "release"
    require(type(CONTROL) is str and len(CONTROL) == 64, "no custody authority")
    proof = json.loads(cap.multiplex.file(root / "receipt.json", CONTROL).read_text())
    require(
        proof["binding"]["upstream"] == RECORDS
        and proof["binding"]["all_raw_untagged"]
        and all(
            proof["binding"][k] is False for k in ("allow_training", "allow_evaluation", "allow_promotion")
        ),
        "guard is not a custody-only veto",
    )
    mask = np.load(cap.multiplex.file(root / "veto.npy", proof["veto"]), allow_pickle=False)
    require(mask.dtype == bool and mask.shape == (base.SIZE,), "wrong recording guard shape")
    return mask


def unambiguous(keys, components):
    # A public recording cannot teach two different answers even if one
    # of those drawings was disqualified for another reason.
    return ~cap.graph.touches(components, keys != keys[components])


def stage():
    proof = cap.public_sources()
    physical = check_recordings()
    control = custody()
    table, _, keys, formula, groups, final, passed, report = cap.stage(control, physical)
    require(np.array_equal(control, final), "custodian omitted an identity or recording contact")
    ok = unambiguous(keys, physical)
    positions = passed["mol_id"].to_numpy()
    report["unique_assignment"] = cap.counts(positions, ok, keys, formula)
    selected = passed.filter(pl.Series(ok[positions]))
    ids = selected["mol_id"].to_numpy()
    require(
        len(ids) and not control[ids].any() and not np.isin(groups[ids], groups[control]).any(),
        "custody or admissibility violation",
    )
    current = np.unique(ids)
    graph = graph_cache().found(table["smiles"].gather(current))
    report["graphs_missing"] = int((~table["smiles"].gather(current).is_in(graph["smiles"].implode())).sum())
    _, first = np.unique(keys[ids], return_index=True)
    core = current if len(current) == len(first) else ids[first]
    require(len(np.unique(keys[core])) == len(core), "ambiguous metric owner")
    report["components_admissible"] = len(np.unique(groups[core]))
    report["projection"] = base.digest(np.column_stack((selected["scan"].to_numpy(), ids)))
    binding = dict(
        sources=proof,
        axis={str(k): v for k, v in cap.AXIS.items()},
        control=CONTROL,
        recordings=RECORDS,
        producer=sha(__file__),
    )
    return selected, table, keys, formula, groups, report, binding


def execute(scope):
    require(not OUTPUT.exists(), "capacity already measured")
    rows, _, keys, formula, _, report, proof = stage()
    print(report, flush=True)
    quote = cap.pricing(keys, formula, rows)
    doc = dict(
        binding=proof,
        counts=report,
        pricing=quote,
        role="deployment_capacity",
        allow_training=False,
        allow_evaluation=False,
        allow_promotion=False,
        process=usage.process(),
        cost=scope.report(),
    )
    with OUTPUT.open("x") as f:
        f.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    print(sha(OUTPUT), quote["compositions"], quote["geometry"], usage.process(), flush=True)


if __name__ == "__main__":
    with usage.Scope() as budget:
        execute(budget)
    print(budget.report())
