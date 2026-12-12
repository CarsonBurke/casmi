"""Counterfactual single proton carrier at a contradictory acquisition mode.

The current signed development tape derives mode from carrier. The separately
reported original mode requires a fresh input contract and is diagnostic only.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import polars as pl

from casmi.chem import parse_adduct
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import precursor_transfer as transfer
from scripts.v33.precursor_misses import unsupported
from scripts.v33.precursor_support import contains_any, db_union, issue_registered, merge, size

FLIP = {"[M+H]+": "[M-H]-", "[M-H]-": "[M+H]+"}


def matched(scans):
    """Match the trigger on source instrument and carrier without reading labels."""
    rows = (
        scans.filter(pl.col("adduct").is_in(list(FLIP)))
        .select("scan_id", "mol_id", "adduct", "domain", "precursor_mz", "mode")
        .sort("scan_id")
    )
    candidates = defaultdict(list)
    conflicts = []
    for sid, owner, name, domain, mz, mode in rows.iter_rows():
        if parse_adduct(name).mode == mode.lower():
            candidates[name, domain].append((sid, owner, mz))
        else:
            conflicts.append((sid, owner, name, domain, mz))
    use = {}
    taken = set()
    for sid, owner, name, domain, mz in conflicts:
        result = min(
            (
                (abs(mz - other_mz), other)
                for other, mol, other_mz in candidates[name, domain]
                if mol != owner and other not in taken
            ),
            default=None,
        )
        if result is not None:
            use[sid] = result[1]
            taken.add(result[1])
    return len(conflicts), use


def training():
    panel, scans, selected, store, banned, counts = transfer.source()
    tape = transfer.issue(scans, store, banned)
    total, pairs = matched(scans)
    controls = set(pairs.values())
    require(set(pairs).isdisjoint(controls) and controls | set(pairs) <= set(tape), "wrong pair eligibility")
    for sid, name, mz in scans.select("scan_id", "adduct", "precursor_mz").iter_rows():
        if sid not in tape:
            continue
        _, adds = tape[sid]
        adds["matched"] = adds["mode"] if sid in pairs else ()
        adds["placebo"] = (
            transfer.interval(store, banned, parse_adduct(FLIP[name]).neutral_mass(mz))
            if sid in controls
            else ()
        )
    out = transfer.judge(panel, scans, selected, store, banned, tape)
    return {"counts": counts, "triggered": total, "matched": len(pairs), "epoch": out["epoch"]}


def original_modes():
    """Only the assigned scan ordinal, observed metadata and opaque owner ID are needed."""
    from scripts.v33.masked_policy import PANEL, opaque
    from scripts.v33.masked_replay import INPUTS, PINS, N

    cols = ["molecule_id", "adduct", "precursor_mz", "instrument_type"]
    signed = pl.read_parquet(
        checked(INPUTS / "test.parquet", PINS["test_sha256"]), columns=cols + ["ionization_mode"]
    )
    order = signed["molecule_id"].unique(maintain_order=True).to_list()
    allowed = set(order)
    queries = dict(pl.read_parquet("data/splits/queries.parquet", columns=["mol_id", "spectra"]).iter_rows())
    identifiers = pl.read_parquet(
        checked(Path("data/tmp/reach_vs_order_20261211/panel.parquet"), PANEL), columns=["uid"]
    )["uid"]
    mapping = {}
    for uid in identifiers:
        key = opaque(uid)
        if key in allowed:
            mol = int(uid.split(":")[1])
            require(key not in mapping and mol in queries, "invalid acquisition mapping")
            mapping[key] = mol, queries[mol]
    require(
        len(allowed) == N and allowed == mapping.keys(),
        "unrecognized source IDs",
    )
    assignments = [
        (i, opaque_id, mapping[opaque_id][0], sid)
        for i, opaque_id in enumerate(order)
        for sid in mapping[opaque_id][1]
    ]
    link = pl.DataFrame(assignments, schema=["ordinal", "molecule_id", "mol_id", "scan_id"], orient="row")
    source = (
        pl.scan_parquet("data/corpus/spectra_store/meta.parquet", row_index_name="scan_id")
        .filter(pl.col("scan_id").is_in(link["scan_id"].implode()), pl.col("n_peaks") > 0)
        .select(
            "scan_id", "mol_id", "adduct", "precursor_mz", pl.col("domain").alias("instrument_type"), "mode"
        )
        .collect()
    )
    table = link.join(source, on=["scan_id", "mol_id"], validate="1:1", maintain_order="left")
    require(table.select(cols).equals(signed.select(cols)), "different assigned acquisitions")
    return table.with_columns(signed["ionization_mode"])


def development():
    raw = original_modes()
    store, pairs, banned = issue_registered()
    extra = defaultdict(list)
    file_mismatches = source_mismatches = triggers = 0
    for uid, name, mz, sensor, current in raw.select(
        "molecule_id", "adduct", "precursor_mz", "mode", "ionization_mode"
    ).iter_rows():
        require(sensor.lower() in ("positive", "negative"), "unknown polarity")
        ad = parse_adduct(name)
        file_mismatches += ad.mode != current.lower()
        if ad.mode == sensor.lower():
            continue
        source_mismatches += 1
        if name in FLIP:
            extra[uid].extend(transfer.interval(store, banned, parse_adduct(FLIP[name]).neutral_mass(mz)))
            triggers += 1
    require(file_mismatches == 0, "signed mode contract changed")
    proposed = {uid: merge(w) for uid, w in extra.items()}
    baseline = {p.uid: db_union(p.ion) for p in pairs}
    costs = [size(merge(baseline[k] + w)) - size(baseline[k]) for k, w in proposed.items()]
    missed = unsupported((store, pairs, banned))
    hits = sum(contains_any(proposed.get(row["id"], ()), row["db_rows"]) for row in missed)
    return dict(
        signed_scans=len(raw),
        signed_mismatches=file_mismatches,
        source_mismatches=source_mismatches,
        eligible_triggers=triggers,
        triggered_owners=len(extra),
        source_new_rows=sum(costs),
        source_new_members=hits,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "development": development(),
                "training": training(),
                "allow_promotion": False,
                "usage": process(),
            }
        )
    )
