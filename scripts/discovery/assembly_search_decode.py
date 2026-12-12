"""Render the signed distal route ledgers without recomputing or reordering a single score."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.assembly_search import DEPTH, weave
from scripts.discovery.assembly_search_run import ARMS, DEST, LOCKS, PROFILE, PURE, ROOT, source_hashes
from scripts.discovery.assembly_union import LIMIT
from scripts.discovery.assembly_union_run import signed_inputs
from scripts.discovery.cross_source_grammar import INDEX, TABLES
from scripts.discovery.cross_source_index import SITES, verify
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_search import Policy
from scripts.discovery.far_panel_replay import RELEASE, load
from scripts.discovery.far_proposer import INDEX_SHA, product
from scripts.discovery.far_proposer_contacts import subset
from scripts.discovery.far_proposer_grammar import BASE, load_index, require, sha
from scripts.discovery.far_proposer_stress import eligible, partner
from scripts.discovery.ring_assembly import ring_product

TRACE = "b3e74c476a576192356bad2e04cfe23c023585a66df7b53b22f6c6660c63b1c6"
OUTPUT = ROOT / "decoded"
FIELDS = ("new_parent", "new_mixed", "pure")


def replay():
    path = DEST / "issue.json"
    require(sha(path) == TRACE, "unfrozen route ledger")
    doc = json.loads(path.read_bytes())
    require(
        doc["code"] == source_hashes()
        and doc["components"] == LOCKS
        and doc["release"] == RELEASE
        and doc["profile"] == PROFILE,
        "changed search",
    )
    prior, _ = signed_inputs()
    frames = {}
    for arm in ARMS:
        path = DEST / f"{arm}.parquet"
        require(sha(path) == doc["arms"][arm]["file"], "changed response")
        rows = frames[arm] = pl.read_parquet(path)
        require(rows["molecule_id"].equals(prior[arm]["molecule_id"]), "wrong roster")
    return frames, doc


def render(measured, mixed, spec, rows, actions):
    """Only projected drawings and the immutable arm-specific codes. No ranking inputs."""
    generated = spec.left + spec.right
    n = len(measured)
    result = []
    for (left, rings, extras), codes in zip(
        rows.select("codes_new_bridge", "codes_ring", "codes_new_mixed").iter_rows(), actions, strict=True
    ):
        bridge = [product(measured[code // n], measured[code % n]) for code in left]
        cyclic = []
        for code in rings:
            a, b = divmod(code >> 24, n)
            x, y = divmod(code & 0xFFFFFF, 4096)
            cyclic.append(ring_product(measured[a], x, measured[b], y))
        direct = [product(mixed[code // len(generated)], generated[code % len(generated)]) for code in extras]
        pure = [spec.write(code) if code >= 0 else None for code in codes]
        offer = []
        for values in (weave(bridge, cyclic), direct, pure):
            require(len(values) <= DEPTH, "overextended beam")
            offer.append(values + [None] * (DEPTH - len(values)))
        result.append(offer)
    frame = rows.select("molecule_id").hstack(
        pl.DataFrame(result, schema={k: pl.List(pl.String) for k in FIELDS}, orient="row")
    )
    for k in FIELDS:
        require(frame[k].list.head(LIMIT).equals(rows[k]), f"{k} prefix mismatch")
    return frame


def main():
    scope = usage.Scope()
    require(not OUTPUT.exists(), "new release required")
    frames, doc = replay()
    roster = frames["query"]["molecule_id"]
    roles = eligible(roster, load("fit/owners.parquet")["molecule_id"])[0]["matched"]
    masks, fold = np.unique(roles, axis=0, return_inverse=True)
    verify(INDEX)
    with np.load(SITES) as z:
        spec = Policy([pl.read_parquet(INDEX / k) for k in TABLES], z)
    table = load_index(BASE, INDEX_SHA)
    contacts = partner()
    extra, bits = expanded()
    actions = {}
    groups = {k: [] for k in ARMS}
    for arm in ARMS:
        with np.load(PURE / f"{arm}.npz") as z:
            actions[arm] = z["ids"][:, :DEPTH]
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        root = Path(scratch)
        for idx, (keep, reference) in enumerate(zip(masks, doc["groups"], strict=True)):
            dictionaries = []
            for data, labels, name in ((table, contacts, "base.arrow"), (extra, bits, "mixed.arrow")):
                projected = subset(data, labels, keep).drop("skeleton")
                projected.write_ipc(root / name)
                require(sha(root / name) == reference["fit"][name], "unverified projection")
                dictionaries.append(projected["drawing"].to_list())
            for arm in ARMS:
                active = fold == idx
                codes = actions[arm][active]
                np.save(root / "codes.npy", codes)
                require(sha(root / "codes.npy") == reference[arm]["actions"], "changed primitive search")
                rows = frames[arm].filter(pl.Series(active))
                groups[arm].append(render(*dictionaries, spec, rows, codes))
        stage = root / "sealed"
        stage.mkdir()
        outputs = {}
        for arm, rows in groups.items():
            out = pl.concat(rows).sort("molecule_id")
            require(out["molecule_id"].equals(roster), "incomplete")
            path = stage / f"{arm}.parquet"
            out.write_parquet(path, metadata={"trace": TRACE, "release": RELEASE, "arm": arm})
            outputs[arm] = {
                "file": sha(path),
                "counts": {k: int(out[k].explode(empty_as_null=False).count()) for k in FIELDS},
            }
        info = {
            "trace": TRACE,
            "release": RELEASE,
            "depth": DEPTH,
            "views": len(masks),
            "script": sha(Path(__file__)),
            "arms": outputs,
            "process": usage.process(),
            "usage": scope.report(),
        }
        receipt.write(stage / "issue.json", info)
        stage.rename(OUTPUT)
    print(sha(OUTPUT / "issue.json"), info)


if __name__ == "__main__":
    main()
