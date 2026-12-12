"""Chemistry contact veto for an isolated GNPS diagnostic. No protected evaluation allowed.

Use the entire pre-draw source frame, never a selected evaluation query.
This does not perform transitive closure through arbitrary analogs or
approve any spectrum. Only the opaque exclusion may go to copy custody.
"""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from scripts.discovery import external_prior_family as relation
from scripts.discovery import multiplex_custody as transfer
from scripts.discovery import prospective_capacity as capacity
from scripts.discovery import prospective_custody as custody
from scripts.discovery import prospective_export as issuer
from scripts.discovery import prospective_families as families
from scripts.discovery import prospective_inventory as inventory
from scripts.discovery import prospective_policy_cover as policy
from scripts.discovery.prospective_frame import require, sha
from scripts.v33 import masked_policy

SOURCE = "cab12dfa3a7eb7553ca3bb01706f5f540308b4b97777b28e373e985270ef55d2"
OPAQUE = "9acac67a126bd932b38c13783831b4ae4a16eec5a790d9d76bf94ceb8b5e8a95"
OUTPUT = Path("data/tmp/discovery_prospective_transfer_guard_20261212")
ROOT = OUTPUT / "chemistry"


def incoming():
    relation.verify()
    doc = json.loads(custody.bound(transfer.HARD / "receipt.json", SOURCE))
    require(doc["scope"] == transfer.schema(), "changed upstream hard veto")
    group = np.load(BytesIO(custody.bound(transfer.HARD / "group.npy", doc["group"])), allow_pickle=False)
    denied = np.load(BytesIO(custody.bound(transfer.HARD / "veto.npy", doc["veto"])), allow_pickle=False)
    require(
        group.shape == denied.shape == (relation.base.SIZE - custody.N,)
        and group.dtype == np.int32
        and denied.dtype == bool
        and np.array_equal(group < 0, denied),
        "wrong suffix axis",
    )
    return group


def controls(table):
    # This approved cover predates every secondary assignment and vetoes all
    # eligible raw controls. Add historical roles without selecting a study.
    mask = np.load(BytesIO(custody.bound(policy.INFERENCE, OPAQUE)), allow_pickle=False)
    source = issuer.roles()
    raw = np.unique(source["owner"])
    require(mask.shape == (len(table),) and mask.dtype == bool and mask[raw].all(), "incomplete control veto")
    mask |= capacity.history(table)
    mask[: custody.N] |= source["historical"]
    return mask, raw


def physical_views(raw):
    """All catalogued drawings of the entire observable control frame, plus unresolved skeleton peers."""
    cat = inventory.catalogue
    frame, skeleton, _ = inventory.identity(dict(parent=raw))
    grid = cat._read("skel")
    rows = masked_policy.skeleton_candidates(grid, np.unique(skeleton))
    keys, _, _ = cat._keys(rows)
    matches = np.isin(keys, frame["key"].to_numpy().astype("S14")) | (keys == b"")
    selected = rows[matches]
    path = cat.ISO / "fp.npy"
    table = np.load(path, mmap_mode="r", allow_pickle=False)
    require(
        table.shape == (90821723, 32) and table.dtype == np.uint64 and not path.is_symlink(),
        "bad physical fingerprint index",
    )
    bits = table[selected]
    require(bits.any(axis=1).all(), "unresolved alternative fingerprint")
    pin = hashlib.sha256(selected.tobytes() + bits.tobytes()).hexdigest()
    return bits, dict(candidates=len(rows), views=len(bits), unknown=int((keys == b"").sum()), pin=pin)


def scaffold_contacts(core, blocked):
    require(len(core) == len(blocked) and not core.null_count(), "unresolved scaffold")
    literal = core.to_numpy() != ""
    code = core.cast(pl.Categorical).to_physical().to_numpy()
    return literal & families.touches(code, literal & blocked)


def close_direct(group, known, hit_positions):
    """Seal all hard identities of a direct hit, without propagating via another analog."""
    require(len(group) == len(known) and np.all(group[hit_positions] >= 0), "outside active cohort")
    blocked = known | (group < 0)
    blocked[hit_positions] = True
    return families.touches(group, blocked)


def provenance():
    return dict(
        schema="casmi.transfer.direct.v1",
        role="transfer_custody_only",
        upstream=SOURCE,
        scope=OPAQUE,
        roles=issuer.ROLES,
        code={
            m.__name__: sha(m.__file__)
            for m in (relation, transfer, inventory, inventory.catalogue, masked_policy, capacity)
        },
        producer=sha(__file__),
        allow_training=False,
        allow_promotion=False,
        allow_evaluation=False,
        needs_physical_veto=True,
        transitive_morgan=False,
    )


def publish(scope):
    require(not ROOT.exists(), "existing direct chemistry release")
    before = provenance()
    group = incoming()
    table = relation.base.owners()
    names = table["smiles"]
    blocked, raw = controls(table)
    core = relation.base.scaffolds(names)
    shared = scaffold_contacts(core, blocked)[custody.N :]
    restricted = close_direct(group, shared, np.empty(0, np.int64))
    left = np.flatnonzero(~restricted)
    print("Scaffold", len(group), len(left), int(blocked.sum()), usage.process(), flush=True)
    extra, addresses = physical_views(raw)
    reference = relation.cohort._bits(names.gather(np.flatnonzero(blocked)))
    suffix = relation.cohort._bits(names.gather(left + custody.N))
    print("Morgan", len(reference), len(extra), len(suffix), usage.process(), flush=True)
    detected, work = relation.hits(suffix, np.concatenate((reference, extra)))
    deny = close_direct(group, restricted, left[detected])
    require(deny[restricted].all() and not np.isin(group[~deny], group[deny]).any(), "unclosed veto")
    measured = relation.base.roster()["mol_id"].to_numpy().astype(np.int64) - custody.N
    owners = measured[~deny[measured]]
    counts = dict(
        owners=len(np.unique(owners)),
        scans=len(owners),
        suffix_denied=int(deny.sum()),
        groups=len(np.unique(group[~deny])),
    )
    require(before == provenance(), "method drift")
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as d:
        stage = Path(d) / "chemistry"
        stage.mkdir()
        np.save(stage / "veto.npy", deny, allow_pickle=False)
        doc = dict(
            inputs=before,
            veto=sha(stage / "veto.npy"),
            counts=counts,
            work=work,
            alternates=addresses,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print(counts, work, sha(ROOT / "receipt.json"), doc["veto"])


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
