"""Private owner and candidate ancestry, independent of candidate predictions or rank."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.discovery import ion_transfer_ancestry as audit
from scripts.discovery import ion_transfer_policy as policy
from scripts.discovery.ion_transfer_sources import checked_source
from scripts.v33 import response_transfer_closure as closure
from scripts.v33 import response_transfer_forward as forward
from scripts.v34 import slate_inputs as grid

ROOT = grid.ROOT
PROJECTION = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
CLOSURE = "bca481eda0acbd4529cde20f48d0c1b62f16841e661265649d8fe3a1bc254a39"


def eligible(flags, *, formula):
    return ~np.logical_or.reduce(
        [v for group in flags for k, v in group.items() if formula or k != "formula"]
    )


def owner_mask(family, flags, formula, historical=False):
    return ~audit.closed_family(family, ~eligible(flags, formula=formula) | historical)


def challenge(owners, endpoints, pairs):
    q, a, b = pairs.T
    return owners[q] & endpoints[a] & endpoints[b]


def complete(flags, exact, fitted, unknown_formula, *, formula):
    """A resolved, disjoint heavy-atom certificate suffices to rule out identity."""
    if (fitted == 0).any():
        raise ValueError("uncertified fit skeleton")
    blocked = (exact == 0) | np.isin(exact, fitted)
    other = [{k: v for k, v in group.items() if k != "unresolved"} for group in flags]
    return eligible(other, formula=formula) & ~blocked & ~(unknown_formula & formula)


def certificates(names, keys):
    """Fill just the heavy-atom certificates missing from the drawn digest store."""
    drawn = audit.graph_ids(names)[1].copy()
    registered = forward.resolve_ik14_to_skel([keys.to_numpy().astype("S14")])[0]
    absent = drawn == 0
    # Unified admissions require a real drawn certificate even when the offered key has an alias.
    if absent.any():
        unique, inverse = np.unique(names.filter(absent).to_numpy(), return_inverse=True)
        drawn[absent] = closure.cached_skeletons(pl.Series("smiles", unique))[inverse]
    return drawn, registered, int(absent.sum())


def fitted_skeletons(names, keys):
    drawn = audit.graph_ids(names)[1].copy()
    registered = forward.resolve_ik14_to_skel([keys.to_numpy().astype("S14")])[0]
    absent = (drawn == 0) & (registered == 0)
    if absent.any():
        drawn[absent] = closure.cached_skeletons(names.filter(absent))
    require(((drawn > 0) | (registered > 0)).all(), "missing fitted skeleton")
    union = np.union1d(drawn, registered)
    return union[union != 0], drawn[absent], absent


def tally(fields):
    return {k: int(v.sum()) for k, v in fields.items()}


def run():
    for name in ("masks.npz", "ancestry.json", "certificates.npz"):
        if (ROOT / name).exists():
            raise FileExistsError(name)
    manifest = json.loads(grid.checked(ROOT / "receipt.json", PROJECTION).read_bytes())
    d, _ = grid.load(PROJECTION)
    for name, path in ((audit, audit.__file__), (policy, policy.__file__), (grid, grid.__file__)):
        checked_source(Path(path), manifest["sources"][Path(name.__file__).name])
    prev = json.loads(grid.checked(grid.TRANSFER / "receipt.json", grid.TRANSFER_SHA).read_bytes())
    with np.load(grid.checked(grid.TRANSFER / "judge.npz", prev["judge"]), allow_pickle=False) as f:
        fixed = dict(f)
    old = json.loads(grid.checked(grid.TRANSFER / "closure.json", CLOSURE).read_bytes())
    first = json.loads(grid.checked(grid.TRANSFER / "forward.json", old["audit"]).read_bytes())
    grid.checked(Path(closure.__file__), old["source"])
    grid.checked(Path(forward.__file__), first["code"])
    panel, rows, issued, menu, score, *_ = policy.direct()
    require(np.array_equal(score, fixed["score"]), "Direct changed")
    query, raw, md, index, family = audit.query_data(panel)
    require(np.array_equal(family, fixed["family"]), "families changed")
    # Existing chemistry checks reduce the two endpoints with OR. Self-pairs expose their
    # exact per-slot flags without changing those checks or selecting any candidate.
    slot = np.arange(len(rows))
    diag = np.column_stack((menu.owner, slot, slot))
    a = audit.measure(panel, rows, issued, diag)
    np.testing.assert_array_equal(d["scan_owner"], index)
    np.testing.assert_array_equal(d["supported"], a["valid"])
    np.testing.assert_array_equal(d["mol_rows"], a["rows"][:, 0])
    pairs = fixed["pairs"]
    response = list(a["candidate"].values())
    masks = {}
    for formula, suffix, paired in ((True, "", "strict"), (False, "_skeleton", "skeleton")):
        owners = owner_mask(family, a["query"].values(), formula, a["historical"])
        endpoints = eligible(response, formula=formula)
        np.testing.assert_array_equal(challenge(owners, endpoints, pairs), fixed[paired])
        masks["response_owner" + suffix] = owners
        masks["response_endpoint" + suffix + "_legacy"] = endpoints
    end, registered, missing = certificates(rows["smiles"], rows["mk"])
    train, _, _ = audit.read_ancestors()
    reference, recovered, _ = fitted_skeletons(train["smiles"], train["key"])
    require(not len(recovered), "incomplete prior response exclusions")
    unknown = (rows["formula"] == "").to_numpy()
    for formula, suffix in ((True, ""), (False, "_skeleton")):
        masks["response_endpoint" + suffix] = complete(response, end, reference, unknown, formula=formula)
    print(
        "response",
        tally(masks),
        "missing",
        missing,
        "uncertified",
        int((end == 0).sum()),
        process(),
        flush=True,
    )
    aliases, formulas, library, source, scans, extra = forward.fitted_owners()
    names = pl.concat([source["smiles"], extra["smiles"]])
    keys = pl.concat([source["key"], extra["ik14"]])
    fitted, recovered, absent = fitted_skeletons(names, keys)
    require(len(recovered) == old["resolved"] == 74, "new Fold A ancestors")
    owner, endpoint, counts = forward.chemistry(
        aliases, formulas, library, source, extra, panel, issued, query, rows[diag[:, 1:].ravel()]
    )
    require(counts == first["fit"], "changed fitted roster")
    dev_drawn, dev_known, _ = certificates(panel["smiles"], panel["key"])
    owner["extra_skeleton"] = np.isin(dev_known, recovered) | np.isin(dev_drawn, recovered)
    endpoint["extra_skeleton"] = np.isin(registered, recovered) | np.isin(end, recovered)
    owner.update(forward.acquisitions(md, query, index, raw, scans, source, extra))
    for formula, suffix, paired in ((False, "", "valid"), (True, "_formula", "unseen_formula")):
        keep = owner_mask(family, [owner], formula)
        legacy = eligible([endpoint], formula=formula)
        np.testing.assert_array_equal(np.flatnonzero(challenge(keep, legacy, pairs)), old[paired])
        masks["forward_owner" + suffix] = keep
        masks["forward_endpoint" + suffix + "_legacy"] = legacy
        masks["forward_endpoint" + suffix] = complete([endpoint], end, fitted, unknown, formula=formula)
    masks["condition_owner"] = a["sizes"] > 0
    masks["historical_owner"] = ~a["historical"]
    masks["certified_endpoint"] = end > 0
    require(all(v.dtype == bool for v in masks.values()), "exposure flags must be boolean")
    scenarios = {}
    for scope, r, f in (
        ("strict", "", ""),
        ("skeleton", "_skeleton", ""),
        ("unseen_formula", "", "_formula"),
    ):
        owners = masks["response_owner" + r] & masks["forward_owner" + f]
        ends = masks["response_endpoint" + r] & masks["forward_endpoint" + f]
        full = owners & np.logical_and.reduceat(ends, d["start"])
        scenarios[scope] = dict(
            owners=int(owners.sum()),
            families=len(np.unique(family[owners])),
            endpoints=int(ends.sum()),
            slots=int((ends & owners[d["owner"]]).sum()),
            full=int(full.sum()),
            full_supported=int((full & masks["condition_owner"]).sum()),
            supported=int((owners & masks["condition_owner"]).sum()),
            paired=int(challenge(owners, ends, pairs).sum()),
        )
    np.savez(
        ROOT / "certificates.npz", endpoint=end, recovered=recovered, recovered_indices=np.flatnonzero(absent)
    )
    np.savez(ROOT / "masks.npz", **masks)
    receipt = dict(
        schema="casmi.v34.slate-ancestry.v1",
        projection=PROJECTION,
        closure=CLOSURE,
        forward=forward.FORWARD,
        pairs=audit.PAIR_SHA,
        masks=grid.sha(ROOT / "masks.npz"),
        certificates=grid.sha(ROOT / "certificates.npz"),
        source=grid.sha(Path(__file__)),
        archive_pairs=len(pairs),
        fit=counts,
        response=a["train"],
        owner=tally(owner),
        endpoint=tally(endpoint),
        missing_drawn=missing,
        coverage=tally(masks),
        scenarios=scenarios,
        allow_promotion=False,
    )
    with (ROOT / "ancestry.json").open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    print(grid.sha(ROOT / "ancestry.json"), receipt, process())


if __name__ == "__main__":
    with Scope() as usage:
        run()
    print(usage.report())
