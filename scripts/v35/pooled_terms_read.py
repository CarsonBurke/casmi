"""Post-issue measurements only. No new scores leave the judge."""

from __future__ import annotations

import json

import numpy as np

from casmi.eval.replay import require
from casmi.v34.receipt import authenticated
from scripts.v34 import slate_contract, slate_judge, slate_judge_reference
from scripts.v34 import slate_judge_tapes as tapes

DOMAINS = "a9fda4e9e0a427fe41f3eca1106e00b34359aae451f0fc8073501b3fb8a10eeb"
PRIMARY = "strict/all/combined_domains/pool"


def read():
    # Authenticate the original 37110 menu before reading the answer roster.
    record = json.loads(authenticated(slate_judge.ROOT / "domains.json", DOMAINS))
    meta, axes = tapes.projection(tapes.PROJECTION)
    vectors, pins = tapes.read_all(tapes.registered("domains"), meta["slots"], axes)
    parents = dict(
        projection=tapes.PROJECTION,
        ancestry=tapes.ANCESTRY,
        slots=meta["slots"],
        prior=tapes.PRIOR,
        atlas=slate_judge_reference.ATLAS,
        receipts=pins,
        allow_promotion=False,
    )
    require(all(record[k] == v for k, v in parents.items()), "wrong 37110 custody")
    masks = tapes.ancestry(tapes.ANCESTRY)
    c = slate_judge_reference.reference()
    prior = tapes.check_projection(c, meta, axes)
    np.testing.assert_array_equal(prior["direct"], c.score)
    gates, cells, coverage = slate_judge.supports(c, axes, masks)
    require(coverage == record["coverage"] and gates["technical"].all(), "different support")
    model = {name: vectors["model_domains/" + name] for name in slate_contract.MODEL}
    combined = {
        name: vectors["combined_domains/" + name] for name in (*slate_contract.MIXES, *slate_contract.DIRECT)
    }
    expected = slate_contract.expected(axes, prior, model, gates["technical"])
    error = max(slate_contract.check_close(combined[k], v, k) for k, v in expected.items())
    outcomes, winners = {}, {}

    def account(label, score, baseline, key):
        control = outcomes[baseline] if label != baseline else None
        rr, measured = slate_judge.account(c, score, baseline, control)
        saved = record["summary"][key]
        for field in ("mixed", "top1", "top25"):
            np.testing.assert_allclose(measured[field], saved[field], rtol=0, atol=1e-12)
        for field, value in measured["vs_control"].items():
            require(abs(value - saved["vs_control"][field]) < 1e-12, f"changed {key} {field}")
        outcomes[label] = rr
        winners[label] = np.lexsort((c.key, -score, c.owner))[c.start]

    eligible = gates["strict"]
    surfaces = dict(direct=c.score, **{k: prior[k] for k in slate_contract.DIRECT})
    buckets = {}
    for name, fixed in surfaces.items():
        account(name, fixed, name, name)
        buckets[name] = slate_judge.Slots.build(fixed, c.owner, c.key, eligible)
    for name in slate_contract.MIXES:
        base = slate_judge.MATCHED.get(name, "direct")
        scored = buckets[base].apply(combined[name])
        account(name, scored, base, "strict/all/combined_domains/" + name)
    same = slate_judge.Slots.build(c.score, c.owner, c.key, eligible, axes["formula_id"])
    account(
        "same_formula", same.apply(combined["pool"]), "direct", PRIMARY.replace("/all/", "/same_formula/")
    )
    delta = outcomes["pool"] - outcomes["direct"]
    checks = dict(
        max_error=error,
        coverage=coverage["strict"],
        direct=float(c.weight @ outcomes["direct"]),
        pool=float(c.weight @ outcomes["pool"]),
        net=float(c.weight @ delta),
        increases=int((delta > 1e-12).sum()),
        decreases=int((delta < -1e-12).sum()),
    )
    return c, prior, gates, cells, masks, model, combined, outcomes, winners, parents, checks


def clean_masks(c, masks, gates):
    """Owner and endpoint exposure are joint requirements for each lineage."""
    channels = {}
    for name in ("forward", "response"):
        owners, keys = (masks[f"{name}_{axis}"] for axis in ("owner", "endpoint"))
        channels[name] = gates["technical"] & owners[c.owner] & keys
    require(np.array_equal(channels["forward"] & channels["response"], gates["strict"]), "strict drift")
    return dict(**channels, strict=gates["strict"], unseen_formula=gates["unseen_formula"])


def coverage(c, channels, clean):
    """Counts by actual drawing origin and by retained proposer support."""
    from scripts.v34.slate_prior import SOURCES

    slices = {"all": np.ones_like(c.generated), "catalogue": ~c.generated, "generated": c.generated}
    slices.update({k: channels == j for j, k in enumerate(SOURCES)})
    slices.update(
        {f"{name}/{k}": slices[name] & slices[k] for name in ("catalogue", "generated") for k in SOURCES}
    )
    return {
        k: dict(
            slots=int(use.sum()),
            owners=int(np.logical_or.reduceat(use, c.start).sum()),
            **{
                key: dict(
                    eligible_slots=int((use & mask).sum()),
                    owners_with_eligible_source=int(np.logical_or.reduceat(use & mask, c.start).sum()),
                    all_source_slots_eligible=int(
                        (
                            np.logical_or.reduceat(use, c.start)
                            & np.logical_and.reduceat(~use | mask, c.start)
                        ).sum()
                    ),
                )
                for key, mask in clean.items()
            },
        )
        for k, use in slices.items()
    }
