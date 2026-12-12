"""Aggregate-only prospective plan for one paired physical correction comparison.

The current checkpoints are ineligible. Nothing here evaluates, exports cases,
opens a protected roster or grants authorization to score. Use --check SHA256
to verify the registered manifest and role and lineage fingerprints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.replay import require
from scripts.discovery import panel_capacity as panel
from scripts.discovery import panel_feasibility_ancestry as lineage

EFFECT = 0.03
DESIGN = "fresh"
PRIMARY = "np_like/natural/refit"
PROTOCOL = {
    "primary": PRIMARY,
    "comparison": "Direct refit plus V34 conditional physical evidence minus matched Direct refit",
    "nomination": "same blinded pre-V34 slate per owner, no oracle insertions or truth filters",
    "fallback": "retain Direct order when unsupported, grade all queries including empty slates",
    "statistic": "paired mean canonical RR@25 per family, one owner and all eligible scans",
    "decision": "all four paired two-sided 95% lower endpoints positive, no adaptive reuse",
    "resampling": "8192 paired family bootstrap draws within stratum, shared across endpoints",
    "absence_weights": list(panel.power.WEIGHTS),
    "priors": ["full", "cleared"],
    "target": EFFECT,
    "sensitivity_only": "all alternatives, including masked and prior-response exclusion designs",
    "allow_evaluation": False,
    "allow_promotion": False,
    "requires": [
        "Refit both systems and all retrieval, proposal, calibration and training ancestors on fit allowlist",
        "Prove held owner, alias, copy, family and acquisition exclusion throughout, including teachers",
        "Bind model hashes, physical fusion rule, aggregation, ties, masking, raw inputs and grading code",
        "Remove masked identities across all catalogues, reretrieval, fingerprints and prior lookups",
        "Issue both blinded from equivalent raw acquisitions before exposing any held targets to scoring",
    ],
}


def signature(value, expected=None):
    digest = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    require(expected is None or expected == digest, "prospective manifest changed")
    return digest


def role_digest(frame):
    return receipt.frame_digest(frame.select("scan", "mol_id", "family", "copy_root").sort("scan"))


def role(frame):
    return dict(
        owners=frame["mol_id"].n_unique(),
        scans=len(frame),
        families=frame["family"].n_unique(),
        copy_roots=frame["copy_root"].n_unique(),
        sha256=role_digest(frame),
    )


def partition(frame, selected, fit):
    """Audit every scan. Excluded relatives are disallowed in either role."""
    require(
        len(selected) == selected["family"].n_unique() == selected["mol_id"].n_unique(), "held duplicates"
    )
    require(frame["scan"].n_unique() == len(frame), "duplicate acquisition")
    held = frame.filter(pl.col("mol_id").is_in(selected["mol_id"].implode()))
    quarantine = frame.filter(
        pl.col("family").is_in(selected["family"].implode())
        & ~pl.col("mol_id").is_in(selected["mol_id"].implode())
    )
    require(
        len(held.join(selected, on=["mol_id", "family", "scan", "copy_root", "missing"], how="semi"))
        == len(selected),
        "unresolved selected owner",
    )
    for column in ("mol_id", "copy_root", "family"):
        require(not held[column].is_in(fit[column].implode()).any(), "family or recording leaks to fit")
    union = pl.concat([held, fit, quarantine])
    require(len(union) == union["scan"].n_unique() == len(frame), "incomplete partition")
    require(role_digest(union) == role_digest(frame), "acquisition roster changed")
    return held, quarantine


def census(frame, blocked):
    free = frame.filter(~pl.col("family").is_in(blocked.implode()))
    return dict(owners=free["mol_id"].n_unique(), scans=len(free), families=free["family"].n_unique())


def support_counts(held, cases):
    groups = (
        held.group_by("mol_id")
        .agg(
            any_supported=pl.col("supported").any(),
            all_supported=pl.col("supported").all(),
            positive_energy=pl.col("positive_energy").any(),
        )
        .join(cases, on="mol_id", validate="1:1")
    )
    require(len(groups) == len(cases), "support audit dropped a case")
    member = groups.filter(pl.col("test_absence") == 0)
    absent = groups.filter(pl.col("test_absence") == 1)
    rates = [g["any_supported"].mean() for g in (member, absent)]
    weights = [(1 - w) * rates[0] + w * rates[1] for w in panel.power.WEIGHTS]
    return dict(
        scans=int(held["supported"].sum()),
        owners_all=int(groups["all_supported"].sum()),
        owners_any=int(groups["any_supported"].sum()),
        owners_no_energy=int((~groups["positive_energy"]).sum()),
        members_any=int(member["any_supported"].sum()),
        absent_any=int(absent["any_supported"].sum()),
        supported_mass=weights,
        equal_supported_effect_if_zero_elsewhere=[EFFECT / w if w else None for w in weights],
    )


def allocate(frame, eligible, natural, extras):
    slots = panel.Slots.collect(frame, eligible)
    counts = slots.minimum(EFFECT, DESIGN, natural)
    summary = dict(
        available_members=len(slots.members),
        available_natural_absent=len(slots.absent),
        available_shared=int(slots.mixed.sum()),
        available_total=slots.total,
        feasible=counts is not None,
    )
    if counts is None:
        if slots.feasible(1, 1, natural):
            summary["best_threshold"] = slots.best(
                slots.total if natural else len(slots.members), DESIGN, natural
            )[0]
        return summary
    n, m = counts
    representatives = slots.select(n, m, natural=natural)
    selected, fit, _ = panel.split(frame, representatives, n)
    require(eligible[representatives].all(), "ineligible selection")
    require(
        selected["missing"].equals(selected["test_absence"] & natural),
        "absence eligibility mismatch",
    )
    held, quarantine = partition(frame, selected, fit)
    require(len(fit) > 0, "empty training complement")
    require(held["mol_id"].n_unique() == n + m, "missing acquisition")
    cases = selected.select("mol_id", "family", pl.col("test_absence").cast(pl.UInt8)).sort("mol_id")
    return dict(
        **summary,
        members=n,
        absent=m,
        stratum_sha256=receipt.frame_digest(cases),
        threshold=panel.detectable(n, m, DESIGN),
        synthetic_joint_power=panel.probability(n, m, EFFECT, panel.CRITICAL[DESIGN]),
        held=role(held),
        historical_support=support_counts(held, cases),
        held_by_domain=held.group_by("domain").len().sort("domain").rows(),
        excluded_outside_scans={
            name: int(ids.is_in(cases["mol_id"].implode()).sum()) for name, ids in extras.items()
        },
        fit=role(fit),
        quarantine=role(quarantine),
    )


def report():
    source = panel.source
    owners, scans, _ = source.cohort()
    inputs, prior = lineage.response()
    frame = panel.observations(owners, lineage.support(scans, prior)).sort("scan")
    structures, *fold = lineage.fold(inputs, owners, scans, prior)
    studies = {
        "foldA": fold,
        "direct_v5": lineage.writer(lineage.PACK, lineage.writer_inputs(), owners, scans),
        "v13_wpack2": lineage.writer(lineage.WPACK, lineage.PINS, owners, scans),
    }
    current, extra = {}, {}
    for name, (ids, rows, accepted) in studies.items():
        require(
            ids.n_unique() == len(owners)
            and len(rows) == len(frame)
            and frame["mol_id"].is_in(ids.implode()).all(),
            "registered training admission changed",
        )
        extra[name] = accepted.filter(~pl.col("scan").is_in(rows.implode()))["mol_id"]
        current[name] = dict(
            admitted_owners=ids.n_unique(),
            admitted_scans=len(rows),
            additional_scans=len(extra[name]),
            all_training_roles_sha256=receipt.frame_digest(accepted.select("mol_id", "scan").sort("scan")),
            remaining=census(frame, owners["family"]),
        )
    response = {}
    for name, role_filter in (("fit", pl.col("fold") != 0), ("validation", pl.col("fold") == 0)):
        group = prior.filter(role_filter)
        response[name] = dict(
            size=len(group),
            same_owners=int(owners["mol_id"].is_in(group["mol_id"].implode()).sum()),
            same_scans=int(scans["scan"].is_in(group["scan"].implode()).sum()),
        )
    links, unresolved = lineage.prior_links(owners, prior, structures)
    response["unresolved_prior_routes"] = unresolved
    links["exact"] = owners["mol_id"].is_in(prior["mol_id"].implode()).to_numpy()
    links["any_chemistry"] = np.logical_or.reduce([v for k, v in links.items() if k != "formula"])
    links["including_formula"] = links["any_chemistry"] | links["formula"]
    eligible = {}
    for name, mask in links.items():
        affected = owners["family"].filter(pl.Series(mask)).unique()
        response[name] = dict(
            owners=int(mask.sum()), families=len(affected), remaining=census(frame, affected)
        )
        if name in ("any_chemistry", "including_formula"):
            eligible[name] = ~frame["family"].is_in(affected.implode()).to_numpy()
    scopes = panel.scopes(frame)
    np_like = scopes["np_like"]
    plans = {
        PRIMARY: allocate(frame, np_like, True, extra),
        "np_like/masked/refit": allocate(frame, np_like, False, extra),
    }
    for name, clean in eligible.items():
        for scope in ("np_like", "all"):
            plans[scope + "/natural/exclude_" + name] = allocate(frame, scopes[scope] & clean, True, extra)
        plans["np_like/masked/exclude_" + name] = allocate(frame, np_like & clean, False, extra)
    # Choose from supported recordings, but partition() retains the whole owner bag.
    supported = frame["supported"].to_numpy()
    for scope in ("np_like", "all"):
        ok = scopes[scope] & supported
        plans[scope + "/natural/any_support"] = allocate(frame, ok, True, extra)
        plans[scope + "/natural/any_support_exclude_including_formula"] = allocate(
            frame, ok & eligible["including_formula"], True, extra
        )
    plans["np_like/masked/any_support"] = allocate(frame, np_like & supported, False, extra)
    require(plans[PRIMARY]["feasible"], "primary design unavailable")
    sources = [__file__, lineage.__file__, panel.__file__, source.__file__, panel.power.__file__]
    return dict(
        schema="casmi.board.v34.prospective.v1",
        protocol=PROTOCOL,
        roster=role(frame),
        lineage=dict(
            census=source.CENSUS,
            routes=source.MANIFEST,
            labels=source.LABEL_SHA,
            bindings={str(k): v for k, v in lineage.PINS.items()},
            code={Path(path).name: receipt.file_digest(Path(path))["sha256"] for path in sources},
        ),
        existing_systems=current,
        prior_response=response,
        refit_only=plans,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="SHA256")
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = report()
        digest = signature(result, args.check)
    print(
        json.dumps(
            dict(sha256=digest, manifest=result, process=usage.process(), usage=scope.report()),
            allow_nan=False,
        )
    )
