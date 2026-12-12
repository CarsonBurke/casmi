"""Independent, post-issue grade of relation models on the Direct development panel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import _moved
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.usage import Scope, process
from casmi.v34.receipt import authenticated
from scripts.v34 import slate_inputs
from scripts.v34 import slate_judge as judge
from scripts.v34 import slate_judge_reference as reference
from scripts.v34 import slate_judge_tapes as tapes

ROOT = Path("data/tmp/v35_relation_20261211")
OUT = Path("data/tmp/v35_relation_transfer_20261211/report.json")
FIT = "e182def85f3bc6dbe08ba9e82257782d385c16721e7ee73d84f87156ff5e3a28"
ISSUE = "7bae7f90ca9b3c1a248d81fb06a6a124ed9d25eeec5c4d29d16c99fc9448ba70"
PHYSICS = "22df6343ee06333a05d8b28c9968320e1425a15122e1b97399952f053cb2ba7f"
PREVIOUS = "735d5a45ece1e40dd1e17cc84e8f692752f16384d43d81502b13aa7659d04c00"
ARMS = ("local", "paired", "recycled")
ROLE = "relation_domains/"
LOCAL, PAIRED, RECYCLED = (ROLE + "relation_" + arm for arm in ARMS)
PRIMARY = f"strict/all/{RECYCLED} - strict/all/{LOCAL}"
POPULATIONS = (
    "v13_C1C2",
    "c3",
    "strict/complete",
    "strict/partial",
    "instrument/timstof",
    "strict/instrument/timstof",
    "enveda-np-examples/v13_C1C2",
    "enveda-np-examples/c3",
    "enveda-180/c3",
)


def relation_scores(slots, available):
    """Check the external pins and signed support before loading any masks or answers."""
    require(FIT and ISSUE, "unregistered fit or score issue")
    fit_path = ROOT / "fit/receipt.json"
    fit = json.loads(authenticated(fit_path, FIT))
    meta, scores = tapes.read_scores(ROOT / "slate/receipt.json", ISSUE, slots, available)
    require(
        fit["schema"] == "casmi.v35.relation.fit.v1"
        and fit["role"] == meta["fit_role"] == "fit"
        and fit["allow_promotion"] is False
        and fit["uniform"] is True
        and fit["grid_sha"] == meta["grid_sha"] == tapes.NEURAL_GRID
        and tuple(fit["arms"]) == ARMS
        and meta["arms"] == ["relation_" + k for k in ARMS]
        and fit["epochs"] == 10
        and fit["budget"] == 2048
        and (fit["scans"], fit["slots"], fit["ions"]) == (27292, 139808, 6403104)
        and meta["fit"] == FIT
        and meta["fit_path"] == str(fit_path)
        and meta["weights"] == fit["weights"],
        "different relation fit, population or menu",
    )
    checked(fit_path.with_name("weights.pt"), fit["weights"])
    tapes._all_scans(meta, PHYSICS)
    # The issuer keys its modules by `__name__`: current names since the layer layout, former ones before it
    dependencies = {_moved.canonical(k): v for k, v in meta["dependencies"].items()}
    require(
        dependencies[_moved.canonical("casmi.v35.relational")] == fit["sources"]["relational.py"]
        and dependencies["scripts.v35.relation_fit"] == fit["sources"]["relation_fit.py"]
        and meta["canonical"] == "physical-bytes-v1"
        and meta["permutations"] == ["original", "reverse"]
        and meta["weak_order"] is True
        and meta["max_permutation"] == dict.fromkeys(ARMS, 0.0),
        "model or candidate order changed at issue",
    )
    return {ROLE + k: values for k, values in scores.items()}


def archive(pins):
    prior = json.loads(authenticated(judge.ROOT / "hard.json", PREVIOUS))
    paired = prior["paired"]
    require(
        prior["receipts"] == pins
        and prior["projection"] == tapes.PROJECTION
        and prior["ancestry"] == tapes.ANCESTRY
        and prior["prior"] == tapes.PRIOR
        and prior["atlas"] == reference.ATLAS
        and paired["n_families"] == 581
        and paired["draws"] == 8192
        and len(paired["contrasts"]) == 1256,
        "different previous comparison",
    )
    return prior["coverage"], {k: v["exact"] for k, v in paired["contrasts"].items()}


def comparisons():
    pairs = []
    for scope in ("technical", *judge.SCOPES):
        for policy in ("all", "same_formula"):
            stem = f"{scope}/{policy}/"
            for name in (LOCAL, PAIRED, RECYCLED):
                pairs.append((stem + name, "direct"))
                pairs.extend(
                    (stem + name, stem + control)
                    for control in ("model_domains/raw", "model_domains/conditional")
                )
            for a, b in (
                (PAIRED, LOCAL),
                (RECYCLED, LOCAL),
                (RECYCLED, PAIRED),
                (RECYCLED, "v35_domains/full"),
            ):
                pairs.append((stem + a, stem + b))
    return pairs


def placements(c, formulas, gates, prior, predictions, labels):
    # The historical masked-prior arms permute their own incumbent slots.
    surfaces = {"direct": c.score, **{k: prior[k] for k in judge.MATCHED.values()}}
    outcomes = {"direct": c.outcomes["direct"]}
    plans, reports = {}, {}
    for key in labels:
        if key in surfaces:
            outcomes[key] = np.nan_to_num(grouped_rr(c.start, c.truth, surfaces[key]))
            continue
        scope, policy, name = key.split("/", 2)
        require(policy in ("all", "same_formula"), "unexpected placement")
        base = judge.MATCHED.get(name.split("/")[1], "direct")
        group = (scope, policy, base)
        if group not in plans:
            plans[group] = judge.Slots.build(
                surfaces[base], c.owner, c.key, gates[scope], formulas if policy == "same_formula" else None
            )
        score = plans[group].apply(predictions[name])
        if name.startswith(ROLE):
            outcomes[key], reports[key] = judge.account(c, score, base, outcomes[base])
        else:
            outcomes[key] = np.nan_to_num(grouped_rr(c.start, c.truth, score))
    return outcomes, reports


def paired(c, cells, outcomes, previous, pairs, *, draws=8192):
    """Reproduce all prior exact contrasts without recomputing their subgroup reports."""
    old_pairs = [tuple(k.split(" - ")) for k in previous]
    mix = {k: cells[k] for k in ("v13_C1C2", "c3")}
    joint = judge.intervals(c.family, mix, outcomes, old_pairs + pairs, draws=draws)
    current = {k: outcomes[k] for pair in pairs for k in pair}
    result = judge.intervals(c.family, cells, current, pairs, draws=draws)
    result["critical"] = joint["critical"]
    result["joint_contrasts"] = len(joint["contrasts"])
    result["previous_simultaneous95"] = {}
    for key, rows in joint["contrasts"].items():
        exact = rows["exact"]
        initial = previous[key] if key in previous else result["contrasts"][key]["exact"]
        for field in ("delta", "ci95", "paired_se"):
            require(
                np.allclose(exact[field], initial[field], atol=1e-12, rtol=0), f"changed {field} for {key}"
            )
        if key in previous:
            result["previous_simultaneous95"][key] = exact["simultaneous95"]
        else:
            result["contrasts"][key]["exact"] = exact
    retained = np.logical_or.reduceat(c.truth, c.start)
    gross, populations = {}, {}
    for a, b in pairs:
        label = f"{a} - {b}"
        x, y = outcomes[a], outcomes[b]
        gross[label] = judge.changes(x, y, c.weight, retained)
        delta = result["contrasts"][label]["exact"]["delta"]
        require(abs(gross[label]["net"] - delta) < 1e-12, "inconsistent mixture")
        populations[label] = {}
        for name in POPULATIONS:
            mask = cells[name]
            n = int(mask.sum())
            if n:
                populations[label][name] = judge.changes(x[mask], y[mask], np.full(n, 1 / n), retained[mask])
    return dict(**result, gross=gross, by_population=populations)


def grade():
    require(FIT and ISSUE, "unregistered fit or score issue")
    meta, d = tapes.projection(tapes.PROJECTION)
    new = relation_scores(meta["slots"], np.diff(d["slot_off"]) > 0)
    old, pins = tapes.read_all(tapes.registered("hard"), meta["slots"], d)
    expected, previous = archive(pins)
    masks = tapes.ancestry(tapes.ANCESTRY)
    c = reference.reference()
    prior = tapes.check_projection(c, meta, d)
    gates, cells, coverage = judge.supports(c, d, masks)
    require(expected == coverage, "eligibility changed")
    pairs = comparisons()
    labels = dict.fromkeys(name for key in previous for name in key.split(" - "))
    labels.update(dict.fromkeys(name for pair in pairs for name in pair))
    outcomes, reports = placements(c, d["formula_id"], gates, prior, old | new, labels)
    result = paired(c, cells, outcomes, previous, pairs)
    require(len(pairs) == 104 and result["joint_contrasts"] == 1360, "wrong comparison count")
    return dict(
        schema="casmi.v35.relation-transfer.v1",
        fit=FIT,
        issue=ISSUE,
        previous=PREVIOUS,
        projection=tapes.PROJECTION,
        ancestry=tapes.ANCESTRY,
        physics=PHYSICS,
        primary=PRIMARY,
        allow_promotion=False,
        slots=c.slots,
        scope="Reused Direct development owners. Strict eligibility controls slot exchanges only. "
        "Scores use all opponents. Exact intervals use the cumulative menu and subgroup intervals are pointwise.",
        source={
            Path(p).name: slate_inputs.sha(p)
            for p in (__file__, judge.__file__, tapes.__file__, reference.__file__)
        },
        coverage=coverage,
        summary=reports,
        paired=result,
    )


if __name__ == "__main__":
    require(not OUT.exists(), "already graded")
    with Scope() as scope:
        result = grade()
    result.update(usage=process(), resources=scope.report())
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)
    print(OUT, slate_inputs.sha(OUT), result["usage"], result["paired"]["contrasts"][PRIMARY]["exact"])
