"""Paired exposed diagnostics after raw score issuance. No deployment promotion."""

from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import chem, usage
from scripts.discovery import (
    deployment_repeat_issue as issue,
)
from scripts.discovery import (
    observed_event_grade as judge,
)
from scripts.discovery import (
    path_gradient as pg,
)
from scripts.discovery import (
    products_opportunity_grade as publication,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery import (
    rel_issue,
)
from scripts.discovery.refit_model_data import require

FIT = "969146d4a86ae5062dacd70244f6af9d05d57ba5ce65512271d9415ecae4979f"
PIN = "34980e17a82b08017fb92ba9e872480d0c9c1d1658653c61e66810522433ca50"
ORIGINAL = {
    "history": "d1022b474802251320fecbf39b406d8ca96ddaf99cab0d454f028b80cc280937",
    "prospective": "75597d325fe9e902e474c7fd8b7a57f8f2fb640028d0916b34a5b0a4232bedc3",
}
PREDEFINED = (
    "all",
    "v13_C1C2",
    "c3",
    "np250",
    "heavy550_notwin",
    "v13_C1",
    "v13_C2_np",
    "enveda-np-examples",
    "enveda-180",
    "gnps",
    "massbank",
    "tims",
    "multi",
    "single",
    "outside",
    "fit_clear",
    "train_clear",
    "train_and_v13_clear",
)
PRIMARY = "products.joint.balanced.native - products.joint.repeat.native"


def attach(role):
    require(role in ORIGINAL, "exposed populations only")
    replay, signed = issue.load(FIT, PIN)
    owner = signed["reports"][role]["owners"]
    root = judge.event.ROOT / "yield_reader_issue"
    anchor = json.loads(rel_issue._read(root / f"{role}_grade.json", ORIGINAL[role], 1 << 20))
    require(
        anchor["owners"] == owner
        and anchor["pin"] == issue.ORIGINAL
        and anchor["fit"] == issue.train.BASELINE,
        "different frozen comparator",
    )
    bank, layout, z, raw = judge.rank.open_all(role, *judge.judge.closure()[role])
    require(data.sha(bank.ids) == owner, "wrong observation order")
    del z
    labels = judge.judge.labels(bank, layout, raw)
    require(
        anchor["truth"] == data.sha(labels.truth_key) and anchor["family"] == data.sha(labels.family),
        "changed development answers",
    )
    return replay[role], labels, anchor


def chemistry(groups, inventory):
    """Use only the grader's pre-existing formula index. Keep absent compositions explicit."""
    known = groups >= 0
    require(((groups >= -1) & (groups < len(inventory))).all(), "unknown formula index")
    v = inventory[groups[known]]
    free = np.zeros(len(groups), bool)
    rich = free.copy()
    free[known] = v[:, chem.ELEMENT_INDEX["N"]] == 0
    rich[known] = v[:, chem.ELEMENT_INDEX["O"]] >= 4
    return dict(
        nitrogen_free=free,
        oxygen_rich=free & rich,
        nitrogen_present=known & ~free,
        complement=known & ~(free & rich),
        formula_unavailable=~known,
    )


def strata(labels):
    groups = {k: labels.cells[k] for k in PREDEFINED if k in labels.cells}
    groups.update(chemistry(labels.known, judge.judge.catalogue._read("group_formula")))
    legacy = groups["outside"] if "outside" in groups else groups["train_and_v13_clear"]
    groups.update(legacy_contact=~legacy, legacy_clear_oxygen=legacy & groups["oxygen_rich"])
    return {name: mask for name, mask in groups.items() if mask.any()}


def contrasts():
    pairs = []
    for policy in issue.inputs.POLICIES:
        for offset in issue.inputs.OFFSETS:
            prefix = f"{policy}.{offset}."
            for arm in issue.READERS:
                pairs.append((prefix + arm + ".integrated", prefix + arm + ".native"))
                for channel in issue.CHANNELS:
                    name = prefix + arm + "." + channel
                    if arm != "repeat":
                        pairs.append((name, prefix + "repeat." + channel))
                    if arm in ("dual", "balanced"):
                        pairs.append((name, prefix + "mixed." + channel))
                    if offset == "joint":
                        pairs.append((name, f"{policy}.transfer.{arm}.{channel}"))
                        if arm in issue.train.ARMS:
                            pairs.append((name, prefix + "independent.integrated"))
                    if offset in ("joint", "transfer") and arm == "repeat":
                        pairs.append((name, prefix + "base"))
    return tuple(pairs)


def movement(g, truth, score, anchor):
    """d NLL / d beta at beta=1 for anchor + beta*(score-anchor).

    This direction changes the reader's incremental log evidence, not the
    anchor. For integrated prices beta acts on the final restored change.
    """
    p = pg.probabilities(g, score)
    delta = (score[g.pos] - anchor[g.pos])[:, None]
    a = pg.moments(g, p, delta)
    loss = pg.loss(p, truth)
    derivative = pg.pressure(a, truth)[:, 0]
    require(
        np.allclose(derivative[:, 2], a.global_mean[truth.rows, 0] - delta[truth.ix, 0], atol=1e-10, rtol=0),
        "gradient decomposition failed",
    )
    return loss, derivative


def summary(mask, rows, losses, derivatives, truth):
    h = mask[truth.rows]
    n = int(mask.sum())
    retained = int(h.sum())
    scores = {}
    for k, r in rows.items():
        keys = k.split(".")
        channel = keys[-1] if len(keys) == 3 else "native"
        control = rows[f"{keys[0]}.repeat.{channel}"]
        gain = mask & (r["rank"] == 1) & (control["rank"] != 1)
        drop = mask & (r["rank"] != 1) & (control["rank"] == 1)
        scores[k] = dict(
            rr=float(r["rr"][mask].mean()),
            first=float(r["first"][mask].mean()),
            paid=float(r["paid"][mask].mean()),
            within=float(r["within"][mask].mean()),
            loss=losses[k][h].mean(0).tolist() if retained else None,
            gradient=derivatives[k][h].mean(0).tolist() if retained else None,
            changed=int((mask & (r["top"] != control["top"])).sum()),
            rescued=int(gain.sum()),
            spoiled=int(drop.sum()),
            cross_rescue=int((gain & ~control["correct_group"]).sum()),
            cross_spoil=int((drop & ~r["correct_group"]).sum()),
            formula_over_five=int((losses[k][h, 0] > 5).sum()),
        )
    return dict(n=n, retained=retained, scores=scores)


def analyze(m, base, responses, labels, cells):
    slot = judge.grade.target_slots(m, labels)
    g = pg.geometry(m.groups)
    truth = pg.answers(g, slot)
    rows, losses, derivatives = {}, {}, {}
    for k, score in issue.prices(m, base, responses):
        row = judge.common.outcomes({k: score}, m, slot)[k]
        loss, derivative = movement(g, truth, score, base[k.split(".")[0]])
        require(np.allclose(loss[:, 2], row["nll"][truth.rows], rtol=0, atol=1e-10), "NLL mismatch")
        if k.endswith(".integrated"):
            native = k.removesuffix("integrated") + "native"
            require(
                np.allclose(loss[:, 1], losses[native][:, 1], rtol=0, atol=1e-10),
                "integration changed conditional odds",
            )
        rows[k], losses[k], derivatives[k] = row, loss, derivative
    return {k: v["rr"] for k, v in rows.items()}, {
        k: summary(mask, rows, losses, derivatives, truth) for k, mask in cells.items()
    }


def run(role, scope):
    replay, labels, anchor = attach(role)
    cells = strata(labels)
    credits, details = {}, {}
    for policy, (m, base, delta) in replay.items():
        rr, details[policy] = analyze(m, base, delta, labels, cells)
        credits.update({policy + "." + name: x for name, x in rr.items()})
    pairs = contrasts()
    points, comparisons = judge.common.intervals(role, labels.family, labels.cells, credits, pairs)
    for policy in issue.inputs.POLICIES:
        for k in ("independent", "repeat"):
            name = policy + "." + k
            require(
                abs(anchor["prices"][name] - points[f"{policy}.joint.{k}.native"]) < 1e-11,
                "different benchmark",
            )
    result = dict(
        prices=points,
        contrasts=comparisons,
        summary=details,
        primary=comparisons[PRIMARY],
        caution="Exposed deployment sensitivity only. Additional contacts possible on every stratum.",
        draws=8192,
        components=["formula", "structure", "total"],
        owners=anchor["owners"],
        truth=anchor["truth"],
        family=anchor["family"],
        reference=ORIGINAL[role],
        grader=data.digest(__file__),
        issue=PIN,
        fit=FIT,
        deployment_only=True,
        allow_evaluation=False,
    )
    print("Primary", result["primary"], flush=True)
    publication.publish(issue.train.ROOT / role, role, scope, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tuple(ORIGINAL))
    with usage.Scope() as scope, threadpool_limits(limits=1):
        run(parser.parse_args().role, scope)
