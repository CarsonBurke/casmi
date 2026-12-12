"""Open signed orders and audit exposed targets, ancestor contacts and products coverage."""

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import (
    crossfit_mass_grade as contact,
)
from scripts.discovery import (
    deployment_repeat_grade,
    fit_structure_bank,
    fit_structure_issue_release,
    regate_supplement_grade,
    rel_issue,
    rel_reader_grade,
    v13_scalar_audit,
)
from scripts.discovery import (
    observed_physical_early_grade as benchmark,
)
from scripts.discovery import (
    retrieval_race_gate as issue,
)
from scripts.discovery.refit_model_data import digest, require, sha

train = issue.source.train
bank = train.bank
CONTROL = {"history": 0.4500116406593359, "prospective": 0.6138641589510148}
PAIRS = (("three", "free"), ("three", "duplex"), ("four", "three"), ("rank", "free"), ("adaptive", "free"))


def audit(labels):
    """Report contact with any admitted target representation, regardless of its final rank."""
    n = len(labels.family)
    lengths = np.array([len(v) for v in labels.offered])
    ids = np.repeat(np.arange(n), lengths)
    sid = bank.canonical(np.concatenate(labels.offered).astype(np.int64))
    logical = bank.logical(sid, bank.source.observed_search.catalogue())
    masks = {}

    def record(name, mask):
        masks[name] = np.bincount(ids[mask], minlength=n) > 0

    support = bank.base.load(bank.stream.BANK)
    record("free_negative", contact.touched(support.logical, logical))
    del support
    draws, _ = bank.load(train.BANK)
    slots = draws["logical"]
    pos = np.searchsorted(slots, logical)

    def selected(index):
        used = np.zeros(len(slots) + 1, bool)
        used[index] = True
        return contact.touched(slots, logical) & used[pos]

    record("fit_direct", selected(draws["index"][0, : bank.race.N, 0, 0]))
    record("supplement_direct", selected(draws["index"][0, bank.race.N :, 0, 0]))
    for tag, index in zip(train.ARMS, draws["index"], strict=True):
        record(tag + "_negative", selected(index[:, :, 1:]))
    del index, draws
    fit = rel_issue.load_fit()
    address = contact.compact(fit.bits.bank, sid)
    ancestor = np.zeros(len(sid), bool)
    for i in range(2):
        split = fit_structure_bank.read(i, fit_structure_issue_release.SUPPORT)
        ancestor |= contact.touched(split.slots, address)
        del split
    record("fit_oof", ancestor)
    old, extra = rel_reader_grade.rotation_rows(fit)
    record(
        "supplement_ancestor",
        (rel_reader_grade.contacts(sid, old) > 0) | (rel_reader_grade.contacts(sid, extra) > 0),
    )
    masks["admitted_no_contact"] = (lengths > 0) & ~np.logical_or.reduce(tuple(masks.values()))
    masks["admitted_direct"] = masks["fit_direct"] | masks["supplement_direct"]
    masks["admitted_no_direct"] = (lengths > 0) & ~masks["admitted_direct"]
    masks["admitted"] = lengths > 0
    return masks


def inventory(role, doc, labels, masks):
    c = doc["contract"]
    physical, layout, raw, _ = issue.source.load_full(role, c["fit"], c["issue"])
    require(sha(physical.ids) == doc["owners"], "changed physical owners")
    old = json.loads(issue.checked(issue.previous.ROOT / "receipt.json", issue.DUPLEX).read_bytes())
    duplex = issue.source.control.load(role, old["fit"], old["issue"])
    if role == "history":
        flags = v13_scalar_audit.cells(v13_scalar_audit.align(physical.ids))
        for key in ("C2_np", "C2_truth_in_np_db", "C2_e180", "C1", "C2"):
            masks[key] = flags[key]
    else:
        masks["enveda"] = labels.cells["enveda-180"]
        masks["np"] = labels.cells["enveda-np-examples"]
        masks["np_clear"] = masks["np"] & masks["train_and_v13_clear"]

    def credit(z):
        rows, _, known, _, _ = benchmark.judge.compute(layout, z[None], {}, labels)
        return dict(rr=rows["within"], known=known)

    output = {"duplex": credit(duplex)}
    for name, z in issue.proposals(raw, duplex):
        output[name] = credit(z)
    return output


def run(role, pin):
    issued, doc = issue.load(role, pin)
    labels, _ = regate_supplement_grade.attach(role, doc["owners"])
    contacts = audit(labels)
    masks = deployment_repeat_grade.strata(labels)
    masks.update({k: v for k, v in contacts.items() if v.any()})
    for k in (
        "all",
        "v13_C1C2",
        "v13_C2_np",
        "np",
        "np_clear",
        "enveda",
        "c3",
        "single",
        "multi",
        "tims",
        "train_and_v13_clear",
    ):
        if k in labels.cells and labels.cells[k].any():
            masks[k] = labels.cells[k]
    native = inventory(role, doc, labels, masks)
    for k in ("np", "enveda", "train_and_v13_clear", "outside", "v13_C2_np", "C2_np", "C2_truth_in_np_db"):
        if k in masks:
            for a in ("admitted_no_contact", "admitted_no_direct"):
                m = masks[k] & contacts[a]
                if m.any():
                    masks[k + "_" + a] = m
    result = {}
    for order in (*issue.ORDERS, "within_raw"):
        if order == "within_raw":
            rows = native
        else:
            rows = {}
            for name, orders in issued.items():
                m = orders[order]
                target = benchmark.prior.target_slots(m, labels)
                rows[name] = benchmark.prior.outcome(m, target, m.scores)
        points, confidence = benchmark.compare(role, labels.family, labels.cells, rows, PAIRS)
        if order == "products":
            require(abs(points["duplex"] - CONTROL[role]) < 1.0e-10, "different control")
        metrics = ("rr", "first", "paid", "within", "match", "oracle")
        if order == "within_raw":
            metrics = ("rr", "known")
        detail = {}
        for k, m in masks.items():
            a, b = (
                (rows["three"]["match"], rows["free"]["match"])
                if order != "within_raw"
                else (contacts["admitted"], contacts["admitted"])
            )
            detail[k] = dict(
                n=int(m.sum()),
                added=int((m & a & ~b).sum()),
                dropped=int((m & b & ~a).sum()),
                scores={arm: {key: float(x[key][m].mean()) for key in metrics} for arm, x in rows.items()},
            )
        contrasts = {}
        for k in (
            "admitted_no_contact",
            "admitted_no_direct",
            "np_clear",
            "C2_np",
            "C2_truth_in_np_db",
            "enveda-180",
            "enveda-np-examples",
            "outside",
            "train_and_v13_clear",
            "v13_C2_np",
            "single",
            "multi",
        ):
            if k not in masks:
                continue
            keep = masks[k]
            if len(np.unique(labels.family[keep])) < 20:
                continue
            delta = np.column_stack([rows[a]["rr"] - rows[b]["rr"] for a, b in PAIRS])[keep]
            point, band = benchmark.round_grade.intervals(labels.family[keep], delta[..., None], draws=8192)
            contrasts[k] = {
                f"{a} - {b}": dict(
                    delta=float(delta[:, j].mean()),
                    ci95=point[j, 0].tolist(),
                    simultaneous95=band[j, 0].tolist(),
                )
                for j, (a, b) in enumerate(PAIRS)
            }
        extras = {}
        if order != "within_raw":
            for name in ("first", "match"):
                observations = {k: dict(rr=v[name].astype(float)) for k, v in rows.items()}
                point, ci = benchmark.compare(role, labels.family, labels.cells, observations, PAIRS)
                extras[name] = dict(points=point, confidence=ci)
        result[order] = dict(
            points=points, confidence=confidence, detail=detail, contrasts=contrasts, extras=extras
        )
        print(order, points, confidence["three - free"], flush=True)
    return dict(
        role=role,
        gate=pin,
        grader=digest(__file__),
        family=sha(labels.family),
        truth=sha(labels.truth_key),
        owners=doc["owners"],
        contacts={k: int(m.sum()) for k, m in contacts.items()},
        results=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=issue.source.ROLES)
    p.add_argument("--gate", required=True)
    args = p.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        issue.io.publish(issue.ROOT / args.role / "grade.json", scope, **run(args.role, args.gate))
