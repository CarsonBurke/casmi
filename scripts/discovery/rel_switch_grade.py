"""Grade the frozen isomer exchange and separate ion dependence from a learned graph prior."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, usage
from scripts.discovery import (
    catalogue_replay,
    isomer_exchange,
    rel_bank,
    rel_issue_grade,
    rel_reader_grade,
    rel_switch,
    round_grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "d761ec428ca44bd766e9c953e7a92fdf111f8c9f507b67b8de183189187b16dd"
ARMS = ("joint", "swap", "sites", "swap_sites", "prior", "prior_sites")
EFFECTS = (
    "ions",
    "ions_disrupted",
    "interaction",
    "sites",
    "sites_swapped",
    "sites_prior",
    "sites_minus_prior",
    "joint_minus_prior",
)
METRICS = ("rr25", "first", "paid", "nll", "miss_nll", "miss_brier")


def effects(values):
    j, x, s, y, p, q = values.swapaxes(0, 1)
    return np.stack((j - x, s - y, (j - x) - (s - y), j - s, x - y, p - q, (j - s) - (p - q), j - p), axis=1)


def estimate(family, delta, names, metrics, draws=rel_reader_grade.DRAWS):
    result = rel_reader_grade.concentration(family)
    point = delta.mean(axis=0)
    require(point.shape == (len(names), len(metrics)), "contrast mismatch")
    if result["families"] < 2:
        return result
    lo, sim = round_grade.intervals(family, delta, draws=draws)
    result["contrasts"] = {
        name: {
            m: dict(delta=point[i, j], bootstrap95=lo[i, j].tolist(), simultaneous95=sim[i, j].tolist())
            for j, m in enumerate(metrics)
        }
        for i, name in enumerate(names)
    }
    return result


def summarize(family, source, use, values, names, metrics):
    pairs = np.stack([family[use], family[source[use]]], axis=1)
    components = isomer_exchange.component_labels(pairs)
    return dict(
        family=estimate(pairs[:, 0], values[use], names, metrics),
        component=estimate(components, values[use], names, metrics),
    )


def paired_margin(sid, target, source, truth, logits):
    """Difference of recipient-to-donor log odds at the *same* physical positions."""
    n, k = sid.shape
    donor = truth[source]
    matched = (donor[:, None] == sid) & (donor[:, None] >= 0)
    own = (truth[:, None] == sid) & (truth[:, None] >= 0)
    require(
        np.array_equal(np.where(own.any(1), own.argmax(1), k), target) and (matched.sum(1) <= 1).all(),
        "bad physical truth mapping",
    )
    eligible = (target < k) & matched.any(1) & (truth != donor)
    rows = np.flatnonzero(eligible)
    positions = matched.argmax(1)[rows]
    margins = []
    for name in ARMS[:4]:
        z = logits[name]
        margins.append(z[rows, target[rows]].astype(float) - z[rows, positions].astype(float))
    actual, exchanged, disrupted, both = margins
    effect = actual - exchanged
    scrambled = disrupted - both
    result = np.stack((effect, scrambled, effect - scrambled), axis=1)
    require(np.isfinite(result).all(), "invalid donor evidence")
    return eligible, np.stack((result, (result > 0) + 0.5 * (result == 0)), axis=-1)


def direction(menu, labels, assignment, logits):
    bank = menu.bits.bank
    truth = rel_bank.sids(bank, catalogue_replay.answers(bank))
    keep, d = paired_margin(menu.sid, labels.target, assignment.source, truth, logits)
    masks = dict(
        both_keys=keep,
        matched=keep & assignment.matched,
        native_first=keep & (labels.target == 0),
        other=keep & (labels.target > 0),
    )
    out = {}
    for name, take in masks.items():
        if take.any():
            values = np.zeros((len(keep), *d.shape[1:]))
            values[keep] = d
            out[name] = summarize(
                labels.family, assignment.source, take, values, EFFECTS[:3], ("log_odds", "positive")
            )
    return out


def response(logits, live):
    """Remove the per-owner offset before measuring sensitivity of relative prices."""
    natural = np.where(live, logits["joint"], 0.0).astype(float)
    moved = np.where(live, logits["swap"], 0.0).astype(float)
    diff = natural - moved
    count = live.sum(1)
    center = diff.sum(1) / count
    rms = np.sqrt(np.where(live, (diff - center[:, None]) ** 2, 0.0).sum(1) / count)
    changed = logits["joint"].argmax(1) != logits["swap"].argmax(1)
    return rms, changed


def grade():
    menu, assign, base, tape = rel_switch.load(PIN)
    rel_reader_grade.verify_tape(base, rel_switch.ISSUE, menu)
    labels = rel_issue_grade.attach(menu)
    logits = {}
    records = []
    for name in ARMS:
        price = base if name in base.arms else tape
        j = price.arms.index(name)
        z = logits[name] = price.logits[j]
        ranks, _ = rel_reader_grade.positions(z, labels.target)
        risks, _ = rel_reader_grade.posterior(z, price.miss[j], labels.target)
        records.append(np.column_stack((ranks, risks)))
    records = np.stack(records, axis=1)
    delta = effects(records)
    rms, changed = response(logits, menu.valid)
    cells = {}
    for name, take in dict(
        exchangeable=assign.exchanged,
        matched=assign.matched,
        adduct=assign.adduct,
        unmatched=assign.exchanged & ~assign.matched,
    ).items():
        scores = records[take].mean(0)
        rr = delta[take, 0, 0]
        cells[name] = dict(
            scores={k: dict(zip(METRICS, row, strict=True)) for k, row in zip(ARMS, scores, strict=True)},
            wins=int((rr > 0).sum()),
            losses=int((rr < 0).sum()),
            top_changed=int(changed[take].sum()),
            centered_rms=np.quantile(rms[take], [0.0, 0.1, 0.5, 0.9, 1.0]).tolist(),
            **summarize(labels.family, assign.source, take, delta, EFFECTS, METRICS),
        )
    return dict(
        schema="casmi.discovery.rel-switch-grade.v1",
        scores=PIN,
        labels=labels.sha256,
        fit=rel_switch.FIT,
        base=rel_switch.ISSUE,
        menu=menu.sha256,
        cells=cells,
        direction=direction(menu, labels, assign, logits),
        draws=rel_reader_grade.DRAWS,
        evaluator=data.digest(__file__),
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                rel_reader_grade,
                rel_switch,
                rel_issue_grade,
                metric,
                round_grade,
                round_grade.frozen,
                rel_bank,
                isomer_exchange,
                catalogue_replay,
            )
        },
        allow_promotion=False,
    )


if __name__ == "__main__":
    root = rel_switch.ROOT / "grade"
    require(not root.exists() and not root.is_symlink(), "already graded")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = grade()
    report.update(process=usage.process(), scope=scope.report())
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "grade"
        stage.mkdir()
        (stage / "grade.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
    print("Grade", data.digest(root / "grade.json"), report["process"], report["scope"])
    print({k: r["rr25"] for k, r in report["cells"]["exchangeable"]["family"]["contrasts"].items()})
