"""Audit interaction support in the frozen 38057 fitting schedule."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import isomer_hard_fit as hard
from scripts.discovery import isomer_support, panel_nested, refit_structure
from scripts.discovery import refit_model as trainer
from scripts.discovery import refit_model_data as data

ROOT = Path("data/tmp/discovery_isomer_coverage_20261211")


def pairs(group):
    """Upper-triangular exact-composition pairs, never an all-owner matrix."""
    order = np.argsort(group, kind="stable")
    end = np.cumsum(np.bincount(group))[group[order]]
    count = end - np.arange(len(group)) - 1
    i = np.repeat(np.arange(len(group)), count)
    j = i + 1 + np.arange(len(i)) - (count.cumsum() - count)[i]
    return order[i], order[j]


def batch_ids(ids, live):
    count = int(live.sum())
    n, t = len(ids), ids.shape[1]
    expected = np.arange(count)
    dest = np.broadcast_to(np.arange(t)[:, None], live.shape)[live]
    assigned = np.empty((count, n), dtype=np.int16)
    for epoch, b in enumerate(ids):
        row = b[live]
        data.require(np.array_equal(np.sort(row), expected), "missing or repeated fitting owner")
        assigned[row, epoch] = dest
    return assigned


def interactions(group, fp, assigned):
    i, j = pairs(group)
    n = len(group)
    data.require(len(i) > 0 and assigned.shape[0] == n and fp.shape[0] == n, "wrong axes")
    mass = np.bitwise_count(fp).sum(axis=1, dtype=np.int32)
    data.require((mass > 0).all(), "empty target fingerprint")
    similarity = np.empty(len(i))
    times = np.empty(len(i), dtype=np.int16)
    # The exact cohort test uses all epochs, preserving split chunks at
    # batch boundaries. Keep the temporary intersection rows contiguous.
    for a in range(0, len(i), 8192):
        sl = slice(a, a + 8192)
        x, y = i[sl], j[sl]
        overlap = np.bitwise_count(fp[x] & fp[y]).sum(axis=1, dtype=np.int32)
        similarity[sl] = overlap / (mass[x] + mass[y] - overlap)
        times[sl] = (assigned[x] == assigned[y]).sum(1)
    max_seen = np.full(n, -1.0)
    nearest = np.full(n, -1.0)
    seen = times > 0
    visible = np.where(seen, similarity, -1.0)
    for rows in (i, j):
        np.maximum.at(nearest, rows, similarity)
        np.maximum.at(max_seen, rows, visible)
    competitive = nearest >= 0
    data.require(np.array_equal(competitive, np.bincount(group)[group] > 1), "lost competitive owner")
    complete = times == assigned.shape[1]
    invalid = np.zeros(n, dtype=bool)
    invalid[i[~complete]] = True
    invalid[j[~complete]] = True
    return dict(
        pairs=len(i),
        visible_pairs=int(seen.sum()),
        every_epoch=int(complete.sum()),
        coverage=float(times.mean() / assigned.shape[1]),
        repetitions=np.bincount(times, minlength=assigned.shape[1] + 1).tolist(),
        eligible_owners=int(competitive.sum()),
        never_met_any=int((competitive & (max_seen < 0)).sum()),
        retained_nearest=int((competitive & (nearest == max_seen)).sum()),
        partial_owners=int(invalid.sum()),
        partial_within_chunk_size=int((invalid & (np.bincount(group)[group] <= 32)).sum()),
        proximity={
            str(cut): dict(
                eligible=int((nearest >= cut).sum()),
                seen=int((max_seen >= cut).sum()),
                pairs=int((similarity >= cut).sum()),
                seen_pairs=int(((similarity >= cut) & seen).sum()),
            )
            for cut in (0.65, 0.80)
        },
    )


def rotation(population, draw, epochs):
    valid = population > 0
    m, k = population[valid], draw[valid]
    data.require(len(m) and (k > 0).all() and (k <= m).all(), "invalid eligible set")
    one = k / m
    return dict(
        eligible_owners=len(m),
        pairs=int(m.sum()),
        inclusion={
            key: dict(
                median=float(np.median(v)),
                mean=float(v.mean()),
                pair_weighted=float(np.average(v, weights=m)),
                expected_distinct=float(v @ m),
            )
            for key, v in (
                ("fixed", one),
                ("independent", 1 - (1 - one) ** epochs),
                ("disjoint", np.minimum(1, epochs * one)),
            )
        },
    )


def measure():
    record = hard.original()
    plan = panel_nested.Plan()
    data.require(plan.sha256 == data.PLAN, "unexpected physical plan")
    role = plan.fit_rows(data.TEACHER)
    fit = refit_structure.load().for_fit(role, teacher=data.TEACHER)
    support = isomer_support.load()
    group = data.formula_ids(fit.formula)
    data.require(
        np.array_equal(group, support.group)
        and np.array_equal(fit.owners, support.owners)
        and support.binding["pairs"] == record["binding"]["pairs"] == data.sha(role),
        "incompatible owner assignment",
    )
    ids, live = data.grouped_batches(group, trainer.EPOCHS)
    data.require(
        data.sha(ids) == record["schedule"]["rows"] and data.sha(live) == record["schedule"]["live"],
        "different training schedule",
    )
    fp = fit.bits[:, :256].copy().view("<u8")
    return dict(
        fit=hard.FIT,
        owners=len(group),
        batches=record["schedule"]["rows"],
        labelled=interactions(group, fp, batch_ids(ids, live)),
        proposal=rotation(support.population[group], np.diff(support.off)[group], trainer.EPOCHS),
        source=data.digest(__file__),
        allow_promotion=False,
    )


def main():
    with usage.Scope() as scope:
        doc = measure()
    doc.update(scope=scope.report(), process=usage.process())
    ROOT.mkdir(exist_ok=False)
    raw = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)
    (ROOT / "report.json").write_text(raw + "\n")
    print(raw)


if __name__ == "__main__":
    main()
