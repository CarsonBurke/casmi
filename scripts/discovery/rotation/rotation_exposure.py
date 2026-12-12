"""Post-grade attribution of exact TRAIN answer exposure to fitting denominators."""

from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path

import numpy as np

from casmi import metric, usage
from scripts.discovery import catalogue_replay as catalogue
from scripts.discovery import isomer_support as fixed
from scripts.discovery import panel_targets, rotation_build, rotation_plan, rotation_support
from scripts.discovery.rotation_plan import EPOCHS, require

GRADE = Path("data/tmp/discovery_rotation_grade_20261211/grade")
GRADE_SHA = "9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae"
PARENT = "9405efa699d54fcb74957fc16f79668eea98468e4f4fed76fe0bdbee19a5f95f"
SCHEDULE = "6be220c52d91adb6e553250fa92af2f69de9332055be6f6f9fae66a7a92b70e2"
ARMS = ["catalogue", "pair", "rot_catalogue", "rot_pair"]


def read_grade():
    """Use the immutable grade, including all ties and catalogue misses."""
    raw = (GRADE / "grade.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == GRADE_SHA, "wrong grade")
    doc = json.loads(raw)
    shape = (2, 18038, 4, 2)
    require(
        doc["rotation"] == rotation_support.RECEIPT_SHA
        and doc["parent_grade"] == PARENT
        and doc["catalogue"] == catalogue.RECEIPT_SHA
        and doc["answers"] == catalogue.ANSWER_SHA
        and doc["arms"] == ARMS
        and doc["allow_promotion"] is False
        and list(shape) == doc["payload_shapes"]["counts"],
        "unmatched parents",
    )
    values = (GRADE / "counts.i32").read_bytes()
    require(hashlib.sha256(values).hexdigest() == doc["counts"], "changed counts")
    counts = np.frombuffer(values, "<i4").reshape(shape)[0]
    require((counts >= 0).all(), "invalid target counts")
    credit = metric.expected_rr(counts[:, :, 0], counts[:, :, 1])
    means = np.array([doc["cells"]["all"]["scores"][arm]["rr25"] for arm in ARMS])
    np.testing.assert_allclose(credit.mean(0), means, atol=1e-12, rtol=0)
    return credit


def lookup(source, targets):
    """Exact row indices or −1, without materializing a dense native index."""
    pos = np.searchsorted(source, targets)
    valid = pos < len(source)
    result = np.full(len(targets), -1, np.int64)
    valid[valid] = source[pos[valid]] == targets[valid]
    result[valid] = pos[valid]
    return result


def exposure(bank, extra, maps, receiver, answers):
    g = receiver.group
    address = np.where(answers >= 0, answers - receiver.off[g] + receiver.rep_start[g], -1)
    require(len(np.unique(address[address >= 0])) == (answers >= 0).sum(), "repeated answer")
    order = bank.rep_start.argsort()
    order = order[bank.native[order] > 0]
    found = lookup(bank.rep_start[order], receiver.rep_start[g])
    yes = found >= 0
    group = order[found.clip(min=0)]
    require(
        np.array_equal(bank.formula[group[yes]], receiver.formula[g[yes]])
        and np.array_equal(bank.native[group[yes]], np.diff(receiver.off)[g[yes]]),
        "misaligned physical groups",
    )
    eligible = yes & (address >= 0)
    pop = np.where(eligible, bank.population[group], 0)
    count = np.where(eligible, np.bincount(bank.group)[group], 0)
    base_order = bank.address.argsort()
    ix = lookup(bank.address[base_order], address)
    original = ix >= 0
    ix[original] = base_order[ix[original]]
    more = lookup(extra, address)
    require(not (original & (more >= 0)).any(), "overlapping draws")
    ix[more >= 0] = len(base_order) + more[more >= 0]
    seen = np.bincount(maps[:, :-1].ravel())
    times = np.where(ix >= 0, seen[ix.clip(min=0)], 0)
    k = np.minimum(fixed.K, pop)
    require(
        not np.any((times > 0) & ~eligible)
        and not np.any((times == 0) & eligible & (pop <= EPOCHS * k))
        and np.all(times <= EPOCHS)
        and np.array_equal(original & (times > 0), original),
        "inconsistent exposure",
    )
    return pop, count, original, times


def cohorts(pop, original, times, covered):
    active = pop > 0
    k = np.minimum(fixed.K, pop)
    neutral = ~original & active
    columns = dict(
        all=np.ones(len(pop)),
        missing=~covered,
        no_group=covered & ~active,
        never=active & (times == 0),
        new=neutral & (times > 0),
        fixed=original,
    )
    require(np.all(sum(v.astype(int) for k0, v in columns.items() if k0 != "all") == 1), "wrong population")
    contrasts = []
    for name, draw, n, k1 in (
        ("new", neutral & (times > 0), np.where(neutral, pop - k, 0), (EPOCHS - 1) * k),
        ("fixed", original, pop, k),
    ):
        p = np.minimum(n, k1) / np.maximum(1, n)
        columns[name + "_in"] = (1 - p) * draw
        columns[name + "_out"] = p * ~draw
        contrasts.append((name + "_in", name + "_out"))
    return columns, contrasts


def estimates(values, family, columns, comparisons, draws=4096):
    """Bootstrap weighted paired changes and differences jointly by molecular family."""
    groups, code = np.unique(family, return_inverse=True)
    names = list(columns)
    weights = np.column_stack(list(columns.values())).astype(float)
    require((weights.sum(0) > 0).all(), "empty exposure stratum")
    delta = values[:, 2:] - values[:, :2]
    data = np.concatenate((weights[:, :, None], weights[:, :, None] * delta[:, None, :]), axis=2)
    totals = np.column_stack([np.bincount(code, v) for v in data.reshape(len(values), -1).T])
    cells = 6
    labels = names[:cells] + [a.removesuffix("_in") + "_balanced" for a, _ in comparisons]

    def contrast(raw):
        a = raw.reshape(-1, len(names), 3)
        require(np.all(a[:, :, 0] > 0), "empty bootstrap stratum")
        x = a[:, :, 1:] / a[:, :, :1]
        return np.concatenate(
            [
                x[:, :cells],
                np.stack([x[:, names.index(i)] - x[:, names.index(j)] for i, j in comparisons], axis=1),
            ],
            axis=1,
        )

    mean = contrast(totals.sum(0))[0]
    samples = np.empty((draws, *mean.shape))
    rng = np.random.default_rng(38015)
    n = len(groups)
    for i in range(0, draws, 64):
        m = min(draws - i, 64)
        pick = rng.integers(n, size=(m, n)) + n * np.arange(m)[:, None]
        w = np.bincount(pick.ravel(), minlength=m * n).reshape(m, n).astype(float)
        samples[i : i + m] = contrast(w @ totals)
    std = samples.std(axis=0, ddof=1)
    dev = np.divide(np.abs(samples - mean), std, out=np.zeros_like(samples), where=std > 1e-14)
    radius = np.quantile(dev.max(axis=(1, 2)), 0.95) * std
    return {
        label: np.column_stack((a, a - b, a + b)).round(7).tolist()
        for label, a, b in zip(labels, mean, radius, strict=True)
    }


def run():
    values = read_grade()
    bank = fixed.load()
    bank.bits._mmap.madvise(mmap.MADV_DONTNEED)
    support = rotation_support.load(bank)
    forbidden = rotation_build.exclusions(bank)
    order, extra = rotation_plan.sample(bank, forbidden)
    require(
        np.array_equal(order, support.order) and fixed._sha(extra) == rotation_support.ADDRESS_SHA,
        "wrong physical support",
    )
    maps, _ = rotation_support.address_maps(bank, support.order)
    require(fixed._sha(maps) == SCHEDULE, "changed schedule")
    receiver = catalogue.load()
    answers, keys, family = catalogue.receiver(receiver)
    labels = panel_targets.load()
    ids = labels.indices(bank.owners)
    require(
        fixed._sha(labels.keys[ids]) == bank.binding["keys"]
        and not np.isin(bank.owners, receiver.owners).any()
        and not np.isin(keys, labels.keys[ids]).any()
        and not np.isin(family, labels.family[ids]).any(),
        "receiver positive contact",
    )
    require(not values[answers < 0].any(), "nonzero misses")
    pop, count, original, times = exposure(bank, extra, maps, receiver, answers)
    columns, contrasts = cohorts(pop, original, times, answers >= 0)
    print(
        "owner counts",
        dict(
            negative_epochs=np.bincount(times).tolist(),
            old=int(original.sum()),
            old_comparisons=int(count[original].sum() * EPOCHS),
            new=int((times > 0).sum()),
            new_comparisons=int(count @ times),
        ),
    )
    for name, w in columns.items():
        use = w > 0
        print(
            name,
            int(use.sum()),
            len(np.unique(family[use])),
            float(w.sum()),
            np.average(values, axis=0, weights=w).round(7).tolist(),
            "exposure",
            np.quantile(times[use], [0, 0.5, 1]).tolist(),
            "size",
            float(np.median(pop[use])),
        )
    print(json.dumps(estimates(values, family, columns, contrasts)))


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
