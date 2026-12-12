"""Post-seal assessment of edit position, conditional on donor and exact formula change."""

from __future__ import annotations

import json
from collections import Counter
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import cache, metric, usage
from casmi.inverse import local_transduction as edits
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import (
    analog_memory_historical as archive,
)
from scripts.discovery import (
    analog_memory_placement as issue,
)
from scripts.discovery import (
    cleavage_issue,
    panel_targets,
    rel_issue,
    rel_issue_grade,
    round_grade,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PROFILE = "d24862d4941a0dfd142faafcda89e9164f5cbbff5f09ae389c257555ee01d7a2"
PIN = "cf19f4a276bc6577ad052399f26ef449d2587f912390ec7b4adaad0a50ca48b3"
CLEAVAGE = "754b5f67d19ad0f6f0d4a1b7f58b0d47dc45c0914822047177c8c24b65e002ca"
COLUMNS = (*issue.model.NAMES, "uniform")
METRICS = ("pair", "rr25", "first", "ties")


def reduce_ties(keys, prices):
    unique, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    values = np.zeros((len(unique), prices.shape[1]), np.float64)
    np.add.at(values, inverse, prices)
    return unique, values / count[:, None]


def credit(z, target):
    require(len(z) > 1 and np.isfinite(z).all(), "missing competition")
    above, tied = metric.place(z, z[target])
    higher = above.sum(0)
    level = tied.sum(0) - 1
    n = len(z) - 1
    return np.stack(
        (
            1 - (higher + 0.5 * level) / n,
            metric.expected_rr(higher, level),
            (higher == 0) / (1 + level),
            level / n,
        ),
        axis=-1,
    )


def summary(rows, family, names=COLUMNS):
    if not rows:
        return dict(sets=0, owners=0)
    q, counts, values = zip(*rows, strict=True)
    owners, inv, denom = np.unique(q, return_inverse=True, return_counts=True)
    merged = np.zeros((len(owners), len(names), len(METRICS)), np.float64)
    np.add.at(merged, inv, values)
    merged /= denom[:, None, None]
    result = dict(
        sets=len(q),
        owners=len(owners),
        families=len(np.unique(family[owners])),
        mean_choices=float(np.mean(counts)),
        scores=dict(zip(names, merged.mean(0).tolist(), strict=True)),
    )
    contrasts = [("measured", n) for n in ("uniform", "direct", "opposite")] + [
        (n, "measured") for n in ("joint", "robust")
    ]
    if "structure" in names:
        contrasts.extend([("measured", "structure"), ("measured", "paired_joint")])
    if result["families"] >= 2:
        diff = np.stack([merged[:, names.index(a)] - merged[:, names.index(b)] for a, b in contrasts], axis=1)
        point, joint = round_grade.intervals(family[owners], diff)
        result["delta"] = {
            f"{a}-{b}": dict(
                mean=diff[:, i].mean(0).tolist(), point=point[i].tolist(), joint=joint[i].tolist()
            )
            for i, (a, b) in enumerate(contrasts)
        }
    return result


def draw(store, sid):
    require(0 <= sid < len(store["status"]) and not store["status"][sid], "missing literal drawing")
    return issue.graph.inputs(issue.inverse_writer.graph_arrays(store, sid))


def grade():
    begin = perf_counter()
    z = issue.load("proposals", PIN, PROFILE)
    menu = rel_issue.load_receiver()
    tape = cleavage_issue.load(CLEAVAGE, archive.FIT, "receiver")
    require(menu.sha256 == tape.menu, "changed incumbent support")
    joint = tape.logits[tape.arms.index("paired_joint")]
    donors = issue.analog_memory_donors.load(issue.measured.DONORS)
    aligned = issue.analog_memory_issue.load("receiver", issue.analog_memory.NEIGHBORS["receiver"])
    offset, take = issue.repeat(z["starts"], z["index"])
    d = z["parents"][z["index"], 0]
    who = z["owner"]
    require(
        np.array_equal(aligned.rows[who, z["column"]], d) and len(take) == len(z["scores"]) == 114533,
        "changed position ledger",
    )
    labels = rel_issue_grade.attach(menu)
    target = panel_targets.load()
    t = target.indices(menu.owners)
    require(
        np.array_equal(t, np.flatnonzero(target.fold == 0))
        and np.array_equal(labels.family, target.family[t]),
        "unknown receiver label role",
    )
    target_rows = target.rows[t]
    store = graph_cache().columns()
    index = DigestStore()
    index.check()
    ident = index.identity
    all_key = ident[target_rows]
    row = np.repeat(np.arange(len(who)), np.diff(offset))
    positive = np.unique(row[z["identity"][take] == all_key[who[row]]])
    print(
        "Certificate candidates",
        len(positive),
        len(np.unique(who[positive])),
        perf_counter() - begin,
        flush=True,
    )
    source = [[], [], [], []]
    fits = []
    matched = Counter()
    for counter, k in enumerate(positive):
        q = who[k]
        edges = slice(offset[k], offset[k + 1])
        ids = take[edges]
        moves = z["allowed"][ids]
        keys = z["identity"][ids]
        prices = z["scores"][edges]
        exact = all_key[q]
        parent = draw(store, donors.rows[d[k]])
        target_code = edits.code(*draw(store, target_rows[q]))
        mask = keys == exact
        require(len(target_code) > 0 and mask.any(), "missing target drawing")
        codes = {}
        # Digest is an address. Verify full literal equality for an answer,
        # every duplicated product and every physically offered comparison.
        slots = np.flatnonzero(menu.valid[q])
        db = ident[menu.sid[q, slots]]
        present = np.isin(keys, db)
        unique, rev, counts = np.unique(keys, return_inverse=True, return_counts=True)
        for j in np.flatnonzero(mask | present | (counts[rev] > 1)):
            code = edits.code(*edits._edit(*parent, moves[j]))
            require(len(code) and np.array_equal(code, codes.setdefault(keys[j], code)), "digest collision")
            if mask[j]:
                require(np.array_equal(code, target_code), "target certificate mismatch")
        if counter % 256 == 255:
            cache.release_random()
        fits.append(q)
        distinct, score = reduce_ties(keys, prices)
        require(np.array_equal(distinct, unique), "alignment changed")
        score = np.column_stack((score, np.zeros(len(score))))
        if len(distinct) < 2:
            matched["single_product"] += 1
            continue
        y = np.flatnonzero(distinct == exact)[0]
        observed = credit(score, y)
        source[0].append((q, len(score), observed))
        if min(z["counts"][k, :2]) > 0:
            source[1].append((q, len(score), observed))
        for rule in np.unique(moves[mask, 0]):
            selected = moves[:, 0] == rule
            keys_r, prices_r = reduce_ties(keys[selected], prices[selected])
            if len(keys_r) > 1:
                where = np.flatnonzero(keys_r == exact)[0]
                v = credit(np.column_stack((prices_r, np.zeros(len(keys_r)))), where)
                source[2].append((q, len(keys_r), v))
                matched[edits.NAMES[edits.RULES[rule, 0]]] += 1
        selected = np.flatnonzero(np.isin(db, distinct))
        if len(selected) < 2 or not np.any(exact == db[selected]):
            continue
        addresses = slots[selected]
        for pos, r in zip(addresses, selected, strict=True):
            actual = edits.code(*draw(store, menu.sid[q, pos]))
            require(np.array_equal(codes[db[r]], actual), "competitor certificate mismatch")
        truth = np.flatnonzero(db[selected] == exact)
        require(len(truth) == 1 and addresses[truth[0]] == labels.target[q], "name assignment collision")
        pick = np.searchsorted(distinct, db[selected])
        incumbent = np.column_stack((score[pick], menu.scores[q, addresses], joint[q, addresses]))
        source[3].append((q, len(pick), credit(incumbent, truth[0])))
    cache.release_random()
    owners, times = np.unique(fits, return_counts=True)
    report = dict(
        proposal=PIN,
        menu=menu.sha256,
        targets=target.sha256,
        labels=labels.sha256,
        paired=CLEAVAGE,
        total=len(menu.owners),
        pairs=len(positive),
        covered=len(owners),
        multiple=int((times > 1).sum()),
        unindexed=int((~labels.indexed[owners]).sum()),
        out128=int((labels.target[owners] >= menu.sid.shape[1]).sum()),
        out25=int((labels.target[owners] >= 25).sum()),
        measurements=list(METRICS),
        events=dict(matched),
        promotion=False,
        grader=data.digest(__file__),
    )
    for i, key in enumerate(("all", "both", "rule", "incumbent")):
        names = COLUMNS if i != 3 else (*COLUMNS, "structure", "paired_joint")
        report[key] = summary(source[i], labels.family, names)
        print(key, report[key]["owners"], report[key]["sets"], report[key].get("scores"), flush=True)
    return report


if __name__ == "__main__":
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = grade()
        report.update(process=usage.process(), scope=scope.report())
        path = issue.ROOT / "grade.json"
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print("Grade", data.digest(path))
    print(usage.process(), scope.report())
