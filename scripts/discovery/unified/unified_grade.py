"""Grade a single frozen inverse on all generated and indexed rivals, including displacement."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from casmi import cache, metric, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import catalogue_replay as catalogue
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_grade as certificates
from scripts.discovery import inverse_writer_comp_issue as physical
from scripts.discovery import inverse_writer_compete as database
from scripts.discovery import panel_targets
from scripts.discovery.frontier_real import require

ROTATION = Path("data/tmp/discovery_rotation_grade_20261211")
FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"
DB = "27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee"
REFERENCE = "9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae"
DEDUP = "85807a6d4c0468e9ebe29fdc3f97ace6742ffba1be4bbbcaeaf6978da666f228"
METRICS = ("rr25", "first", "recall25")
ARMS = ("indexed", "generated", "union")
DRAWS = 4096


def sample(owners, missing, size=1024):
    """Independently reconstruct the approved selection before looking at any grades."""

    def order(j):
        owner = int(owners[j])
        h = hashlib.blake2b(owner.to_bytes(8, "little"), digest_size=16, person=b"casmi-unified-v1")
        return h.digest(), owner

    present = np.flatnonzero(~missing)
    require(
        len(present) >= size > 0 and missing.dtype == bool and missing.shape == owners.shape, "bad sample"
    )
    selected = sorted(present, key=order)[:size]
    return np.sort(np.r_[np.flatnonzero(missing), selected])


def verified(path, digest):
    require(path.is_file() and not path.is_symlink() and grammar.digest(path) == digest, f"invalid {path}")
    return path


def controls(bank, layout):
    """Require exact agreement with the issue and grade that established the DB reference."""
    root = ROTATION / "issue"
    signed = json.loads(verified(root / "scores.json", DB).read_bytes())
    b = signed["binding"]
    axes = dict(
        owners=bank.owners,
        groups=bank.group,
        representatives=bank.rep_start,
        formula=bank.formula,
        candidates=bank.off,
        offsets=layout.scores,
    )
    require(
        b["arms"] == ["rot_catalogue", "rot_pair"]
        and b["shape"] == [2, int(layout.scores[-1])]
        and b["fit"] == FIT
        and b["catalogue"] == catalogue.RECEIPT_SHA
        and all(b[k] == grammar.sha(v) for k, v in axes.items())
        and b["allow_promotion"] is False,
        "mismatched DB scores",
    )
    path = verified(root / "scores.f32", signed["sha256"])
    tape = np.memmap(path, mode="r", dtype="<f4").reshape(b["shape"])[1]
    root = ROTATION / "grade"
    old = json.loads(verified(root / "grade.json", REFERENCE).read_bytes())
    require(
        old["issued"] == DB
        and old["fit"] == FIT
        and old["answers"] == catalogue.ANSWER_SHA
        and old["catalogue"] == catalogue.RECEIPT_SHA
        and old["allow_promotion"] is False
        and old["arms"] == ["catalogue", "pair", "rot_catalogue", "rot_pair"],
        "mismatched reference grade",
    )
    shape = old["payload_shapes"]["counts"]
    require(shape == [2, len(bank.owners), 4, 2], "unexpected reference shape")
    counts = np.fromfile(verified(root / "counts.i32", old["counts"]), dtype="<i4").reshape(shape)[0, :, 3]
    shape = old["payload_shapes"]["order"]
    require(shape == [4, len(bank.owners), metric.MAX_RANK], "unexpected reference order")
    order = np.fromfile(verified(root / "order.i32", old["order"]), dtype="<i4").reshape(shape)[3]
    totals = credit(counts).mean(0)
    truth = old["cells"]["all"]["scores"]["rot_pair"]
    require(np.allclose(totals, [truth[k] for k in METRICS], rtol=0, atol=1e-12), "changed 38232 control")
    return tape, counts, order


def leaders(db, physical):
    """Recover the same stable physical top rows, including ties at the limit."""
    ids = np.arange(len(db))
    if len(db) > metric.MAX_RANK:
        cutoff = np.partition(db, -metric.MAX_RANK)[-metric.MAX_RANK]
        ids = np.flatnonzero(db >= cutoff)
    best = ids[np.argsort(-db[ids], kind="stable")[: metric.MAX_RANK]]
    result = np.full(metric.MAX_RANK, -1, np.int32)
    result[: len(best)] = physical + best
    return result


def check_menu(menu, owners, formula, scores):
    ptr, slots = menu["ptr"], menu["slots"]
    rows = menu["exact"]
    off, group = menu["off"], menu["group"]
    unique, mapping = np.unique(formula, axis=0, return_inverse=True)
    require(
        np.array_equal(owners, menu["owners"])
        and np.array_equal(formula, menu["formula"])
        and np.array_equal(group, mapping.ravel())
        and len(off) == len(unique) + 1
        and len(ptr) == len(owners) + 1
        and rows.ndim == 2
        and rows.dtype == np.int32
        and ptr[0] == off[0] == 0
        and ptr[-1] == len(slots)
        and off[-1] == len(rows)
        and np.all(np.diff(off) >= 0)
        and np.all((np.diff(ptr) >= 0) & (np.diff(ptr) <= 1024))
        and scores.shape == slots.shape
        and scores.ndim == 1
        and scores.dtype == np.float32
        and np.isfinite(scores).all()
        and all(v.ndim == 1 and v.dtype.kind == "i" for v in (ptr, slots, off, group)),
        "changed owners, formula, addresses or scores",
    )
    for j, k in enumerate(group):
        ids = slots[ptr[j] : ptr[j + 1]]
        require(
            not len(ids) or (off[k] <= ids[0] <= ids[-1] < off[k + 1] and (np.diff(ids) > 0).all()),
            "foreign or repeated slot",
        )
    for a, b in zip(off[:-1], off[1:], strict=True):
        chunk = rows[a:b]
        view = chunk.view(f"V{chunk.shape[1] * chunk.itemsize}").ravel()
        require(
            np.array_equal(view, np.unique(view))
            and ((chunk[:, -1] > 0) & (chunk[:, -1] < chunk.shape[1])).all(),
            "unordered or duplicate graph",
        )


def cached_repeats(menu):
    """Reuse only previously verified exact graph checks. Never read prior model prices."""
    old = physical.previous()
    doc = json.loads(verified(database.ROOT / "competition.json", DEDUP).read_bytes())
    require(
        doc["allow_promotion"] is False and doc["code"] == grammar.digest(database.__file__), "changed dedup"
    )
    with np.load(verified(database.ROOT / "competition.npz", doc["outputs"]), allow_pickle=False) as f:
        mask = f["repeated"]
        require(mask.shape == (len(old["exact"]),) and mask.dtype == bool, "wrong identity axis")
    known = np.zeros_like(mask)
    known[old["slots"][old["sources"] & 1 != 0]] = True
    indices = menu["old"]
    require(
        len(indices) == len(menu["exact"]) and (indices >= -1).all() and (indices < len(mask)).all(),
        "invalid cached address",
    )
    ids = np.flatnonzero(indices >= 0)
    for start in range(0, len(ids), 8192):
        sl = ids[start : start + 8192]
        require(np.array_equal(old["exact"][indices[sl]], menu["exact"][sl]), "stale certificate")
    checked = (indices >= 0) & known[indices]
    return checked, checked & mask[indices]


def duplicates(menu, bank, query, columns):
    archive = DigestStore()
    archive.check()
    identity = archive.identity
    checked, repeated = cached_repeats(menu)
    for k, (a, b) in enumerate(zip(menu["off"][:-1], menu["off"][1:], strict=True)):
        fresh = np.flatnonzero(~checked[a:b]) + a
        if not len(fresh):
            continue
        j = query[np.flatnonzero(menu["group"] == k)[0]]
        group = bank.group[j]
        start = bank.rep_start[group]
        rows = np.arange(start, start + bank.off[group + 1] - bank.off[group])
        repeated[fresh] = database.duplicates(menu["exact"][fresh], rows, identity, columns)
        if k % 32 == 31:
            cache.release_random()
    cache.release_random()
    return repeated, int(checked.sum())


def rank(scores, truth):
    """Count competing negatives only. Any correct occurrence at the highest score suffices."""
    if not truth.any():
        return metric.MAX_RANK, 0
    above, ties = metric.place(scores, scores[truth].max())
    return int((above & ~truth).sum()), int((ties & ~truth).sum())


def compare(db, answer, prices, correct, repeats):
    require(
        -1 <= answer < len(db)
        and np.isfinite(db).all()
        and prices.shape == correct.shape == repeats.shape
        and correct.dtype == repeats.dtype == bool
        and correct.sum() <= 1,
        "invalid target or duplicate axis",
    )
    db_truth = np.arange(len(db)) == answer
    require(answer >= 0 or not (correct & repeats).any(), "absent witness already in catalogue")
    merged = np.r_[db, prices[~repeats]]
    target = np.r_[db_truth, correct[~repeats]]
    return [rank(db, db_truth), rank(prices, correct), rank(merged, target)]


def credit(counts):
    higher, tied = counts[..., 0], counts[..., 1]
    first = (higher == 0) / (tied + 1)
    recall = np.clip((metric.MAX_RANK - higher) / (tied + 1), 0, 1)
    return np.stack((metric.expected_rr(higher, tied), first, recall), axis=-1)


def outside_envelope(formula, missing):
    """The dictionary was bounded by extrema of the original absent inventory set."""
    heavy = formula.sum(1) - formula[:, 1]
    minimum = np.maximum(3, (heavy + 2) // 3)
    maximum = 2 * heavy // 3
    cap = formula[missing].max(0)
    lo, hi = minimum[missing].min(), maximum[missing].max()
    return np.column_stack(
        (
            (formula > cap).any(1),
            minimum < lo,
            maximum > hi,
            (formula > 2 * cap).any(1) | (heavy < 2 * lo) | (heavy > 2 * hi),
        )
    )


def evaluate(menu, prices):
    bank, layout = catalogue.open_bank(catalogue.RECEIPT_SHA)
    tape, reference, order = controls(bank, layout)
    answers, _, families = catalogue.receiver(bank)
    absent = answers < 0
    query = sample(bank.owners, absent)
    require(absent.sum() == 446 and len(query) == 1470, "unexpected index coverage")
    check_menu(menu, bank.owners[query], bank.formula[bank.group[query]], prices)
    labels = panel_targets.load()
    train = np.flatnonzero(labels.fold != 0)
    ix = labels.indices(menu["owners"])
    family = families[query]
    require(
        np.array_equal(family, labels.family[ix])
        and (labels.fold[ix] == 0).all()
        and len(train) == 70902
        and not np.intersect1d(labels.keys[ix], labels.keys[train]).size
        and not np.intersect1d(family, labels.family[train]).size,
        "training contact",
    )
    columns = grammar.model.store_columns()
    repeated, cached = duplicates(menu, bank, query, columns)
    audit, counts = [], []
    for i, j in enumerate(query):
        db = tape[layout.scores[j] : layout.scores[j + 1]]
        require(np.array_equal(leaders(db, bank.rep_start[bank.group[j]]), order[j]), "changed DB order")
        sl = slice(*menu["ptr"][i : i + 2])
        ids = menu["slots"][sl]
        row = grammar.graph_arrays(columns, labels.rows[ix[i]])
        target = certificates.key(row)
        hits = certificates.grade.locate(menu["exact"][ids], target)
        local = -1 if absent[j] else answers[j] - layout.starts[j]
        same = repeated[ids]
        counts.append(compare(db, local, prices[sl], hits, same))
        best = np.max(prices[sl][~same], initial=-np.inf)
        audit.append(
            [len(ids), len(db), same.sum(), hits.sum(), (hits & same).sum(), best > db.max(), target is None]
        )
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    counts = np.asarray(counts, np.int32)
    require(np.array_equal(counts[:, 0], reference[query]), "changed DB grades")
    return (
        dict(
            owners=menu["owners"],
            family=family,
            missing=absent[query],
            counts=counts,
            audit=np.asarray(audit, np.int32),
            outside=outside_envelope(menu["formula"], absent[query]),
        ),
        credit(reference),
        absent,
        cached,
    )


def resample(delta, missing, family, draws=DRAWS):
    """Joint family draws retain correlation when one family spans both status strata."""
    _, cluster = np.unique(family, return_inverse=True)
    groups = int(cluster.max()) + 1
    table = np.zeros((groups, 2, delta.shape[1] + 1))
    np.add.at(table, (cluster, missing.astype(int)), np.column_stack((delta, np.ones(len(delta)))))
    rng = np.random.default_rng(38232)
    result = np.empty((draws, 2, delta.shape[1]))
    for a in range(0, draws, 64):
        n = min(64, draws - a)
        sampled = rng.integers(groups, size=(n, groups)) + groups * np.arange(n)[:, None]
        weights = np.bincount(sampled.ravel(), minlength=n * groups).reshape(n, groups)
        values = (weights @ table.reshape(groups, -1)).reshape(n, 2, -1)
        require((values[:, :, -1] > 0).all(), "empty bootstrap stratum")
        result[a : a + n] = values[:, :, :-1] / values[:, :, -1:]
    return result


def breakdown(values, family, audit):
    d = values[:, 2] - values[:, 0]
    return dict(
        n=len(values),
        families=len(np.unique(family)),
        gains=(d > 0).sum(0).tolist(),
        losses=(d < 0).sum(0).tolist(),
        means=dict(zip(ARMS, values.mean(0).tolist(), strict=True)),
        totals=dict(zip(ARMS, values.sum(0).tolist(), strict=True)),
        audit=audit.sum(0).tolist(),
        empty=int((audit[:, 0] == 0).sum()),
    )


def comparison(rows):
    """Post-judgement comparison of two separate decisions with the same search budget."""
    doc = json.loads(verified(database.ROOT / "competition.json", DEDUP).read_bytes())
    missing = rows["missing"]
    family = rows["family"][missing]
    with np.load(verified(database.ROOT / "competition.npz", doc["outputs"]), allow_pickle=False) as f:
        require(
            np.array_equal(f["owners"], rows["owners"][missing]) and np.array_equal(f["family"], family),
            "unmatched 38282 roster",
        )
        original = f["outcome"][:, 2][:, [6, 4, 5]]
        old = f["audit"][:, 5] > 0
    current = credit(rows["counts"][missing, 2])
    new = rows["audit"][missing, 3] > 0
    delta = current - original
    _, groups = np.unique(family, return_inverse=True)
    n = int(groups.max() + 1)
    weights = np.random.default_rng(38232).multinomial(n, np.full(n, 1 / n), size=DRAWS)
    totals = np.zeros((n, 3))
    np.add.at(totals, groups, delta)
    draws = (weights @ totals) / (weights @ np.bincount(groups))[:, None]
    return dict(
        baseline=original.mean(0).tolist(),
        delta=delta.mean(0).tolist(),
        ci95=np.quantile(draws, [0.025, 0.975], axis=0).T.tolist(),
        gains=(delta > 0).sum(0).tolist(),
        losses=(delta < 0).sum(0).tolist(),
        support={
            key: dict(n=int(mask.sum()), contribution=(delta[mask].sum(0) / len(delta)).tolist())
            for key, mask in (("new", new & ~old), ("lost", old & ~new), ("both", old & new))
        },
    )


def economics(rows, baseline, absent):
    values = credit(rows["counts"])
    audit, missing, family = rows["audit"], rows["missing"], rows["family"]
    delta = values[:, 2] - values[:, 0]
    means = np.stack([delta[~missing].mean(0), delta[missing].mean(0)])
    draws = resample(delta, missing, family)
    weights = dict(
        indexed=0.0, missing=1.0, sample=float(missing.mean()), population=float(absent.mean()), example=0.15
    )
    mix = np.array([[1 - p, p] for p in weights.values()])
    points, boot = mix @ means, mix @ draws
    bands = np.quantile(boot, [0.025, 0.975], axis=0).transpose(1, 2, 0)
    sd = boot.std(axis=0, ddof=1)
    z = np.divide(np.abs(boot - points), sd, out=np.zeros_like(boot), where=sd > 1e-13)
    err = sd * np.quantile(z.max(1), 0.95, axis=0)
    rates = {}
    for i, (k, p) in enumerate(weights.items()):
        rates[k] = dict(
            missing=p,
            delta=points[i].tolist(),
            ci95=bands[i].tolist(),
            simultaneous95=np.stack((points[i] - err[i], points[i] + err[i]), axis=1).tolist(),
        )

    # Signed controls are known for every owner. Adjust only the changes.
    def bins(x):
        return (x[:, 2] > 0).astype(int) + (x[:, 1] == 1)

    known = np.bincount(bins(baseline[~absent]), minlength=3)
    buckets = bins(values[~missing, 0])
    sampled = np.bincount(buckets, minlength=3)
    require((sampled > 0).all(), "unrepresented reference stratum")
    correction = np.average(delta[~missing], weights=(known / sampled)[buckets], axis=0)
    loss, gain = -means[0, 0], means[1, 0]
    reasons = rows["outside"]
    outside = reasons[:, :3].any(1) & ~missing
    covered = ~outside & ~missing
    return dict(
        metrics=METRICS,
        draws=DRAWS,
        rates=rates,
        observed_baseline=baseline.mean(0).tolist(),
        estimated_total=(baseline.mean(0) + points[list(weights).index("population")]).tolist(),
        break_even=float(loss / (loss + gain)) if loss >= 0 and gain > 0 else None,
        poststratified=dict(
            indexed_population=known.tolist(),
            indexed_sample=sampled.tolist(),
            delta=correction.tolist(),
            population=(correction * (~absent).mean() + means[1] * absent.mean()).tolist(),
        ),
        audit_fields=[
            "drawn",
            "indexed",
            "repeats",
            "exact",
            "exact_repeated",
            "new_beats_db_head",
            "uncertified_answer",
        ],
        indexed=breakdown(values[~missing], family[~missing], audit[~missing]),
        missing=breakdown(values[missing], family[missing], audit[missing]),
        inventory=dict(
            fields=["exceeds_element", "below_minimum", "above_maximum", "cannot_join"],
            bounds_exceeded=reasons[~missing].sum(0).tolist(),
            outside_indexed=int(outside.sum()),
            outside_empty=int((audit[outside, 0] == 0).sum()),
            inside_delta=delta[covered].mean(0).tolist(),
        ),
        relevant_ties=((rows["counts"][..., 1] > 0) & (rows["counts"][..., 0] < metric.MAX_RANK))
        .sum(0)
        .tolist(),
    )


def main():
    from scripts.discovery import unified_writer as issue

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    require(issue.DB == DB and issue.FIT == FIT, "wrong single model")
    root = issue.ROOT
    with usage.Scope() as scope:
        rows, baseline, absent, reused = evaluate(*issue.issued(args.pin))
        report = economics(rows, baseline, absent)
        report["previous_misses"] = comparison(rows)
        path = root / "decisions.npz"
        with path.open("xb") as stream:
            np.savez(stream, **rows)
        report.update(
            decisions=grammar.digest(path),
            issue=args.pin,
            writer=grammar.digest(issue.__file__),
            grade=grammar.digest(__file__),
            fit=FIT,
            database=DB,
            db_reference=REFERENCE,
            duplicate_cache=DEDUP,
            cached_comparisons=reused,
            answers=catalogue.ANSWER_SHA,
            oracle_inventory=True,
            allow_promotion=False,
        )
    report.update(process=usage.process(), scope=scope.report())
    grammar.stamp(root / "grade.json", report)
    print(report)


if __name__ == "__main__":
    main()
