"""One-model writer decisions with paired live search and a common challenge list."""

from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import cache, usage
from casmi.structure.digests import DigestStore
from scripts.discovery import (
    counterjoin,
    join_grade,
    join_issue,
    join_proposals,
    refit_structure,
    rotation_exposure,
    rotation_support,
    unified_conditional,
    unified_parity,
    unified_writer,
)
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import unified_grade as grade
from scripts.discovery.frontier_real import require
from scripts.discovery.unified_conditional import PRIORS, conditional, normalize

ROOT = Path("data/tmp/discovery_join_decisions_20261212")
MODELS = ("structure", "decoy", "transfer", "both")
LIVE = ("structure", "both")
CASES = tuple(f"fixed_{m}" for m in MODELS) + tuple(f"live_{m}" for m in LIVE)
POLICIES = (*grade.ARMS, *PRIORS)
AUDIT = ("drawn", "duplicates", "exact", "exact_repeated", "new_beats_db_head")
SCORES = ("db_head", "novel_head", "db_truth", "drawn_truth", "novel_wrong", "novel_mass")


def control(pin, size):
    root = join_issue.ROOT / "grade"
    ref = json.loads(grade.verified(root / "grade.json", pin).read_bytes())
    shape = dict(order=[4, size, 25], counts=[2, size, 4, 2])
    require(
        tuple(ref["arms"]) == MODELS == join_grade.ARMS
        and ref["payload_shapes"] == shape
        and ref["catalogue"] == grade.catalogue.RECEIPT_SHA
        and ref["answers"] == grade.catalogue.ANSWER_SHA
        and ref["reference"] == join_grade.REFERENCE
        and ref["counterjoin"] == counterjoin.RECEIPT_SHA
        and ref["rotation"] == rotation_support.RECEIPT_SHA
        and ref["evaluator"] == grammar.digest(join_grade.__file__)
        and ref["allow_promotion"] is False,
        "foreign catalogue grade",
    )

    def read(name):
        path = grade.verified(root / f"{name}.i32", ref[name])
        return np.fromfile(path, "<i4").reshape(shape[name])

    counts = read("counts")[0]
    expected = [[ref["cells"]["all"]["scores"][m][k] for k in grade.METRICS] for m in MODELS]
    require(np.allclose(grade.credit(counts).mean(0), expected, rtol=0, atol=1e-12), "changed controls")
    return ref, counts, read("order")


def exposures(bank, answers, labels, query):
    """Audit common catalogue negatives and the additional exchanged products separately."""
    fixed = rotation_exposure.fixed.load()
    fixed.bits._mmap.madvise(mmap.MADV_DONTNEED)
    support = rotation_support.load(fixed)
    forbidden = rotation_exposure.rotation_build.exclusions(fixed)
    order, extra = rotation_exposure.rotation_plan.sample(fixed, forbidden)
    maps, _ = rotation_support.address_maps(fixed, order)
    require(
        np.array_equal(order, support.order)
        and grammar.sha(extra) == rotation_support.ADDRESS_SHA
        and grammar.sha(maps) == rotation_exposure.SCHEDULE,
        "changed rotation",
    )
    _, _, _, times = rotation_exposure.exposure(fixed, extra, maps, bank, answers)
    require(np.count_nonzero(times) == 5003, "changed rotation exposure")
    del maps, order, extra, support
    train = labels.indices(fixed.owners)
    receiver = labels.indices(bank.owners[query])
    require(
        np.array_equal(train, np.flatnonzero(labels.fold != 0))
        and len(train) == 70902
        and (labels.fold[receiver] == 0).all()
        and grammar.sha(labels.keys[train]) == fixed.binding["keys"]
        and all(
            not np.intersect1d(x[train], x[receiver]).size
            for x in (labels.keys, labels.family, labels.rows, labels.owners)
        ),
        "training contact",
    )
    negatives = counterjoin.load()
    require(np.array_equal(fixed.owners, negatives.owners), "changed fit owners")
    truth = refit_structure.load()
    require(np.array_equal(truth.owners, labels.owners), "unmatched target features")
    bits = truth.bits[receiver]
    # The non-torsion prefix survives the known torsion ring ordering discrepancy.
    common = bit_contacts(bits, negatives.bits)
    return receiver, times[query], common


def bit_contacts(answers, negatives):
    """Check equal packed values byte for byte. A feature contact need not be an identity."""
    from scripts.discovery.counterjoin_issue import hashes

    a = hashes(answers.view(np.uint64))
    b = hashes(negatives.view(np.uint64))
    found = np.zeros((len(a), 2), bool)
    for i in np.flatnonzero(np.isin(a, b, kind="sort")):
        contact = negatives[b == a[i]] == answers[i]
        found[i] = [contact[:, :1024].all(1).any(), contact.all(1).any()]
    return found


def prior_menu(owners, family, missing, formula):
    root = unified_writer.ROOT
    signed = json.loads(grade.verified(root / "grade.json", unified_parity.GRADE).read_bytes())
    require(
        signed["issue"] == unified_conditional.PIN
        and signed["fit"] == grade.FIT
        and signed["database"] == grade.DB
        and signed["grade"] == grammar.digest(grade.__file__)
        and signed["writer"] == grammar.digest(unified_writer.__file__)
        and signed["allow_promotion"] is False,
        "changed prior grade",
    )
    with np.load(grade.verified(root / "decisions.npz", signed["decisions"]), allow_pickle=False) as f:
        require(
            np.array_equal(f["owners"], owners)
            and np.array_equal(f["family"], family)
            and np.array_equal(f["missing"], missing),
            "changed challenge population",
        )
        audit = f["audit"]
    menu, original = unified_writer.issued(unified_conditional.PIN)
    grade.check_menu(menu, owners, formula, original)
    return menu, audit


def reuse(menu, k, field, previous, repeated):
    """A prior physical index conveys a duplicate decision only within its exact inventory."""
    a, b = menu["off"][k : k + 2]
    start, end = previous["off"][k : k + 2]
    index = menu[field][a:b]
    positive = index >= 0
    take = index[positive]
    require(
        (index >= -1).all()
        and ((start <= take) & (take < end)).all()
        and np.array_equal(previous["exact"][take], menu["exact"][a:b][positive]),
        "foreign cached graph",
    )
    return positive, repeated[take]


def duplicates(menus, bank, query, audit, columns):
    """One exact database comparison per fresh drawing in each family of proposal lists."""
    archive = DigestStore()
    archive.check()
    identity = archive.identity
    fixed = menus[0]
    codes = grade.database.digests(fixed["exact"])
    masks = [np.zeros(len(m["exact"]), bool) for m in menus]
    _, first = np.unique(fixed["group"], return_index=True)
    for k, owner in enumerate(first):
        group = bank.group[query[owner]]
        start = bank.rep_start[group]
        width = bank.off[group + 1] - bank.off[group]
        a, b = fixed["off"][k : k + 2]
        physical = np.arange(start, start + width)
        # Match against the same digest store as 38298. Every owner must recover
        # exactly the certified number of repeats, with no ambiguous addresses.
        existing = np.sort(identity[start : start + width])
        lo = np.searchsorted(existing, codes[a:b])
        hi = np.searchsorted(existing, codes[a:b], side="right")
        require((hi - lo <= 1).all(), "ambiguous original database contact")
        masks[0][a:b] = hi > lo
        for j in (1, 2):
            menu = menus[j]
            a, b = menu["off"][k : k + 2]
            known = np.zeros(b - a, bool)
            current = masks[j][a:b]
            for prev, field in enumerate(("prior", "reference")[:j]):
                same, result = reuse(menu, k, field, menus[prev], masks[prev])
                require((~known[same] | (current[same] == result)).all(), "duplicate conflict")
                current[same] = result
                known |= same
            if not known.all():
                current[~known] = grade.database.duplicates(
                    menu["exact"][a:b][~known], physical, identity, columns
                )
        if k % 32 == 31:
            cache.release_random()
    cache.release_random()
    hits = masks[0][fixed["slots"]]
    counts = np.diff(np.r_[0, hits.cumsum()][fixed["ptr"]])
    require(np.array_equal(counts, audit[:, 2]), "changed prior duplicate decisions")
    return masks


def decide(db, answer, prices, hits, repeated):
    """Return tie counts for five fixed policies and source evidence before revealing ranks."""
    ranks = grade.compare(db, answer, prices, hits, repeated)
    novel = prices[~repeated]
    correct = hits[~repeated]
    db_log, db_z = normalize(db)
    new_log, new_z = normalize(novel)
    targets = np.r_[np.arange(len(db)) == answer, correct]
    for p in PRIORS.values():
        ranks.append(grade.rank(conditional(db_log, new_log, p), targets))

    def best(x):
        return float(x.max()) if x.size else -np.inf

    threshold = best(db)
    head = best(novel)
    audit = (len(prices), repeated.sum(), hits.sum(), (hits & repeated).sum(), head > threshold)
    evidence = (
        threshold,
        head,
        db[answer] if answer >= 0 else -np.inf,
        best(prices[hits]),
        best(novel[~correct]),
        np.exp(new_z - np.logaddexp(new_z, db_z)),
    )
    return ranks, audit, evidence


def check_prices(prices, slots):
    require(
        prices.shape == slots.shape and prices.dtype == np.float32 and np.isfinite(prices).all(),
        "misaligned or invalid prices",
    )


def judge(menu, model_ids, costs, rows, query, starts, answers, target, repeated, counts, order, prior=None):
    ranks = np.empty((len(query), len(model_ids), len(POLICIES), 2), np.int32)
    audit = np.empty((*ranks.shape[:2], len(AUDIT)), np.int32)
    evidence = np.empty((*ranks.shape[:2], len(SCORES)), float)
    for prices in costs:
        check_prices(prices, menu["slots"])
    for i, j in enumerate(query):
        sl = slice(*menu["ptr"][i : i + 2])
        slots = menu["slots"][sl]
        hits = grade.certificates.grade.locate(menu["exact"][slots], target[i])
        dup = repeated[slots]
        if prior is not None:
            require(hits.sum() == prior[i, 3] and (hits & dup).sum() == prior[i, 4], "changed fixed support")
        for h, (m, prices) in enumerate(zip(model_ids, costs, strict=True)):
            tape = rows[MODELS[m]]
            db = tape["db_prices"][slice(*tape["db_ptr"][i : i + 2])]
            if prior is not None:
                require(np.array_equal(grade.leaders(db, starts[i]), order[m, j]), "changed database order")
            ranks[i, h], audit[i, h], evidence[i, h] = decide(db, answers[i], prices[sl], hits, dup)
            require(np.array_equal(ranks[i, h, 0], counts[j, m]), "changed database counts")
    return ranks, audit, evidence


def evaluate(args):
    from scripts.discovery import join_fixed

    ref, counts, order = control(args.reference, 18038)
    links = json.loads(grade.verified(join_fixed.ROOT / "links.json", args.fixed).read_bytes())
    require(
        args.structure == join_fixed.ORIGINAL
        and links["both"] == args.both
        and links["fit"] == ref["fit"]
        and links["database"] == ref["issued"],
        "different fixed and live models or catalogue controls",
    )
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    answers, _, family = grade.catalogue.receiver(bank)
    absent = answers < 0
    query = grade.sample(bank.owners, absent)
    require(len(query) == 1470 and absent.sum() == 446, "changed sample")
    labels = grade.panel_targets.load()
    selected, epochs, contacts = exposures(bank, answers, labels, query)
    require(np.array_equal(labels.family[selected], family[query]), "changed family")
    owners, missing = bank.owners[query], absent[query]
    formula = bank.formula[bank.group[query]]
    starts = bank.rep_start[bank.group[query]]
    local = np.where(missing, -1, answers[query] - layout.starts[query])
    offsets = np.r_[0, np.diff(layout.scores)[query].cumsum()]
    rows = join_fixed.issued(args.fixed)
    fixed = json.loads(grade.verified(join_fixed.ROOT / "scores.json", links["scores"]).read_bytes())
    check_path = grade.verified(join_fixed.ROOT / "check.f32", fixed["probes"])
    probe_errors = np.fromfile(check_path, dtype="<f4").reshape(2, -1) - np.stack(
        [rows[m]["db_prices"][offsets[:-1]] for m in ("decoy", "transfer")]
    )
    require(tuple(rows) == MODELS, "changed treatment order")
    for tape in rows.values():
        require(
            np.array_equal(tape["db_ptr"], offsets)
            and tape["db_prices"].shape == (offsets[-1],)
            and tape["db_prices"].dtype == np.float32,
            "invalid catalogue slots",
        )
    prior, audit = prior_menu(owners, family[query], missing, formula)
    menus, costs = [prior], [[rows[m]["fixed_prices"] for m in MODELS]]
    for name in LIVE:
        menu, price = join_proposals.issued(name, getattr(args, name))
        grade.check_menu(menu, owners, formula, price)
        menus.append(menu)
        costs.append([price])

    columns = grammar.model.store_columns()
    target = []
    for i, row in enumerate(labels.rows[selected]):
        target.append(grade.certificates.key(grammar.graph_arrays(columns, row)))
        if i % 128 == 127:
            cache.release_random()
    cache.release_random()
    require(np.array_equal([x is None for x in target], audit[:, 6]), "changed certification")
    repeats = duplicates(menus, bank, query, audit, columns)
    output = [
        judge(
            menu,
            models,
            prices,
            rows,
            query,
            starts,
            local,
            target,
            dup,
            counts,
            order,
            prior=audit if i == 0 else None,
        )
        for i, (menu, models, prices, dup) in enumerate(
            zip(menus, [range(4), (0,), (3,)], costs, repeats, strict=True)
        )
    ]
    ranks, decisions, scores = [np.concatenate(x, 1) for x in zip(*output, strict=True)]
    result = dict(
        owners=owners,
        missing=missing,
        family=family[query],
        counts=ranks,
        audit=decisions,
        scores=scores,
        outside=grade.outside_envelope(formula, missing),
        rotation_epochs=epochs,
        counterjoin_contact=contacts,
        probe_errors=probe_errors,
    )
    return result, grade.credit(counts), absent


def changes(later, earlier):
    diff = later - earlier
    return dict(
        net=diff.mean(0).tolist(),
        gains=(diff > 0).sum(0).tolist(),
        losses=(diff < 0).sum(0).tolist(),
        gross=np.maximum(diff, 0).sum(0).tolist(),
        cost=np.minimum(diff, 0).sum(0).tolist(),
    )


def decompose(values, audit, before, after):
    """Exact change of mean missing credit from added, removed and retained truth support."""
    left, right = audit[:, before, 2] > 0, audit[:, after, 2] > 0
    delta = values[:, after, 2] - values[:, before, 2]
    require(not delta[~(left | right)].any(), "credit without absent witness")
    return {
        key: dict(n=int(mask.sum()), delta=(delta[mask].sum(0) / len(delta)).tolist())
        for key, mask in dict(added=right & ~left, lost=left & ~right, shared=left & right).items()
    }


def margins(scores):
    def describe(x):
        x = x[np.isfinite(x)]
        return dict(
            n=len(x), mean=float(x.mean()) if len(x) else None, median=float(np.median(x)) if len(x) else None
        )

    db, novel, db_truth, new_truth, wrong, mass = scores.T
    return dict(
        db_truth=describe(db_truth),
        drawn_truth=describe(new_truth),
        novel_wrong=describe(wrong),
        novel_over_db=describe(novel - db),
        novel_wrong_over_db_truth=describe(wrong[np.isfinite(db_truth)] - db_truth[np.isfinite(db_truth)]),
        db_over_drawn_truth=describe(db - new_truth),
        novel_mass=describe(mass),
    )


def intervals(point, draws):
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    return dict(delta=point.tolist(), ci95=np.moveaxis(bounds, 0, -1).tolist())


def paired(values, missing, family):
    """Simultaneous family resampling on the same receiver axis for all comparisons."""
    x = values[..., 0]
    boot = grade.resample(x.reshape(len(x), -1), missing, family, draws=grade.DRAWS).reshape(
        grade.DRAWS, 2, *x.shape[1:]
    )
    means = np.stack((x[~missing].mean(0), x[missing].mean(0)))
    rates = {"indexed": 0.0, "missing": 1.0, "sample": float(missing.mean()), **PRIORS}
    mix = np.array([[1 - p, p] for p in rates.values()])

    def group(scores):
        return np.einsum("ij,...jkl->...ikl", mix, scores)

    totals, draws = group(means), group(boot)
    compete = {}
    for i, label in enumerate(CASES):
        change = totals[:, i] - totals[:, i, :1]
        paired_change = draws[:, :, i] - draws[:, :, i, :1]
        compete[label] = dict(mean=totals[:, i].tolist(), **intervals(change, paired_change))
    contrasts = {}
    for a, b in ((0, 1), (0, 2), (0, 3), (4, 5), (0, 4), (3, 5)):
        point = totals[:, b] - totals[:, a]
        sampled = draws[:, :, b] - draws[:, :, a]
        effect = intervals(point, sampled)
        effect["net_of_database"] = intervals(point - point[:, :1], sampled - sampled[:, :, :1])
        contrasts[f"{CASES[b]} - {CASES[a]}"] = effect

    def primary(v):
        diff = v[..., 5, :] - v[..., 4, :]
        return np.stack(
            (diff[..., 0, 2] - diff[..., 0, 0], diff[..., 1, 2], diff[..., 3, 2], diff[..., 4, 2]), axis=-1
        )

    point, samples = primary(totals), primary(draws)
    sd = samples.std(0, ddof=1)
    z = np.divide(abs(samples - point), sd, out=np.zeros_like(samples), where=sd > 1e-13)
    radius = sd * np.quantile(z.max(1), 0.95)
    return dict(
        rates=list(rates),
        mass=list(rates.values()),
        cases=compete,
        paired=contrasts,
        primary=dict(
            names=["indexed_displacement", "missing", "population", "illustrative"],
            simultaneous95=np.stack((point - radius, point + radius), axis=1).tolist(),
            **intervals(point, samples),
        ),
    )


def describe(rows, baseline, absent):
    values = grade.credit(rows["counts"])
    a, missing, family = rows["audit"], rows["missing"], rows["family"]
    outside = rows["outside"][:, :3].any(1)
    negative = rows["rotation_epochs"] > 0
    exchange = rows["counterjoin_contact"]
    report = dict(
        metrics=grade.METRICS,
        policies=POLICIES,
        treatments=CASES,
        audit=AUDIT,
        evidence=SCORES,
        families=len(np.unique(family)),
        draws=grade.DRAWS,
        role=dict(
            fit_positive_contacts=0,
            rotation_negative=int(negative.sum()),
            exchanged_non_torsion=int(exchange[:, 0].sum()),
            exchanged_full=int(exchange[:, 1].sum()),
        ),
        envelope=rows["outside"][~missing].sum(0).tolist(),
        indexed_outside=int((~missing & outside).sum()),
        rr25=paired(values, missing, family),
        decisions={},
        support={
            f"{CASES[b]} - {CASES[c]}": decompose(values[missing], a[missing], c, b)
            for c, b in ((4, 5), (0, 4), (3, 5))
        },
        transitions={},
    )
    for i, label in enumerate(CASES):

        def cell(mask, i=i):
            v = values[mask, i]
            return dict(
                n=int(mask.sum()),
                totals=v.sum(0).tolist(),
                scores=v.mean(0).tolist(),
                empty=int((a[mask, i, 0] == 0).sum()),
                audit=a[mask, i].sum(0).tolist(),
                changes={p: changes(v[:, k], v[:, 0]) for k, p in enumerate(POLICIES[2:], 2)},
                margins=margins(rows["scores"][mask, i]),
            )

        idx = MODELS.index(label.split("_", 1)[1])
        # Keep the exact population database mean and estimate only the incremental effect.
        ref = baseline[:, idx]
        delta = values[:, i] - values[:, i, :1]

        def bins(x):
            return (x[:, 2] > 0).astype(int) + (x[:, 1] == 1)

        pop = np.bincount(bins(ref[~absent]), minlength=3)
        group = bins(values[~missing, i, 0])
        sample = np.bincount(group, minlength=3)
        require((sample > 0).all(), "absent reference stratum")
        p = absent.mean()
        index = delta[~missing]
        cost = np.average(index, weights=(pop / sample)[group], axis=0)
        report["decisions"][label] = dict(
            indexed=cell(~missing),
            missing=cell(missing),
            estimated_population=(
                ref.mean(0) + (1 - p) * index.mean(0) + p * delta[missing].mean(0)
            ).tolist(),
            poststratified=(ref.mean(0) + (1 - p) * cost + p * delta[missing].mean(0)).tolist(),
            indexed_sensitivity={
                k: dict(n=int(mask.sum()), delta=delta[mask].mean(0).tolist())
                for k, mask in dict(
                    inside=~missing & ~outside,
                    outside=~missing & outside,
                    negative=negative,
                    clean=~missing & ~negative & ~exchange[:, 0],
                ).items()
                if mask.any()
            },
        )
    for k, mask in dict(indexed=~missing, missing=missing).items():
        report["transitions"][k] = {
            p: changes(values[mask, 5, h], values[mask, 4, h]) for h, p in enumerate(POLICIES)
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixed", "reference", *LIVE):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "already judged")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        rows, baseline, absent = evaluate(args)
        print("Maximum probe error decoy, transfer", np.abs(rows["probe_errors"]).max(1))
        doc = describe(rows, baseline, absent)
    doc.update(
        pins=vars(args),
        original=unified_parity.GRADE,
        code=grammar.digest(__file__),
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with TemporaryDirectory(dir=ROOT.parent, prefix=".join-decisions-") as tmp:
        stage = Path(tmp)
        path = stage / "decisions.npz"
        np.savez(path, **rows)
        doc["decisions_sha"] = grammar.digest(path)
        grammar.stamp(stage / "grade.json", doc)
        stage.rename(ROOT)
    print(doc["rr25"]["primary"], doc["role"], doc["usage"], doc["scope"])


if __name__ == "__main__":
    main()
