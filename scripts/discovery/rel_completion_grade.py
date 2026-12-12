"""Evaluate sealed open completions against exact catalogue and graph witnesses."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import cache, usage
from casmi.inverse import completion
from casmi.structure.digests import DigestStore
from scripts.discovery import adaptive_issue, join_decisions, join_fixed, join_proposals, writer_closure
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_prices as issue
from scripts.discovery import unified_grade as grade
from scripts.discovery.frontier_real import require

NAMES = ("original", *completion.ARMS)


def simultaneous(means, boot):
    sigma = boot.std(axis=0, ddof=1)
    z = np.divide(abs(boot - means), sigma, where=sigma > 1e-13, out=np.zeros_like(boot))
    mult = np.quantile(z.reshape(len(boot), -1).max(1), 0.95)
    radius = mult * sigma
    return dict(
        point=means.tolist(),
        simultaneous95=np.stack([means - radius, means + radius], -1).tolist(),
        multiplier=float(mult),
    )


def compare(rows):
    credit = grade.credit(rows["counts"])
    hit = rows["audit"][:, :, 2] > 0
    missing, family = rows["missing"], rows["family"]
    rate = np.array([0, 1, 446 / 18038, 0.15])
    mix = np.stack([1 - rate, rate], axis=-1)
    primary = credit[:, :, 2, 0]
    changes = primary[:, 1:2] - primary[:, [0, 2, 3]]
    reachable = hit[:, 1:2].astype(float) - hit[:, [0, 2, 3]]
    mixed = np.column_stack((changes, reachable))
    boot = grade.resample(mixed, missing, family)
    means = np.stack((mixed[~missing].mean(0), mixed[missing].mean(0)))
    summary = dict(
        order=NAMES,
        policies=join_decisions.POLICIES,
        family=int(len(np.unique(family))),
        bootstrap=grade.DRAWS,
        primary="conditioned minus each of original, methyl, retrieve",
        missing_rates=rate.tolist(),
        rr=simultaneous(mix @ means[:, :3], mix @ boot[:, :, :3]),
        reach=simultaneous(means[1, 3:], boot[:, 1, 3:]),
        cases={},
    )
    for j, name in enumerate(NAMES):

        def scores(mask, j=j):
            values = credit[mask, j]
            return dict(
                rr_first_paid=values.mean(0).tolist(),
                totals=values.sum(0).tolist(),
                displaced=float((values[:, 2, 0] - values[:, 0, 0]).mean()),
                changed=join_decisions.changes(values[:, 2], credit[mask, 0, 2]),
                audit=rows["audit"][mask, j].sum(0).tolist(),
            )

        generated = missing & hit[:, j]
        gained = generated & ~hit[:, 0]
        lost = missing & ~hit[:, j] & hit[:, 0]
        feasible = rows["feasible"]
        shared = generated & hit[:, 0]
        summary["cases"][name] = dict(
            indexed=scores(~missing),
            absent=scores(missing),
            reach=int(generated.sum()),
            gains=int(gained.sum()),
            outside=int((generated & ~feasible).sum()),
            losses=int(lost.sum()),
            gained_owners=rows["owners"][gained].tolist(),
            novel_grammar=rows["owners"][generated & ~feasible].tolist(),
            lost_owners=rows["owners"][lost].tolist(),
            gross=credit[gained, j, 2].sum(0).tolist(),
            cost=credit[lost, 0, 2].sum(0).tolist(),
            shared=(credit[shared, j, 2] - credit[shared, 0, 2]).sum(0).tolist(),
        )
    return summary


def prior_grade(owners, missing, family):
    root = writer_closure.ROOT
    doc = json.loads(grade.verified(root / "grade.json", writer_closure.GRADE).read_bytes())
    require(
        doc["code"] == grammar.digest(join_decisions.__file__)
        and doc["pins"]["structure"] == issue.caps.PRICES
        and tuple(doc["policies"]) == join_decisions.POLICIES
        and doc["allow_promotion"] is False,
        "unverified original support",
    )
    with np.load(grade.verified(root / "decisions.npz", doc["decisions_sha"]), allow_pickle=False) as f:
        require(
            np.array_equal(f["owners"], owners)
            and np.array_equal(f["missing"], missing)
            and np.array_equal(f["family"], family),
            "different owner role",
        )
        j = doc["treatments"].index("live_structure")
        return f["counts"][:, j], f["audit"][:, j], f["rotation_epochs"]


def union_flags(menu, prior, owners, formula, bank, sample, columns):
    store = DigestStore()
    store.check()
    viewed = store.identity
    duplicates = []
    for data, field in ((prior, "slots"), (menu, "novel_slots")):
        # Exact key order must be strictly increasing per formula, with no duplicate offers.
        by_formula = dict(
            owners=owners,
            formula=formula,
            group=data["group"],
            off=data["off"],
            exact=data["exact"],
            slots=data[field],
            ptr=data["ptr"] if field == "slots" else data["novel_ptr"],
        )
        if field == "slots":
            grade.check_menu(by_formula, owners, formula, np.zeros_like(data[field], np.float32))
        else:
            require(np.array_equal(prior["group"], menu["group"]), "different novel owner axis")
        mask = np.zeros(len(data["exact"]), bool)
        for k, (a, b) in enumerate(zip(data["off"][:-1], data["off"][1:], strict=True)):
            if a == b:
                continue
            ix = sample[np.flatnonzero(data["group"] == k)[0]]
            group = bank.group[ix]
            start = bank.rep_start[group]
            rows = np.arange(start, start + bank.off[group + 1] - bank.off[group])
            block = data["exact"][a:b]
            if field == "novel_slots":
                view = block.view(f"V{block.shape[1] * 4}").ravel()
                require(np.array_equal(view, np.unique(view)), "repeated new graph")
            mask[a:b] = grade.database.duplicates(block, rows, viewed, columns)
            if k % 16 == 15:
                cache.release_random()
        duplicates.append(mask[data[field]])
        cache.release_random()
    return duplicates


def evaluate(pin):
    menu, prices, prior, original = issue.load(pin)
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    answers, _, families = grade.catalogue.receiver(bank)
    sample = grade.sample(bank.owners, answers < 0)
    owners, family = bank.owners[sample], families[sample]
    missing = answers[sample] < 0
    formula = bank.formula[bank.group[sample]]
    require(
        missing.sum() == 446
        and len(owners) == 1470
        and np.array_equal(menu["owners"], owners)
        and np.array_equal(menu["formula"], formula),
        "changed inventory or roster",
    )
    expected, audit, exposure = prior_grade(owners, missing, family)
    db = join_fixed.matching_tape(
        adaptive_issue, join_proposals.STRUCTURE, join_proposals.DATABASE, layout, sample, ("structure",)
    )["structure"]
    ptr = np.r_[0, np.diff(layout.scores)[sample].cumsum()]
    labels = grade.panel_targets.load()
    selected = labels.indices(owners)
    require(
        (labels.fold[selected] == 0).all() and np.array_equal(labels.family[selected], family),
        "foreign target",
    )
    columns = grammar.model.store_columns()
    dup, novel_dup = union_flags(menu, prior, owners, formula, bank, sample, columns)
    answer = np.where(missing, -1, answers[sample] - layout.starts[sample])
    counts = np.empty((len(sample), len(NAMES), len(join_decisions.POLICIES), 2), np.int32)
    evidence = np.empty((len(sample), len(NAMES), len(join_decisions.AUDIT)), np.int32)
    hits = np.zeros(len(original), bool)
    novel_hits = np.zeros(len(novel_dup), bool)
    parts = []
    for i, row in enumerate(labels.rows[selected]):
        graph = grammar.graph_arrays(columns, row)
        if missing[i]:
            parts.append(writer_closure.available(graph))
        truth = grade.certificates.key(graph)
        old = slice(*prior["ptr"][i : i + 2])
        added = slice(*menu["novel_ptr"][i : i + 2])
        before = prior["exact"][prior["slots"][old]]
        fresh = menu["exact"][menu["novel_slots"][added]]
        if len(fresh):
            a = before.view(f"V{before.shape[1] * 4}").ravel()
            b = fresh.view(f"V{fresh.shape[1] * 4}").ravel()
            require(not len(np.intersect1d(a, b, assume_unique=True)), "repeated owner product")
        hits[old] = grade.certificates.grade.locate(before, truth)
        novel_hits[added] = grade.certificates.grade.locate(fresh, truth)
        if i % 32 == 31:
            cache.release_random()
    cache.release_random()
    feasible = np.zeros(len(sample), bool)
    feasible[missing] = [np.any(s[:, 2]) for s in writer_closure.supported(parts)]
    require(feasible.sum() == 348, "changed balanced grammar")
    interventions = list(
        zip(
            prices,
            issue.materialize(menu["choices"], hits, novel_hits),
            issue.materialize(menu["choices"], dup, novel_dup),
            strict=True,
        )
    )
    for j, (values, targets, repeated) in enumerate([(original, hits, dup), *interventions]):
        for i, label in enumerate(answer):
            sl = slice(*prior["ptr"][i : i + 2])
            indexed = db[ptr[i] : ptr[i + 1]]
            counts[i, j], evidence[i, j], _ = join_decisions.decide(
                indexed,
                label,
                values[sl],
                targets[sl],
                repeated[sl],
            )
    require(
        np.array_equal(expected, counts[:, 0]) and np.array_equal(audit, evidence[:, 0]),
        "original Structure decisions changed",
    )
    return dict(
        owners=owners,
        missing=missing,
        family=family,
        rotation_epochs=exposure,
        feasible=feasible,
        counts=counts,
        audit=evidence,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices")
    pin = parser.parse_args().prices
    with usage.Scope() as scope:
        rows = evaluate(pin)
        report = compare(rows)
    path = issue.ROOT / "decisions.npz"
    with path.open("xb") as f:
        np.savez(f, **rows)
    report.update(
        pin=pin,
        prices=grammar.digest(issue.__file__),
        code=grammar.digest(__file__),
        original=writer_closure.GRADE,
        decisions=grammar.digest(path),
        allow_promotion=False,
        oracle_inventory=True,
        process=usage.process(),
        scope=scope.report(),
    )
    grammar.stamp(issue.ROOT / "grade.json", report)
    print(report["rr"], report["scope"], report["process"])
    for name, case in report["cases"].items():
        print(
            name,
            case["reach"],
            case["gains"],
            case["outside"],
            case["losses"],
            case["absent"]["totals"][2],
            case["indexed"]["rr_first_paid"][2],
        )


if __name__ == "__main__":
    main()
