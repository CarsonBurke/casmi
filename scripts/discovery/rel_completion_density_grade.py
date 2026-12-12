"""Read an issued chemistry correction, then evaluate exact private offers and their decisions."""

import argparse
import json

import numpy as np

from casmi import cache, usage
from scripts.discovery import adaptive_issue, join_decisions, join_fixed, join_proposals
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_density as issue
from scripts.discovery import rel_completion_grade as old
from scripts.discovery import unified_grade as grade
from scripts.discovery.frontier_real import require

PRIOR = "cd643d866626cff88c76670e6b12e9b1459b978cbc18dbd149ab6a534fd1d2d1"
BASE = issue.publication.ROOT
LANES = ("original", "conditioned")
ARMS = ("plain", "harmonic", "arithmetic")


def evaluate(pin):
    (menu, prices, prior, original), adjustments = issue.load(pin)
    meta = json.loads(grade.verified(BASE / "grade.json", PRIOR).read_bytes())
    require(
        meta["pin"] == issue.ISSUE
        and meta["code"] == grammar.digest(old.__file__)
        and meta["order"][:2] == list(LANES)
        and meta["allow_promotion"] is False,
        "unknown prior judge",
    )
    with np.load(grade.verified(BASE / "decisions.npz", meta["decisions"]), allow_pickle=False) as f:
        reference = dict(f)

    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    answers, _, families = grade.catalogue.receiver(bank)
    sample = grade.sample(bank.owners, answers < 0)
    owners, family = bank.owners[sample], families[sample]
    missing = answers[sample] < 0
    formula = bank.formula[bank.group[sample]]
    require(
        np.array_equal(menu["owners"], owners)
        and np.array_equal(menu["formula"], formula)
        and np.array_equal(owners, reference["owners"])
        and np.array_equal(missing, reference["missing"])
        and np.array_equal(family, reference["family"]),
        "unknown receiver",
    )
    db = join_fixed.matching_tape(
        adaptive_issue, join_proposals.STRUCTURE, join_proposals.DATABASE, layout, sample, ("structure",)
    )["structure"]
    ptr = np.r_[0, np.diff(layout.scores)[sample].cumsum()]
    labels = grade.panel_targets.load()
    selected = labels.indices(owners)
    require((labels.fold[selected] == 0).all(), "foreign target")
    columns = grammar.model.store_columns()
    dup, novel_dup = old.union_flags(menu, prior, owners, formula, bank, sample, columns)
    answer = np.where(missing, -1, answers[sample] - layout.starts[sample])
    shape = (len(sample), len(LANES), len(ARMS))
    counts = np.empty((*shape, len(join_decisions.POLICIES), 2), np.int32)
    audits = np.empty((*shape, len(join_decisions.AUDIT)), np.int32)
    density = np.full((*shape[:2], 4), np.nan)
    hits = np.zeros(len(original), bool)
    novel_hits = np.zeros(len(novel_dup), bool)
    for i, row in enumerate(labels.rows[selected]):
        graph = grammar.graph_arrays(columns, row)
        truth = grade.certificates.key(graph)
        initial = slice(*prior["ptr"][i : i + 2])
        added = slice(*menu["novel_ptr"][i : i + 2])
        hits[initial] = grade.certificates.grade.locate(prior["exact"][prior["slots"][initial]], truth)
        novel_hits[added] = grade.certificates.grade.locate(menu["exact"][menu["novel_slots"][added]], truth)
        if i % 32 == 31:
            cache.release_random()
    cache.release_random()
    choices = menu["choices"][0]
    treatments = [
        (original, hits, dup),
        (
            prices,
            issue.publication.materialize(choices, hits, novel_hits),
            issue.publication.materialize(choices, dup, novel_dup),
        ),
    ]
    for j, (raw, hit, duplicate) in enumerate(treatments):
        for i, label in enumerate(answer):
            sl = slice(*prior["ptr"][i : i + 2])
            observed = hit[sl]
            repeats = duplicate[sl]
            active = ~repeats
            values = raw[sl]
            indexed = db[ptr[i] : ptr[i + 1]]
            terms = adjustments[j][sl]
            corrected = issue.correction(values, terms, active)
            if (observed & active).any():
                density[i, j, :2] = terms[observed & active][0]
            if (active & ~observed).any():
                wrong = np.where(active & ~observed, values, -np.inf).argmax()
                density[i, j, 2:] = terms[wrong]
            for h, row in enumerate((values, *corrected.T)):
                counts[i, j, h], audits[i, j, h], _ = join_decisions.decide(
                    indexed,
                    label,
                    row,
                    observed,
                    repeats,
                )
    require(
        np.array_equal(counts[:, :, 0], reference["counts"][:, :2])
        and np.array_equal(audits[:, :, 0], reference["audit"][:, :2]),
        "unreproduced control",
    )
    return dict(owners=owners, missing=missing, family=family, counts=counts, audits=audits, density=density)


def summarize(rows):
    values = grade.credit(rows["counts"])
    missing, family = rows["missing"], rows["family"]
    union = values[..., 2, 0]
    diff = union[:, :, 1:2] - union[:, :, [0, 2]]
    rates = np.array([0, 1, 446 / 18038, 0.15])
    mix = np.stack([1 - rates, rates], axis=1)
    flat = diff.reshape(len(values), -1)
    means = np.stack([flat[~missing].mean(0), flat[missing].mean(0)])
    boot = grade.resample(flat, missing, family)
    result = dict(
        lanes=LANES,
        treatments=ARMS,
        policies=join_decisions.POLICIES,
        rates=rates.tolist(),
        metrics=grade.METRICS,
        draws=grade.DRAWS,
        families=len(np.unique(family)),
        order=[f"{lane} harmonic minus {arm}" for lane in LANES for arm in ("plain", "arithmetic")],
        raw=old.simultaneous(mix @ means, mix @ boot),
    )
    for label, subset in (("indexed", ~missing), ("missing", missing)):
        result[label] = dict(
            means=values[subset].mean(0).tolist(),
            totals=values[subset].sum(0).tolist(),
            gains=(diff[subset] > 0).sum(0).tolist(),
            losses=(diff[subset] < 0).sum(0).tolist(),
        )
    deltas = rows["density"][missing, :, :2] - rows["density"][missing, :, 2:]
    result["truth_vs_first_wrong"] = dict(
        n=np.isfinite(deltas).sum(0).tolist(),
        median=np.nanmedian(deltas, axis=0).tolist(),
        positive=(deltas > 0).sum(0).tolist(),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    pin = parser.parse_args().pin
    with usage.Scope() as scope:
        rows = evaluate(pin)
        results = summarize(rows)
    path = issue.ROOT / "decisions.npz"
    with path.open("xb") as f:
        np.savez(f, **rows)
    results.update(
        grade=grammar.digest(__file__),
        parent=PRIOR,
        issue=pin,
        positions=grammar.digest(path),
        allow_promotion=False,
        oracle_inventory=True,
        usage=usage.process(),
        scope=scope.report(),
    )
    grammar.stamp(issue.ROOT / "grade.json", results)
    for label in ("indexed", "missing"):
        print(label, np.asarray(results[label]["means"])[:, :, :, 0])
    print(results["raw"], results["truth_vs_first_wrong"], results["usage"], results["scope"])


if __name__ == "__main__":
    main()
