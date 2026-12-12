"""Issue family- and library-held allocation likelihoods before grading their interleavings."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_calibration as model
from scripts.discovery import adaptive_issue, join_fixed
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_rewire as rw
from scripts.discovery import rel_completion_search as search
from scripts.discovery import rel_completion_search_grade as parent
from scripts.discovery import rel_completion_search_issue as search_issue
from scripts.discovery import rel_completion_search_prices as prices
from scripts.discovery import unified_grade as grade
from scripts.discovery import unified_opportunity as head
from scripts.discovery import unified_opportunity_grade as controls
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_rel_source_calibration_20261212")
PRICES = "03c0709e94a36747b7af0a83d0b1d85fe00060b97f4b65ffa5dc0fb8ce885b83"
PARENT = "1ee8856b84b78cca547e1ffc9811cc51c9179d76272e45533a6a7471f300b77a"
PRIORS = (446 / 18038, 0.05, 0.15, 0.30)
SPLITS = ("family", "library")


def binding():
    return dict(
        prices=PRICES,
        prior=PARENT,
        treatments=list(model.TREATMENTS),
        priors=list(PRIORS),
        splits=list(SPLITS),
        fields=list(model.FIELDS),
        learner=grammar.digest(model.__file__),
        folds=grammar.digest(head.__file__),
        library=grammar.digest(controls.__file__),
        issuer=grammar.digest(__file__),
        oracle_inventory=True,
        allow_promotion=False,
    )


def archive():
    record = source.read_receipt(search.ROOT / "grade.json", PARENT)
    require(
        record["pin"] == PRICES
        and record["code"] == grammar.digest(parent.__file__)
        and record["allow_promotion"] is False,
        "changed prior adjudication",
    )
    return np.load(checked(search.ROOT / "decisions.npz", record["decisions"]), allow_pickle=False)


def rows(callback=None):
    """Project only answer-blind menu characteristics. The callback is for a later sealed grade."""
    fresh, values, _ = prices.load(PRICES)
    earlier, original = source.issued("structure", search.caps.PRICES)
    geometry = rw.load(search_issue.REWIRE)["generated"]
    bank, layout = grade.catalogue.open_bank(grade.catalogue.RECEIPT_SHA)
    arms = (
        ("earlier", earlier, original, fresh["oldmass"], geometry),
        ("fresh", fresh, values, fresh["mass"], fresh["geometry"]),
    )
    owners = np.r_[earlier["owners"], fresh["owners"]]
    indices = np.searchsorted(bank.owners, owners)
    require(
        np.array_equal(owners, bank.owners[indices]) and len(np.unique(owners)) == len(owners),
        "foreign roster",
    )
    tape = join_fixed.matching_tape(
        adaptive_issue, source.STRUCTURE, source.DATABASE, layout, indices, ("structure",)
    )["structure"]
    ptr = np.r_[0, np.diff(layout.scores)[indices].cumsum()]
    x = np.empty((len(owners), len(model.FIELDS)))
    labels = []
    addr = []
    p = 0
    with archive() as f:
        for role, menu, costs, mass, chemistry in arms:
            duplicate = f[f"{role}_duplicate"]
            require(
                np.array_equal(menu["owners"], f[f"{role}_owners"])
                and len(costs) == len(mass) == len(duplicate) == menu["ptr"][-1],
                "changed candidate mapping",
            )
            labels.append(f[f"{role}_family"])
            addr.append(
                dict(
                    ptr=grammar.sha(menu["ptr"]),
                    slots=grammar.sha(menu["slots"]),
                    prices=grammar.sha(costs),
                    duplicates=grammar.sha(duplicate),
                    mass=grammar.sha(mass),
                )
            )
            for j in range(len(menu["owners"])):
                sl = slice(*menu["ptr"][j : j + 2])
                d = tape[ptr[p] : ptr[p + 1]]
                x[p], db, gen = model.observations(
                    d, costs[sl], chemistry[menu["slots"][sl], 0], mass[sl], duplicate[sl]
                )
                if callback is not None:
                    callback(p, indices[p], layout.starts[indices[p]], db, gen, role, sl, duplicate[sl])
                p += 1
    family = np.concatenate(labels)
    return (
        x,
        owners,
        family,
        dict(
            catalogue=grammar.sha(tape),
            dbptr=grammar.sha(ptr),
            offers=addr,
            owners=grammar.sha(owners),
            features=grammar.sha(x),
            family=grammar.sha(family),
        ),
    )


def predict(x, owners, family):
    # Fresh outcomes do not appear in this function, including the standardization pass.
    old = search.ORIGINAL
    with archive() as f:
        missing = f["earlier_missing"]
        recovered = f["earlier_audit"][:, 2] > 0
    require(len(missing) == old and len(owners) == old + search.N, "unknown owners")
    libraries = controls.signatures(owners)
    require(all(libraries), "missing library")
    splits = head.splits(family, libraries)
    scores = np.full((len(owners), len(SPLITS), len(model.TREATMENTS), 2), np.nan)
    reports = []
    for mode, name, fit, test in splits:
        fit[old:] = False
        require(not np.intersect1d(family[fit], family[test]).size, "leaked family")
        if mode == "library":
            held = set().union(*(libraries[k] for k in np.flatnonzero(test)))
            require(all(held.isdisjoint(libraries[k]) for k in np.flatnonzero(fit)), "leaked library")
        pos = SPLITS.index(mode)
        require(np.isnan(scores[test, pos]).all(), "duplicate prediction")
        prediction, params = model.held_logits(x, missing, recovered, fit, test)
        scores[test, pos] = prediction
        train = np.flatnonzero(fit)
        labels = missing[train]
        reports.append(
            dict(
                mode=mode,
                name=name,
                test=np.flatnonzero(test).tolist(),
                fit=train.tolist(),
                n=len(train),
                missing=int(labels.sum()),
                recovered=int((labels & recovered[train]).sum()),
                parameters={
                    k: {field: v.tolist() for field, v in asdict(m).items()} for k, m in params.items()
                },
            )
        )
    require(np.isfinite(scores).all(), "unassigned likelihood")
    return scores, reports


def load(pin):
    doc = source.read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "different calibration")
    with np.load(checked(ROOT / "prediction.npz", doc["prediction"]), allow_pickle=False) as f:
        values = dict(f)
    require(
        values["scores"].shape == (search.ORIGINAL + search.N, len(SPLITS), len(model.TREATMENTS), 2)
        and np.isfinite(values["scores"]).all(),
        "missing receiver score",
    )
    return values, doc


def issue():
    x, owners, family, axes = rows()
    scores, report = predict(x, owners, family)
    ROOT.mkdir()
    with (ROOT / "prediction.npz").open("xb") as f:
        np.savez(f, scores=scores, x=x, owners=owners, family=family)
    return dict(
        binding=binding(), axes=axes, folds=report, prediction=grammar.digest(ROOT / "prediction.npz")
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc["usage"], doc["scope"], "complements", len(doc["folds"]))
    grammar.stamp(ROOT / "receipt.json", doc)
