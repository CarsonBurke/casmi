"""Pair acquisition swaps and bound attenuation of each within-reader correction."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import (
    common_e,
    ion_transfer_ancestry,
    rel_reader_fit,
    structure_envelope,
)
from scripts.discovery import rel_live_grade as grade
from scripts.discovery import rel_live_swap as swap
from scripts.discovery.refit_model_data import require


def linked(family, donor):
    """The same spectrum can affect two owners. Bootstrap their families jointly."""
    ids = np.arange(len(family))
    result = grade.domains.family_union(family, np.r_[ids, donor], np.r_[ids, ids])
    require(np.array_equal(result, result[donor]), "donor split across clusters")
    return result


def composition(formula, groups, donor, families):
    """Actual composition after the frozen physical intervention, never available to matching."""
    moved = donor != np.arange(len(donor))
    exact = moved & (formula == formula[donor])
    desc = {}
    for name, labels in (
        ("formula", list(formula)),
        ("matched", list(zip(formula, groups, strict=True))),
    ):
        count = Counter(labels)
        count_f = Counter(zip(labels, families, strict=True))
        desc[name] = dict(
            possible=sum(n for n in count.values() if n > 1),
            distinct_families=sum(
                count[q] > count_f[q, family] for q, family in zip(labels, families, strict=True)
            ),
        )
    desc.update(
        moved=int(moved.sum()),
        exact=int(exact.sum()),
        exact_other_family=int((exact & (families != families[donor])).sum()),
    )
    return desc, exact


def scale_terms():
    """Read only the learned scalar applied to the original price, no fit on historical labels."""
    proof = json.loads(checked(rel_reader_fit.ROOT / "fit/fit.json", swap.FIT).read_bytes())
    path = checked(Path(proof["parent"]["artifact"]), proof["weights"])
    states = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    return {k: float(state["log_scale"].exp()) for k, state in states.items()}


def centered(x, start, owner):
    mean = np.add.reduceat(x, start) / np.diff(np.r_[start, len(owner)])
    return x - mean[owner]


def relation(x, y, start, owner, left, right, eligible):
    """One comparison per owner independent of the number of offered alternatives."""
    xy, xx, yy = (np.add.reduceat(a, start) for a in (x * y, x * x, y * y))
    denom = np.sqrt(xx * yy)
    corr = xy[eligible] / denom[eligible]
    dx = np.sign(x[left] - x[right])
    dy = np.sign(y[left] - y[right])
    concordance = np.bincount(owner[left], weights=0.5 * (1 + dx * dy)) / np.bincount(owner[left])
    return dict(correlation=float(corr.mean()), adjacent=float(concordance[eligible].mean()))


def mechanism(h, moved, scores, order):
    start = np.flatnonzero(np.r_[True, np.diff(h.owner) != 0])
    ids = np.lexsort((h.keys, -h.prices, h.owner))
    same = h.owner[ids[:-1]] == h.owner[ids[1:]]
    left, right = ids[:-1][same], ids[1:][same]
    scales = scale_terms()
    raw = centered(h.prices.astype(float), start, h.owner)
    residual = {
        k: centered(y.astype(float), start, h.owner) - scales[k if k in scales else "joint"] * raw
        for k, y in scores.items()
    }

    def rms(x):
        return np.sqrt(np.add.reduceat(x * x, start) / np.bincount(h.owner))

    native = rms(raw)
    result = {}
    for k, x in residual.items():
        scale = scales[k if k in scales else "joint"]
        result[k] = dict(
            **relation(residual["joint"], x, start, h.owner, left, right, moved),
            scale=scale,
            correction_to_price_q10_50_90=np.quantile(rms(x) / (scale * native), [0.1, 0.5, 0.9]).tolist(),
            changed_first=int((moved & (order["joint"][:, 0] != order[k][:, 0])).sum()),
        )
    return result


def run(pin):
    h = swap.inputs.load(swap.HISTORY)
    old, old_miss = grade.release(swap.ISSUE, swap.FIT, swap.HISTORY)
    doc = json.loads(checked(swap.ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == swap.binding(), "changed swap release")
    donor, _, strata = swap.assignment(h)
    moved = donor != np.arange(len(donor))
    with np.load(checked(swap.ROOT / "tape.npz", doc["tape"]), allow_pickle=False) as z:
        require(
            np.array_equal(z["donor"], donor)
            and doc["moved"] == moved.sum()
            and np.array_equal(z["logits"][~moved[h.owner]], old["joint"][~moved[h.owner]])
            and np.array_equal(z["miss"][~moved], old_miss["joint"][~moved]),
            "changed control or unexpected donor order",
        )
        price, miss = z["logits"], z["miss"]
    result = grade.evaluate(
        h, {"joint": old["joint"], "donor": price}, {"joint": old_miss["joint"], "donor": miss}
    )
    scores = dict(joint=old["joint"], ce=old["ce"], prior=old["prior"], donor=price)
    offsets = np.r_[0, np.bincount(h.owner).cumsum()]
    order = {k: grade.judge.order(offsets[:-1], h.keys, v) for k, v in scores.items()}
    original = json.loads(checked(grade.ROOT / "grade.json", swap.GRADE).read_bytes())
    require(
        original["release"] == swap.ISSUE
        and original["issuer"] == common_e.sha(grade.__file__)
        and original["full"]["scores"]["exact"]["joint"] == result["full"]["scores"]["exact"]["joint"],
        "different original grade",
    )
    pop = grade.population(swap.inputs.source.base.DATA).sort("uid")
    owners, _, _, _, family = ion_transfer_ancestry.query_data(pop)
    formula = owners["formula"].to_numpy()
    require(all(formula), "missing formula in post-grade read")
    count, exact = composition(formula, strata, donor, family)
    truth = pop["truth_key"].to_numpy()
    masked = pop["masked_c3"].to_numpy()
    weight = 0.85 * (~masked) / (~masked).sum() + 0.15 * masked / masked.sum()
    rr = {k: grade.judge.paid(order[k], truth) for k in ("joint", "donor")}
    linked_family = linked(family, donor)
    masks = {"v13_C1C2": ~masked, "c3": masked, "moved": moved}
    if exact.any():
        masks["same_composition"] = exact
    paired = grade.judge.intervals(linked_family, masks, rr, [("joint", "donor")])
    bounds = {}
    for k, price in scores.items():
        r = structure_envelope.envelope(offsets, h.keys, truth, weight, h.prices, price)
        ref = result if k == "donor" else original
        require(
            abs(r["vector_rr"] - 0.1821116857786955) < 1e-12
            and abs(r["explicit_rr"] - ref["full"]["scores"]["exact"][k]) < 1e-12,
            "crossing endpoint changed",
        )
        bounds[k] = {name: r[name] for name in ("global_rr", "per_query_rr", "events", "dominators")}
    return dict(
        binding=doc["binding"],
        pin=pin,
        scope_of_swap=count,
        linked_family=paired,
        largest_component=int(np.bincount(linked_family).max()),
        mechanism=mechanism(h, moved, scores, order),
        oracle=bounds,
        fixed_recipient_ledger=result,
    )


def main(pin):
    target = swap.ROOT / "grade.json"
    require(not target.exists(), "existing swap grade")
    with usage.Scope() as scope:
        doc = run(pin)
    doc.update(
        scope=scope.report(),
        usage=usage.process(),
        issuer=common_e.sha(__file__),
        sources={
            m.__name__: common_e.sha(m.__file__) for m in (grade, structure_envelope, ion_transfer_ancestry)
        },
        allow_promotion=False,
    )
    with target.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(common_e.sha(target), doc["usage"], doc["scope"])
    print(doc["scope_of_swap"], doc["linked_family"], doc["largest_component"])
    print(doc["mechanism"], doc["oracle"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True)
    main(parser.parse_args().issue)
