"""Open historical answers only after authenticating scores and fixing all output orders."""

from __future__ import annotations

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import (
    challenge_live_grade as previous,
)
from scripts.discovery import (
    challenge_live_partition as partition,
)
from scripts.discovery import (
    common_e,
    rel_live_vocabulary,
    structure_blockers,
)
from scripts.discovery import (
    rel_live as issue,
)
from scripts.discovery import (
    rel_live_inputs as inputs,
)
from scripts.discovery import (
    system_grade as judge,
)
from scripts.posterior import domains
from scripts.v33.masked_policy import population
from scripts.v34 import slate_prior

CONTROL = inputs.CONTROL
ROOT = inputs.ROOT
VOCAB = "bb2097e0c310e381ababadf2c00a44efa05933231e108448a40eb75d212901eb"


def release(pin, fit, observations):
    from scripts.discovery import rel_reader_fit

    doc = json.loads(checked(issue.ISSUE / "receipt.json", pin).read_bytes())
    proof = issue.binding(fit, observations)
    require(
        doc["binding"] == proof and list(doc["binding"]["policies"]) == list(proof["policies"]),
        "different historical observations, fit, or policy order",
    )
    rel_reader_fit.verify(fit)
    names = list(proof["policies"])
    with np.load(checked(issue.ISSUE / "scores.npz", doc["sha256"]), allow_pickle=False) as z:
        logits, miss = z["logits"], z["miss"]
    require(
        logits.dtype == miss.dtype == np.float32
        and logits.shape == (len(names), common_e.N)
        and miss.shape == (len(names), inputs.N)
        and np.isfinite(logits).all()
        and np.isfinite(miss).all(),
        "changed historical scores",
    )
    return dict(zip(names, logits, strict=True)), dict(zip(names, miss, strict=True))


def posterior(owner, hit, logits, miss):
    """One complete categorical decision, including the event of no offered answer."""
    n = len(miss)
    require(
        owner.shape == logits.shape == hit.shape
        and hit.dtype == np.bool_
        and np.all(np.diff(owner) >= 0)
        and np.array_equal(np.unique(owner), np.arange(n))
        and np.bincount(owner[hit], minlength=n).max() <= 1,
        "invalid key or miss support",
    )
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    maximum = np.maximum(np.maximum.reduceat(logits, start), miss).astype(float)
    denom = np.add.reduceat(np.exp(logits - maximum[owner]), start) + np.exp(miss - maximum)
    log_z = maximum + np.log(denom)
    target = miss.astype(float)
    target[owner[hit]] = logits[hit]
    on = np.bincount(owner[hit], minlength=n) > 0
    prob = np.exp(miss - log_z)
    return dict(
        nll=float(np.mean(log_z - target)),
        miss_brier=float(np.square(prob - (~on).astype(float)).mean()),
        miss_frequency=float((~on).mean()),
        miss_probability=float(prob.mean()),
        predicted_absent=int((miss > np.maximum.reduceat(logits, start)).sum()),
    )


def contrasts(arms):
    pairs = [(a, CONTROL) for a in arms]
    pairs.extend(("joint", a) for a in arms if a != "joint")
    return pairs


def report(family, cells, rr, pairs, active):
    values = {k: v[active] for k, v in rr.items()}
    masks = {k: v[active] for k, v in cells.items() if (active & v).any()}
    result = judge.intervals(family[active], masks, values, pairs)
    result["hits"] = {
        k: dict(
            first=int((v == 1).sum()),
            top25=int((v > 0).sum()),
            wins=int((v > values[CONTROL]).sum()),
            losses=int((v < values[CONTROL]).sum()),
        )
        for k, v in values.items()
    }
    return result


def verify(doc):
    signed = json.loads(checked(inputs.structure.ROOT / "grade.json", partition.PIN).read_bytes())
    require(signed["release"] == inputs.REFERENCE, "wrong historical comparator")
    for tag in ("full", "no_known_contact_family"):
        ref = signed[tag]["retained"]
        result = doc[tag]
        require(
            result["n_families"] == signed[tag]["families"]
            and all(
                abs(result["scores"][label][CONTROL] - ref[old][CONTROL]) < 1e-12
                for label, old in (("v13_C1C2", "members"), ("c3", "masked"), ("exact", "mixed"))
            )
            and all(result["hits"][CONTROL][k] == ref["hits"][CONTROL][k] for k in ("first", "top25")),
            "different baseline ranking",
        )


def errors(owner, hit, native, scores, rr):
    ref, above, fail = structure_blockers.blockers(owner, hit, *native, inputs.N)
    require(fail.sum() == 638 and above.sum() == 5540 and hit.sum() == 792, "changed joint blockers")
    out = {}
    for name, z in scores.items():
        wins = z[ref[owner[above]]] > z[above]
        out[name] = dict(
            first_of_638=int((fail & (rr[name] == 1)).sum()),
            beaten_of_5540=int(wins.sum()),
            lost_of_72=int(((rr[CONTROL] == 1) & (rr[name] != 1)).sum()),
        )
    return fail, out


def unseen(history):
    """Report all missing categorical rows without changing any observations or selecting a model."""
    vocab = json.loads(checked(rel_live_vocabulary.PATH, VOCAB).read_bytes())
    require(
        vocab["issuer"] == common_e.sha(rel_live_vocabulary.__file__)
        and vocab["role"] == "fit"
        and vocab["ions"] == inputs.rel_ions.FIT
        and vocab["width"] == 2048,
        "changed FIT vocabulary",
    )
    x = history.values
    missing = {}
    for k, c in (("mz", 0), ("loss", 1), ("adduct", 6)):
        ids = np.rint(x[..., c]).astype(np.int32) % vocab["width"]
        missing[k] = history.valid & ~np.isin(ids, vocab["supported"][k])
    missing["any"] = np.logical_or.reduce(list(missing.values()))
    missing["mz_and_loss"] = missing["mz"] & missing["loss"]
    weight = x[..., 3].astype(float)
    weight /= weight.sum(1, keepdims=True)
    stats = {
        k: dict(owners=int(m.any(1).sum()), ions=int(m.sum()), weight=float(weight[m].sum() / len(x)))
        for k, m in missing.items()
    }
    require(
        stats["any"]["owners"] == 89 and abs(stats["any"]["weight"] - 0.022806204814701594) < 1e-10,
        "unseen support changed",
    )
    return missing["any"].any(1), stats


def run(pin, fit, observations):
    new, miss = release(pin, fit, observations)
    return evaluate(inputs.load(observations), new, miss)


def evaluate(history, new, miss):
    """Grade complete, authenticated physical-order observations on their original support."""
    require(
        "joint" in new
        and CONTROL not in new
        and set(new) == set(miss)
        and all(
            arr.shape == (n,) and arr.dtype == np.float32 and np.isfinite(arr).all()
            for collection, n in ((new, common_e.N), (miss, inputs.N))
            for arr in collection.values()
        ),
        "unmatched live tape",
    )
    ids, owner, tab = inputs.source.offers()
    keys = tab["mk"].to_numpy()
    native, explicit, learned = inputs.components()
    require(
        np.array_equal(history.keys, keys)
        and np.array_equal(history.owner, owner)
        and np.array_equal(history.prices, native),
        "changed slot order",
    )
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    scores = {CONTROL: native, **new}
    order = {k: judge.order(start, keys, x) for k, x in scores.items()}

    # Only after issuing every rank. The judge sees the same labels as the signed predecessor.
    data = inputs.source.base.DATA
    panel, masks = roster(data)
    exact = masks["v13_C1C2"] | masks["c3"]
    frame, qids = domains._design(data, panel, masks)
    family = frame[qids]["family"].to_numpy()
    pop = population(data).sort("uid")
    truth = pop["truth_key"].to_numpy()
    c3 = pop["masked_c3"].to_numpy()
    require(
        ids.equals(pop["uid"])
        and np.array_equal(panel["uid"].to_numpy()[exact], ids.to_numpy())
        and np.array_equal(masks["c3"][exact], c3),
        "changed grade roster",
    )
    rr = {k: judge.paid(v, truth) for k, v in order.items()}
    hit = keys == truth[owner]
    multi = history.values[:, 0, 9] > 1
    outside = previous.origin.untouched(pop, family)
    supported = previous.nearest(owner, keys, truth)
    fail, blockers = errors(owner, hit, (learned, explicit), scores, rr)
    # The final two flags measure the finite-width graph bottleneck.
    reduced = ((history.sites[:, :, 2] & 192) != 0).any(1)
    limited = np.bincount(owner[reduced], minlength=inputs.N) > 0
    truth_limited = np.bincount(owner[reduced & hit], minlength=inputs.N) > 0
    affected, support = unseen(history)
    cells = {
        **{k: v[exact] for k, v in masks.items()},
        **supported,
        "single_scan": ~multi,
        "multiple_scan": multi,
        "unseen_parameter": affected,
        "seen_parameters": ~affected,
        "contracted_menu": limited,
        "exact_menu": ~limited,
        "contracted_available_answer": truth_limited,
        "exact_available_answer": ~truth_limited & supported["supported"],
        "both_coordinates_lost": fail,
        "one_coordinate_held": supported["supported"] & ~fail,
    }
    p = inputs.inverse_live_issue.load()["pooled"]
    count = np.bitwise_count(p.bits[p.drawing, :256]).sum(1).astype(int)
    pair = partition.matched(owner, keys, truth, count, tab["formula"].fill_null("").to_numpy(), scores)
    require(
        pair["same_both"]["pairs"] == 3841 and pair["same_both"]["n"] == 713,
        "changed formula or count comparisons",
    )
    prior = slate_prior.load(judge.PRIOR)
    require(np.array_equal(prior["owner"], owner), "changed origin axis")
    w = 0.85 * (~c3) / (~c3).sum() + 0.15 * c3 / c3.sum()
    origins = {}
    for k, z in new.items():
        x = np.column_stack((native, np.zeros(len(native)), z))
        parts, paid, *_ = previous.origin.bookkeeping(owner, keys, truth, prior["generated"], x)
        require(
            np.array_equal(paid["bits"], rr[k]) and np.array_equal(paid["spec2fp"], rr[CONTROL]),
            "changed ranks in credit ledger",
        )
        origins[k] = {label: float(w @ v) for label, v in parts.items()}
    doc = dict(
        posterior={k: posterior(owner, hit, z, miss[k]) for k, z in new.items()},
        unsupported=support,
        vocabulary=VOCAB,
        blockers=blockers,
        pairs=pair,
        origin_credit=origins,
        full=report(family, cells, rr, contrasts(new), np.ones(len(ids), bool)),
        no_known_contact_family=report(family, cells, rr, contrasts(new), outside),
    )
    verify(doc)
    return doc


def main(pin, fit, observations):
    path = ROOT / "grade.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope:
        doc = run(pin, fit, observations)
    doc.update(
        release=pin,
        fit=fit,
        inputs=observations,
        reference=partition.PIN,
        sources={
            m.__name__: common_e.sha(m.__file__)
            for m in (partition, structure_blockers, domains, previous, previous.origin, judge)
        },
        issuer=common_e.sha(__file__),
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(common_e.sha(path), doc["usage"], doc["scope"])
    print(doc["full"]["scores"]["exact"])
    print({k: v["exact"] for k, v in doc["full"]["contrasts"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    parser.add_argument("--observations", required=True)
    args = parser.parse_args()
    main(args.issue, args.fit, args.observations)
