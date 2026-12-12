"""All-owner diagnostics on independently sealed H1/NP500 price tapes."""

import argparse

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import atom_literal_council as local
from scripts.discovery import atom_menu_grade as grade
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

prefix = local.prefix
challenge = prefix.challenge
STRESS = {
    "h1": "832ac6b5997a32c69bfd571dfadcd21997d5c1bc3e33c6695d935480fdd361c4",
    "np500": "c2f74d1b29de17baa4a932d02e401ba48024f09a56f3baf51177428a2889b845",
}


def read(name, model, pin):
    spec = read_receipt(local.ROOT / f"{model}.json", pin)
    if model == "exchange":
        binding = local.issued.binding()
        require(pin == prefix.EXCHANGE, "different Exchange issue")
    else:
        binding = local.binding(spec["binding"]["fit"])
    require(
        binding == spec["binding"] and not spec["allow_evaluation"] and not spec["allow_promotion"],
        "changed score context",
    )
    x = local.incumbent(name)
    out = local.issued.archive.load(local.ROOT / f"{model}.npz", spec["sha256"])
    full = {k: getattr(out, name + "_" + k).astype(float) for k in binding["arms"]}
    top = {
        k: (getattr(out, name + "_prefix_" + k).astype(float) if model == "council" else a[x.top])
        for k, a in full.items()
    }
    require(
        all(a.shape == x.score.shape and np.isfinite(a).all() for a in full.values())
        and all(a.shape == x.top.shape and np.isfinite(a).all() for a in top.values()),
        "invalid vectors",
    )
    return x, full, top


def labels(name, x):
    """Only the grade stage joins truth and family."""
    actual = read_receipt(challenge.ROOT / f"{name}.json", STRESS[name])
    if name == "h1":
        path = prefix.d1.check_unsealed(prefix.d1.DATA / prefix.replay.REGISTRY_REL)
        y = pl.scan_parquet(path).filter(pl.col("panel") == "H1")
    else:
        path = prefix.d1.check_unsealed(prefix.d1.DATA / prefix.replay.NP500_SHELF_QUERIES_REL)
        y = pl.scan_parquet(path)
    y = y.select(pl.col("qid").cast(pl.Int64), "truth_key", "family").sort("qid").collect()
    family = y["family"].to_numpy()
    require(
        np.array_equal(y["qid"], x.qid)
        and sha(np.unique(family, return_inverse=True)[1]) == actual["family"],
        "unmatched labels",
    )
    return y, family, actual


def rerank(before, scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    live = (before > 0) & (before <= order.shape[1])
    rank = np.argmax(order == (before[:, None] - 1), 1) + 1
    return np.where(live, rank, before)


def ceiling(before, raw, k):
    order = np.argsort(-raw, axis=1, kind="stable")[:, :k]
    tail = (before > 1) & (before <= raw.shape[1])
    nominated = (order == before[:, None] - 1).any(1) & tail
    count = (order != 0).sum(1)
    prior = tail & (before <= count + 1)
    gain = 1 - challenge.credit(before)
    return dict(
        extra=float(count.mean()),
        hits=int(nominated.sum()),
        prefix_hits=int(prior.sum()),
        oracle=float(np.mean(gain * nominated)),
        prefix=float(np.mean(gain * prior)),
    ), gain * (nominated.astype(float) - prior)


def evaluate(name, model, pin):
    x, full, top = read(name, model, pin)

    def order(score):
        return challenge.ordered(x.owner, x.key, x.tie, score)

    frozen = order(x.score)
    require((sha(x.score), sha(x.owner[frozen]), sha(x.key[frozen])) == prefix.EXPECTED[name], "v13 drift")
    start = np.bincount(x.owner[frozen], minlength=len(x.qid)).cumsum()
    require(
        np.array_equal(frozen[np.r_[0, start[:-1]][:, None] + np.arange(15)], x.top),
        "wrong top representatives",
    )
    y, family, actual = labels(name, x)
    truth = y["truth_key"].to_numpy().astype("S14")

    def ranking(scores):
        return challenge.rank_of(x.owner, x.key, truth, order(scores))

    before = ranking(x.score)
    base = challenge.credit(before)
    judge = prefix.legacy.Judge(prefix.literal.slots(name), y, np.char.decode(x.key, "ascii"))
    require(
        np.array_equal(judge.grade(x.score).rr, base)
        and abs(base.mean() - actual["raw"]["v13"]["rr"]) < 1.0e-12
        and np.array_equal(rerank(before, x.score[x.top]), before),
        "wrong incumbent grade",
    )
    ranks = {"v13": before}
    for arm, raw in full.items():
        ranks["native_" + arm] = ranking(raw)
        if arm == "intact":
            require(
                np.array_equal(judge.grade(raw).rr, challenge.credit(ranks["native_intact"])),
                "independent native judge mismatch",
            )
        mass = grade.reprice(
            x.group[None].astype(np.int64), x.score[None], raw[None] * 0.25, np.ones((1, len(raw)), bool)
        )[0]
        ranks["mass_" + arm] = ranking(mass)
        ranks["restricted_" + arm] = rerank(before, top[arm])
        ranks["added_" + arm] = rerank(before, x.score[x.top] + 0.25 * top[arm])
    if model == "council":
        ranks["added_full_context"] = rerank(before, x.score[x.top] + 0.25 * full["intact"][x.top])
    values = {key: challenge.credit(v) for key, v in ranks.items()}
    tests = {k: v - base for k, v in values.items() if k != "v13"}
    for form in ("native_", "mass_", "restricted_", "added_"):
        tests.update(
            {
                form + "intact_minus_" + k: values[form + "intact"] - values[form + k]
                for k in full
                if k != "intact"
            }
        )
    if model == "council":
        tests["context_refresh"] = values["added_intact"] - values["added_full_context"]
    oracle = {}
    for k in (1, 3, 5):
        oracle[k], tests["oracle_" + str(k)] = ceiling(before, top["intact"], k)
    w = np.full(len(base), 1 / len(base))
    ci = challenge.intervals(
        w, family, np.zeros(len(base), bool), np.stack(list(tests.values()), axis=1), np.ones(len(base), bool)
    )
    summaries = {
        k: dict(
            rr=float(values[k].mean()),
            fixed=int(((before != 1) & (v == 1)).sum()),
            spoiled=int(((before == 1) & (v != 1)).sum()),
            heads=int((v == 1).sum()),
            wins=int((values[k] > base).sum()),
            losses=int((values[k] < base).sum()),
        )
        for k, v in ranks.items()
    }
    print(
        name,
        {
            k: summaries[k]
            for k in ("v13", "native_intact", "mass_intact", "restricted_intact", "added_intact")
        },
        oracle,
        flush=True,
    )
    return dict(
        owners=len(base),
        families=len(np.unique(family)),
        scores=summaries,
        contrasts=dict(zip(tests, ci, strict=True)),
        oracle=oracle,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("exchange", "council"))
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(1):
        reports = {name: evaluate(name, args.model, args.pin) for name in local.PINS}
        local.issued.archive.publish(
            local.ROOT / f"{args.model}_grade.json",
            scope,
            source=vars(args),
            grader=digest(__file__),
            adapter=digest(local.__file__),
            prefix=local.PINS,
            references=STRESS,
            reports=reports,
            allow_promotion=False,
            allow_evaluation=False,
        )
