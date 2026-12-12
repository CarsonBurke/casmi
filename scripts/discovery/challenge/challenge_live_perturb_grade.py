"""Evaluate fixed input interventions after the precision control has passed."""

import json

import numpy as np

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import (
    challenge_live_adaptive_grade as prior,
)
from scripts.discovery import (
    challenge_live_partition as partition,
)
from scripts.discovery import (
    challenge_live_perturb as issue,
)
from scripts.discovery import (
    challenge_live_precision as precision,
)
from scripts.discovery import (
    common_e,
)
from scripts.discovery import (
    system_grade as judge,
)
from scripts.posterior import domains
from scripts.v33.masked_policy import population

RELEASE = "6587ce9e7702f7872178b19b5efa3613a44b8f607599d78f2f5129620df02cc7"


def load():
    doc = json.loads(checked(precision.ISSUE / "receipt.json", RELEASE).read_bytes())
    audit = doc["audit"]
    require(
        doc["binding"] == precision.binding()
        and audit["learned"]["maximum"] < 0.0002
        and audit["logits"]["maximum"] < 0.002
        and audit["permutation"]["maximum"] < 0.002,
        "failed fixed numerical gate",
    )
    with np.load(checked(precision.ISSUE / "prices.npz", doc["sha256"]), allow_pickle=False) as z:
        prices, stats, shift = z["prices"], z["stats"], z["drift"]
    with np.load(
        checked(issue.ISSUE / "prices.npz", precision.reference()["sha256"]), allow_pickle=False
    ) as z:
        native = z["prices"][:2]
    require(
        prices.shape == (len(issue.ARMS), common_e.N)
        and stats.shape == (len(issue.ARMS), 845, 2)
        and shift.shape == (2, 845)
        and np.isfinite(prices).all()
        and np.isfinite(stats).all()
        and np.isfinite(shift).all(),
        "different response axes",
    )
    return (
        dict(zip(issue.ARMS, prices, strict=True)),
        dict(zip(issue.ARMS, stats, strict=True)),
        native,
        shift,
    )


def compare_prices(scores, ranks, rr, left, right, owner):
    differences = np.abs(scores[left] - scores[right])
    return dict(
        maximum=float(differences.max()),
        p99=float(np.quantile(differences, 0.99)),
        affected=int(np.unique(owner[differences > 0]).size),
        top1=int(np.count_nonzero(ranks[left][:, 0] != ranks[right][:, 0])),
        order=int(np.count_nonzero((ranks[left] != ranks[right]).any(1))),
        paid=int(np.count_nonzero(rr[left] != rr[right])),
        maximum_rr=float(np.max(abs(rr[left] - rr[right]))),
    )


def run():
    scores, stats, native, shift = load()
    ids, owner, tab, count, old, old_stats = prior.controls()
    n = common_e.N
    owner, count = owner[:n], count[:n]
    keys = tab["mk"].to_numpy()
    scores.update(archived=old[:n], device=native[0], device_rotated=native[1])
    stats["archived"] = old_stats
    start = np.flatnonzero(np.r_[True, np.diff(owner) != 0])
    ranks = {k: judge.order(start, keys, x) for k, x in scores.items()}
    panel, masks = roster(prior.source.base.DATA)
    frame, qids = domains._design(prior.source.base.DATA, panel, masks)
    family = frame[qids]["family"].to_numpy()
    pop = population(prior.source.base.DATA).sort("uid")
    require(ids.equals(pop["uid"]), "different exposure")
    truth = pop["truth_key"].to_numpy()
    hit = keys == truth[owner]
    rr = {k: judge.paid(pred, truth) for k, pred in ranks.items()}
    masked = pop["masked_c3"].to_numpy()
    batch, _ = issue.pack.load(issue.PACK)
    mult = batch["scan_idx"].max(1) > 0
    spans = []
    for k in ("adduct_id", "instrument_id"):
        spans.append(((batch[k] != batch[k][:, :1]) & batch["peak_valid"]).any(1))
    cells = dict(
        v13_C1C2=~masked,
        c3=masked,
        single=~mult,
        multi=mult,
        dense=batch["peak_valid"].sum(1) == 128,
        sparse=batch["peak_valid"].sum(1) < 128,
        adduct_varies=spans[0],
    )
    if np.any(spans[1]):
        cells["instrument_varies"] = spans[1]
    primary = [(name, "native") for name in issue.ARMS if name != "native"]
    report = judge.intervals(family, cells, rr, primary, draws=judge.DRAWS)
    proof = json.loads(checked(prior.issue.ROOT / "grade.json", partition.PIN).read_bytes())
    require(
        abs(proof["full"]["retained"]["mixed"]["v4/posterior_m2"] - report["scores"]["exact"]["archived"])
        < 1e-12,
        "changed v4 control",
    )
    calibration = {}
    for name, block in stats.items():
        loss = partition.decomposition(scores[name][hit], block[owner[hit]], count[hit], issue.DIM)
        calibration[name] = {k: float(x.mean()) for k, x in loss.items()}
    pairs = partition.matched(owner, keys, truth, count, tab["formula"].fill_null("").to_numpy(), scores)
    parity = {}
    for a, b in (
        ("device", "native"),
        ("device_rotated", "device"),
        ("rotate_tuple", "native"),
        ("native", "archived"),
    ):
        parity[a + " - " + b] = compare_prices(scores, ranks, rr, a, b, owner)
    diff = shift[0] != 0
    drift = scores["device"] != scores["native"]
    require(not (drift & ~diff[owner]).any(), "price changed with unmodified CLS")
    return dict(report=report, calibration=calibration, pairs=pairs, parity=parity)


def main():
    with usage.Scope() as scope:
        result = run()
    result.update(
        issuer=common_e.sha(__file__),
        release=RELEASE,
        predecessor=partition.PIN,
        grade=common_e.sha(prior.__file__),
        scope=scope.report(),
        usage=usage.process(),
        allow_promotion=False,
    )
    path = issue.pack.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(common_e.sha(path), result["scope"], result["usage"], result["parity"])
    p = result["report"]
    print(p["counts"])
    for k, x in p["scores"]["exact"].items():
        diff = p["contrasts"].get(k + " - native", {}).get("exact", {})
        print(
            k,
            round(x, 6),
            diff.get("simultaneous95"),
            result["calibration"].get(k, {}).get("alignment"),
            result["pairs"]["same_both"]["rates"][k],
        )


if __name__ == "__main__":
    main()
