"""Incumbent rank transitions, constrained challengers and family-held choice tests."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from casmi import usage
from casmi.chem import MetricKeys
from casmi.eval.transfer import checked
from scripts.discovery import atom_local_issue as local
from scripts.discovery import atom_menu_inputs as menus
from scripts.discovery import atom_menu_issue as issuer
from scripts.discovery import retrieval_agree_inputs as literal
from scripts.discovery import retrieval_race_v13 as race
from scripts.discovery import v13_ko_rank_inputs as legacy
from scripts.discovery import v13_scalar_audit as audit
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt
from scripts.kaggle import v13_replay

ROOT = Path("data/tmp/discovery_challenger_stress_20261212")
PINS = dict(
    race="3e449de5a32e7fc905fbd8d5fb6cfbcdd97603d48aa8a594309f6f70c79740c1",
    fit="229b4f84fb320f28b8dbe5d943b24e7c01b0bdffb6ff66c31fd045e196c4e2ee",
    local="64a144f9d9c69d578cb009e54ea2ced258760100aafa55d5483b3ba75957c190",
    grounded="fa6aef1f4b137aa8e0b35bfb4a8c8f94f1a32251452c903d51dbbb01c29db55f",
    grounded_controls="1ef77618f7adf485feb7c5da20155cacdebd1a3f6c9451fc445d4729d2a3e416",
    segment="031322e79921de5cde5afd31ef4a1d20ff7af9377eadeb44f7e554a64992c82b",
)
CHECKS = {
    "w1": (0.780506, 0.19911, 0.14350732, 0.08170144),
    "h1": (0.554422, 0.04928, 0.06016833),
    "np500": (0.834846, 0.06090, 0.05277598),
}


def w1_prices(run, menu, loc):
    root = issuer.directory(run)
    doc = read_receipt(root / "receipt.json", PINS[run])
    record = doc["reports"]["w1"]
    require(
        doc["binding"] == issuer.binding() and doc["run"] == run and menu.identity() == record["identity"],
        "W1 drift",
    )
    with np.load(checked(root / "w1.npz", record["payload"]), allow_pickle=False) as f:
        z = dict(f)
    valid = z.pop("eligible")
    require(np.array_equal(valid, menu.valid), "unmatched W1 support")
    issuer.validate(menu, z, valid)
    return {k: v[loc].astype(float) for k, v in z.items()}


def inputs(name):
    rivals = race.read(name, PINS["fit"], PINS["race"])
    if name == "w1":
        menu = menus.w1()
        ids, slots, index, loc, _ = menus.literal(("score", "member", "written", "formula", "mk"))
        require(np.array_equal(ids, menu.owners) and np.array_equal(menu.sid[loc], index), "incorrect W1")
        raw = w1_prices("grounded", menu, loc)
        scores = dict(
            v13=slots["score"].to_numpy(),
            race=rivals["three"].astype(float),
            grounded=raw["joint"],
            segment=w1_prices("segment", menu, loc)["joint"],
            count=w1_prices("grounded_controls", menu, loc)["joint"],
            global_match=raw["ion"],
        )
        key = slots["mk"].to_numpy().astype("S14")
        owner = loc[0]
        n = len(ids)
    else:
        doc = read_receipt(local.ROOT / "issue.json", PINS["local"])
        require(doc["binding"] == local.binding(doc["binding"]["fits"]["grounded"]), "changed provider")
        with np.load(checked(local.ROOT / "scores.npz", doc["sha256"]), allow_pickle=False) as f:
            raw = {k: f[f"{name}_grounded_{k}"].astype(float) for k in ("intact", "global", "count")}
        slots, people, _ = legacy.acquire(name, corrected=True)
        original = literal.slots(name)
        require(slots.select(original.columns).equals(original), "incorrect ordering")
        people = people.sort("qid")
        n = len(people)
        owner = np.searchsorted(people["qid"].to_numpy(), slots["qid"].to_numpy())
        require(np.array_equal(people["qid"].to_numpy()[owner], slots["qid"]), "unknown owner")
        (module, bundle), _, weights = legacy.readers()
        z, _ = v13_replay.score_by_owner(module, slots.drop("smiles"), bundle, weights)
        key = MetricKeys().keys(slots["smiles"], require_cached=True).astype("S14")
        scores = dict(
            v13=z,
            race=rivals["three"].astype(float),
            grounded=raw["intact"],
            count=raw["count"],
            global_match=raw["global"],
        )
    tie = slots["ik14"].to_numpy().astype("S14")
    member = (slots["member"] & ~slots["written"]).to_numpy()
    formula = slots["formula"].rank("dense").to_numpy()
    require(all(v.shape == key.shape and np.isfinite(v).all() for v in scores.values()), "bad scores")
    require((key != b"").all() and np.isfinite(formula).all(), "bad key or formula")
    # Retain maximal score per metric key independently for each native ordering.
    seq = {k: ordered(owner, key, tie, v) for k, v in scores.items()}
    hashes = {k: [sha(v), sha(owner[seq[k]]), sha(key[seq[k]])] for k, v in scores.items()}
    print("sealed", name, hashes, flush=True)
    if name == "w1":
        people = audit.align(ids)
        family = people["merged_family"].to_numpy()
        c3 = audit.cells(people)["c3"]
    else:
        family = people["family"].to_numpy()
        c3 = np.zeros(n, bool)
    truth = people["truth_key"].to_numpy().astype("S14")
    w = np.where(c3, 0.15 / 238, 0.85 / 607) if name == "w1" else np.full(n, 1 / n)
    ranks = {k: rank_of(owner, key, truth, idx) for k, idx in seq.items()}
    for k, expected in zip(("v13", "race", "grounded", "segment"), CHECKS[name], strict=False):
        require(abs(w @ credit(ranks[k]) - expected) < 5.1e-6, f"changed {name} {k} grade")
    if name == "w1":
        require(np.array_equal(credit(ranks["v13"]), people["v13_raw_window"].to_numpy()), "wrong W1 replay")
    else:
        judge = legacy.Judge(slots, people, np.char.decode(key, "ascii"))
        require(np.array_equal(judge.grade(scores["v13"]).rr, credit(ranks["v13"])), "wrong replay")
    # Restrict all challengers to the very same literal representatives that v13 emitted.
    idx = seq["v13"]
    size = np.bincount(owner[idx], minlength=n)
    take = np.arange(25)[None, :] < size[:, None]
    addr = np.where(take, (size.cumsum() - size)[:, None] + np.arange(25)[None, :], 0)
    pos = idx[addr]
    hit = (key[pos] == truth[:, None]) & take
    require(np.array_equal(hit.any(1), credit(ranks["v13"]) > 0), "incorrect paid keys")
    scores = {k: v[pos].astype(float) for k, v in scores.items()}
    scores["local"] = scores["grounded"] - scores["count"]
    return hashes, ranks, scores, take, member[pos], formula[pos], w, family, c3


def ordered(owner, key, tie, score):
    order = np.lexsort((tie, -score, owner))
    repeated = (
        pl.DataFrame(dict(owner=owner[order], key=key[order]))
        .select(pl.struct(pl.all()).is_first_distinct())
        .to_series()
        .to_numpy()
    )
    return order[repeated]


def rank_of(owner, key, truth, order):
    n = len(truth)
    starts = np.r_[0, np.bincount(owner[order], minlength=n).cumsum()]
    match = np.flatnonzero(key[order] == truth[owner[order]])
    row = owner[order[match]]
    require(len(np.unique(row)) == len(row), "duplicate answer")
    out = np.zeros(n, int)
    out[row] = 1 + match - starts[row]
    return out


def credit(rank):
    return ((rank > 0) & (rank <= 25)) / np.maximum(1, rank)


def order25(x, take):
    return np.where(take, -x, np.inf).argsort(axis=1, kind="stable")


def rerank(x, take, y):
    order = order25(x, take)
    return np.where(credit(y) > 0, 1 + np.argmax(order == y[:, None] - 1, axis=1), 0)


def bands(rank):
    return dict(
        head=rank == 1,
        early=(rank >= 2) & (rank <= 5),
        late=(rank > 5) & (rank <= 25),
        deep=rank > 25,
        absent=rank == 0,
    )


def transitions(before, after, w):
    return {
        k: dict(
            n=int(use.sum()),
            mass=float(w[use].sum()),
            moved={j: int((use & m).sum()) for j, m in bands(after).items()},
            delta=float(w[use] @ (credit(after) - credit(before))[use]),
        )
        for k, use in bands(before).items()
    }


def features(scores, take, member, formula):
    z = scores["v13"]
    baseline = [
        np.maximum(z - z[:, :1], -20),
        -np.log1p(np.arange(25))[None, :] + np.zeros_like(z),
        member.astype(float),
        (formula == formula[:, :1]).astype(float),
    ]
    x = {k: np.stack(baseline, axis=-1) for k in ["base"]}
    for k, v in scores.items():
        if k == "v13":
            continue
        centered = v - (v * take).sum(1, keepdims=True) / take.sum(1, keepdims=True).clip(1)
        sd = np.sqrt((centered**2 * take).sum(1, keepdims=True) / take.sum(1, keepdims=True).clip(1))
        x[k] = np.concatenate((x["base"], (centered / sd.clip(1.0e-6))[..., None]), axis=2)
    return x


def conditional(x, take, target, family):
    # One unweighted vote per retained owner. No estimates shared across archives.
    f = np.unique(family, return_inverse=True)[1] % 5
    valid = (target > 0) & (target <= 25)
    pred = np.zeros_like(take, dtype=float)
    results = []
    for fold in range(5):
        tr = valid & (f != fold)
        val = f == fold
        a = x[tr]
        keep = take[tr]
        label = target[tr] - 1
        i = np.arange(len(a))

        def fun(beta, keep=keep, a=a, label=label, i=i):
            z = np.where(keep, a @ beta, -np.inf)
            normalizer = logsumexp(z, axis=1)
            prob = np.exp(z - normalizer[:, None])
            prob[i, label] -= 1
            loss = (normalizer - z[i, label]).sum() + 0.5 * (beta @ beta)
            return loss, np.einsum("ij,ijk->k", prob, a) + beta

        result = minimize(fun, np.zeros(x.shape[2]), method="L-BFGS-B", jac=True)
        require(result.success, result.message)
        pred[val] = x[val] @ result.x
        results.append(dict(train=int(tr.sum()), check=int(val.sum()), coef=result.x.tolist()))
    loss = np.zeros(len(target))
    loss[valid] = (
        logsumexp(np.where(take[valid], pred[valid], -np.inf), axis=1) - pred[valid, target[valid] - 1]
    )
    return rerank(pred, take, target), loss, results, sha(pred)


def scenario(w, paid, base, win):
    residual = w * paid * (1 - base)

    def recovery(m):
        d = residual[m].sum()
        return float(residual[m] @ win[m] / d) if d else None

    f = recovery(paid)
    return dict(
        share=f,
        gross=float(residual @ win),
        early=recovery(paid & (base >= 0.2)),
        late=recovery(paid & (base < 0.2)),
        v7=[0.518 + (r - 0.518) * f - 0.44 * 0.02 * 0.96 for r in (0.70149, 0.78944, 0.888)]
        if f is not None
        else None,
    )


def intervals(w, family, c3, delta, live):
    # Cluster all contrasts and strata together. Studentized max bands within a panel.
    groups = np.unique(family, return_inverse=True)[1]
    rng = np.random.default_rng(38015)
    draws = []
    point = np.zeros(delta.shape[1])
    for k in (False, True):
        if not (c3 == k).any():
            continue
        mask = (c3 == k) & live
        require(mask.any(), "empty stratum")
        point += w[c3 == k].sum() * delta[mask].mean(0)
    for _ in range(64):
        freq = rng.multinomial(groups.max() + 1, np.full(groups.max() + 1, 1 / (groups.max() + 1)), size=64)
        block = 0
        for k in (False, True):
            if not (c3 == k).any():
                continue
            q = freq[:, groups] * ((c3 == k) & live)
            block = block + w[c3 == k].sum() * (q @ delta) / q.sum(1, keepdims=True)
        draws.append(block)
    sample = np.vstack(draws)
    sd = sample.std(0, ddof=1)
    t = np.quantile((np.abs(sample - point) / sd.clip(1e-12)).max(1), 0.95)
    return np.stack((point, point - sd * t, point + sd * t), 1).tolist()


def run(name):
    hashes, ranks, scores, take, member, formula, w, family, c3 = inputs(name)
    y = ranks["v13"]
    base = credit(y)
    paid = base > 0
    tail = paid & (y > 1)
    n = len(w)
    row = np.arange(n)
    route = member[row, (y - 1).clip(0, 24)]
    raw = {k: dict(rr=float(w @ credit(v)), transition=transitions(y, v, w)) for k, v in ranks.items()}
    tests = {k: order25(v, take) for k, v in scores.items() if k != "v13"}
    restricted = {}
    for k in tests:
        after = rerank(scores[k], take, y)
        restricted[k] = dict(
            rr=float(w @ credit(after)),
            transition=transitions(y, after, w),
            first_delta=int((after == 1).sum() - (y == 1).sum()),
        )
    main = [k for k in ("race", "grounded", "segment") if k in scores]
    ceilings = {}
    delta = {}
    for width in (1, 3, 5, 10, 15):
        propose = {k: order[:, :width] for k, order in tests.items() if k in main}
        hit = {k: (v == y[:, None] - 1).any(1) & tail for k, v in propose.items()}
        union = np.logical_or.reduce(list(hit.values()))
        # Compute real per-query distinct alternatives, excluding the current leader.
        available = np.zeros_like(take)
        for a in propose.values():
            available[row[:, None], a] = True
        available[:, 0] = False
        count = (available & take).sum(1)
        prefix = tail & (y <= 1 + count)
        random = tail * count / (take.sum(1) - 1).clip(1)
        expected = tail * (1 - base)
        unique = {k: v & (np.sum(list(hit.values()), axis=0) == 1) for k, v in hit.items()}
        oracle = {
            **hit,
            "union": union,
            "prefix": prefix,
            "random": random,
            **{f"only_{k}": v for k, v in unique.items()},
        }
        ceilings[width] = dict(
            mean_slots=float(w @ count),
            budget={k: scenario(w, tail, base, v) for k, v in oracle.items()},
            hits={k: int(v.sum()) for k, v in hit.items()},
            unique={k: int(v.sum()) for k, v in unique.items()},
            joint_hits=int(union.sum()),
            route={
                k: dict(owners=int(m.sum()), hits=int((m & union).sum()), budget=scenario(w, m, base, union))
                for k, m in dict(listed=tail & route, generated=tail & ~route).items()
            },
        )
        delta[f"union_{width}"] = expected * union
        delta[f"prefix_advantage_{width}"] = expected * (union.astype(float) - prefix)
    x = features(scores, take, member, formula)
    x["all"] = np.concatenate([x["base"], *(x[k][:, :, -1:] for k in main)], axis=2)
    for omitted in main:
        x["without_" + omitted] = np.concatenate(
            [x["base"], *(x[k][:, :, -1:] for k in main if k != omitted)], axis=2
        )
    paid_weights = np.zeros_like(w)
    for subset in (c3, ~c3):
        if subset.any():
            mask = subset & paid
            paid_weights[mask] = w[subset].sum() / mask.sum()
    cross = {}
    losses = {}
    rr = {}
    for k, a in x.items():
        r, loss, coef, pin = conditional(a, take, y, family)
        rr[k] = credit(r)
        losses[k] = loss
        cross[k] = dict(
            rr=float(w @ rr[k]),
            loss=float(paid_weights @ loss),
            transition=transitions(y, r, w),
            folds=coef,
            order=pin,
        )
        delta[k + "_v13"] = rr[k] - base
        if k != "base":
            delta[k + "_base"] = rr[k] - rr["base"]

    def report(values, live):
        return dict(
            zip(values, intervals(w, family, c3, np.stack(list(values.values()), 1), live), strict=True)
        )

    nll = {k: losses["base"] - v for k, v in losses.items() if k != "base"}
    for k in main:
        delta["unique_" + k] = rr["all"] - rr["without_" + k]
        nll["unique_" + k] = losses["without_" + k] - losses["all"]
    nll["grounded_count"] = losses["count"] - losses["grounded"]
    return dict(
        panel=name,
        owners=n,
        families=len(np.unique(family)),
        paid=int(paid.sum()),
        input_hashes=hashes,
        family=sha(np.unique(family, return_inverse=True)[1]),
        raw=raw,
        restricted=restricted,
        ceilings=ceilings,
        cross=cross,
        rr_intervals=report(delta, np.ones(n, bool)),
        nll_gains=report(nll, paid),
        target={
            str(r): [(target - 0.529 + 0.44 * 0.02 * 0.96) / (r - 0.529) for target in (0.65, 0.70)]
            for r in (0.70149, 0.78944, 0.888)
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=CHECKS)
    name = p.parse_args().panel
    ROOT.mkdir(exist_ok=True)
    pin = digest(__file__)
    with usage.Scope() as scope, threadpool_limits(limits=1):
        doc = run(name)
    require(pin == digest(__file__), "source drift")
    doc.update(
        program=pin,
        receipts=PINS,
        scope=scope.report(),
        process=usage.process(),
        allow_promotion=False,
        allow_evaluation=False,
    )
    path = ROOT / (name + ".json")
    payload = json.dumps(doc, indent=2, allow_nan=False)
    with path.open("x") as f:
        f.write(payload)
    print(digest(path), doc["scope"], doc["process"], doc["nll_gains"], flush=True)
