"""Frozen support projection, likelihood parity and active-bit attribution.

Only the historical controls use their own archived queries. Every new
network is scored from its own encoder and fitted fingerprint prior.
"""

import json

import numpy as np

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import (
    challenge_live_adaptive as issue,
)
from scripts.discovery import (
    challenge_live_grade as previous,
)
from scripts.discovery import (
    choice_observations,
    common_e,
)
from scripts.discovery import (
    inverse_live_crossings as origin,
)
from scripts.discovery import (
    inverse_live_inputs as source,
)
from scripts.discovery import (
    system_grade as judge,
)
from scripts.posterior import domains
from scripts.v33.masked_policy import population
from scripts.v34 import slate_prior

RELEASE = "b8b13dea96ae705c13f32496367d743547ee12cba5fb832396c726118750ee0f"
TERMS = "cb51f5f5cccc1cbce5c13210531f7db05fa023c7cb59a2f57f02ebfd60a687e2"
OLD = "be9f609d578311f4e5dc3fc720ecaf3d7cf9469bece80e08b51b8093e7b4ff20"
CHAIN = (
    "tower",
    "tower/fingerprint",
    "tower/evidence",
    "tower/evidence_m2",
    "tower/posterior_m2",
    "v4/posterior_m2",
)


def release():
    root = issue.ROOT / "issue"
    doc = json.loads(checked(root / "receipt.json", RELEASE).read_bytes())
    require(doc["binding"] == issue.binding(), "changed model or input release")
    with np.load(checked(root / "energies.npz", doc["sha256"]), allow_pickle=False) as z:
        p, s = z["prices"], z["stats"]
    require(
        p.dtype == s.dtype == np.float32
        and p.shape == (len(issue.ARMS), len(issue.AXES), issue.challenge_live.N)
        and s.shape == (len(issue.ARMS), 845, 3)
        and np.isfinite(s).all()
        and np.isfinite(p).all()
        and np.allclose(p[:, 0], p[:, 1] + p[:, 2], atol=2e-5, rtol=1e-6)
        and np.array_equal(p[-1, :3], issue.control()),
        "changed dimensions, components or control scores",
    )
    names = {
        k if a == 0 else k + "/" + term: p[i, a]
        for i, k in enumerate(issue.ARMS)
        for a, term in enumerate(issue.AXES)
    }
    stats = {k: s[i, :, 1:] for i, k in enumerate(issue.ARMS)}
    return names, stats


def archived(ids, owner, fp):
    """Project the archived logit vector using the same active Morgan-2 positions."""
    path = checked(
        source.base.DATA / "tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz",
        choice_observations.ENC,
    )
    with np.load(path, allow_pickle=False) as z:
        index = {int(mid): k for k, mid in enumerate(z["mol_ids"])}
        odds = z["z_rank"][[index[int(k.split(":")[1])] for k in ids]]
    require(
        odds.shape == (845, issue.M2)
        and odds.dtype == np.float32
        and np.isfinite(odds).all()
        and np.max(abs(odds)) <= np.float32(issue.CLAMP),
        "changed old logits",
    )
    stats = np.column_stack((np.logaddexp(0.0, odds.astype(float)).sum(1), odds.mean(1)))
    prior = np.empty(len(owner), np.float32)
    for lo, hi in ((0, common_e.N), (common_e.N, len(owner))):
        split = lo + 1 + np.flatnonzero(np.diff(owner[lo:hi]))
        for a, b in zip(np.r_[lo, split], np.r_[split, hi], strict=True):
            prior[a:b] = np.unpackbits(fp[a:b], axis=1).astype(np.float32) @ odds[owner[a]]
    with np.load(checked(choice_observations.TARGET, judge.OBSERVATIONS), allow_pickle=False) as z:
        active = z["direct"][:, 2]
        require(
            z["slots"].item() == judge.SLOTS and np.array_equal(prior[: common_e.N], active),
            "archived bit score differs from signed projection",
        )
    return prior, stats


def additions(scores, stats, owner, count):
    """Test each network individually after removing or rescaling the count contribution."""
    require((count > 0).all() and (count <= issue.M2).all(), "invalid Morgan count")
    scores["negative_count"] = -count.astype(float)
    for name, x in stats.items():
        active = scores[name + "/posterior_m2"].astype(float)
        scores[name + "/normalized_m2"] = active / np.sqrt(count)
        scores[name + "/centered_m2"] = active - x[owner, 1] * count


def controls():
    ids, owner, tab = source.offers()
    receipt = json.loads(
        checked(source.ROOT / "features.json", issue.challenge_live.observations.FEATURES).read_bytes()
    )
    with np.load(checked(source.ROOT / "features.npz", receipt["sha256"]), allow_pickle=False) as z:
        require(np.array_equal(owner, z["owner"]), "different active order")
        fp = z["bits"][z["drawing"], :256]
    with np.load(issue.challenge_live.inputs.load_tail(), allow_pickle=False) as z:
        fp = np.r_[fp, z["bits"][z["drawing"], :256]]
        owner = np.r_[owner, z["owner"]]
    active, stat = archived(ids, owner, fp)
    return ids, owner, tab, np.bitwise_count(fp).sum(1).astype(np.int32), active, stat


def compare_by_density(owner, keys, truth, count, scores, generated):
    hit = keys == truth[owner]
    answer = np.zeros(len(truth), int)
    answer[owner[hit]] = np.flatnonzero(hit)
    eligible = np.bincount(owner[hit], minlength=len(truth)) > 0
    require(eligible.sum() == hit.sum(), "repeated answer")
    ref = answer[owner]
    gap = count - count[ref]
    result = {}
    for label, condition in (
        ("equal", gap == 0),
        ("fewer", gap < 0),
        ("more", gap > 0),
        ("all", np.ones(len(gap), bool)),
    ):
        for route, subset in (("all", True), ("database", ~generated), ("generated", generated)):
            chosen = condition & ~hit & eligible[owner] & subset
            group = owner[chosen]
            n = np.bincount(group, minlength=len(truth))
            active = n > 0
            if not active.any():
                continue
            wins = {}
            for key, x in scores.items():
                dx = x[ref[chosen]] - x[chosen]
                rates = np.bincount(group, weights=(dx > 0) + 0.5 * (dx == 0), minlength=len(truth))
                wins[key] = float(np.mean(rates[active] / n[active]))
            result[label + "/" + route] = dict(n=int(active.sum()), pairs=len(group), rate=wins)
    return result


def attribution(ids, owner, tab, count, scores, stats, expected):
    n = common_e.N
    owner, count = owner[:n], count[:n]
    keys = tab["mk"].to_numpy()
    prior = slate_prior.load(judge.PRIOR)
    require(np.array_equal(prior["owner"], owner), "different origins")
    generated = prior["generated"]
    panel, masks = roster(source.base.DATA)
    frame, qids = domains._design(source.base.DATA, panel, masks)
    pop = population(source.base.DATA).sort("uid")
    require(ids.equals(pop["uid"]), "changed query order")
    truth = pop["truth_key"].to_numpy()
    family = frame[qids]["family"].to_numpy()
    masked = pop["masked_c3"].to_numpy()
    w = 0.85 * (~masked) / (~masked).sum() + 0.15 * masked / masked.sum()
    hit = keys == truth[owner]
    require(hit.sum() == 792, "different observed positive count")
    counts = {}
    losses = {}
    for name, mask in (
        ("all", hit),
        ("database", hit & ~generated),
        ("generated", hit & generated),
        ("masked", hit & masked[owner]),
        ("members", hit & ~masked[owner]),
    ):
        counts[name] = dict(n=int(mask.sum()), active=float(count[mask].mean()))
        losses[name] = {}
        for k, stat in stats.items():
            bce = (stat[owner[mask], 0].astype(float) - scores[k + "/posterior_m2"][:n][mask]) / issue.M2
            require(np.isfinite(bce).all() and (bce >= 0).all(), "invalid Bernoulli loss")
            losses[name][k] = float(bce.mean())
    pairs = list(zip(CHAIN[1:], CHAIN[:-1], strict=True))
    for key in ("tower", "v4"):
        for mod in ("centered", "normalized"):
            pairs.append((f"{key}/{mod}_m2", key + "/posterior_m2"))
    pairs.extend([("tower/posterior", "tower/evidence"), ("v4/posterior_m2", "tower")])
    points = {}
    rr = {}
    for k, h in pairs:
        v = np.column_stack((scores[h][:n], np.zeros(n), scores[k][:n]))
        parts, paid, *_ = origin.bookkeeping(owner, keys, truth, generated, v)
        points[k + " - " + h] = {key: float(w @ x) for key, x in parts.items()}
        rr[k] = paid["bits"]
        rr[h] = paid["spec2fp"]
    for k, r in rr.items():
        require(np.isclose(w @ r, expected[k], rtol=0, atol=1e-12), "different price order")
    intervals = judge.intervals(family, {"v13_C1C2": ~masked, "c3": masked}, rr, pairs, draws=judge.DRAWS)
    selected = {k: scores[k][:n] for k in (*CHAIN, "v4/centered_m2", "tower/centered_m2", "negative_count")}
    density = compare_by_density(owner, keys, truth, count, selected, generated)
    return dict(counts=counts, bce=losses, contributions=points, intervals=intervals, density=density)


def run():
    scores, stats = release()
    ids, owner, tab, count, scores["v4/posterior_m2"], stats["v4"] = controls()
    additions(scores, stats, owner, count)
    result = previous.evaluate(scores, issue.adaptive_issue.NAMES, baseline="tower")
    old = json.loads(checked(source.ROOT / "terms.json", TERMS).read_bytes())
    crossings = json.loads(checked(source.ROOT / "crossings.json", previous.CROSSINGS).read_bytes())
    ref = json.loads(checked(issue.challenge_live.ROOT / "grade.json", OLD).read_bytes())
    for tag in ("full", "no_known_contact_family"):
        require(
            result[tag]["retained"]["mixed"]["v4/posterior_m2"] == crossings[tag]["mixed"]["bits"],
            "different retained v4 score",
        )
        for menu in ("retained", "expanded"):
            require(
                result[tag][menu]["mixed"]["tower"] == ref[tag][menu]["mixed"]["tower"],
                "different tower score",
            )
    require(
        result["full"]["expanded"]["mixed"]["v4/posterior_m2"] == old["expanded"]["scores"]["exact"]["bits"],
        "different expanded v4 score",
    )
    result["attribution"] = attribution(
        ids, owner, tab, count, scores, stats, result["full"]["retained"]["mixed"]
    )
    return result


def main():
    with usage.Scope() as scope:
        result = run()
    result.update(
        issuer=common_e.sha(__file__),
        release=RELEASE,
        terms=TERMS,
        control=OLD,
        scope=scope.report(),
        usage=usage.process(),
        allow_promotion=False,
    )
    path = issue.ROOT / "grade.json"
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(common_e.sha(path), result["scope"], result["usage"])
    print(result["full"]["retained"]["mixed"], result["full"]["retained"]["primary"])
    print(result["attribution"]["bce"])


if __name__ == "__main__":
    main()
