"""Family-paired comparisons of four independent Structure interventions."""

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.replay import require, roster
from casmi.eval.transfer import checked
from scripts.discovery import (
    challenge_live_adaptive_grade as reference,
)
from scripts.discovery import (
    challenge_live_grade as previous,
)
from scripts.discovery import (
    challenge_live_partition as partition,
)
from scripts.discovery import (
    choice_observations,
    common_e,
)
from scripts.discovery import (
    inverse_live_inputs as source,
)
from scripts.discovery import (
    mass_live as issue,
)
from scripts.discovery import (
    system_grade as judge,
)
from scripts.posterior import domains
from scripts.v33.masked_policy import population
from scripts.v34 import slate_prior

CONTROL = "structure"
NAMES = (CONTROL, *issue.ARMS)
AXES = issue.AXES
M2 = issue.adapter.M2
ROOT = issue.ROOT


def arrays(folder, receipt):
    with np.load(checked(folder / "energies.npz", receipt["sha256"]), allow_pickle=False) as z:
        p, s = z["prices"], z["stats"]
    n = len(receipt["binding"]["arms"])
    require(
        p.dtype == s.dtype == np.float32
        and p.shape == (n, len(AXES), issue.base.N)
        and s.shape == (n, 845, 3)
        and np.isfinite(p).all()
        and np.isfinite(s).all()
        and np.allclose(p[:, 0], p[:, 1] + p[:, 2], atol=2e-5, rtol=1e-6),
        "invalid score tape",
    )
    return p, s


def release(pin, fit):
    signed = json.loads(checked(issue.ISSUE / "receipt.json", pin).read_bytes())
    require(signed["binding"] == issue.binding(fit), "wrong fit, input or scoring policy")
    prior = issue.adapter.ROOT / "issue"
    old = json.loads(checked(prior / "receipt.json", reference.RELEASE).read_bytes())
    require(
        old["binding"] == issue.adapter.binding()
        and old["binding"]["fit"] == signed["binding"]["reference_fit"]
        and old["binding"]["modes"][CONTROL] == "original",
        "wrong Structure reference",
    )
    idx = old["binding"]["arms"].index(CONTROL)
    p, s = arrays(prior, old)
    entries = {CONTROL: (p[idx].copy(), s[idx].copy())}
    del p, s
    entries.update(zip(issue.ARMS, zip(*arrays(issue.ISSUE, signed), strict=True), strict=True))
    prices = {
        k if j == 0 else k + "/" + term: p[j] for k, (p, _) in entries.items() for j, term in enumerate(AXES)
    }
    stats = {k: s for k, (_, s) in entries.items()}
    return prices, stats


def render(owner, keys, scores):
    """Sort by owner and key once. Stable ties then recover the portable metric order."""
    order = np.lexsort((keys, owner))
    o, k = owner[order], keys[order]
    start = np.flatnonzero(np.r_[True, np.diff(o) != 0])
    require(np.array_equal(o[start], np.arange(len(start))), "non-contiguous proposal owners")
    lengths = np.diff(np.r_[start, len(o)])
    group = np.repeat(start, lengths)
    rank = np.arange(len(o)) - group
    active = rank < judge.DEPTH
    ref = judge.order(start, k, scores[CONTROL][order])
    result = {}
    for name, x in scores.items():
        pred = np.full_like(ref, "")
        perm = np.lexsort((-x[order], o))
        pred[o[active], rank[active]] = k[perm[active]]
        result[name] = pred
    require(np.array_equal(result[CONTROL], ref), "control order changed")
    return result


def menus(scores):
    ids, owner, tab = source.offers()
    keys = tab["mk"].to_numpy()
    tail = json.loads(checked(source.ROOT / "tail.json", issue.base.inputs.TAIL).read_bytes())
    with np.load(issue.base.inputs.load_tail(), allow_pickle=False) as f:
        group, unused = f["owner"], f["keys"]
    require(
        len(owner) == common_e.N
        and len(owner) + len(group) == issue.base.N
        and choice_observations.slot_hash(ids.gather(group), unused) == tail["slots"],
        "changed unused slots",
    )
    members = np.r_[owner, group]
    drawings = np.r_[keys, unused].astype("U14")
    rendered = {"retained": render(owner, keys, scores), "expanded": render(members, drawings, scores)}
    return ids, owner, tab, group, rendered


def contrasts(effects):
    p = 0.025 / len(effects)
    result = {}
    for label, dx in effects.items():
        lo, low, high, hi = np.quantile(dx[1:], [p, 0.025, 0.975, 1 - p])
        result[label] = dict(delta=float(dx[0]), ci95=[low, high], simultaneous95=[lo, hi])
    return result


def factorial(mixed):
    base, mass, anchor, joint = (mixed[k] for k in NAMES)
    return contrasts(
        {
            "mass": 0.5 * ((mass - base) + (joint - anchor)),
            "anchor": 0.5 * ((anchor - base) + (joint - mass)),
            "interaction": (joint - anchor) - (mass - base),
        }
    )


def summarize(family, masked, active, rr, cohorts, *, draws=judge.DRAWS):
    """Paired outcome differences after grading, with one draw shared across both menus."""
    _, idx = np.unique(family[active], return_inverse=True)
    n = idx.max() + 1
    weights = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    result = {}
    for menu, values in rr.items():
        valid = {k: v[active] for k, v in values.items()}
        data = np.column_stack(list(valid.values()))
        report = {}
        grouped = []
        for label, mask in (("members", ~masked[active]), ("masked", masked[active])):
            totals = np.zeros((n, len(values) + 1))
            np.add.at(totals, idx[mask], np.c_[data[mask], np.ones(mask.sum())])
            x = np.vstack([totals.sum(axis=0), weights @ totals])
            require((x[:, -1] > 0).all(), "missing bootstrap class")
            grouped.append(x[:, :-1] / x[:, [-1]])
            report[label] = dict(zip(valid, grouped[-1][0].tolist(), strict=True))
        sampled = 0.85 * grouped[0] + 0.15 * grouped[1]
        mixed = dict(zip(valid, sampled.T, strict=True))
        report["mixed"] = {k: float(x[0]) for k, x in mixed.items()}
        report["primary"] = contrasts({k: mixed[k] - mixed[CONTROL] for k in issue.ARMS})
        report["factorial"] = factorial(mixed)
        report["hits"] = {
            k: dict(
                first=int((v == 1).sum()),
                top25=int((v > 0).sum()),
                wins=int((v > valid[CONTROL]).sum()),
                losses=int((v < valid[CONTROL]).sum()),
            )
            for k, v in valid.items()
        }
        report["retained_cohorts"] = {
            k: dict(
                n=int((active & m).sum()),
                scores={name: float(x[active & m].mean()) for name, x in values.items()},
            )
            for k, m in cohorts.items()
        }
        result[menu] = report
    return result


def capacity(old_counts, supported, rr):
    overlay = issue.inputs.OVERLAY
    prior = json.loads(checked(overlay / "receipt.json", issue.OBSERVATIONS).read_bytes())
    with np.load(checked(overlay / "mass.npz", prior["sha256"]), allow_pickle=False) as z:
        new_counts = np.diff(z["indptr"])
    require(
        old_counts.shape == new_counts.shape == supported.shape and (new_counts == 128).sum() == 548,
        "changed cap population",
    )
    out = {}
    for label, count in (("original", old_counts), ("mass", new_counts)):
        require(((count > 0) & (count <= 128)).all(), "invalid cap")
        for mode, active in (("at", count == 128), ("below", count < 128)):
            out[label + "/" + mode] = dict(
                n=int(active.sum()),
                supported=int(supported[active].sum()),
                scores={
                    menu: {k: float(values[k][active].mean()) for k in NAMES} for menu, values in rr.items()
                },
            )
    return out


def alignment(owner, tab, truth, scores, stats):
    prior = json.loads(checked(source.ROOT / "features.json", issue.base.observations.FEATURES).read_bytes())
    with np.load(checked(source.ROOT / "features.npz", prior["sha256"]), allow_pickle=False) as z:
        require(np.array_equal(z["owner"], owner), "changed positive fingerprints")
        count = np.bitwise_count(z["bits"][z["drawing"], :256]).sum(1).astype(int)
        lengths = np.add.reduceat(
            z["pooled_indices"] < issue.inputs.BOUND, z["pooled_indptr"][:-1], dtype=np.int64
        )
    keys = tab["mk"].to_numpy()
    hit = keys == truth[owner]
    report = {}
    on_menu = {}
    for k, s in stats.items():
        active = scores[k + "/posterior_m2"][: len(owner)]
        terms = partition.decomposition(active[hit], s[owner[hit], 1:], count[hit], M2)
        report[k] = {name: float(x.mean()) for name, x in terms.items()}
        on_menu[k] = scores[k][: len(owner)]
        on_menu[k + "/posterior_m2"] = active
    pairs = partition.matched(owner, keys, truth, count, tab["formula"].fill_null("").to_numpy(), on_menu)
    require(
        hit.sum() == 792 and pairs["same_both"]["pairs"] == 3841 and pairs["same_both"]["n"] == 713,
        "changed positive or matched population",
    )
    return report, pairs, lengths


def verify(doc):
    ref = json.loads(checked(issue.adapter.ROOT / "grade.json", partition.PIN).read_bytes())
    require(
        ref["issuer"] == common_e.sha(reference.__file__)
        and ref["release"] == reference.RELEASE
        and abs(doc["alignment"][CONTROL]["loss"] - ref["attribution"]["bce"]["all"][CONTROL]) < 1e-12,
        "different Structure likelihood",
    )
    for tag in ("full", "no_known_contact_family"):
        prior, actual = ref[tag], doc[tag]
        require(all(prior[k] == actual[k] for k in ("n", "families", "masked")), "different population")
        for k in (CONTROL, *(CONTROL + "/" + axis for axis in AXES[1:])):
            require(prior["tail"][k] == actual["tail"][k], "different tail ledger")
            for menu in ("retained", "expanded"):
                a, b = actual[menu], prior[menu]
                require(
                    all(a[section][k] == b[section][k] for section in ("members", "masked", "mixed"))
                    and all(a["hits"][k][x] == b["hits"][k][x] for x in ("first", "top25"))
                    and all(
                        c["scores"][k] == b["retained_cohorts"][t]["scores"][k]
                        for t, c in a["retained_cohorts"].items()
                    ),
                    "different Structure ranking",
                )


def run(pin, fit):
    scores, stats = release(pin, fit)
    ids, owner, tab, group, orders = menus(scores)
    keys = tab["mk"].to_numpy()
    panel, masks = roster(source.base.DATA)
    frame, qids = domains._design(source.base.DATA, panel, masks)
    family = frame[qids]["family"].to_numpy()
    pop = population(source.base.DATA).sort("uid")
    require(ids.equals(pop["uid"]), "different owner order")
    truth = pop["truth_key"].to_numpy()
    masked = pop["masked_c3"].to_numpy()
    outside = previous.origin.untouched(pop, family)
    cohorts = previous.nearest(owner, keys, truth)
    prior = slate_prior.load(judge.PRIOR)
    require(np.array_equal(prior["owner"], owner), "changed origins")
    rr = {
        menu: {k: judge.paid(order, truth) for k, order in outputs.items()}
        for menu, outputs in orders.items()
    }
    parts = {}
    for name in issue.ARMS:
        x = np.column_stack((scores[CONTROL][: len(owner)], np.zeros(len(owner)), scores[name][: len(owner)]))
        credit, paid, *_ = previous.origin.bookkeeping(owner, keys, truth, prior["generated"], x)
        require(
            np.array_equal(paid["bits"], rr["retained"][name])
            and np.array_equal(paid["spec2fp"], rr["retained"][CONTROL]),
            "changed paired ranks",
        )
        parts[name] = credit
    report, pairs, lengths = alignment(owner, tab, truth, scores, stats)
    doc = dict(alignment=report, pairs=pairs, capacity=capacity(lengths, cohorts["supported"], rr))
    for tag, active in (("full", np.ones(len(ids), bool)), ("no_known_contact_family", outside)):
        out = summarize(family, masked, active, rr, cohorts)
        w = (
            0.85 * (active & ~masked) / (active & ~masked).sum()
            + 0.15 * (active & masked) / (active & masked).sum()
        )
        credits = {k: {t: float(w @ x) for t, x in c.items()} for k, c in parts.items()}
        out.update(
            n=int(active.sum()),
            families=len(np.unique(family[active])),
            masked=int(masked[active].sum()),
            retained_origin_credit=credits,
            tail=previous.reference.judge_direction(scores, owner, keys, group, truth, active),
        )
        doc[tag] = out
    verify(doc)
    return doc


def main(pin, fit):
    path = ROOT / "grade.json"
    require(not path.exists(), "already graded")
    with usage.Scope() as scope:
        doc = run(pin, fit)
    doc.update(
        issuer=common_e.sha(__file__),
        release=pin,
        fit=fit,
        reference=reference.RELEASE,
        prior_grade=partition.PIN,
        draws=judge.DRAWS,
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(common_e.sha(path), doc["usage"], doc["scope"])
    for tag in ("full", "no_known_contact_family"):
        for menu in ("retained", "expanded"):
            print(tag, menu, {k: doc[tag][menu]["mixed"][k] for k in NAMES})
    print(doc["full"]["retained"]["primary"], doc["full"]["retained"]["factorial"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--issue", required=True)
    args = parser.parse_args()
    main(args.issue, args.fit)
