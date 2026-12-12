"""Translate independent within-formula responses using uniform physical references."""

from __future__ import annotations

import json

import numpy as np

from scripts.discovery import (
    observed_path_mass,
)
from scripts.discovery import (
    path_contamination as prior,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    trajectory_null as sample,
)
from scripts.discovery import (
    trajectory_null_issue as issue,
)
from scripts.discovery.refit_model_data import require

ROOT = sample.ROOT / "prices"
INPUT = "bf36aead7954f4e4a9b9d09bffcebf8b87347cd8c1fcebecb9799d7550451862"
ANCHOR = "db94d88b669927f849c47c8c788a196c08bbec359b492ff2fa43f9f5dba90333"
CONTROLS = ("independent", "fixed", "half", "marginal")
ALTERNATIVES = ("center", "selected", "unused", "arithmetic", "four", "half_center")


def references(menu, values, plan, p, peer):
    """Estimate the two complete-inventory moments without revealing any target.

    Use all retained entries as one exact stratum. Give sampled residual
    candidates (N−m)/k copies in the other. The prefix with four and all
    available replicates share their randomization. Frequencies are physical
    representatives, independent of activation and base scores.
    """
    owner, group, n, slot = (plan[p + "_" + field] for field in ("owner", "group", "n", "slot"))
    row, col, start, width = sample.groups(menu)
    live = slot >= 0
    k = live.sum(1)
    require(
        np.array_equal(owner, row[start])
        and np.array_equal(group, menu.groups[row[start], col[start]])
        and np.array_equal(k, np.minimum(n - width, sample.K))
        and np.all(live == (np.arange(sample.K) < k[:, None]))
        and np.all(slot < len(peer)),
        "changed reference layout",
    )
    measured = values[row, col] - menu.scores[row, col]
    background = np.zeros(slot.shape, np.float64)
    background[live] = peer[slot[live]]
    require(np.isfinite(measured).all() and np.isfinite(background).all(), "invalid log response")
    selected = np.add.reduceat(measured, start)
    unused = background.sum(1) / np.maximum(1, k)
    four = background[:, :4].sum(1) / np.maximum(1, np.minimum(4, k))
    missing = n - width
    extra_weight = missing / np.maximum(1, k)
    logextra = np.logaddexp.reduce(np.where(live, background, -np.inf), axis=1)
    logextra += np.log(np.where(k > 0, extra_weight, 1.0))
    logtotal = np.logaddexp(np.logaddexp.reduceat(measured, start), logextra)
    mean = (selected + missing * unused) / n
    return dict(
        center=mean,
        selected=selected / width,
        unused=np.where(k > 0, unused, selected / width),
        arithmetic=logtotal - np.log(n),
        four=(selected + missing * four) / n,
        half_center=mean * 0.5,
    )


def prices(menu, raw, plan, policy, peer, mix=None):
    g = prior.pg.geometry(menu.groups)
    g.owner_index = np.searchsorted(g.distinct, g.owner)
    p0 = prior.pg.probabilities(g, menu.scores)
    post = prior.pg.probabilities(g, raw)
    q = p0.formula - p0.total[g.owner]
    delta = post.formula - p0.formula
    out = dict(
        independent=raw,
        fixed=observed_path_mass.adjust(menu.groups, menu.scores, raw)["fixed"],
        half=prior.lift(g, raw, post, prior.logprob(g, q + 0.5 * delta)),
    )
    if mix is not None:
        integrated = prior.pg.probabilities(g, raw + mix)
        out["marginal"] = prior.lift(g, raw, post, integrated.formula - integrated.total[g.owner])
    location = references(menu, raw, plan, policy, peer)
    require(
        np.array_equal(g.owner, plan[policy + "_owner"])
        and np.array_equal(menu.groups[g.pos][g.lo], plan[policy + "_group"]),
        "formula order changed",
    )
    for name, shift in location.items():
        out[name] = prior.lift(g, raw, post, prior.logprob(g, post.formula - shift))
    known = plan[policy + "_slot"][:, 0] >= 0

    def quantiles(x):
        return np.quantile(x, [0.01, 0.25, 0.50, 0.75, 0.99]).tolist()

    diagnostic = dict(
        support=int(len(known)),
        unused=int(known.sum()),
        offset=quantiles(location["center"]),
        selection=quantiles((location["selected"] - location["unused"])[known]),
        prefix=quantiles(abs(location["four"] - location["center"])),
    )
    return out, diagnostic


def release():
    require(data.digest(prior.LOCK) == ANCHOR, "changed marginal baseline")
    baseline = json.loads(prior.LOCK.read_bytes())["binding"]
    require(
        data.digest(prior.__file__) == baseline["script"] and baseline["fit"] == sample.path.FIT,
        "different independent model",
    )
    plan, source = sample.load(issue.PLAN)
    _, measurements = issue.read(issue.ISSUE, INPUT)
    menus, previous, _, _ = sample.path.load(sample.REFERENCE)
    pressure, fields = prior.source.read(baseline["pressures"])
    proof = dict(
        schema="casmi.discovery.trajectory-null-prices.v1",
        sampler=issue.binding(),
        input=INPUT,
        baseline=ANCHOR,
        producer=data.digest(__file__),
        modules={m.__name__: data.digest(m.__file__) for m in (prior, prior.pg, observed_path_mass)},
        roles={},
        allow_promotion=False,
    )
    output = {}
    with measurements:
        for role, controls in previous.items():
            peer = measurements[role]
            menu = menus[role]
            owners = source["roles"][role]["owners"]
            anchor = baseline["roles"][role]
            require(owners == anchor["owners"] == pressure["report"][role]["owners"], "other controls")
            ix = (*prior.source.ARMS, *prior.source.PEER, *prior.source.FIELDS).index("mix")
            output[role] = {}
            proof["roles"][role] = dict(owners=owners)
            for policy in sample.POLICIES:
                raw = controls[policy]["independent"]
                mix = fields[role][ix] if policy == "products" else None
                results, stats = prices(menu[policy], raw, plan[role], policy, peer, mix)
                hashes = {k: data.sha(x) for k, x in results.items()}
                if policy == "products":
                    for k in CONTROLS:
                        require(hashes[k] == anchor[policy]["hashes"][k], f"other {k} control")
                proof["roles"][role][policy] = dict(stats, hashes=hashes, sid=data.sha(menu[policy].sid))
                output[role][policy] = results
    return proof, output, menus


if __name__ == "__main__":
    from casmi import usage

    with usage.Scope() as scope:
        proof, _, _ = release()
        doc = dict(binding=proof, process=usage.process(), scope=scope.report())
        path = ROOT / "receipt.json"
        ROOT.mkdir()
        with path.open("x") as f:
            json.dump(doc, f, allow_nan=False, indent=2)
        print(data.digest(path), doc["process"], doc["scope"])
        for role, response in proof["roles"].items():
            for policy in sample.POLICIES:
                print(role, policy, {k: v for k, v in response[policy].items() if k != "hashes"})
