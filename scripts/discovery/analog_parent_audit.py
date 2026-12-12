"""Development-only receipt checks for the parent policies. No answer or team exposure reads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.inverse import analog_memory_quartets as quartets
from casmi.inverse import convergent_rank
from scripts.discovery.observed_bundle import require

ROOT = Path("data/tmp/discovery_analog_parent_20261212")
SOURCE = Path("data/tmp/discovery_novel_parent_20261212")
WIDE = Path("data/tmp/discovery_novel_convergence_20261212")
PHYSICAL = Path("data/tmp/discovery_novel_physical_20261212")
QUARTETS = Path("data/tmp/discovery_analog_raw_20261212/quartets")
ROLES = ("history", "prospective")
PINS = {
    "choices": (SOURCE, "fc41b75440b4631b47a0d6ff9dafdf4386a1c3eb4632b87f902a8097cb2b8516"),
    "drawings": (SOURCE, "0732d490cbbafaeb1b3098648d5d38554f2108b51b5be1f9c8e64ab92e5de45e"),
    "product": (SOURCE, "14122b0de5755bd7e0dea7ff4b27f2bdd6126e0e6a588dc9da20b7958e83b3da"),
    "base": (SOURCE, "106f78d020c567485e03a132bb4c0e7cf12e1df97f06ab46055184a1662de006"),
    "requests": (WIDE, "3409674ede37c6b1487ccf4932e5d79e48dc1db3c51474a552b64879ddc09b7a"),
    "candidates": (WIDE, "450029bb409d1f4e21e53ea792f99b83e575ad72071e62f4e4fbcb774a1c383d"),
    "verified": (WIDE, "0b84eab8c9670a37c82a06ce1949d44c3a1ed836f3a01462ba698a21b9384ab4"),
    "rank": (WIDE, "7e05506a6e3a0e34242189818cac1ce4acfac4e17be7df1ab4c7d0688e735afe"),
    "inputs": (PHYSICAL, "43b88cffdf0f34468576be5e36af7c751d91c49ab04fbc3dc3258d62738151ab"),
    "ordered": (PHYSICAL, "53f0170fd66854e99b9afd960490dd87721ba6e1bb3af3f478bbd0bc456dd56d"),
    "receipt": (QUARTETS, "c51906cd9120eb481709e017ba492edd3364daeedbeef2cce93936fa7acb148d"),
}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp(path, doc):
    encoded = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)
    with path.open("x") as f:
        f.write(encoded + "\n")
    print(path, sha(path), flush=True)


def metadata(name):
    folder, pin = PINS[name]
    path = folder / (name + ".json")
    require(sha(path) == pin, "changed release " + name)
    return json.loads(path.read_bytes())


def load(name, *fields):
    info = metadata(name)
    path = PINS[name][0] / (("prices" if name == "receipt" else name) + ".npz")
    key = {"verified": "addresses", "drawings": "addresses", "product": "roster"}.get(name, "sha")
    require(sha(path) == info[key], "different arrays " + name)
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in fields or z.files}


def fallback():
    request = load("drawings", "request")["request"]
    incidence = load("product", "incidence")["incidence"]
    parents = load("choices", "anchor")["anchor"]
    old = load("base", "contacts", "chance")
    public = parents[request] < 0
    chance = np.zeros_like(old["chance"])
    np.add.at(chance, incidence[public], 1.0 / np.bincount(request)[request[public]])
    require(np.array_equal(chance > 0, old["contacts"][:, :2].any(1)), "different public parent support")
    require(np.all(chance <= old["chance"]), "inconsistent retained fallback mass")
    return old["chance"], chance


def audit():
    rank = load("rank", "ptr", "scores", "order", "power", "pair", "precursor", "slots")
    source = load("requests", "eq", "score", "skeleton", "sid")
    paths = load("candidates", "previous", "counts", "path", "request", "legal")
    old, public = fallback()
    n = paths["counts"][:, -1]
    pairs, key, weight, _ = convergent_rank.representatives(
        paths["path"], paths["request"], source["eq"], source["skeleton"],
        source["score"], source["sid"], paths["legal"], n,
    )
    order = rank["order"]
    per = np.empty_like(weight)
    per[order] = rank["pair"]
    four, six = quartets.disjoint(pairs, key, len(source["eq"]), n, per)
    sparse = load("receipt", "position", "four", "six")
    live = sparse["position"]
    require(
        np.array_equal(live, np.flatnonzero(four[order] > 0))
        and np.array_equal(four[order[live]], sparse["four"])
        and np.allclose(six[order[live]], sparse["six"], atol=1e-12, rtol=1e-13),
        "changed disjoint parent votes",
    )
    prev = paths["previous"][order]
    count = n[order]
    support = weight[order]
    require(np.all(prev[count == 0] >= 0), "unsupported new graph")
    support[count == 0] = np.minimum(1.0, old[prev[count == 0]])
    require(np.array_equal(support, rank["power"]), "changed singleton parent votes")
    active = np.isfinite(rank["scores"][6])
    prices = rank["scores"][2] + np.log(support + rank["pair"])
    require(np.array_equal(prices, rank["scores"][6]), "changed full prices")

    # Products unique to the narrow beam survive only where the same graph is still
    # requested by a public parent. Wider witnesses always come from public parents.
    drop = (count < 2) & (public[prev] == 0)
    require((prev[drop] >= 0).all(), "removed corroborated product")
    support[count == 0] = np.minimum(1.0, public[prev[count == 0]])
    retained = active & ~drop
    narrower = np.full_like(prices, -np.inf)
    narrower[retained] = rank["scores"][2, retained] + np.log((support + rank["pair"])[retained])
    rows = load("ordered", *(r + "_slots" for r in ROLES))
    start = 0
    reports = {}
    for role in ROLES:
        measured = rows[role + "_slots"]
        stop = start + len(measured)
        sl = slice(rank["ptr"][start], rank["ptr"][stop])
        missing = (measured >= 0) & drop[measured]
        before = after = changes = loses = forced = 0
        lost_mass = eligible = 0.0
        for j, (a, b) in enumerate(zip(rank["ptr"][start:stop], rank["ptr"][start + 1 : stop + 1], strict=True)):
            def top(x):
                idx = np.flatnonzero(np.isfinite(x[a:b])) + a
                return idx[np.argsort(-x[idx], kind="stable")[:128]]

            prev_top = top(prices)
            next_top = top(narrower)
            before += len(prev_top)
            after += len(next_top)
            valid = np.flatnonzero(measured[j] >= 0)
            require(np.array_equal(prev_top[valid], measured[j, valid]), "different physical prefix")
            changes += len(np.setdiff1d(prev_top, next_top, assume_unique=True))
            loses += int(len(prev_top) > 0 and (not len(next_top) or prev_top[0] != next_top[0]))
            forced += drop[prev_top].sum()
            if len(prev_top):
                z = logsumexp(prices[a:b])
                lost_mass += np.exp(prices[a:b][drop[a:b]] - z).sum()
                eligible += 1
        reports[role] = dict(
            n=len(measured), all=int(sl.stop - sl.start), active=int(active[sl].sum()),
            exclusive=int((active[sl] & drop[sl]).sum()), full_mass_lost=lost_mass / eligible,
            prefix=before, narrower=after, prefix_only=int(forced), measured=int((measured >= 0).sum()),
            measured_only=int(missing.sum()), owners=int(missing.any(1).sum()), prefix_changes=changes, first_changes=loses,
        )
        start = stop
    require(start + 1 == len(rank["ptr"]), "inconsistent owner axes")
    return dict(
        roles=reports, pairs=len(key), four=len(live),
        drop=hashlib.sha256(drop).hexdigest(),
        public_parent_equations=len(source["sid"]),
        contributing_equations=len(np.unique(source["eq"][paths["request"]])),
        source={k: v[1] for k, v in PINS.items()},
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as usage_scope:
        result = audit()
    result.update(scope=usage_scope.report(), process=usage.process(), code=sha(__file__))
    print(result["roles"], result["scope"], result["process"], flush=True)
    stamp(ROOT / "support.json", result)
