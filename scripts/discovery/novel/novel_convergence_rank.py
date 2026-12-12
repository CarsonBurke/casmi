"""Seal wide and narrow policy logits on the complete private candidate sets before outcomes."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import convergent_rank as kernel
from casmi.inverse import local_rank
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_convergence_price as pricing
from scripts.discovery import novel_parent_emit as narrow
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PRICES = "a4b2df60857acecedb5374a27ef844f9a6c6e32bd9d3878eba470880d5e8df2b"
ROOT = pricing.ROOT
encode = pricing.encode
scan = encode.verify.scan
ARMS = ("narrow", "reprice", "structure", "count", "clarity", "opportunity", "pair", "partition")


def binding():
    return dict(
        prices=PRICES,
        controls=narrow.policy.binding(),
        proposals=encode.verify.PIN,
        choices=scan.PIN,
        operator=io.digest(__file__),
        weights=io.digest(kernel.__file__),
        arms=list(ARMS),
        priors=local_rank.PRIORS.tolist(),
        allow_promotion=False,
        oracle_inventory=False,
    )


def measured(paths, source, existing):
    extent = len(paths["digest"])
    address = np.repeat(np.arange(extent), np.diff(paths["path"]))
    evidence = source["evidence"][paths["request"]]
    result = np.full(extent, -np.inf)
    check = np.full(extent, np.inf)
    known = paths["previous"] >= 0
    result[known] = check[known] = existing["precursor"][paths["previous"][known]]
    np.maximum.at(result, address, evidence)
    np.minimum.at(check, address, evidence)
    require(
        np.isfinite(result).all() and np.allclose(result, check, atol=1e-5, rtol=1e-5),
        "inconsistent evidence",
    )
    result[known] = existing["precursor"][paths["previous"][known]]
    return result


def prices(doc, candidates, projection, value, prior, baseline, paths):
    previous = candidates["previous"]
    inherited = previous >= 0
    active = ~projection["duplicate"]
    received = np.r_[np.flatnonzero(inherited & active), projection["cached"], projection["position"]]
    require(np.array_equal(np.sort(received), np.flatnonzero(active)), "missing or repeated price")
    e = np.full(len(previous), -np.inf)
    e[inherited] = prior[previous[inherited]]
    e[projection["cached"]] = projection["stored"]
    e[projection["position"]] = value
    e[~active] = -np.inf
    ll = measured(candidates, paths, baseline)
    proposed = e + ll
    require(
        np.array_equal(proposed[inherited], baseline["score"][1, previous[inherited]]),
        "altered control evidence",
    )
    scores, report = kernel.contributions(candidates, paths, baseline["chance"])
    price = np.full((len(ARMS), len(e)), -np.inf)
    price[0, inherited] = baseline["score"][2, previous[inherited]]
    count = np.log(scores["count"])
    weight = np.log(scores["mass"])
    price[1, inherited] = (proposed + weight)[inherited]
    price[2] = proposed
    price[3] = proposed + count
    price[4] = proposed + weight - count
    price[5] = proposed + weight
    price[6] = proposed + np.log(scores["mass"] + scores["shared"])
    price[7] = proposed + scores["partition"]
    require(
        np.array_equal(np.isfinite(price[2:]).all(0), active)
        and np.array_equal(np.isfinite(price[:2]).all(0), inherited & active),
        "invalid active arm",
    )
    # Match the initial writer's stable tie order before appending any new products.
    q = np.repeat(np.arange(doc["n"]), np.diff(candidates["ptr"]))
    key = np.where(inherited, previous, len(previous) + np.arange(len(previous)))
    order = np.lexsort((key, q)).astype(np.int32)
    require(
        np.array_equal(previous[order][inherited[order]], np.arange(inherited.sum())),
        "unstable old identities",
    )
    return dict(
        scores=np.ascontiguousarray(price[:, order]),
        order=order,
        precursor=ll[order],
        skeleton=projection["skeleton"],
        support=scores["count"][order],
        pair=scores["shared"][order],
        power=scores["mass"][order],
    ), report


def issue():
    start = perf_counter()
    doc, projection, value = pricing.load(PRICES)
    _, candidates = encode.support.load(encode.verify.PIN)
    _, source = scan.source.load(scan.PIN)
    _, _, prior = encode.narrow.model.load(encode.narrow.PIN)
    _, existing = encode.narrow.load(encode.density.PIN)
    sid, joint = narrow.policy.controls()
    _, links, _ = encode.verify.load(encode.PIN)
    ready = perf_counter()
    arrays, report = prices(doc, candidates, projection, value, prior, existing, source)
    priced = perf_counter()
    arrays.update(ptr=links["ptr"], slots=links["slots"][arrays["order"]])
    initial = narrow.policy.initial(arrays, arrays["scores"], sid, joint)
    path = ROOT / "rank.npz"
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return dict(
        binding=binding(),
        sha=io.digest(path),
        initial=initial,
        report=report,
        n=doc["n"],
        shape=list(arrays["scores"].shape),
        load_s=ready - start,
        price_s=priced - ready,
        survey_s=perf_counter() - priced,
    )


def load(pin):
    doc = read_receipt(ROOT / "rank.json", pin)
    require(doc["binding"] == binding(), "changed contrasts or model inputs")
    with np.load(checked(ROOT / "rank.npz", doc["sha"]), allow_pickle=False) as f:
        rows = dict(f)
    require(
        list(rows["scores"].shape) == doc["shape"]
        and rows["ptr"][-1] == len(rows["slots"]) == doc["shape"][1],
        "invalid private score addresses",
    )
    return doc, rows


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    result.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in result.items() if k != "binding"})
    io.stamp(ROOT / "rank.json", result)
