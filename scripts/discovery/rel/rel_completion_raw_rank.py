"""Freeze all raw writer interleavings and availability probabilities before grading."""

from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import completion_calibration as model
from casmi.inverse import completion_raw_rank as selection
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release, observed_transfer_issue
from scripts.discovery import rel_completion_calibration as calib
from scripts.discovery import rel_completion_raw_lex as supply
from scripts.discovery import rel_completion_raw_prices as prices
from scripts.discovery.frontier_real import require

COSTS = "8dc21f7087737cc1beb917f8eccbe4f31b0cba6f1dc0fc6d7c0da738c9980f4f"
CALIB = "a2e0679f9887d3fb8ba9cfb3c1d2986002edf9f01c76580baf3b9328541af769"
ROOT = supply.ROOT


def binding():
    return dict(
        costs=COSTS,
        calibration=CALIB,
        controls=supply.JOINT,
        branches=list(selection.BRANCHES),
        code=grammar.digest(__file__),
        operator=grammar.digest(selection.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def fit():
    training = calib.load(CALIB)[0]
    with calib.archive() as f:
        missed = f["earlier_missing"]
        reached = f["earlier_audit"][:, 2] > 0
        require(
            len(missed) == 1470 and np.array_equal(training["owners"][:1470], f["earlier_owners"]),
            "different source-law fit",
        )
    x = training["x"][:1470]
    return (
        model.Likelihood.fit(x, missed, balanced=True),
        model.Likelihood.fit(x[missed], reached[missed], balanced=False),
    )


def project(role, begin, request, menu, values, doc, ptr, scores, probabilities, posterior, models, transfer):
    bank, layout, z, menus = rank.open_all(role, *observed_issue_release.PINS[role])
    m = menus["evidence"]
    controls = transfer[role]["evidence"]
    joint = controls.cross[2]
    require(
        controls.arms[2] == "joint"
        and joint.shape == m.sid.shape
        and not joint[~m.valid].any()
        and doc["roles"][role]["owners"] == grammar.sha(bank.ids),
        "changed raw control",
    )
    routes = bank.search.routes
    for i in range(len(bank.ids)):
        owner = begin + i
        slots = slice(*ptr[owner : owner + 2])
        req = slice(*request[owner : owner + 2])
        rr = menu["route"][req]
        a, b = layout.route_off[i : i + 2]
        active = layout.routes[a:b]
        positions = np.searchsorted(active, rr)
        require(
            np.array_equal(active[positions], rr)
            and np.array_equal(routes.group[rr], menu["group"][req])
            and np.array_equal(routes.probability[rr], menu["prior"][req]),
            "route assignment changed",
        )
        if len(rr):
            aa, bb = layout.offsets[i : i + 2]
            full = selection.evidence(z[0, aa:bb], routes.visible[active], routes.probability[active])
            posterior[req] = full[positions]
        native = [z[0, slice(*layout.slot[j : j + 2])] for j in positions + a]
        scores[:, slots], probabilities[owner] = selection.compete(
            joint[i, m.valid[i]],
            posterior[req],
            native,
            values[slots],
            menu["geometry"][menu["slots"][slots], 0],
            menu["mass"][slots],
            menu["duplicate"][slots],
            menu["ptr"][req.start : req.stop + 1] - slots.start,
            *models,
        )
    return m.sid.copy(), np.where(m.valid, joint, -np.inf)


def issue():
    start = perf_counter()
    menu, values, doc, ptr = prices.load(COSTS)
    models = fit()
    transfer, _ = observed_transfer_issue.load(supply.JOINT)
    n = len(ptr) - 1
    size = len(selection.BRANCHES)
    scores = np.full((size, len(values)), -np.inf)
    probabilities = np.zeros((n, size, 3))
    request = np.searchsorted(menu["owner"], np.arange(n + 1))
    posterior = np.zeros(len(menu["route"]))
    begin = 0
    catalogues = []
    ready = perf_counter()
    for role in supply.ROLES:
        catalogues.append(
            project(
                role,
                begin,
                request,
                menu,
                values,
                doc,
                ptr,
                scores,
                probabilities,
                posterior,
                models,
                transfer,
            )
        )
        begin += doc["roles"][role]["n"]
        print("closed", role, perf_counter() - start, flush=True)
    sid, joint = (np.concatenate(v) for v in zip(*catalogues, strict=True))
    require(
        begin == n == len(sid)
        and np.allclose(probabilities.sum(2), 1)
        and np.isneginf(scores[:, menu["duplicate"]]).all(),
        "unclosed roster or duplicate competition",
    )
    with (ROOT / "ranking.npz").open("xb") as f:
        np.savez(f, sid=sid, joint=joint, scores=scores, probabilities=probabilities, posterior=posterior)
    return dict(
        binding=binding(),
        sha=grammar.digest(ROOT / "ranking.npz"),
        n=n,
        load_s=ready - start,
        issue_s=perf_counter() - ready,
        mean=probabilities.mean(0).tolist(),
        priced=np.isfinite(scores).sum(1).tolist(),
    )


def load(pin):
    doc = source.read_receipt(ROOT / "ranking.json", pin)
    require(doc["binding"] == binding(), "different raw ranker")
    with np.load(checked(ROOT / "ranking.npz", doc["sha"]), allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(usage=usage.process(), scope=scope.report())
    print(doc)
    grammar.stamp(ROOT / "ranking.json", doc)
