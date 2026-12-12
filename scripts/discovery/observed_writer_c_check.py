"""Independent full-catalogue verification for exposed C score tapes, before spelling."""

import argparse
import json
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from casmi.inverse import completion_raw, completion_raw_rank
from casmi.structure.digests import DigestStore
from scripts.discovery import observed_writer_c_issue as io
from scripts.discovery import observed_writer_c_rank as rank
from scripts.discovery import rel_completion_raw_issue as original
from scripts.discovery.observed_bundle import require
from scripts.discovery.refit_model_data import digest, sha

PINS = {
    "history": "32bc8cadd8d89e95d2cc998c007e1f3069b86995401470881298eb0711618732",
    "prospective": "11ff0c30367f6ed15f45ea65d71f820e903ff5956695ff6985cf61230953a5b0",
}


def check(role):
    root = io.ROOT / role
    receipt = io.read(root, "rank", role, PINS[role])
    source = io.inputs(role)
    require(sha(source.ids) == receipt["owners"], "incompatible owners")
    r, layout, menu = source.routes, source.layout, source.menu
    routes = completion_raw.select(r)
    _, req, ledger, prices, models = rank.inputs(root, role, receipt["upstream"])
    actual = io.load(root / "proposals.npz", receipt["proposals"])
    store = DigestStore()
    store.check()
    identities = store.identity
    columns = original.grammar.model.store_columns()
    grid = io.query.observed_search.catalogue()
    banned = io.query.observed_search.exclusions(role)
    checked = offers = listed = active = 0
    error = 0.0
    for i in np.linspace(0, len(source.ids) - 1, 32, dtype=int):
        a, b = req.ptr[i : i + 2]
        if a == b:
            require(not actual.index[i].any(), "unsupported proposals")
            continue
        active += 1
        attempted = routes.group[a:b]
        require(
            np.array_equal(
                req.seed[a:b], original.seeds(menu.sid[i], menu.groups[i], menu.scores[i], attempted)
            ),
            "different selected seeds",
        )
        routes_live = layout.routes[slice(*layout.route_off[i : i + 2])]
        posterior = completion_raw_rank.evidence(
            source.z[slice(*layout.offsets[i : i + 2])], r.visible[routes_live], r.probability[routes_live]
        )
        pos = np.searchsorted(routes_live, routes.route[a:b])
        index = [source.z[slice(*layout.slot[k : k + 2])] for k in layout.route_off[i] + pos]
        cut = ledger.cut[a : b + 1]
        sl = slice(cut[0], cut[-1])
        address = ledger.slots[sl]
        duplicate = ledger.duplicate[address]
        listed += int(duplicate.sum())
        for j, group in enumerate(attempted):
            rows = ledger.slots[cut[j] : cut[j + 1]]
            if not len(rows):
                continue
            codes = np.zeros((len(rows), 365), np.int32)
            for h, s in enumerate(rows):
                data = ledger.raw[slice(*ledger.off[s : s + 2])]
                codes[h, : len(data)] = data
                codes[h, -1] = len(data)
            start = grid.off[group]
            ids = np.arange(start, start + grid.reps[group])
            if len(banned):
                ids = np.setdiff1d(ids, banned, assume_unique=True)
            verified = original.membership.duplicates(codes, ids, identities, columns)
            require(np.array_equal(verified, ledger.duplicate[rows]), "different drawn membership")
        catalogue = menu.scores[i, menu.sid[i] >= 0]
        scores, _ = completion_raw_rank.compete(
            catalogue,
            posterior[pos],
            index,
            prices[sl],
            ledger.splice[address],
            ledger.mass[sl],
            duplicate,
            cut - cut[0],
            *models,
        )
        use = np.flatnonzero(np.isfinite(scores[7]))
        selected = use[np.argsort(-scores[7, use], kind="stable")[:128]]
        count = len(selected)
        require(
            count == np.count_nonzero(actual.index[i])
            and np.array_equal(actual.native[i, :count], prices[sl][selected]),
            "different acquisition",
        )
        for dest, s in zip(actual.index[i, :count] - 1, address[selected], strict=True):
            require(
                np.array_equal(
                    actual.raw[slice(*actual.off[dest : dest + 2])], ledger.raw[slice(*ledger.off[s : s + 2])]
                ),
                "different certificate",
            )
        error = max(
            error,
            float(
                np.max(
                    np.abs(scores[6, selected] - logsumexp(catalogue) - actual.before[i, :count]), initial=0.0
                )
            ),
        )
        checked += count
        offers += len(address)
    require(error < 1e-10, "different source probabilities")
    return dict(
        source=PINS[role],
        checked=checked,
        offered=offers,
        listed=listed,
        active=active,
        maximum=error,
        role=role,
        code=digest(__file__),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=PINS)
    role = parser.parse_args().role
    start = perf_counter()
    with usage.Scope() as scope:
        doc = check(role)
    doc.update(elapsed=perf_counter() - start, usage=usage.process(), scope=scope.report())
    path = io.ROOT / role / "check.json"
    with path.open("x") as f:
        json.dump(doc, f, indent=2)
    print(digest(path), doc)
