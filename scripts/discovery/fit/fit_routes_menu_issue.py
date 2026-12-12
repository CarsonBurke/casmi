"""Recover physical and logical addresses from sealed sparse price winners."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import fit_routes, observed_bundle, rel_bank_keys
from scripts.discovery import fit_routes_menu as release
from scripts.discovery import fit_routes_nominate as nominate
from scripts.discovery import fit_routes_stream as feed
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@njit(cache=True, nogil=True)
def align(address, row_ptr, groups, off, begin, removed):
    """Find branch by binary search within the receiving owner's offered groups.

    The compact fingerprint axis has no graph holes. The physical drawing
    axis does. The logical price axis, unlike both, skips measured aliases.
    """
    visible = np.diff(off)
    for pos in removed:
        visible[np.searchsorted(off, pos, "right") - 1] -= 1
    n, k = address.shape
    sid = np.full((n, k), -1, np.int32)
    branches = np.full((n, k), -1, np.int32)
    positions = np.full((n, k), -1, np.int64)
    total = 0
    prefix = np.empty(np.max(np.diff(row_ptr)), np.int64)
    for i in range(n):
        a, b = row_ptr[i], row_ptr[i + 1]
        for j in range(a, b):
            prefix[j - a] = total
            total += visible[groups[j]]
        for t in range(k):
            p = address[i, t]
            if p < 0:
                continue
            left, right = a, b
            while left < right:
                mid = (left + right) // 2
                if off[groups[mid]] <= p:
                    left = mid + 1
                else:
                    right = mid
            j = left - 1
            if j < a or p >= off[groups[j] + 1]:
                raise ValueError("winner outside the offered owner support")
            g = groups[j]
            slot = p - off[g]
            sid[i, t] = begin[g] + slot
            branches[i, t] = j
            for r in removed:
                if r == p:
                    raise ValueError("banned representative")
                if off[g] <= r < p:
                    slot -= 1
            positions[i, t] = prefix[j - a] + slot
    return sid, branches, positions, total


def inputs():
    source = feed.layout.SOURCE
    root = fit_routes.ROOT / source
    receipt = root / "receipt.json"
    require(receipt.resolve() == receipt.absolute() and data.digest(receipt) == source, "changed incidence")
    doc = json.loads(receipt.read_bytes())
    require(doc["binding"] == fit_routes.binding() and doc["size"] == release.N, "wrong FIT source")
    result = {}
    for k in ("counts", "group", "channels"):
        p = root / k
        require(p.resolve() == p.absolute() and data.digest(p) == doc["files"][k], "changed route column")
        result[k] = np.memmap(p, fit_routes.FIELDS[k], "r")
    require(
        len(result["counts"]) == release.N
        and result["counts"].sum() == len(result["channels"]) == len(result["group"]) == doc["edges"],
        "changed branch inventory",
    )
    return result


def verify_keys(sid):
    cert = observed_bundle.Certificates(feed.graph.ASSETS / "identity", feed.graph.PINS["identity"])
    parts = []
    for a in range(0, len(sid), 2048):
        idx, rows = rel_bank_keys.ambiguous(sid[a : a + 2048], cert)
        parts.append((a + idx, rows))
    owner, ids = (np.concatenate(columns) for columns in zip(*parts, strict=True))
    unique, inverse = np.unique(ids, return_inverse=True)
    words = cert.resolve(unique)
    duplicates = rel_bank_keys.repeated(owner, words[inverse])
    require(duplicates == 0, "repeated keys require alias removal before outside calibration")
    return dict(ambiguous=len(ids), physical=len(unique), resolved=cert.resolved, repeats=duplicates)


def prepare(prices, proposal):
    grid = fit_routes.observed_search.catalogue()
    plan = feed.layout.load(feed.LAYOUT)
    columns = inputs()
    n = len(columns["group"])
    product = nominate.sweep.products.load_values(proposal["products"], feed.layout.SOURCE, n)
    steps = np.r_[0, columns["counts"].cumsum()]
    require(np.array_equal(np.diff(plan["off"]), grid.reps), "foreign packed inventory")
    p = (slice(None), slice(release.K))
    sid, route, positions, visits = align(
        prices["address"][p], steps, columns["group"], plan["off"], grid.off, plan["banned"]
    )
    require(visits == 10_112_993_738, "changed visible exposure")
    valid = sid >= 0
    require(
        np.all(sid[valid] < feed.graph.stream.N) and not np.isin(sid, fit_routes.search.exclusions([])).any(),
        "out-of-catalogue selection",
    )
    output = dict(
        sid=sid,
        branches=route,
        positions=positions,
        channels=columns["channels"][route],
        groups=columns["group"][route],
        log_mass=plan["margin"][route],
        adjustment=product[route],
        flags=prices["flags"][p],
        native=prices["native"][p],
        scores=np.array(prices["score"][p], copy=True),
        transfer=prices["transfer"][p],
        miss=prices["miss"],
        mass=prices["mass"],
    )
    output["groups"][~valid] = -1
    for key in ("channels", "log_mass", "adjustment", "scores"):
        output[key][~valid] = 0
    release.validate(output)
    return output


def describe(arrays):
    sid = arrays["sid"]
    flags = arrays["channels"]
    ordered = np.sort(arrays["groups"], axis=1)
    distinct = 1 + np.count_nonzero((ordered[:, 1:] != ordered[:, :-1]) & (ordered[:, :-1] >= 0), axis=1)
    return dict(
        recipients=len(sid),
        support=int((sid >= 0).sum()),
        complete=int((sid[:, -1] >= 0).sum()),
        unique=len(np.unique(sid[sid >= 0])),
        group_quantiles=np.quantile(distinct, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        cross=int((distinct > 1).sum()),
        alternative=int(((flags > 0) & (flags & 1 == 0)).sum()),
        lipid=int(np.count_nonzero(arrays["flags"] & 16)),
    )


def issue(pin, scope):
    start = perf_counter()
    require(not release.ROOT.exists(), "already released")
    prices, proposal = nominate.load(pin)
    proof = release.binding(pin, proposal)
    print("nominations", perf_counter() - start, flush=True)
    arrays = prepare(prices, proposal)
    print("decoded", perf_counter() - start, flush=True)
    stats = describe(arrays)
    stats.update(verify_keys(arrays["sid"]))
    print("verified", stats, perf_counter() - start, flush=True)
    require(proof == release.binding(pin, proposal), "changed producer")
    with TemporaryDirectory(dir=fit_routes.ROOT) as temp:
        stage = Path(temp)
        files = {}
        for name, values in arrays.items():
            p = stage / name
            np.ascontiguousarray(values).tofile(p)
            p.chmod(0o444)
            files[name] = data.digest(p)
        doc = dict(binding=proof, files=files, stats=stats, usage=usage.process(), scope=scope.report())
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        receipt.chmod(0o444)
        menu_pin = data.digest(receipt)
        stage.rename(release.ROOT)
    menu = release.load(menu_pin)
    require(np.array_equal(menu.sid, arrays["sid"]), "foreign final support")
    print("menu", menu_pin, stats, perf_counter() - start, usage.process(), scope.report(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pin")
    args = cli.parse_args()
    with usage.Scope() as resources:
        issue(args.pin, resources)
