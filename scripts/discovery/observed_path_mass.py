"""Raw products decisions with independent formula and conditional structure odds."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import observed_event as event
from scripts.discovery import observed_event_direct as direct
from scripts.discovery import observed_transfer as transfer
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_path_mass_20261212")
FIT = "cfe23ba5398d1f8a1020eda3b99a64f9204de6668c69148d3053fa3f98fff330"
PATHS = "76458cd3b7a090858c13b32008bd05947340dcd9f85ae7c8545f8400e661c515"
READERS = ("hazard", "independent", "coupled")
PRIMARY = ("independent.fixed", "independent")


def adjust(groups, base, prices):
    """Keep conditional odds. Either preserve retained mass or correct against uniform permutation.

    Under a random assignment of price increments to the retained drawings, the expected
    multiplicative change in group mass is mean(exp(prices - base)), exactly, including
    when the original distribution is highly concentrated. Dividing by that quantity
    rewards agreement and removes any additive offset constant across one formula.
    """
    valid = groups >= 0
    require(
        groups.ndim == 2
        and groups.dtype.kind == "i"
        and (groups >= -1).all()
        and all(
            a.shape == groups.shape and a.dtype == np.float64 and np.isfinite(a).all() and not a[~valid].any()
            for a in (base, prices)
        ),
        "invalid grouped prices",
    )
    out = {"fixed": np.zeros_like(prices), "agreement": np.zeros_like(prices)}
    if not valid.any():
        return out
    row, col, first = transfer._groups(groups)
    size = np.diff(np.r_[first, len(row)])
    old = base[row, col]
    new = prices[row, col]
    old_z = np.logaddexp.reduceat(old, first)
    new_z = np.logaddexp.reduceat(new, first)
    null = np.logaddexp.reduceat(new - old, first) - np.log(size)
    for key, shift in (("fixed", new_z - old_z), ("agreement", null)):
        value = new - np.repeat(shift, size)
        one = first[size == 1]
        value[one] = old[one]
        mass = np.logaddexp.reduceat(value, first)
        require(
            np.isfinite(value).all()
            and np.allclose(mass, new_z - shift, rtol=0, atol=1e-10)
            and np.all(mass - old_z <= np.log(size) + 1e-10),
            "incorrect formula normalization",
        )
        out[key][row, col] = value
    return out


def contrasts():
    pairs = [PRIMARY]
    for a in READERS:
        for pair in ((a + ".fixed", a), (a + ".agreement", a), (a + ".agreement", a + ".fixed")):
            if pair != PRIMARY:
                pairs.append(pair)
    for a in ("independent", "coupled"):
        pairs.extend((a + method, "hazard") for method in ("", ".fixed", ".agreement"))
    for a in ("independent_at_hazard", "hazard_at_independent"):
        pairs.extend((a, b) for b in ("hazard", "independent"))
    return tuple(pairs)


def candidates(menu, scores):
    original = menu.scores
    require(np.array_equal(menu.groups >= 0, menu.sid >= 0), "incorrect menu support")
    out = {"base": original}
    for name in READERS:
        out[name] = scores[name]
        for k, z in adjust(menu.groups, original, scores[name]).items():
            out[f"{name}.{k}"] = z
    # Pure attribution diagnostics, not release options.
    for a, b in (("independent", "hazard"), ("hazard", "independent")):
        out[f"{a}_at_{b}"] = adjust(menu.groups, scores[b], scores[a])["fixed"]
    return out


def project():
    prices, orders, doc = direct.prices(event.trial("path_reader_issue"), FIT, PATHS)
    reports = {}
    contents = {}
    for role in event.ROLES:
        menu = orders[role]["products"]
        scores = candidates(menu, prices[role]["products"])
        contents[role] = (menu, scores)
        reports[role] = dict(
            owners=doc["reports"][role]["owners"],
            shape=list(menu.sid.shape),
            sid=data.sha(menu.sid),
            groups=data.sha(menu.groups),
            positions=data.sha(menu.positions),
            hashes={k: data.sha(z) for k, z in scores.items()},
        )
    receipt = dict(
        schema="observed.path.mass.v1",
        paths=PATHS,
        fit=FIT,
        hazard=direct.HAZARD,
        products=event.products.PRODUCTS,
        sources={m.__name__: data.digest(m.__file__) for m in (direct, event, transfer, data)},
        issuer=data.digest(__file__),
        primary=list(PRIMARY),
        contrasts=[list(k) for k in contrasts()],
        reports=reports,
        allow_promotion=False,
    )
    return contents, receipt


def load(pin):
    path = ROOT / "receipt.json"
    require(
        ROOT.resolve() == ROOT.absolute() and not path.is_symlink() and data.digest(path) == pin,
        "incorrect formula decision release",
    )
    locked = json.loads(path.read_bytes())
    contents, receipt = project()
    require(locked["binding"] == receipt, "different prices, owners or formula addresses")
    return contents, receipt


if __name__ == "__main__":
    with usage.Scope() as scope:
        _, binding = project()
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "receipt.json"
    doc = dict(binding=binding, usage=usage.process(), scope=scope.report())
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print("issued", data.digest(path), doc["usage"], doc["scope"])
