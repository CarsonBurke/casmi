"""Seal FIT-only counterfactuals and disjoint unlabeled deployment projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.inverse import biosynthesis as edits
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_biosynthesis_positions_20261212")
FIT_GRAPH = "d0a1bca582274c2208c45a53e8f5aa2ca005b5877e5adfb39911459f4d54e038"
EXTRA_GRAPH = "5e5cdbe03f4cf6ed17b2572be96cf74dd59bd40ba597bd2caa2c7d45c5817f46"
ROLES = ("history", "prospective")
N = 3


def checked(path, pin):
    require(path.resolve() == path.absolute() and digest(path) == pin, f"wrong {path}")
    return path


def nearest(groups, scores, target):
    """Retain exactly the true slot and up to three real same-composition runners."""
    rows = np.flatnonzero(target < scores.shape[1])
    slot = target[rows]
    candidate = groups[rows]
    same = candidate == candidate[np.arange(len(slot)), slot, None]
    same[np.arange(len(slot)), slot] = False
    order = np.argsort(-np.where(same, scores[rows], -np.inf), axis=1, kind="stable")[:, :N]
    slots = np.c_[slot, order]
    valid = np.c_[np.ones(len(slot), bool), np.take_along_axis(same, order, axis=1)]
    return rows, slots, valid


def training():
    from scripts.discovery import fit_routes_bridge, fit_routes_target, reader_fit_gap_grade

    menu, price, proof = reader_fit_gap_grade.load_fit()
    labels = fit_routes_target.load(proof["policy"]["target"])
    doc, spec = fit_routes_bridge._manifest(FIT_GRAPH)
    require(doc["binding"]["menu"] == labels.menu == proof["policy"]["menu"], "crossed FIT menus")

    def column(name):
        _, dtype, shape = spec[name]
        path = checked(fit_routes_bridge.ISSUE / name, doc["files"][name])
        return np.memmap(path, mode="r", dtype=dtype, shape=shape)

    sid = column("sid")
    physical = column("physical")
    require(np.array_equal(sid[physical], menu.sid), "wrong drawing map")
    rows, slots, valid = nearest(menu.groups, price, labels.target)
    require(len(rows) == 65960, "wrong positive count")
    index = np.where(valid, physical[rows[:, None], slots], 0)
    distinct, take = np.unique(index, return_inverse=True)
    require(distinct[0] == 0 and np.all(index[:, 0] > 0), "wrong sentinel")
    sites = column("unique")[distinct]
    moved, n, tests = edits.generate(sites[take[:, 0]], sid[index[:, 0]], N)
    family = labels.family[rows]
    held = ((family.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) >> 60) == 0
    require(held.sum() == 4008 and not np.intersect1d(family[held], family[~held]).size, "wrong family split")
    stats = dict(
        synthetic=np.bincount(n, minlength=N + 1).tolist(),
        real=np.bincount(valid.sum(1) - 1, minlength=N + 1).tolist(),
        attempts=int(tests.sum()),
        unique=len(sites),
        held=int(held.sum()),
        training=len(rows) - int(held.sum()),
        physical=FIT_GRAPH,
        price=reader_fit_gap_grade.FIT_PIN,
        labels=labels.sha256,
        menu=labels.menu,
        family=sha(family),
        ids=sha(rows),
    )
    arrays = dict(
        index=take.astype(np.int32),
        moved=moved,
        valid=np.arange(N) < n[:, None],
        held=held,
        slots=slots.astype(np.uint8),
        rows=rows.astype(np.int32),
        sid=sid[distinct],
        sites=sites,
    )
    return stats, arrays


def real_sites(wanted):
    """Resolve each distinct shelf row once from earlier sealed site stores."""
    from scripts.discovery import deployment_regate_geometry, selection_chemistry_data

    seen = np.zeros(len(wanted), bool)
    seen[0] = True
    out = np.zeros((len(wanted), 48, 8), np.uint8)

    def add(keys, sites):
        require(
            np.all(keys[1:] > keys[:-1]) and sites.shape == (len(keys), 48, 8), "unsorted drawing dictionary"
        )
        pending = np.flatnonzero(~seen)
        take = np.searchsorted(keys, wanted[pending]).clip(max=len(keys) - 1)
        hit = keys[take] == wanted[pending]
        out[pending[hit]] = sites[take[hit]]
        seen[pending[hit]] = True

    for keys, sites in selection_chemistry_data.cached():
        add(keys, sites)
    d = deployment_regate_geometry.ROOT
    rec = json.loads(checked(d / "receipt.json", EXTRA_GRAPH).read_bytes())
    with np.load(checked(d / "inputs.npz", rec["sha"]), allow_pickle=False) as z:
        add(z["sid"], z["sites"])
    require(
        seen.all() and not out[0].any() and out[1:, 0, 0].all(),
        f"uncovered deployment geometry {(~seen).sum()}",
    )
    return out


def deployment():
    from scripts.discovery import regate_innovation_grade as base

    views, proof = base.trial.load(base.PIN)
    arrays = {}
    for role in ROLES:
        m, z = views[role]["balanced"]
        for key in ("sid", "groups", "positions"):
            arrays[f"{role}_{key}"] = getattr(m, key)
        arrays[f"{role}_score"] = z["D"]["scalar"]
    sid = np.unique(
        np.concatenate([np.array([-1], np.int32), *(arrays[f"{role}_sid"].ravel() for role in ROLES)])
    )
    arrays["sid"] = sid
    arrays["sites"] = real_sites(sid)
    return dict(unique=len(sid), physical=EXTRA_GRAPH, owners=proof["owners"], price=base.PIN), arrays


def publish(name):
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        report, arrays = training() if name == "fit" else deployment()
        path = ROOT / f"{name}.npz"
        with path.open("xb") as f:
            np.savez(f, **arrays)
        path.chmod(0o444)
        report.update(
            size=path.stat().st_size,
            payload=digest(path),
            program=digest(__file__),
            edits=digest(edits.__file__),
            scope=scope.report(),
            process=usage.process(),
        )
        receipt = path.with_suffix(".json")
        with receipt.open("x") as f:
            json.dump(report, f, allow_nan=False, indent=2)
        receipt.chmod(0o444)
        print(digest(receipt), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["fit", "held"])
    publish(parser.parse_args().name)
