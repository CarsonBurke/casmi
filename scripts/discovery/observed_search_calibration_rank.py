"""Two separate interventions at the full physical gate and the frozen path read."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_path_mass as physical
from scripts.discovery import observed_search_calibration_fit as fit
from scripts.discovery import observed_search_rank as baseline
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PRODUCTS = "a0865ede1cf68a84c504eb1b13138ad5e497d3d2ec50982d031d2e2ada5df44e"
READER = "b0abef7a0d55d7aa57cb43b5f2a1d2f78e97a887e71be7cd2dd299246c8d5663"
ROOT = fit.ROOT.parent / "orders"
ARMS = ("products", *fit.head.ARMS)


def proof(pin):
    return dict(
        schema="casmi.discovery.calibration.gate.v1",
        model=pin,
        training=fit.proof(),
        products=PRODUCTS,
        original=baseline.binding(),
        physical=READER,
        reader="independent",
        reader_sha=data.digest(physical.__file__),
        issuer=data.digest(__file__),
        arms=list(ARMS),
        allow_promotion=False,
    )


def branches(layout, routes, menu):
    """Check sparse addresses against committed owner and group witnesses."""
    live = menu.sid >= 0
    q, k = np.nonzero(live)
    boundaries = layout.slot[1:]
    position = menu.positions[q, k]
    require((position >= 0).all() and (position < boundaries[-1]).all(), "invalid physical slot")
    cells = layout.routes[np.searchsorted(boundaries, position, side="right")]
    require(
        np.array_equal(routes.owner[cells], q) and np.array_equal(routes.group[cells], menu.groups[q, k]),
        "different formula axis",
    )
    return live, cells


def adjust(layout, routes, menu, old, increments):
    live, ix = branches(layout, routes, menu)
    result = np.broadcast_to(old, (len(ARMS), *old.shape)).astype(np.float64)
    for j, name in enumerate(ARMS[1:], 1):
        result[j][live] += increments[name][ix]
    require(np.isfinite(result).all() and not np.any(result[:, ~live]), "invalid late costs")
    return result


def movement(sid, groups):
    return {
        arm: dict(
            changed=int(np.count_nonzero(sid[j] != sid[0])),
            changed_formula=int(np.count_nonzero(groups[j] != groups[0])),
        )
        for j, arm in enumerate(ARMS)
    }


def capture(stage, pin, role, energies, certs, coeff, original, paths):
    bank, layout, z, _ = baseline.rank.open_all(role, *baseline.source.PINS[role])
    require((paths is None) == (role == "test"), "unexpected path coverage")
    menu, path = (original, None) if paths is None else paths
    for field in ("sid", "scores", "groups", "positions"):
        require(
            np.array_equal(getattr(menu, field), getattr(original, field)), "different signed reader menu"
        )
    routes = bank.search.routes
    extra = fit.increments(pin, role, routes)
    base = baseline.model.adjustments(role, routes)["products"]
    offsets = {"products": base}
    for name, v in extra.items():
        offsets[name] = base.astype(np.float64) + v
    corrected = adjust(layout, routes, menu, path["independent"], extra) if path is not None else None
    values, audit = baseline.early.order(
        bank,
        layout,
        z,
        energies[role],
        energies["public"],
        coeff,
        certs,
        certs.resolve,
        arms=ARMS,
        adjustment=offsets,
    )
    require(
        all(np.array_equal(values[k][0], getattr(original, k)) for k in baseline.early.FIELDS),
        "early control changed",
    )
    file = stage / (role + ".npz")
    late = None
    if corrected is not None:
        values["late"] = corrected
        top = np.where(menu.sid >= 0, corrected, -np.inf).argmax(2)
        late = movement(
            np.take_along_axis(menu.sid[None], top[:, :, None], 2)[:, :, 0],
            np.take_along_axis(menu.groups[None], top[:, :, None], 2)[:, :, 0],
        )
    np.savez(file, **values)
    return dict(
        owners=data.sha(bank.ids),
        n=len(bank.ids),
        sha256=data.digest(file),
        bytes=file.stat().st_size,
        audit=audit,
        early=movement(values["sid"][:, :, 0], values["groups"][:, :, 0]),
        late=late,
    )


def issue(scope, pin):
    binding = proof(pin)
    require(not ROOT.exists(), "already issued")
    baseline_rows, source = baseline.load(PRODUCTS)
    prices, previous = physical.load(READER)
    sweep = baseline.sweep
    energies = sweep.load(baseline.previous.SWEEP)
    certs = baseline.bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
    coeff = float(baseline.basis.load_weights()[0])
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "orders"
        stage.mkdir()
        reports = {}
        for role in baseline.source.PINS:
            stats = capture(
                stage, pin, role, energies, certs, coeff, baseline_rows[role]["products"], prices.get(role)
            )
            require(
                stats["owners"] == source["roles"][role]["owners"]
                and (role == "test" or previous["reports"][role]["owners"] == stats["owners"]),
                "other roster",
            )
            print(role, stats, flush=True)
            reports[role] = stats
        require(binding == proof(pin), "changed issuer")
        doc = dict(binding=binding, roles=reports, usage=usage.process(), scope=scope.report())
        path = stage / "receipt.json"
        path.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        digest = data.digest(path)
        stage.rename(ROOT)
    print(digest, doc["usage"], doc["scope"], flush=True)


def load(pin, role):
    path = ROOT / "receipt.json"
    require(path.resolve() == path.absolute() and data.digest(path) == pin, "wrong ranking release")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == proof(doc["binding"]["model"]), "other model")
    file = ROOT / (role + ".npz")
    require(
        not file.is_symlink() and data.digest(file) == doc["roles"][role]["sha256"], "changed price bytes"
    )
    with np.load(file, allow_pickle=False) as f:
        late = f["late"] if role != "test" else None
        early = {k: f[k] for k in baseline.early.FIELDS}
    names = {
        arm: SimpleNamespace(**{k: x[i] for k, x in early.items()}, valid=early["sid"][i] >= 0)
        for i, arm in enumerate(ARMS)
    }
    return names, (dict(zip(ARMS, late, strict=True)) if late is not None else None), doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    with usage.Scope() as job:
        issue(job, args.model)
