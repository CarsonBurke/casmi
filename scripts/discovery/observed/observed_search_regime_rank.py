"""Reprice the complete physical pool, then separately the unmodified path menu."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_search_calibration_rank as gate
from scripts.discovery import observed_search_regime_fit as fit
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

MODEL = "1f3c32f8fc0feccc34b16095d49dbeaf2cdaaf1ce2c152e45d86e5783cf357e9"
ARMS = ("products", *fit.ARMS)
ROOT = fit.ROOT / "orders"
baseline = gate.baseline


def proof():
    return dict(
        schema="casmi.discovery.signed.acquisition.transfer.v1",
        model=MODEL,
        training=fit.binding(),
        arms=list(ARMS),
        products=gate.PRODUCTS,
        original=baseline.binding(),
        independent=gate.READER,
        physical=data.digest(gate.physical.__file__),
        gate=data.digest(gate.__file__),
        issuer=data.digest(__file__),
        allow_promotion=False,
    )


def rescore(layout, routes, menu, current, increments):
    """Apply once per physical assignment, never charge padding or select a new row."""
    live, rows = gate.branches(layout, routes, menu)
    require(current.shape == live.shape, "wrong path scores")
    costs = np.broadcast_to(current, (len(ARMS), *current.shape)).astype(np.float64)
    for i, arm in enumerate(ARMS[1:], 1):
        costs[i][live] += increments[arm][rows]
    require(np.isfinite(costs).all() and not np.any(costs[:, ~live]), "invalid path scores")
    return costs


def motion(sid, group):
    return {
        k: dict(structure=int((x != sid[0]).sum()), formula=int((y != group[0]).sum()))
        for k, x, y in zip(ARMS, sid, group, strict=True)
    }


def release(path, role, coeff, energy, certs, menu, reader):
    bank, layout, z, _ = baseline.rank.open_all(role, *baseline.source.PINS[role])
    routes = bank.search.routes
    extra = fit.increments(MODEL, role, routes)
    base = baseline.model.adjustments(role, routes)["products"]
    offsets = {"products": base, **{k: base.astype(np.float64) + v for k, v in extra.items()}}
    output, audit = baseline.early.order(
        bank,
        layout,
        z,
        energy[role],
        energy["public"],
        coeff,
        certs,
        certs.resolve,
        arms=ARMS,
        adjustment=offsets,
    )
    for name in baseline.early.FIELDS:
        require(np.array_equal(output[name][0], getattr(menu, name)), "changed early control")
    late = None
    require((reader is None) == (role == "test"), "unexpected reader scope")
    if reader is not None:
        prior, scores = reader
        for name in ("sid", "scores", "groups", "positions"):
            require(np.array_equal(getattr(prior, name), getattr(menu, name)), "different reader menu")
        output["late"] = rescore(layout, routes, menu, scores["independent"], extra)
        top = np.where(menu.sid >= 0, output["late"], -np.inf).argmax(2)
        ix = (np.arange(len(menu.sid)), top)
        late = motion(menu.sid[ix], menu.groups[ix])
    np.savez(path, **output)
    return dict(
        owners=data.sha(bank.ids),
        n=len(bank.ids),
        sha256=data.digest(path),
        bytes=path.stat().st_size,
        audit=audit,
        early=motion(output["sid"][:, :, 0], output["groups"][:, :, 0]),
        late=late,
    )


def issue(scope):
    binding = proof()
    require(not ROOT.exists(), "existing acquisition release")
    menus, source = baseline.load(gate.PRODUCTS)
    readers, previous = gate.physical.load(gate.READER)
    sweep = baseline.sweep
    energy = sweep.load(baseline.previous.SWEEP)
    certs = baseline.bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
    coeff = float(baseline.basis.load_weights()[0])
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / ROOT.name
        stage.mkdir()
        reports = {}
        for role in baseline.source.PINS:
            result = release(
                stage / (role + ".npz"),
                role,
                coeff,
                energy,
                certs,
                menus[role]["products"],
                readers.get(role),
            )
            require(
                result["owners"] == source["roles"][role]["owners"]
                and (role == "test" or result["owners"] == previous["reports"][role]["owners"]),
                "different owner axis",
            )
            reports[role] = result
            print(role, result["early"], result["late"], flush=True)
        require(binding == proof(), "changed source package")
        doc = dict(binding=binding, roles=reports, usage=usage.process(), scope=scope.report())
        path = stage / "receipt.json"
        path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        digest = data.digest(path)
        stage.rename(ROOT)
    print(digest, doc["usage"], doc["scope"], flush=True)


def load(pin, role):
    p = ROOT / "receipt.json"
    require(p.resolve() == p.absolute() and data.digest(p) == pin, "other price receipt")
    doc = json.loads(p.read_bytes())
    require(
        doc["binding"] == proof() and set(doc["roles"]) == set(baseline.source.PINS), "other price release"
    )
    file = ROOT / (role + ".npz")
    require(not file.is_symlink() and data.digest(file) == doc["roles"][role]["sha256"], "changed price file")
    with np.load(file, allow_pickle=False) as f:
        late = None if role == "test" else dict(zip(ARMS, f["late"], strict=True))
        fields = {k: f[k] for k in baseline.early.FIELDS}
    early = {
        arm: SimpleNamespace(**{k: v[i] for k, v in fields.items()}, valid=fields["sid"][i] >= 0)
        for i, arm in enumerate(ARMS)
    }
    return early, late, doc


if __name__ == "__main__":
    with usage.Scope() as job:
        issue(job)
