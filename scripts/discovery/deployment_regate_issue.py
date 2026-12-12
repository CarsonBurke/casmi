"""Seal only new physical prefixes, fixed-menu Structure values and support overlap."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import metric, usage
from scripts.discovery import deployment_regate as gate
from scripts.discovery import deployment_regate_control as control
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue
from scripts.discovery.refit_model_data import require

ROOT = gate.ROOT / "issue"
CONTROL = "a15d48338c5f638f4dc2f71ecf7b1f9f2e870524732ab90371e11a3ef7f77fc1"
ORIGINAL = "structure"
MODELS = ("mixed", "balanced")


class IssuingSweep(gate.Sweep):
    """Resolve new ambiguities with the production key store, verifying the warm result."""

    def __init__(self):
        super().__init__()
        self.extensions = []

    def resolve(self, sid):
        if self.keys is None:
            super().resolve(sid[:0])
        rows, keys = self.keys
        location = np.searchsorted(rows, sid).clip(max=len(rows) - 1)
        words = keys[location]
        ids = sid[rows[location] != sid]
        if len(ids):
            extra, _, count = gate.rank.catalogue._keys(ids)
            if count:
                missing = extra == b""
                require(int(missing.sum()) == count, "unavailable identity with a cached key")
                added = ids[missing]
                new = gate.rank.witnesses(added)
                require(
                    np.array_equal(new, super().resolve(added)),
                    "persistent key disagrees with the nomination witness",
                )
                extra[missing] = new
                self.extensions.append(dict(n=count, sid=data.sha(added), keys=data.sha(new)))
            words[rows[location] != sid] = extra
        require((words != b"").all(), "missing candidate witness")
        return words


def upstream():
    from scripts.discovery import deployment_inverse_issue

    return deployment_inverse_issue


def prior():
    previous = json.loads(rel_issue._read(control.ROOT, CONTROL, 1 << 20))
    require(
        previous["binding"] == control.binding() and previous["coefficients"] == gate.coefficients(),
        "prior profile or approvals changed",
    )
    return previous


def binding(fit, issue):
    source = upstream()
    require(
        source.ROOT.resolve() == source.ROOT.absolute()
        and data.digest(source.ROOT / "receipt.json") == issue,
        "unrecognized upstream",
    )
    return dict(
        **gate.binding(),
        schema="casmi.deployment.regate.issue.v1",
        control=CONTROL,
        upstream=issue,
        inverse=fit,
        arms=[ORIGINAL, *MODELS],
        projector=data.digest(source.__file__),
        profile=data.digest(control.__file__),
        producer=data.digest(__file__),
    )


def original(role, old, report):
    """The original orders need only their immutable prefix bytes, already replayed on the full bank."""
    require(role in gate.ROLES, "wrong raw role")
    root = gate.rank.issue.ROOT / role / "menu"
    signature = gate.observed_issue_release.PINS[role][-1]
    doc = json.loads(rel_issue._read(root / "receipt.json", signature, 65536))
    require(
        doc["binding"]["owners"] == report["owners"] and doc["binding"]["role"] == role,
        "unrecognized raw order",
    )
    buf = rel_issue._read(root / "menu.npz", doc["sha256"], 32 << 20)
    with np.load(io.BytesIO(buf), allow_pickle=False) as source:
        fields = {k: source[k] for k in gate.FIELDS}
    rows = {
        policy: gate.menu({k: x[j] for k, x in fields.items()}) for j, policy in enumerate(gate.rank.POLICIES)
    }
    rows.update({k: values[0] for k, values in old.items()})
    require(gate.lock(rows, old) == report["locked"], "changed baseline orders or prior chemistry")
    return rows


def pack(orders, fixed):
    x = {k: np.stack([getattr(m, k) for m in orders.values()]) for k in gate.FIELDS}
    x["fixed"] = np.stack([view[0].native for view in fixed.values()])
    require(tuple(orders) == gate.ORDERS and tuple(fixed) == gate.physical.inputs.POLICIES, "different menus")
    return x


def unpack(payload, old, coeffs):
    require(
        set(payload) == {*gate.FIELDS, "fixed"}
        and len(payload["fixed"]) == len(old)
        and all(len(payload[k]) == len(gate.ORDERS) for k in gate.FIELDS),
        "unexpected projected responses",
    )
    menus = {name: gate.menu({k: payload[k][j] for k in gate.FIELDS}) for j, name in enumerate(gate.ORDERS)}
    fixed = {k: gate.frozen(old[k], native, coeffs) for k, native in zip(old, payload["fixed"], strict=True)}
    return menus, fixed


def project(prices, old, coeffs):
    result = {}
    for name, source in old.items():
        m = source[0]
        native = np.zeros_like(m.native)
        ids = m.positions[m.valid]
        require((ids >= 0).all() and (ids < len(prices)).all(), "unavailable source addresses")
        native[m.valid] = prices[ids]
        result[name] = gate.frozen(source, native, coeffs)
    return result


def shared_control(orders, fixed):
    audit = {}
    for k, (old, _, _) in fixed.items():
        m = orders[k]
        match = gate.overlap(old, m)
        valid = match >= 0
        i = np.nonzero(valid)[0]
        j = match[valid]
        exact = m.scores[valid]
        recalculated = old.scores[i, j]
        diff = float(np.abs(exact - recalculated).max(initial=0))
        require(
            np.array_equal(m.native[valid], old.native[i, j]) and diff < 1e-10,
            "repricing and unrestricted scoring disagree",
        )
        audit[k] = dict(n=len(i), error=diff)
    return audit


def boundary(orders, offsets):
    """Refuse a truncated tie that could change credit in the paid prefix."""
    for name, m in orders.items():
        n = m.valid.sum(1)
        require(np.all(np.diff(m.scores, axis=1)[m.valid[:, 1:]] <= 0), "changed ranking order")
        clipped = (np.diff(offsets) > n) & (n == m.valid.shape[1]) & (n >= metric.MAX_RANK)
        if clipped.any():
            scores = m.scores[clipped]
            # Tolerance is relative to the possible answer. A middle
            # position may tie both endpoints even when they differ.
            unpaid, _ = metric.place(scores[:, metric.MAX_RANK - 1, None], scores)
            _, extends = metric.place(scores[:, -1:], scores)
            require(not (extends & ~unpaid).any(), f"unresolved paid tie on {name}")


def split_channels(menu, values):
    """Sample both contractions from the signed native tape at the same drawing addresses."""
    ids = menu.positions[menu.valid]
    require(
        values.ndim == 2
        and values.shape[0] == 3
        and values.dtype == np.float32
        and (ids >= 0).all()
        and (ids < values.shape[1]).all(),
        "wrong inverse channel layout",
    )
    out = np.zeros((2, *menu.sid.shape), np.float32)
    out[:, menu.valid] = values[1:, ids]
    return out


def channels(menu, parts):
    require(
        parts.dtype == np.float32
        and parts.shape == (2, *menu.sid.shape)
        and np.isfinite(parts).all()
        and not parts[:, ~menu.valid].any()
        and np.allclose(parts.sum(0, dtype=np.float64), menu.native, atol=2e-5, rtol=1e-6),
        "wrong signed channel reconstruction",
    )
    return parts


def scope(role, fit, issue, sweep, prior_report, old, directory):
    start = perf_counter()
    bank, layout, z, _ = upstream().load(role, fit, issue)
    require(
        set(z) == {ORIGINAL, *MODELS}
        and layout.offsets[-1] == prior_report["positions"]
        and data.sha(bank.ids) == prior_report["owners"],
        "wrong upstream arms or axes",
    )
    previous = original(role, old, prior_report)
    boundary(previous, layout.offsets)
    m = previous["products"]
    split = {ORIGINAL: channels(m, split_channels(m, z[ORIGINAL]))}
    graph = sweep.read(role)
    products = gate.search.adjustments(role, bank.search.routes)["products"]
    ready = perf_counter()
    output = {}
    for name in MODELS:
        now = perf_counter()
        orders, audit = sweep.orders(bank, layout, z[name], graph, products)
        boundary(orders, layout.offsets)
        ranked = perf_counter()
        fixed = project(z[name][0], old, sweep.coeffs)
        split[name] = channels(fixed["products"][0], split_channels(m, z[name]))
        lock = gate.lock(orders, fixed)
        support = gate.support(previous, orders)
        common = shared_control(orders, fixed)
        p = directory / f"{role}_{name}.npz"
        np.savez(p, **pack(orders, fixed))
        output[name] = dict(
            bytes=p.stat().st_size,
            sha256=data.digest(p),
            locked=lock,
            support=support,
            common=common,
            audit=audit,
            rank_s=ranked - now,
            elapsed_s=perf_counter() - now,
        )
        print(role, name, support["new_work"], common, output[name]["elapsed_s"], flush=True)
        del orders, fixed
    path = directory / f"{role}_channels.npz"
    np.savez(path, **split)
    return dict(
        channels=dict(bytes=path.stat().st_size, sha256=data.digest(path)),
        owners=prior_report["owners"],
        models=output,
        prepare_s=ready - start,
        elapsed_s=perf_counter() - start,
    )


def run(fit, issue, usage_scope):
    require(not ROOT.exists() and ROOT.resolve() == ROOT.absolute(), "existing or indirect release")
    cfg = binding(fit, issue)
    previous = prior()
    frozen, _ = gate.physical.load(gate.FIT, gate.PHYSICAL)
    sweep = IssuingSweep()
    reports = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        for role in gate.ROLES:
            reports[role] = scope(role, fit, issue, sweep, previous["reports"][role], frozen[role], stage)
        require(cfg == binding(fit, issue) and prior() == previous, "projection source changed")
        doc = dict(
            binding=cfg,
            reports=reports,
            extensions=sweep.extensions,
            scope=usage_scope.report(),
            usage=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, sort_keys=True) + "\n")
        stage.rename(ROOT)
    print(data.digest(ROOT / "receipt.json"), doc["usage"], doc["scope"], flush=True)


def load(pin):
    """Check all releases for both roles before any outcome is opened."""
    require(ROOT.resolve() == ROOT.absolute(), "indirect re-gate")
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 1 << 20))
    cfg = doc["binding"]
    require(
        cfg == binding(cfg["inverse"], cfg["upstream"]) and set(doc["reports"]) == set(gate.ROLES),
        "different inverse authority",
    )
    previous = prior()
    frozen, _ = gate.physical.load(gate.FIT, gate.PHYSICAL)
    output = {}
    for role, report in doc["reports"].items():
        base = previous["reports"][role]
        require(report["owners"] == base["owners"] and set(report["models"]) == set(MODELS), "changed roster")
        reference = original(role, frozen[role], base)
        output[role] = {ORIGINAL: (reference, frozen[role])}
        for arm in MODELS:
            record = report["models"][arm]
            blob = rel_issue._read(ROOT / f"{role}_{arm}.npz", record["sha256"], record["bytes"])
            with np.load(io.BytesIO(blob), allow_pickle=False) as f:
                orders, fixed = unpack({k: f[k] for k in f.files}, frozen[role], previous["coefficients"])
            require(
                gate.lock(orders, fixed) == record["locked"]
                and gate.support(reference, orders) == record["support"]
                and shared_control(orders, fixed) == record["common"],
                "changed signed prices or support",
            )
            output[role][arm] = orders, fixed
        record = report["channels"]
        blob = rel_issue._read(ROOT / f"{role}_channels.npz", record["sha256"], record["bytes"])
        with np.load(io.BytesIO(blob), allow_pickle=False) as f:
            require(tuple(f.files) == (ORIGINAL, *MODELS), "wrong channel arms")
            for arm in f.files:
                m = output[role][arm][1]["products"][0]
                m.contractions = channels(m, f[arm])
    return output, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    parser.add_argument("issue")
    args = parser.parse_args()
    with usage.Scope() as meter:
        run(args.fit, args.issue, meter)
