"""Reproduce raw native and joint gates. A changed inverse alters one frozen linear feature."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.discovery import (
    deployment_repeat_issue as physical,
)
from scripts.discovery import (
    observed_bundle as bundle,
)
from scripts.discovery import (
    observed_early_issue as sweep,
)
from scripts.discovery import (
    observed_early_rank as early,
)
from scripts.discovery import (
    observed_early_release,
    observed_issue_release,
    rel_issue,
)
from scripts.discovery import (
    observed_early_table as basis,
)
from scripts.discovery import (
    observed_issue_rank as rank,
)
from scripts.discovery import (
    observed_search_release as search,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_regate_20261212")
ROLES = tuple(physical.inputs.ROLES)
ORDERS = (*rank.POLICIES, *physical.inputs.POLICIES)
FIELDS = ("sid", "groups", "positions", "native", "scores")
OFFSETS = ("joint", "transfer")
FIT = "969146d4a86ae5062dacd70244f6af9d05d57ba5ce65512271d9415ecae4979f"
PHYSICAL = "34980e17a82b08017fb92ba9e872480d0c9c1d1658653c61e66810522433ca50"


def binding():
    modules = (physical, bundle, sweep, early, observed_early_release, basis, rank, search, rel_issue)
    return dict(
        **physical.train.POLICY,
        claims="exposed diagnostics",
        readers=PHYSICAL,
        fit=FIT,
        orders=list(ORDERS),
        offsets=list(OFFSETS),
        exposure={role: list(observed_issue_release.PINS[role]) for role in ROLES},
        transfer=basis.prior.FIT,
        all_prices=observed_early_release.SWEEP,
        adjustments=search.PIN,
        modules={m.__name__: data.digest(m.__file__) for m in modules},
        shared=data.digest(__file__),
    )


def coefficients():
    path = basis.transfer_fit.ROOT / "fit" / "fit.json"
    fit = json.loads(rel_issue._read(path, basis.prior.FIT, 1 << 20))
    result = {}
    for offset in OFFSETS:
        x = fit["reports"][offset]
        require(
            x["columns"] == basis.early.model.feature_names(offset, basis.transfer_prior.NAMES),
            "wrong offset feature order",
        )
        result[offset] = float(np.float32(x["coefficients"][0]))
    require(result["joint"] == float(basis.load_weights()[0]), "wrong original structure slope")
    return result


class Sweep:
    def __init__(self):
        self.coeffs = coefficients()
        receipt = json.loads(
            rel_issue._read(sweep.ROOT / "receipt.json", observed_early_release.SWEEP, 1 << 20)
        )
        require(
            receipt["binding"] == sweep.binding() and receipt["history"]["intersection"] == 0,
            "changed scalar transfer basis",
        )
        self.files = receipt["files"]
        self.public = self.read("public")
        self.certs = bundle.Certificates(sweep.ASSETS / "identity", sweep.PINS["identity"])
        require(len(self.public) == len(self.certs), "different physical axes")
        self.keys = None

    def read(self, role):
        require(
            role in (*ROLES, "public") and sweep.ROOT.resolve() == sweep.ROOT.absolute(),
            "invalid scalar role",
        )
        entry = self.files[role]
        path = sweep.ROOT / (role + ".npy")
        require(
            not path.is_symlink()
            and path.stat().st_size == entry["bytes"]
            and data.digest(path) == entry["sha256"],
            "incorrect joint projection",
        )
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        require(x.dtype == np.float32 and x.shape == (entry["length"],), "incorrect scalar axis")
        return x

    def resolve(self, sid):
        """Read issued and previously cached keys only. No structure parsing on a new prefix."""
        if self.keys is None:
            self.keys = tuple(
                np.load(
                    io.BytesIO(bundle.verified(self.certs.root / (k + ".npy"), self.certs.key_pins[k])),
                    allow_pickle=False,
                )
                for k in ("key_rows", "key")
            )
        rows, keys = self.keys
        ix = np.searchsorted(rows, sid).clip(max=len(rows) - 1)
        out = keys[ix]
        unknown = rows[ix] != sid
        if unknown.any():
            stored, _, missing = rank.catalogue._keys(sid[unknown])
            require(not missing, "changed inverse needs an unissued canonical witness")
            out[unknown] = stored
        require((out != b"").all(), "missing candidate witness")
        return out

    def orders(self, bank, layout, z, graph, adjustment):
        raw, first = rank.order(bank, layout, z, self.certs, resolve=self.resolve)
        joint, second = early.order(
            bank,
            layout,
            z,
            graph,
            self.public,
            self.coeffs["joint"],
            self.certs,
            self.resolve,
            arms=physical.inputs.POLICIES,
            adjustment={"products": adjustment},
        )
        require(np.array_equal(joint["scores"], joint["gate"]), "gate and final price diverged")
        orders = {}
        for batch, policies in ((raw, rank.POLICIES), (joint, physical.inputs.POLICIES)):
            for i, policy in enumerate(policies):
                orders[policy] = menu({name: batch[name][i] for name in FIELDS})
        return orders, dict(native=first, joint=second)


def menu(fields):
    result = SimpleNamespace(**fields, valid=fields["sid"] >= 0)
    shape = result.valid.shape
    require(
        all(fields[k].dtype == early.FIELDS[k] and fields[k].shape == shape for k in FIELDS)
        and np.array_equal(result.valid, result.groups >= 0)
        and np.array_equal(result.valid, result.positions >= 0)
        and not result.scores[~result.valid].any()
        and not result.native[~result.valid].any()
        and np.isfinite(result.native).all()
        and np.isfinite(result.scores).all(),
        "wrong prefix fields",
    )
    return result


def frozen(old, native, coeffs):
    """Change the Structure feature and leave every other term untouched."""
    m, base, response = old
    require(
        native.dtype == np.float32
        and native.shape == m.sid.shape
        and np.isfinite(native).all()
        and not native[~m.valid].any(),
        "invalid native offset",
    )
    change = native.astype(np.float64) - m.native
    revised = {k: base[k] + coeffs[k] * change if k in OFFSETS else base[k] for k in physical.inputs.OFFSETS}
    fixed = menu(
        dict(sid=m.sid, groups=m.groups, positions=m.positions, native=native, scores=revised["joint"])
    )
    return fixed, revised, response


def fixed_prices(fixed):
    """Nominal and formula-marginalized prices at fixed positions, before any outcome attachment."""
    m, base, response = fixed
    for k in OFFSETS:
        start = base[k]
        yield k + ".base", start
        for name, delta in zip(physical.READERS, response, strict=True):
            yield k + "." + name + ".native", start + delta[0]
            yield k + "." + name + ".integrated", physical.path_marginal.prices(m.groups, start, delta)


def overlap(old, new):
    """New slot -> old slot within each owner, -1 when no old assignment exists.

    Native energies are intentionally mutable. Global positions remain immutable
    on the physical score tape, including owner, representative and formula.
    """
    require(old.sid.shape == new.sid.shape, "different owner inventory")
    row, col = np.nonzero(old.valid)
    order = np.argsort(old.positions[row, col])
    pos = old.positions[row[order], col[order]]
    out = np.full(old.sid.shape, -1, np.int16)
    if not len(pos):
        return out
    require((np.diff(pos) > 0).all(), "duplicate physical slot")
    ix = np.searchsorted(pos, new.positions).clip(max=len(pos) - 1)
    match = new.valid & (pos[ix] == new.positions)
    source = order[ix[match]]
    i = np.nonzero(match)[0]
    j = col[source]
    require(
        np.array_equal(i, row[source])
        and np.array_equal(old.sid[i, j], new.sid[match])
        and np.array_equal(old.groups[i, j], new.groups[match]),
        "changed owner or drawing",
    )
    out[match] = j
    return out


def support(previous, revised):
    """Unique assignments are positions on a fixed role-local owner axis."""

    def positions(m):
        return m.positions[m.valid]

    def whole(views):
        return np.union1d(*(positions(views[k]) for k in physical.inputs.POLICIES))

    old = whole(previous)
    new = whole(revised)
    novel = np.setdiff1d(new, old, assume_unique=True)
    result = dict(old_union=len(old), new_union=len(new), new_work=len(novel), new_hash=data.sha(novel))
    for k, m in revised.items():
        before = previous[k]
        slot = overlap(before, m)
        top = slot[:, :25]
        valid = m.valid
        gain = valid & (slot < 0)
        result[k] = dict(
            slots=int(valid.sum()),
            shared=int((slot >= 0).sum()),
            new=int(gain.sum()),
            affected=int(gain.any(axis=1).sum()),
            prefix=int(valid[:, :25].sum()),
            common25=int(((top >= 0) & (top < 25)).sum()),
            changed_first=int((before.sid[:, 0] != m.sid[:, 0]).sum()),
        )
    return result


def lock(orders, fixed):
    require(tuple(orders) == ORDERS and tuple(fixed) == physical.inputs.POLICIES, "incomplete reprice")
    return dict(
        orders={k: {field: data.sha(getattr(x, field)) for field in FIELDS} for k, x in orders.items()},
        fixed={
            k: dict(native=data.sha(x[0].native), prices={name: data.sha(p) for name, p in fixed_prices(x)})
            for k, x in fixed.items()
        },
    )
