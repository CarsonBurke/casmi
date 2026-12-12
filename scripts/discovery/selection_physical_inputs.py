"""Project only new owner–structure pairs and one shared sentinel on each affected owner."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import observed_two_channel_issue as witness
from scripts.discovery import observed_two_channel_release as existing
from scripts.discovery import observed_two_portable as portable
from scripts.discovery import selection_admit as admission
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = admission.schema.ROOT / "physical"
ISSUE = "2638738bf944876f36c119f212ee9f96260032e829f42a68d4f7f2c143763a72"
ROLES = admission.ROLES
WIDTH = 16
DRAWING = ("sid", "sites", "whole", "cut_off", "cuts", "mask")
CHANNEL = ("owner", "position", "index", "values", "channel", "heavy", "isotope", "hit_off", "hits")


def binding():
    return dict(
        schema="casmi.density.k2-extension.v1",
        source=digest(__file__),
        order=ISSUE,
        old_k2=existing.PIN,
        wide=witness.binding(),
        width=WIDTH,
        roles=list(ROLES),
        helpers={
            m.__name__: digest(m.__file__)
            for m in (
                portable,
                portable.modal,
                portable.bridge,
                portable.secondary,
                portable.codec,
                portable.codec.graph,
                admission,
                witness,
                witness.reuse,
            )
        },
        allow_promotion=False,
    )


def selected(sid, take, width=WIDTH):
    """One control for each owner with added offers. May split long lists into several rows."""
    require(
        width > 0
        and sid.shape == take.shape
        and sid.ndim == 2
        and (take >= -1).all()
        and (take < sid.shape[1]).all()
        and (sid[take >= 0] >= 0).all(),
        "invalid existing positions",
    )
    added = (sid >= 0) & (take < 0)
    selected = added.copy()
    shared = take >= 0
    rows = np.flatnonzero(shared.any(1) & added.any(1))
    selected[rows, shared[rows].argmax(1)] = True
    size = selected.sum(1)
    lengths = (size + width - 1) // width
    owner = np.repeat(np.arange(len(take), dtype=np.int32), lengths)
    position = np.full((len(owner), width), -1, np.int32)
    row, slot = np.nonzero(selected)
    local = np.arange(len(slot)) - np.repeat(size.cumsum() - size, size)
    position[(lengths.cumsum() - lengths)[row] + local // width, local % width] = slot
    i, j = np.nonzero(position >= 0)
    require(np.array_equal(row, owner[i]) and np.array_equal(slot, position[i, j]), "lost fresh position")
    return owner, position


def assemble(effects, take, owner, position, new, sid):
    """Restore by address, with complete and exact shared evidence verification."""
    require(
        effects.shape == (2, *sid.shape)
        and take.shape == sid.shape
        and new.shape == (2, *position.shape)
        and effects.dtype == new.dtype == np.float32
        and np.isfinite(new).all()
        and len(position) == len(owner)
        and not new[:, position < 0].any(),
        "wrong sparse prices",
    )
    expected = selected(sid, take, position.shape[1])
    require(
        np.array_equal(expected[0], owner) and np.array_equal(expected[1], position), "misrouted controls"
    )
    result = np.zeros_like(effects)
    row, col = np.nonzero(take >= 0)
    result[:, row, col] = effects[:, row, take[row, col]]
    i, j = np.nonzero(position >= 0)
    row, col = owner[i], position[i, j]
    audit = take[row, col] >= 0
    old = result[:, row[audit], col[audit]]
    current = new[:, i[audit], j[audit]]
    if not np.array_equal(old, current):
        err = np.abs(old - current)
        raise ValueError(f"control drift n={np.count_nonzero(err)} max={err.max()} on {old.shape[1]} checks")
    fresh = ~audit
    result[:, row[fresh], col[fresh]] = new[:, i[fresh], j[fresh]]
    require(not result[:, sid < 0].any(), "changed padding")
    return result


def ring_coordinates(role, source):
    """Only physical columns are needed. Avoid reading old addressed event lists."""
    root = witness.ROOT
    receipt = root / "receipt.json"
    require(receipt.absolute() == receipt.resolve() and digest(receipt) == existing.PIN, "wrong K2 release")
    doc = json.loads(receipt.read_bytes())
    info = doc["reports"][role]
    require(
        doc["binding"] == witness.binding()
        and info["axes"]["products"]["physical"]["sid"] == sha(source.sid),
        "unrelated K2 coordinates",
    )
    spec = witness._layout(**info["size"])
    return witness.k2.Inventory(
        *(witness._open(root / role / key, *spec[key], info["files"][key]) for key in witness.GEOMETRY)
    )


def drawings(sid, sources):
    """Use prior K1 and K2 drawing dictionaries. Pack unseen portion in one graph pass."""
    remain = np.arange(1, len(sid), dtype=np.int32)
    covered = []
    primary = []
    report = {}
    for role, source in sources.items():
        row = np.minimum(np.searchsorted(source.sid, sid[remain]), len(source.sid) - 1)
        hit = source.sid[row] == sid[remain]
        primary.append(source)
        if hit.any():
            old = ring_coordinates(role, source)
            covered.append((remain[hit], witness.reuse._take(old, row[hit])))
            del old
        report[role] = int(hit.sum())
        remain = remain[~hit]
    report["fresh"] = len(remain)
    if len(remain):
        rows = np.r_[np.int32(-1), sid[remain]]
        raw = portable.secondary.raw
        sites, k1, k2 = portable.drawings(raw.ROOT, rows, raw.PIN)
        primary.append(
            SimpleNamespace(
                sid=rows, sites=sites, whole=k1.whole, cut_off=k1.cut_off, cuts=k1.cuts, mask=k1.mask
            )
        )
        covered.append((remain, (k2.ring_off[1:], k2.ring, k2.group, k2.exposure[1:])))
    inv = admission.offers.ext.inventory(sid, primary)
    dual = portable.codec.assemble(len(sid), covered)
    n = np.diff(inv.cut_off)
    require(np.array_equal(dual.exposure[:, 0], n * (n - 1) // 2), "mismatched K1 and K2 geometry")
    return inv, dual, report


def demands(input):
    owners = []
    slots = []
    wanted = []
    shift = 0
    audits = {}
    for role in ROLES:
        (old, _, _, _), fresh, _ = input[role]
        take = admission.offers.ext.alignment(old, fresh)
        owner, position = selected(fresh.sid, take)
        emit = np.where(position >= 0, fresh.sid[owner[:, None], position], -1)
        active = emit >= 0
        copied = (take[owner[:, None], position] >= 0) & active
        audits[role] = dict(
            owners=len(np.unique(owner)),
            live=int(active.sum()),
            control=int(copied.sum()),
            novel=int((active & ~copied).sum()),
            row_hash=sha(owner),
            slot_hash=sha(position),
        )
        owners.append(owner + shift)
        slots.append(position)
        wanted.append(emit)
        shift += len(old.sid)
    return np.concatenate(owners), np.vstack(slots), np.vstack(wanted), audits


def project():
    start = perf_counter()
    controls = admission.load(ISSUE)
    owner, slot, needed, support = demands(controls)
    sources = {}
    for role in ROLES:
        old = witness.resolve.load(role)["products"].source
        original, _, _, owners = controls[role][0]
        require(
            sha(old.owners) == owners and np.array_equal(old.sid[old.index], original.sid),
            "different input ions",
        )
        sources[role] = old
    ions = np.concatenate([v.values for v in sources.values()])[owner]
    sid = np.unique(needed).astype(np.int32)
    require(sid[0] == -1 and len(sid) > 1, "missing physical structure or pad")
    index = np.searchsorted(sid, needed).astype(np.int32)
    ready = perf_counter()
    primary, secondary, stats = drawings(sid, sources)
    del sources
    built = perf_counter()
    print("drawings", stats, "seconds", built - ready, flush=True)
    original = portable.bridge.Inputs(**vars(primary), index=index, values=ions, hit_off=None, hits=None)
    virtual = portable.modal.condition(original)
    require(np.array_equal(virtual.restore(virtual.index), index), "incomplete carrier assignment")
    modal = perf_counter()
    paired = portable.secondary.assign(virtual, secondary)
    finished = perf_counter()
    arrays = dict(owner=owner, slot=slot, index=index, **vars(primary))
    arrays.update({"v_" + k: getattr(virtual, k) for k in CHANNEL})
    arrays.update({"p_" + k: getattr(paired, k) for k in (*witness.GEOMETRY, "off", "hits", "isotope")})
    profile = dict(
        support=support,
        geometry=stats,
        virtual=len(virtual.index),
        drawings=len(sid) - 1,
        k1=len(virtual.hits),
        k2=len(paired.hits),
        requests=sha(needed),
        time=dict(
            source=ready - start, draw=built - ready, primary=modal - built, secondary=finished - modal
        ),
    )
    return arrays, profile


def load(pin):
    root = ROOT / "inputs"
    path = root / "receipt.json"
    require(path.resolve() == path.absolute() and digest(path) == pin, "changed evidence release")
    doc = json.loads(path.read_bytes())
    blob = root / "subset.npz"
    require(
        binding() == doc["binding"] and not blob.is_symlink() and digest(blob) == doc["sha"],
        "changed projections",
    )
    with np.load(blob, allow_pickle=False) as f:
        base = SimpleNamespace(**{k: f[k] for k in DRAWING}, index=f["index"])
        v = portable.modal.Conditional(base, **{k: f["v_" + k] for k in CHANNEL})
        inv = witness.k2.Inventory(*(f["p_" + k] for k in witness.GEOMETRY))
        dual = portable.secondary._wrap(v, inv, f["p_off"], f["p_hits"], f["p_isotope"])
        require(
            np.array_equal(v.restore(v.index), base.index)
            and sha(base.sid[base.index]) == doc["audit"]["requests"],
            "incomplete projection",
        )
        return v, dual, f["owner"], f["slot"]


def issue(scope):
    proof = binding()
    target = ROOT / "inputs"
    require(not target.exists(), "already projected")
    arrays, profile = project()
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        path = stage / "subset.npz"
        np.savez(path, **arrays)
        receipt = dict(
            binding=proof,
            audit=profile,
            sha=digest(path),
            size=path.stat().st_size,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(target)
    print(profile, digest(target / "receipt.json"), usage.process(), scope.report())


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
