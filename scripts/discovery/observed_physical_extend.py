"""Extend physical evidence to the new early-menu pairs, without recomputing old drawings."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    observed_bridge,
    observed_bridge_release,
    observed_search,
)
from scripts.discovery import (
    observed_bridge_channel as channel,
)
from scripts.discovery import (
    observed_bridge_issue as physical,
)
from scripts.discovery import (
    observed_early_release as early,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_physical_early_20261212")
EARLY = "0254d786aecb18919ceb8fd8c9aa8f85c8866bd18d4592c20c13043b10164216"
LATE = "673a75dc9c2adad961ae9a1e44ad4448ee248126de322ad4b1dc048a570e116d"
ROLES = ("history", "prospective")
VIRTUAL = ("owner", "position", "index", "values", "hit_off", "hits", "channel", "heavy", "isotope")


def proof():
    return dict(
        schema="casmi.physical.extension.v1",
        model_inputs=EARLY,
        shared=LATE,
        channel=data.digest(channel.__file__),
        physical=data.digest(physical.__file__),
        graph=physical.GRAPH_PIN,
        source=observed_bridge_release.PINS,
        extension=data.digest(__file__),
        allow_promotion=False,
    )


def alignment(old, new):
    """New position to old position on a per-owner basis. -1 indicates an added pair or padding."""
    require(old.sid.shape == new.sid.shape, "different owner axis")
    n, k = old.sid.shape
    order = np.argsort(old.sid, axis=1)
    row = np.arange(n)[:, None]
    key = row * (2**31)
    oldkey = (old.sid[row, order] + key).ravel()
    at = np.minimum(np.searchsorted(oldkey, new.sid + key), len(oldkey) - 1)
    prior = order.ravel()[at]
    keep = (new.sid >= 0) & (oldkey[at] == new.sid + key)
    for name in ("positions", "groups", "native"):
        require(
            np.array_equal(getattr(old, name)[row, prior][keep], getattr(new, name)[keep]), "address mismatch"
        )
    return np.where(keep, prior, -1).astype(np.int16)


def requested(new, prior):
    """Add one shared numerical control per owner, irrespective of rank correctness."""
    copied = prior >= 0
    want = (new.sid >= 0) & ~copied
    owners = np.flatnonzero(copied.any(1))
    want[owners, copied[owners].argmax(1)] = True
    return np.where(want, new.sid, -1)


def inventory(sid, sources):
    """Assemble a single sorted physical dictionary from disjoint verified arrays."""
    chosen = np.full(len(sid), -1, np.int32)
    row = np.zeros(len(sid), np.int32)
    for i, source in enumerate(sources):
        indices = np.minimum(np.searchsorted(source.sid, sid), len(source.sid) - 1)
        ok = (chosen < 0) & (source.sid[indices] == sid)
        chosen[ok] = i
        row[ok] = indices[ok]
    require((chosen >= 0).all() and sid[0] == -1, "uncovered molecular drawing")
    counts = np.empty(len(sid), np.int32)
    sites = np.empty((len(sid), 48, 8), np.uint8)
    whole = np.empty((len(sid), 24), np.uint8)
    for i, source in enumerate(sources):
        sel = chosen == i
        ids = row[sel]
        sites[sel] = source.sites[ids]
        whole[sel] = source.whole[ids]
        counts[sel] = source.cut_off[ids + 1] - source.cut_off[ids]
    off = np.r_[np.int32(0), counts.cumsum(dtype=np.int32)]
    cuts = np.empty((off[-1], 24), np.uint8)
    mask = np.empty((off[-1], 2), np.uint64)
    for i, source in enumerate(sources):
        sel = np.flatnonzero(chosen == i)
        width = counts[sel]
        live = np.repeat(sel, width)
        local = np.arange(len(live)) + np.repeat(width - width.cumsum(), width)
        dest, src = off[live] + local, source.cut_off[row[live]] + local
        cuts[dest] = source.cuts[src]
        mask[dest] = source.mask[src]
    return SimpleNamespace(sid=sid, sites=sites, whole=whole, cut_off=off, cuts=cuts, mask=mask)


def add_graphs(need, sources, stage):
    wanted = np.unique(np.concatenate([x.ravel() for x in need.values()]))
    missing = wanted[wanted >= 0]
    for raw in sources:
        missing = np.setdiff1d(missing, raw.sid, assume_unique=True)
    report = dict(physical=len(wanted) - 1, novel=len(missing))
    if len(missing):
        extra = np.r_[np.int32(-1), missing]
        with TemporaryDirectory(dir=ROOT) as tmp:
            cache, stats = physical._cache(Path(tmp), extra[1:])
            sites, inv = observed_bridge.drawings(physical.GRAPH, extra, physical.GRAPH_PIN, cached=cache)
        sources.append(
            SimpleNamespace(
                sid=extra, sites=sites, whole=inv.whole, cuts=inv.cuts, cut_off=inv.cut_off, mask=inv.mask
            )
        )
        report["extra"] = stats
    fresh = inventory(wanted, sources)
    path = stage / "drawing.npz"
    np.savez(path, **vars(fresh))
    report["sha256"] = data.digest(path)
    return fresh, report


def publish(scope):
    target = ROOT / "inputs"
    require(not target.exists() and not target.is_symlink(), "already projected")
    ROOT.mkdir(exist_ok=True, parents=True)
    binding = proof()
    menus, doc = early.load(EARLY)
    raw = {}
    need = {}
    prior = {}
    for role in ROLES:
        old, new = menus[role]["late"], menus[role]["full"]
        a = raw[role] = physical.load(role)
        require(
            data.sha(a.owners) == doc["reports"][role]["owners"]
            and np.array_equal(old.sid, a.sid[a.index])
            and not np.isin(new.sid[new.sid >= 0], observed_search.exclusions(role)).any(),
            "wrong menu alignment or forbidden rows",
        )
        prior[role] = alignment(old, new)
        need[role] = requested(new, prior[role])
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        draws, info = add_graphs(need, list(raw.values()), stage)
        print(info, flush=True)
        reports = {}
        for role in ROLES:
            index = np.searchsorted(draws.sid, need[role]).astype(np.int32)
            require(np.array_equal(draws.sid[index], need[role]), "invalid projection")
            source = SimpleNamespace(index=index, values=raw[role].values, **vars(draws))
            v = channel.condition(source)
            require(np.array_equal(v.restore(v.index), index), "incomplete restoration")
            path = stage / (role + ".npz")
            np.savez(path, raw=index, prior=prior[role], **{k: getattr(v, k) for k in VIRTUAL})
            reports[role] = dict(
                sha256=data.digest(path),
                menu=data.sha(menus[role]["full"].sid),
                old=data.sha(menus[role]["late"].sid),
                owners=data.sha(raw[role].owners),
                reused=int((prior[role] >= 0).sum()),
                added=int(((index > 0) & (prior[role] < 0)).sum()),
                audit=int(((index > 0) & (prior[role] >= 0)).sum()),
                virtual=len(v.index),
                events=len(v.hits),
            )
        require(proof() == binding, "changed inputs")
        receipt = dict(
            binding=binding, drawing=info, reports=reports, usage=usage.process(), scope=scope.report()
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        stage.rename(target)
    print(data.digest(target / "receipt.json"), reports, flush=True)


def load(pin):
    root = ROOT / "inputs"
    require(
        root.resolve() == root.absolute() and data.digest(root / "receipt.json") == pin, "changed extension"
    )
    doc = json.loads((root / "receipt.json").read_bytes())
    require(proof() == doc["binding"] and tuple(doc["reports"]) == ROLES, "wrong projection source")

    def arrays(name, record):
        path = root / (name + ".npz")
        buf = path.read_bytes()
        require(hashlib.sha256(buf).hexdigest() == record["sha256"], "corrupt projection")
        with np.load(io.BytesIO(buf), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    draws = arrays("drawing", doc["drawing"])
    out = {}
    for role in ROLES:
        fields = arrays(role, doc["reports"][role])
        raw = SimpleNamespace(index=fields.pop("raw"), **draws)
        prior = fields.pop("prior")
        obj = channel.Conditional(source=raw, **fields)
        require(np.array_equal(obj.restore(obj.index), raw.index), "corrupt inverse")
        out[role] = (prior, obj)
    return out, doc


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish(scope)
    print(usage.process(), scope.report())
