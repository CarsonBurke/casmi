"""Complete placement coverage with the exact new bridges in the canonical child."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import (
    analog_memory_counterfactual as inherited,
)
from scripts.discovery import (
    analog_memory_counterfactual_release as source,
)
from scripts.discovery import (
    analog_memory_counterfactual_verify as direct,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = inherited.inventory.ROOT
NAMES = ("coverage", "site")
WIDTH = 1 << 30


def binding(profile):
    return dict(
        schema="casmi.discovery.measured.child.v1",
        parent=source.PIN,
        drawings=inherited.inventory.DRAWINGS,
        names=list(NAMES),
        promotion=False,
        prefix=profile,
        producer=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                inherited,
                direct,
                direct.physical,
                direct.edit,
                direct.draw,
                inherited.channel,
                inherited.observed_bridge,
                inherited.ion_bridge_match,
                inherited.analog_memory_anchors,
            )
        },
    )


def opportunities(support, rows, z):
    require(
        np.all((z["graph"] >= 0) & (z["graph"] < WIDTH))
        and np.array_equal(z["graph"], support.graph)
        and np.array_equal(z["request"], support.request),
        "misaligned offers",
    )
    effects = direct.edit.RULES[z["orbit_move"][:, 0], 0]
    complete = np.logical_or.reduceat(
        ~np.isin(effects, [direct.edit.ADD, direct.edit.OPEN]), z["orbit_off"][:-1]
    )
    owner = rows["owner"][z["request"]]
    code = owner.astype(np.int64) * WIDTH + z["graph"]
    unique, index = np.unique(code, return_inverse=True)
    current = np.full(len(unique), -1, np.float32)
    np.maximum.at(current, index[complete], support.values[complete, 1])
    require(
        np.max(np.abs(current[index[complete]] - support.values[complete, 1])) <= 1e-6,
        "different inherited values for identical drawings",
    )
    return unique, index, current


def prepare(ids, stream, ptr):
    require(
        len(ids) > 0 and np.all((stream[ptr[ids]] > 0) & (stream[ptr[ids]] <= 128)),
        "unrepresentable atom count",
    )
    fields = direct.decode(ids, stream, ptr)
    status = np.zeros(len(ids), np.uint8)
    for v in (status, *fields):
        v.setflags(write=False)
    physical = direct.physical
    whole, atom, off, cuts, mask = physical._prepare(
        np.arange(len(ids)), np.zeros(len(ids), bool), status, *fields
    )
    physical._finish(whole, atom, off, cuts, mask)
    return SimpleNamespace(
        cuts=cuts, cut_off=np.r_[np.int32(0), off], whole=np.vstack((np.zeros((1, 24), np.uint8), whole))
    )


def measure(pairs, stream, ptr, observations):
    # Bucket by row length. Thousands of examples from one owner would
    # otherwise force every unrelated profile to use the same wide padding.
    start = perf_counter()
    owner, graph = np.divmod(pairs, WIDTH)
    unique, take = np.unique(graph, return_inverse=True)
    source = prepare(unique, stream, ptr)
    decoded = perf_counter()
    raw, row, count = np.unique(owner, return_inverse=True, return_counts=True)
    column = np.arange(len(pairs)) - np.repeat(count.cumsum() - count, count)
    bucket = np.ceil(np.log2(count)).astype(np.int32)
    original = virtual = events = 0
    out = np.full(len(pairs), np.nan, np.float64)
    for k in np.unique(bucket):
        choose = np.flatnonzero(bucket == k)
        ids = np.flatnonzero(bucket[row] == k)
        r = np.searchsorted(choose, row[ids])
        c = column[ids]
        table = np.zeros((len(choose), count[choose].max()), np.int32)
        table[r, c] = take[ids] + 1
        source.index = table
        source.values = observations[raw[choose]]
        v = inherited.channel.condition(source)
        score = direct.coverage(v.values, v.channel, v.index.shape[1], v.hit_off, v.hits)
        out[ids] = v.restore(score)[r, c]
        original += table.size
        virtual += v.index.size
        events += len(v.hits)
    require(np.isfinite(out).all(), "missing observation")
    stats = dict(
        pairs=len(pairs),
        physical=len(unique),
        max_atoms=int(np.max(source.whole[:, 5])),
        cuts=len(source.cuts),
        events=events,
        packed=original,
        virtual=virtual,
        decode_s=decoded - start,
        assign_s=perf_counter() - decoded,
    )
    return out.astype(np.float32), stats


def summary(values, parent, z):
    request = z["request"]
    starts = np.flatnonzero(np.r_[True, np.diff(request) != 0])
    lengths = np.diff(np.r_[starts, len(request)])
    require(len(np.unique(request)) == len(starts), "interleaved parent requests")

    def span(x):
        return np.maximum.reduceat(x, starts) - np.minimum.reduceat(x, starts)

    old = span(parent.values[:, 0])
    new = span(values)
    mean = np.add.reduceat(values.astype(np.float64), starts) / lengths
    out = np.column_stack((values, values - np.repeat(mean, lengths))).astype(np.float32)
    diff = values - parent.values[:, 1]
    require(
        np.min(diff) >= -1e-6
        and np.max(values) <= 1.000001
        and np.min(values) >= 0
        and np.isfinite(out).all(),
        "inherited evidence exceeds actual child",
    )
    effect = direct.edit.RULES[z["rule"], 0]
    stats = dict(
        rows=len(values),
        centers=len(starts),
        changes=int((diff > 1e-6).sum()),
        new=int(((new > 1e-6) & (old <= 1e-6)).sum()),
        lost=int(((new <= 1e-6) & (old > 1e-6)).sum()),
        strong=int((new >= 0.05).sum()),
        varied=int((new > 1e-6).sum()),
        max_error=float(-diff.min()),
        by_motion={
            name: dict(rows=int((effect == i).sum()), changed=int(((effect == i) & (diff > 1e-6)).sum()))
            for i, name in enumerate(direct.edit.NAMES)
        },
    )
    return out, stats


def read(name, pin, profile):
    root = ROOT / name
    require(
        name in ("partial", "complete")
        and root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"receipt.json", "axis.npz"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "untrusted projection",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "unknown child projection")
    doc = json.loads(raw)
    require(doc["header"] == binding(profile), "changed child authority")
    with (root / "axis.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == doc["sha256"], "changed child payload")
        f.seek(0)
        with np.load(f, allow_pickle=False) as x:
            return dict(x)


def issue(profile, scope):
    start = perf_counter()
    name = "partial" if profile is None else "complete"
    spec = binding(profile)
    require(not (ROOT / name).exists(), "repeat projection")
    support = inherited.load()
    _, rows = inherited.novel_parent_select.load(inherited.novel_parent_graphs.PIN)
    _, z, stream, ptr = inherited.novel_parent_graphs.load(support.drawings)
    values = np.concatenate(
        [
            inherited.observed_search.load(r, inherited.observed_issue_release.PINS[r][0]).ions.values
            for r in inherited.ROLES
        ]
    )
    unique, index, current = opportunities(support, rows, z)
    original = int((current < 0).sum())
    if profile is None:
        pending = np.flatnonzero(current < 0)
        candidates = unique[pending] % WIDTH
        selected = np.union1d(np.unique(candidates)[::16], candidates[unique[pending] // WIDTH < 16])
        use = pending[np.isin(candidates, selected)]
    else:
        part = read("partial", profile, None)
        use = np.searchsorted(unique, part["keys"])
        require(np.array_equal(unique[use], part["keys"]) and np.all(current[use] < 0), "different prefix")
        current[use] = part["scores"]
        use = np.flatnonzero(current < 0)
    size = len(use)
    print(
        "Ready",
        original,
        size,
        "unique missing of",
        len(unique),
        "elapsed",
        perf_counter() - start,
        flush=True,
    )
    scores, stats = measure(unique[use], stream, ptr, values)
    current[use] = scores
    stats.update(original=original, unique=len(unique))
    if profile is None:
        payload = dict(keys=unique[use], scores=scores)
        require(np.min(scores) >= 0 and np.max(scores) <= 1.000001, "malformed profile")
        live = current[index] >= 0
        require((current[index[live]] >= support.values[live, 1] - 1e-6).all(), "inconsistent profile child")
    else:
        require((current >= 0).all(), "still missing child")
        complete, summary_stats = summary(current[index], support, z)
        payload = dict(values=complete, request=z["request"], graph=z["graph"])
        stats.update(summary_stats)
    require(binding(profile) == spec, "changed product projection")
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / name
        stage.mkdir()
        np.savez(stage / "axis.npz", **payload)
        doc = dict(
            header=spec,
            sha256=data.digest(stage / "axis.npz"),
            stats=stats,
            scope=scope.report(),
            process=usage.process(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT / name)
    print("Sealed", name, data.digest(ROOT / name / "receipt.json"), stats, flush=True)


def load():
    from scripts.discovery.analog_memory_all_child_release import PARTIAL, PIN

    fields = read("complete", PIN, PARTIAL)
    require(
        fields["values"].shape == (774758, len(NAMES))
        and fields["request"].shape == fields["graph"].shape == (774758,),
        "wrong complete projection",
    )
    for v in fields.values():
        v.setflags(write=False)
    return inherited.Support(**fields, names=NAMES, sha256=PIN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse")
    args = parser.parse_args()
    with usage.Scope() as scope:
        issue(args.reuse, scope)
    print(usage.process(), scope.report())
