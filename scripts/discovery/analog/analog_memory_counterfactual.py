"""Issue counterfactual K1 support in the exact signed local-transducer offer order."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.inverse import (
    analog_memory_anchors,
    local_parent,
    local_transduction,
)
from casmi.inverse import (
    analog_memory_counterfactual as kernel,
)
from scripts.discovery import (
    analog_memory_counterfactual_inventory as inventory,
)
from scripts.discovery import (
    ion_bridge_match,
    novel_parent_graphs,
    novel_parent_select,
    observed_bridge,
    observed_issue_release,
    observed_search,
)
from scripts.discovery import (
    observed_bridge_channel as channel,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

INVENTORY = "95cbe2745ffeb05ce2f4a6d8d504bad8ed99d5e806edb07dce0a7e7b2bfee3ab"
ROOT = inventory.ROOT / "scores"
ROLES = ("history", "prospective")


@dataclass(frozen=True, slots=True, eq=False)
class Support:
    values: np.ndarray
    names: tuple[str, ...]
    sha256: str
    request: np.ndarray
    graph: np.ndarray
    drawings: str = inventory.DRAWINGS


def binding():
    return dict(
        schema="casmi.discovery.analog-counterfactual.v1",
        inventory=INVENTORY,
        selections=novel_parent_graphs.PIN,
        drawings=inventory.DRAWINGS,
        raw={r: observed_issue_release.PINS[r][0] for r in ROLES},
        names=list(kernel.NAMES),
        producer=data.digest(__file__),
        promotion=False,
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                kernel,
                inventory,
                observed_bridge,
                channel,
                ion_bridge_match,
                analog_memory_anchors,
                local_parent,
                local_transduction,
                novel_parent_graphs,
                novel_parent_select,
                observed_search,
            )
        },
    )


def open_all():
    base = inventory.load(INVENTORY)
    doc, x = novel_parent_select.load(novel_parent_graphs.PIN)
    summary, z, _, _ = novel_parent_graphs.load(inventory.DRAWINGS)
    require(
        summary["paths"] == len(z["request"]) == 774758 and summary["n"] == doc["n"] == 2283,
        "changed offer count",
    )
    measurements = []
    start = 0
    for role in ROLES:
        panel = observed_search.load(role, observed_issue_release.PINS[role][0])
        use = (x["owner"] >= start) & (x["owner"] < start + len(panel))
        require(
            data.sha(panel.ids) == doc["roles"][role]["roster"]
            and panel.sha256 == summary["roles"][role]["raw"]
            and not np.isin(x["sid"][use], panel.banned).any(),
            "crossed raw observation or parent",
        )
        measurements.append(panel.ions.values)
        start += len(panel)
    require(
        start == doc["n"]
        and np.all(np.diff(x["owner"][z["request"]]) >= 0)
        and np.array_equal(z["move"], z["orbit_move"][z["orbit_off"][:-1]])
        and np.array_equal(local_parent.INDEX.ravel()[z["rule"]], x["shift"][z["request"]]),
        "changed physical offer order",
    )
    return base, x, z, np.concatenate(measurements)


def layout(owners, slots, tables, values):
    """One virtual choice per physical equation, replicated for its two side and split bands."""
    owner, reverse, width = np.unique(owners, return_inverse=True, return_counts=True)
    start = np.repeat(width.cumsum() - width, width)
    index = np.zeros((len(owner), width.max(), 3), np.int32)
    column = np.arange(len(owners)) - start
    index[reverse, column] = 3 * slots[:, None] + np.arange(1, 4, dtype=np.int32)
    index = index.reshape(len(owner), -1)
    raw = SimpleNamespace(
        index=index, values=values[owner], whole=tables.whole, cut_off=tables.cut_off, cuts=tables.cuts
    )
    virtual = channel.condition(raw)
    valid = np.flatnonzero(virtual.position >= 0)
    restore = np.full(index.size, -1, np.int32)
    restore[virtual.position.ravel()[valid]] = valid
    inverse = restore.reshape(len(owner), -1, 3)[reverse, column]
    require(
        np.array_equal(virtual.index.ravel()[inverse], index.reshape(len(owner), -1, 3)[reverse, column])
        and (inverse >= 0).all()
        and (inverse // virtual.index.shape[1] == inverse[:, :1] // virtual.index.shape[1]).all(),
        "inconsistent interpretations of the same pair",
    )
    return virtual, inverse


def report(values, product_off):
    begins = product_off[:-1]
    width = np.diff(product_off)
    active = width > 1
    high = np.maximum.reduceat(values[:, 0], begins)
    low = np.minimum.reduceat(values[:, 0], begins)
    discrepancy = np.abs(np.add.reduceat(values[:, 2:5].astype(np.float64), begins, axis=0) / width[:, None])
    require(
        np.isfinite(values).all()
        and (np.abs(values) <= 1.000001).all()
        and (values[:, 0] >= 0).all()
        and (values[:, 0] <= values[:, 1] + 1e-7).all()
        and (values[:, 5] >= -1e-7).all()
        and (values[:, 5] <= values[:, 0] + 1e-7).all()
        and discrepancy.max() < 1e-6,
        "misallocated peak mass or failed centering",
    )
    return dict(
        nontrivial=int(active.sum()),
        support=int((high > 0).sum()),
        varied=int(((high - low) > 1e-6).sum()),
        strong=int(((high - low) >= 0.05).sum()),
        symmetry_changed=int(((values[:, 1] - values[:, 0]) > 1e-6).sum()),
        near_scope=np.quantile((high - low)[active], [0.5, 0.75, 0.9, 0.99]).tolist(),
        min=values.min(0).tolist(),
        max=values.max(0).tolist(),
    )


def evaluate(base, x, z, values, sample=False):
    start = perf_counter()
    if sample:
        selected = np.r_[
            np.linspace(0, 844, 128).round().astype(int), np.linspace(845, 2282, 128).round().astype(int)
        ]
        live = np.flatnonzero(np.isin(x["owner"][z["request"]], selected))
        widths = np.diff(z["orbit_off"])[live]
        offsets = np.r_[np.int32(0), widths.cumsum(dtype=np.int32)]
        pos = np.arange(offsets[-1]) + np.repeat(z["orbit_off"][live] - offsets[:-1], widths)
        moves = z["orbit_move"][pos]
        request = z["request"][live]
    else:
        request = z["request"]
        moves = z["orbit_move"]
        offsets = z["orbit_off"]
    product_off = np.r_[0, np.flatnonzero(np.diff(request)) + 1, len(request)]
    equations = request[product_off[:-1]]
    require(
        len(np.unique(equations)) == len(equations) and offsets[-1] == len(moves),
        "interleaved request or incomplete orbit",
    )
    principal, inverse = np.unique(
        np.searchsorted(x["block"], equations, side="right") - 1, return_inverse=True
    )
    row = x["block"][principal]
    slot = np.searchsorted(base.sid, x["sid"][row]).astype(np.int32)
    target = x["formula"][row]
    require(
        np.array_equal(base.sid[slot], x["sid"][row])
        and np.array_equal(
            base.whole[slot, 8:].astype(np.int16) + local_parent.DELTA[x["shift"][row]], target
        ),
        "wrong parent formula or physical axis",
    )
    origin = perf_counter()
    tables = kernel.sides(slot, target, base)
    built = perf_counter()
    v, back = layout(x["owner"][equations], inverse, tables, values)
    assigned = perf_counter()
    out = kernel.values(
        v.index,
        v.values,
        v.channel,
        back,
        v.hit_off,
        v.hits,
        tables,
        base.cuts,
        base.mask,
        moves,
        offsets,
        product_off,
    )
    done = perf_counter()
    stats = dict(
        pairs=len(equations),
        offers=len(request),
        moves=len(moves),
        equations=len(slot),
        cuts=len(tables.cuts),
        virtual=len(v.index),
        events=len(v.hits),
        layout_s=origin - start,
        variants_s=built - origin,
        assignment_s=assigned - built,
        pooling_s=done - assigned,
        total_s=done - start,
        **report(out, product_off),
    )
    print(stats, flush=True)
    return out, stats


def run(sample, scope):
    proof = binding()
    start = perf_counter()
    inputs = open_all()
    print("Open", perf_counter() - start, flush=True)
    values, stats = evaluate(*inputs, sample=sample)
    if sample:
        other, _ = evaluate(*inputs, sample=True)
        require(np.array_equal(values, other), "unstable site projection")
        return
    z = inputs[2]
    require(not ROOT.exists() and binding() == proof, "stale or repeated publication")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp) / "scores"
        stage.mkdir()
        np.savez(stage / "axis.npz", values=values, request=z["request"], graph=z["graph"])
        doc = dict(
            header=proof,
            sha256=data.digest(stage / "axis.npz"),
            stats=stats,
            process=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(ROOT)
    print("Sealed", data.digest(ROOT / "receipt.json"))


def load():
    from scripts.discovery.analog_memory_counterfactual_release import PIN

    require(
        ROOT.resolve() == Path.cwd() / ROOT
        and {p.name for p in ROOT.iterdir()} == {"axis.npz", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in ROOT.iterdir()),
        "unsafe counterfactual support",
    )
    raw = (ROOT / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == PIN, "unknown counterfactual projection")
    proof = json.loads(raw)
    require(proof["header"] == binding(), "different grammar, observation, or intervention")
    with (ROOT / "axis.npz").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == proof["sha256"], "corrupted site positions")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            values, request, graph = z["values"], z["request"], z["graph"]
    require(
        values.shape == (len(request), kernel.F) and request.shape == graph.shape == (774758,),
        "incorrect offer correspondence",
    )
    for a in (values, request, graph):
        a.setflags(write=False)
    return Support(values, kernel.NAMES, PIN, request, graph)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(args.profile, scope)
    print(usage.process(), scope.report())
