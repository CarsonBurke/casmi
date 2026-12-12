"""Grade-free resource census and bounded graph-coherent Forward packing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.v34.slate_physics import digest, receipt, require
from scripts.v35 import layout_cost_inputs as source

BUDGET = 16384
FRAGMENTS = 131071
INSTANCES = 511
OUT = Path("data/tmp/v35_layout_cost_20261211")
VISIBLE_KEYS = "cbb082a60bf7ba86d9b5536336eabebdf91ffe294198ca75715466ce42e65e96"


def schedule(ids, rows, fragments, atoms, *, cap=FRAGMENTS, instances=INSTANCES, policy="coherent"):
    """Return a permutation and chunk boundaries. Graph attributes use compressed row indices.

    Group all scans of a drawing in one block whenever physically possible. Run the
    pinned packer on each returned section, then scatter back by the permutation.
    """
    if (
        ids.ndim != 1
        or ids.shape != rows.shape
        or not len(ids)
        or instances < 1
        or (rows < 0).any()
        or rows.max() >= len(fragments)
        or atoms.shape != fragments.shape
    ):
        raise ValueError("invalid packing axes")
    scan_major = np.lexsort((ids, rows))
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(rows[scan_major]))]
    sizes = np.diff(np.r_[starts, len(ids)])
    distinct = rows[scan_major[starts]]
    mass = fragments[distinct]
    if (mass <= 0).any() or (mass > cap).any():
        raise ValueError("unpackable drawing")
    # The slot budget equals the pair budget, so the latter always binds first.
    available = np.minimum(cap // mass, instances)
    copies = (sizes + available - 1) // available
    group = np.repeat(np.arange(len(sizes)), copies)
    prior = np.arange(len(group)) - np.repeat(copies.cumsum() - copies, copies)
    position = prior * available[group]
    length = np.minimum(sizes[group] - position, available[group])
    begin = starts[group] + position
    cost = mass[group] * length
    if policy == "coherent":
        # Isolate high token lengths so a single 63+ atom drawing rarely forces
        # every other molecule and fragment in its batch to use double-width rows.
        row_class = np.searchsorted([63, 127, 255], atoms[distinct[group]], side="right")
        order = np.lexsort((begin, -cost, length, row_class))
    elif policy == "stable":
        order = np.arange(len(group))
    else:
        raise ValueError("unknown policy")
    length = length[order]
    first = length.cumsum() - length
    order_keys = scan_major[np.arange(len(ids)) + np.repeat(begin[order] - first, length)]
    borders = [0]
    used = 0
    for pos, nf, n in zip(first.tolist(), cost[order].tolist(), length.tolist(), strict=True):
        if used + nf > cap or pos + n - borders[-1] > instances:
            borders.append(pos)
            used = 0
        used += nf
    return order_keys, np.array([*borders, len(ids)], np.int64)


def blocks(ordered_sizes, limit):
    """Soft outer limit of raw_reader._blocks. Never split an owner."""
    if limit <= 0 or (ordered_sizes <= 0).any():
        raise ValueError("invalid outer limit or size")
    starts = np.r_[0, ordered_sizes.cumsum()]
    i = 0
    out = np.empty(len(ordered_sizes), np.int64)
    slot = 0
    while i < len(out):
        j = max(i + 1, starts.searchsorted(starts[i] + limit, side="right") - 1)
        out[i:j] = slot
        slot += 1
        i = j
    return out


def balance(mass, n=2):
    """Assign complete owners to workers by longest processing time first."""
    load = np.zeros(n, np.int64)
    worker = np.empty(len(mass), np.int64)
    for i in np.argsort(-mass, kind="stable"):
        k = load.argmin()
        worker[i] = k
        load[k] += mass[i]
    return worker


def describe(v):
    a = np.asarray(v)
    if not len(a):
        return {}
    stats = np.quantile(a, [0.5, 0.9, 0.99, 1.0], method="higher").astype(np.int64)
    return dict(
        sum=int(a.sum()),
        p50=int(stats[0]),
        p90=int(stats[1]),
        p99=int(stats[2]),
        maximum=int(stats[3]),
        top_one_pct_share=float(np.sort(a)[-((len(a) + 99) // 100) :].sum() / max(1, a.sum())),
    )


def evidence(width, peaks, ions):
    """Per-scan rows, nonlinear complete-graph projection and payload bytes."""
    width, peaks, ions = (np.asarray(x, np.int64) for x in (width, peaks, ions))
    if (
        width.shape != peaks.shape
        or width.shape != ions.shape
        or (width <= 0).any()
        or (ions < 0).any()
        or (peaks < ions).any()
    ):
        raise ValueError("incorrect measured support")
    edges = width * (width - 1) // 2
    return dict(
        instances=width,
        global_peaks=width * peaks,
        projected=width * ions,
        edges=edges,
        edge_ions=edges * ions,
        flat_bytes=width * (64 * ions + 16),
        expanded_pair_bytes=edges * (128 * ions + 32),
    )


@dataclass
class Geometry:
    ids: np.ndarray
    rows: np.ndarray
    owner: np.ndarray
    peaks: np.ndarray
    ions: np.ndarray
    atoms: np.ndarray
    bonds: np.ndarray
    formulas: np.ndarray
    fragments: np.ndarray
    heavy: np.ndarray

    @classmethod
    def build(cls, table, cache):
        from casmi.cache import random_access

        cols = cache.columns()
        keys, rows = np.unique(table["rows"], return_inverse=True)
        require(keys[0] >= 0 and keys[-1] < len(cols["status"]), "unrecognized graph")

        def values(group):
            offset = cols[group + "_off"]
            random_access(offset)
            return offset[keys + 1].astype(np.int64) - offset[keys]

        random_access(cols["status"])
        status = cols["status"][keys]
        require(np.isin(status, [0, 1]).all(), "unsupported graph")
        return cls(
            table["ids"],
            rows,
            table["owner"],
            table["peaks"],
            table["ions"],
            values("atom"),
            values("bond"),
            values("formula"),
            values("frag"),
            status == 1,
        )

    def population(self):
        width = np.bincount(self.ids)
        scan = evidence(width, self.peaks, self.ions)
        for k, x in (("fragments", self.fragments), ("formulas", self.formulas), ("heavy", self.heavy)):
            scan[k] = np.bincount(self.ids, weights=x[self.rows]).astype(np.int64)
        owner = {k: np.bincount(self.owner, weights=x).astype(np.int64) for k, x in scan.items()}
        owner["scans"] = np.bincount(self.owner)
        return dict(
            owners=len(owner["scans"]),
            scans=len(width),
            distinct=len(self.fragments),
            distinct_frags=int(self.fragments.sum()),
            distinct_heavy=int(self.heavy.sum()),
            acquisition={k: describe(v) for k, v in scan.items()},
            owner={k: describe(v) for k, v in owner.items()},
            drawings={
                k: describe(v)
                for k, v in (
                    ("fragments", self.fragments),
                    ("formulas", self.formulas),
                    ("atoms", self.atoms),
                )
            },
        )

    def groups(self, mode="single"):
        """By first occurrence, as in the raw bag reader."""
        _, first, dense = np.unique(self.owner, return_index=True, return_inverse=True)
        original = np.argsort(first)
        mapped = dense[self.ids]
        calls = np.bincount(mapped)
        if mode == "single":
            assignment = np.zeros(len(first), int)
        elif mode == "count":
            assignment = np.arange(len(first)) * 2 // len(first)
        elif mode == "balanced":
            cost = np.bincount(mapped, weights=self.fragments[self.rows]).astype(np.int64)
            assignment = balance(cost[original])
        else:
            raise ValueError(mode)
        for k in np.unique(assignment):
            order = original[assignment == k]
            mask = blocks(calls[order], BUDGET)
            group = np.full(len(first), -1, np.int64)
            group[order] = mask
            idx = np.argsort(group[mapped], kind="stable")
            cut = np.searchsorted(group[mapped][idx], np.arange(mask[-1] + 2))
            yield [idx[a:b] for a, b in zip(cut, cut[1:], strict=False)]

    def evaluate(self, groups, policy, cap=FRAGMENTS, instances=INSTANCES):
        from casmi.v33 import instance_packing as pack
        from casmi.v33.joint_forward_pairformer import _fragment_chunks_from_sizes

        totals = {}
        times, max_bytes, max_pairs = 0.0, 0, 0
        lower = 0
        for position in groups:
            ids, rows = self.ids[position], self.rows[position]
            lower += max(
                (len(ids) + instances - 1) // instances, (int(self.fragments[rows].sum()) + cap - 1) // cap
            )
            begin = perf_counter()
            if policy == "current":
                order = np.lexsort((ids, rows))
                chunks = _fragment_chunks_from_sizes(
                    rows[order], self.fragments, max_slots=cap, max_pairs=cap, max_instances=instances
                )
            else:
                order, offsets = schedule(
                    ids, rows, self.fragments, self.atoms, cap=cap, instances=instances, policy=policy
                )
                chunks = list(zip(offsets[:-1], offsets[1:], strict=True))
            times += perf_counter() - begin
            require(np.array_equal(np.sort(order), np.arange(len(rows))), "graph order lost entries")
            for a, b in chunks:
                section = order[a:b]
                mol, im, scan, isp = pack.instance_indices(rows[section], ids[section])
                size = b - a
                nf, nu = self.fragments[mol], self.formulas[mol]
                pairs = int(nf[im].sum())
                require(pairs <= cap and size <= instances, "batch overflow")
                shape = pack.plan_ragged_host_layout(
                    mol,
                    im,
                    scan,
                    isp,
                    self.atoms[mol],
                    self.bonds[mol],
                    nu,
                    nf,
                    self.peaks[scan],
                    n_inst=size,
                    edge_mult=24,
                )[0]
                transfer = shape.layout()[1]
                max_bytes = max(max_bytes, transfer)
                max_pairs = max(max_pairs, pairs)
                values = dict(
                    blocks=1,
                    instances=size,
                    pairs=pairs,
                    gather=nf.sum(),
                    expanded_formulas=nu[im].sum(),
                    padded_pairs=shape.pairs,
                    padded_slot=shape.frags,
                    padded_chunks=shape.chunks * shape.chunk_len,
                    padded_item_rows=shape.item_rows,
                    padded_edges=shape.edges,
                    padded_peaks=shape.peaks,
                    token_attention=shape.rows * shape.row_len**2,
                    tokens=shape.rows * shape.row_len,
                    local_fg=shape.chunks * shape.chunk_len * shape.row_len,
                    host_bytes=transfer,
                    code_bytes=shape.codes,
                )
                for k, v in values.items():
                    totals[k] = totals.get(k, 0) + int(v)
        return dict(
            **totals,
            outer=len(groups),
            floor_blocks=lower,
            max_transfer=int(max_bytes),
            max_pairs=max_pairs,
            planner_ms=times * 1e3,
        )


def parallel(g):
    result = {}
    for mode in ("count", "balanced"):
        devices = [g.evaluate(groups, "current") for groups in g.groups(mode)]
        result[mode] = {
            key: [v[key] for v in devices]
            for key in (
                "blocks",
                "instances",
                "gather",
                "pairs",
                "padded_pairs",
                "padded_item_rows",
                "padded_edges",
                "token_attention",
                "local_fg",
                "host_bytes",
            )
        }
    return result


def census(g):
    labels = next(g.groups())
    require(np.array_equal(np.sort(np.concatenate(labels)), np.arange(len(g.ids))), "outer blocks lost rows")
    report = {name: g.evaluate(labels, name) for name in ("current", "stable", "coherent")}
    for values in report.values():
        require(values["pairs"] == int(g.fragments[g.rows].sum()), "work discrepancy")
    return dict(population=g.population(), layout=report, devices=parallel(g))


def check_source():
    import inspect

    from casmi.e2s import kpack
    from casmi.v32 import input as ingest
    from casmi.v33 import instance_packing as pack
    from casmi.v33 import joint_forward_pairformer as joint
    from casmi.v33.serve_pipeline import ServeSpectraPacker
    from scripts.v33 import physical_grid
    from scripts.v34 import raw_reader

    manifest = json.loads(source.grid.checked(source.PACKAGE / "manifest.json", source.READER).read_bytes())
    for module, name in (
        (pack, "casmi/v33/instance_packing.py"),
        (kpack, "casmi/e2s/kpack.py"),
        (ingest, "casmi/v32/input.py"),
        (physical_grid, "scripts/v33/physical_grid.py"),
    ):
        source.grid.checked(Path(module.__file__), manifest["files"][name])
    for component, key in (
        (joint._fragment_chunks_from_sizes, "casmi/v33/joint_forward_pairformer.py"),
        (ServeSpectraPacker, "casmi/v33/serve_pipeline.py"),
        (raw_reader.RawReader.pack, "raw_reader.py"),
    ):
        original = source.grid.checked(source.PACKAGE / key, manifest["files"][key]).read_text()
        require(inspect.getsource(component) in original, f"different packing kernel {key}")
    return manifest["files"]["casmi/v33/instance_packing.py"]


def anchors(g, table):
    results = {}
    for key, n, nf, ng, nb in (
        ("fresh", 73358, 81413557, 36882422, 628),
        ("corrected", 30192, 56416399, 26975937, 437),
    ):
        values = g.evaluate([np.flatnonzero(table[key])], "current")
        require(
            (values["instances"], values["pairs"], values["gather"], values["blocks"]) == (n, nf, ng, nb),
            "failed pinned execution replay",
        )
        results[key] = values
    return results


def run():
    from casmi.molstore import mol_cache
    from casmi.usage import process

    kernel = check_source()
    cache = mol_cache()
    parent = receipt(source.domains.ROOT, source.slates.PHYSICS)
    require(cache.root.name == parent["store"] and not cache.computed, "wrong MolStore")
    report = dict(
        source=digest(Path(__file__)),
        inputs=digest(Path(source.__file__)),
        kernel=kernel,
        projection=source.slates.PROJECTION,
        visible=source.V8,
        release=source.TEST_SHA,
        subset=VISIBLE_KEYS,
    )
    for name, table in (
        ("direct", source.direct()),
        ("visible_41", source.visible(cache)),
        ("local", source.local()),
    ):
        g = Geometry.build(table, cache)
        if name == "direct":
            report["anchors"] = anchors(g, table)
        if name == "visible_41":
            require(table["proof"] == VISIBLE_KEYS, "other visible keys")
            report["visible_width"] = {
                str(k): {
                    key: int(v.sum()) for key, v in evidence(np.full(len(g.ions), k), g.peaks, g.ions).items()
                }
                for k in (25, 41, 64, 128, 500)
            }
        report[name] = census(g)
        print(name, report[name]["layout"], process(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "report.json"
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), process())


if __name__ == "__main__":
    from casmi.usage import Scope

    with Scope() as usage:
        run()
    print(usage.report())
