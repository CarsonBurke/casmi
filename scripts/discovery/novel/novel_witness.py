"""Post-grade, exposed-development coverage ceiling for the local transducer.

No per-target data leaves this module. Blind issue imports only local_transduction,
never this reverse audit. All collisions get exact round-trip drawing checks.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from numba import njit

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import local_transduction as lt
from casmi.structure.digests import DigestStore
from casmi.structure.graph import graph_cache
from scripts.discovery import inverse_writer as io
from scripts.discovery import ion_bridge_graph, observed_issue_grade, observed_search
from scripts.discovery import refit_catalogue_build as index
from scripts.discovery import rel_completion_raw_ceiling as ceiling
from scripts.discovery import rel_completion_raw_edits as edits
from scripts.discovery import rel_completion_raw_lex as inputs
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_novel_witness_20261212")
PIN = "cd0f6621e551b20317fd8f549279c7d283a6aaf5affc5b19754c69f155718733"


def target_graphs(columns):
    frozen = json.loads(checked(ceiling.ROOT / "audit.json", PIN).read_bytes())
    require(frozen["grade"] == ceiling.GRADE and frozen["oracle"], "changed reference grade")
    table = pl.read_parquet(checked(ceiling.ROOT / "postgrade.parquet", frozen["sha"]))
    grade = ceiling.read()
    common = graph_cache()
    banned, cases, targets = {}, [], []
    for role in inputs.ROLES:
        raw = inputs.raw(role)
        banned[role] = raw.banned
        require(np.array_equal(raw.banned, observed_search.exclusions(role)), "changed raw exclusions")
        labels = observed_issue_grade.history if role == "history" else observed_issue_grade.prospective
        _, cells, _, text, known = labels(raw)
        mask = cells["c3"] if role == "history" else grade["prospective_subset_unindexed"]
        require(mask.sum() == (238 if role == "history" else 89), "changed exposed population")
        local = np.flatnonzero(mask)
        previous = table.filter(pl.col("role") == role).sort("case")
        require(
            np.array_equal(previous["case"], grade[role + "_owner"][mask])
            and np.array_equal(previous["known"], known[mask] >= 0)
            and np.array_equal(previous["picked"], grade[role + "_any_offer"][mask]),
            "changed label alignment",
        )
        rows = ion_bridge_graph.addresses(common, pl.Series("smiles", [text[i] for i in local]))
        for row, case in zip(rows, previous.to_dicts(), strict=True):
            cases.append(case)
            if row < 0 or columns["status"][row]:
                targets.append(None)
            else:
                targets.append(edits.inputs(io.graph_arrays(columns, row)))
        cache.release_random()
    return banned, cases, targets


@njit(cache=True, nogil=True)
def _scan(identities, wanted, offsets, order):
    """The 20-bit index is only an accelerator. Equality of an entire digest permits a graph read."""
    rows = []
    for i, ident in enumerate(identities):
        key = np.int64(ident & np.uint64(len(offsets) - 2))
        for j in range(offsets[key], offsets[key + 1]):
            if ident == wanted[order[j]]:
                rows.append(i)
                break
    return rows


def lookup(identities, wanted):
    bins = 1 << 20
    keys = (wanted & (bins - 1)).astype(np.int32)
    offsets = np.r_[0, np.cumsum(np.bincount(keys, minlength=bins))]
    return np.asarray(_scan(identities, wanted, offsets, np.argsort(keys, kind="stable")), dtype=np.int64)


def reverse(target):
    if target is None:
        return None
    rows, keys, moves = lt.products(*target, lt.ALL)
    if not len(rows):
        return None
    return lt.code(*target), rows, keys, moves[:, 0] ^ 1


def forward(visible, identities, flags, grid, columns, banned, case, group):
    """Allow one vote per distinct physical parent and rule after exact bidirectional verification."""
    allowed = {}
    if group is not None:
        target, rows, keys, rules = group
        old = np.flatnonzero(np.isin(keys, identities[visible]) & (keys > 0))
        ids = identities[visible]
        for k in old:
            for i in np.flatnonzero(ids == keys[k]):
                sid = int(visible[i])
                if sid in banned or columns["status"][sid] or (sid, int(rules[k])) in allowed:
                    continue
                graph = edits.inputs(io.graph_arrays(columns, sid))
                if not np.array_equal(lt.code(*graph), rows[k, : rows[k, -1]]):
                    continue
                made, _, _ = lt.products(*graph, rules[k : k + 1])
                matches = (made[:, -1] == len(target))
                require(
                    bool(len(target)) and np.any((made[matches, : len(target)] == target).all(1)),
                    "failed inverse certificate",
                )
                g = np.searchsorted(grid.off, sid, side="right") - 1
                allowed[(sid, int(rules[k]))] = int(grid.reps[g])
    hit = bool(allowed)
    extra = hit and not case["picked"]
    f = np.asarray([flags[i] for i, _ in allowed], dtype=np.uint8)
    np_parent = bool((f & (isomers.COCONUT | isomers.LOTUS)).any())
    curated = np_parent or bool((f & isomers.LITERATURE).any())
    easy = any(v <= 128 for v in allowed.values())
    line = {
        "sources": (case["role"], case["source"]),
        "n": 1,
        "editable": group is not None,
        "attempts": len(group[1]) if group is not None else 0,
        "refused": int(np.sum(group[2] == 0)) if group is not None else 0,
        "visible_parents": len({k[0] for k in allowed}),
        "any": hit,
        "new": extra,
        "new_beyond_bridge128": extra and not case["seed_128"],
        "new_beyond_viable": hit and case["remaining"],
        "new_beyond_v13": extra and not case.get("archived_hit", True) and case["role"] == "history",
        "np_parent": np_parent,
        "np_new": extra and np_parent,
        "curated": curated,
        "curated_new": extra and curated,
        "small_group": easy,
        "small_new": extra and easy,
        "route": case["attempted"],
        "route_new": case["attempted"] and extra,
        "absent_formula": not case["known"],
        "absent_formula_new": not case["known"] and extra,
    }
    ops = {lt.RULES[k, 0] for _, k in allowed}
    for op, name in enumerate(lt.NAMES):
        line[name] = op in ops
        line[name + "_new"] = op in ops and extra
    return line


def run():
    started = perf_counter()
    columns = ion_bridge_graph.columns()
    banned, cases, targets = target_graphs(columns)
    grid = observed_search.catalogue()
    flags = index._read("flags")
    digests = DigestStore()
    digests.check()
    identities = digests.identity[: grid.off[-1]]
    require(len(flags) == len(identities) == grid.off[-1], "changed parent store")
    loaded = perf_counter()
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        groups = list(pool.map(reverse, targets))
    wanted = np.unique(np.concatenate([r[2] for r in groups if r is not None]))
    written = perf_counter()
    candidates = lookup(identities, wanted[wanted > 0])
    g = np.searchsorted(grid.off, candidates, side="right") - 1
    visible = candidates[
        (candidates < grid.off[g] + grid.reps[g]) & ((flags[candidates] & isomers.RADICAL) == 0)
    ]
    looked = perf_counter()
    out = {}
    for j, (case, group) in enumerate(zip(cases, groups, strict=True)):
        line = forward(visible, identities, flags, grid, columns, set(banned[case["role"]]), case, group)
        for source in line.pop("sources"):
            cell = out.setdefault(source, {})
            for k, v in line.items():
                cell[k] = cell.get(k, 0) + int(v)
        if j % 32 == 0:
            cache.release_random()
    require(set(out) == {"history", "prospective", "np", "e180", "gnps", "massbank", "enveda-180"}, "sources")
    finished = perf_counter()
    return dict(
        oracle=True,
        aggregate_only=True,
        allow_promotion=False,
        ceiling=PIN,
        grade=ceiling.GRADE,
        script=io.digest(__file__),
        grammar=io.digest(lt.__file__),
        physical=int(grid.off[-1]),
        wanted=int(len(wanted)),
        candidates=len(candidates),
        representative=len(visible),
        counts=out,
        wall_s=np.diff([started, loaded, written, looked, finished]).tolist(),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = run()
    result.update(scope=scope.report(), process=usage.process())
    ROOT.mkdir(exist_ok=True)
    io.stamp(ROOT / "aggregate.json", result)
    print(result)
