"""Structural reach of a blind connected repair policy, on frozen masked W1 proposals only.

Run as python -m scripts.discovery.frontier_repair under cpujob. The proposer sees
only archived ranked drawings. The grader asks whether a target decomposition
was available, never which target to give the proposer. No synthetic score.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from numba import njit

from casmi.chem import ELEMENT_INDEX, ELEMENTS, formula_vector, parse_formula
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.structure.certify import certificate, csr_of
from casmi.structure.graph import graph_cache
from casmi.usage import process
from scripts.discovery.writer_complement import REACH, SOURCES
from scripts.discovery.writer_uniform import bind
from scripts.v33.masked_policy import population

RELEASE = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"
DATA = Path("data")


@njit(cache=True)
def _component(start, off, nbr, edge, cut, second, seen, queue):
    """Breadth-first component of the graph after deleting one or two edges."""
    seen[start] = True
    queue[0] = start
    size = 1
    i = 0
    while i < size:
        v = queue[i]
        i += 1
        for j in range(off[v], off[v + 1]):
            w = nbr[j]
            if not seen[w] and edge[j] != cut and edge[j] != second:
                seen[w] = True
                queue[size] = w
                size += 1
    return size


@njit(cache=True, inline="always")
def _atom_label(atom, hs):
    return int(atom[0]) + ((16 + int(atom[3])) << 8) + (hs << 16) + (int(atom[4]) << 24)


@njit(cache=True)
def _part(vertices, atoms, ends, kinds, capped, exact):
    """Canonical labelled certificates of an induced piece and its element graph."""
    n = len(vertices)
    index = np.full(len(atoms), -1, np.int64)
    element = np.empty(n, np.int64)
    label = np.empty(n, np.int64)
    sites = 0
    for i in range(n):
        v = vertices[i]
        index[v] = i
        element[i] = atoms[v, 0]
        if exact:
            hs = int(atoms[v, 2]) + capped[v]
            sites += int(hs > 0)
            label[i] = _atom_label(atoms[v], hs)

    local = np.empty((len(ends), 2), np.int64)
    orders = np.empty(len(ends), np.int64)
    count = 0
    for i in range(len(ends)):
        a, b = index[ends[i, 0]], index[ends[i, 1]]
        if a >= 0 and b >= 0:
            local[count, 0], local[count, 1] = a, b
            orders[count] = kinds[i]
            count += 1
    off, nbr, bond = csr_of(n, local[:count], orders[:count])
    full = np.empty(0, np.int64)
    if exact:
        full = certificate(label, off, nbr, bond)
        if not len(full):
            raise ValueError("refused labelled certificate")
    skeleton = certificate(element, off, nbr, np.ones(len(bond), np.int64))
    if not len(skeleton):
        raise ValueError("refused skeleton certificate")
    return full.astype(np.int32), skeleton.astype(np.int32), sites


@njit(cache=True)
def _separations(atoms, ends, kinds, ring):
    """The only minimal two-edge separators consist of two non-bridges.

    In a connected molecule a bridge is precisely an edge outside all rings.
    For a pair of ring bonds, disconnecting the endpoints of either therefore
    implies exactly two connected induced subgraphs, with both edges crossing.
    """
    n, m = len(atoms), len(ends)
    off, nbr, edges = csr_of(n, ends, np.arange(m))
    seen = np.zeros(n, np.bool_)
    queue = np.empty(n, np.int64)
    capped = np.empty(n, np.int64)
    if _component(0, off, nbr, edges, -1, -1, seen, queue) != n:
        raise ValueError("disconnected drawing")
    result = []
    for i in range(m):
        a, b = ends[i]
        for j in range(i, m if ring[i] else i + 1):
            if ring[i] and (i == j or not ring[j]):
                continue
            seen.fill(False)
            left = _component(a, off, nbr, edges, i, j, seen, queue)
            if seen[b]:
                continue
            right = _component(b, off, nbr, edges, i, j, seen, queue[left:])
            if left + right != n:
                raise ValueError("invalid separator")
            first = int(kinds[i])
            second = 0 if i == j else int(kinds[j])
            capped.fill(0)
            capped[a], capped[b] = first, first
            if i != j:
                capped[ends[j, 0]] += second
                capped[ends[j, 1]] += second
            exact = max(first, second) <= 2
            x, sx, u = _part(queue[:left], atoms, ends, kinds, capped, exact)
            y, sy, v = _part(queue[left:], atoms, ends, kinds, capped, exact)
            order = min(first, second) * 10 + max(first, second)
            result.append((order, x, y, sx, sy, u * v if order == 1 else 0))
    return result


class Cut(NamedTuple):
    order: int  # 1, 2, 11, 12 or 22. Other bond types enter only the skeleton bound.
    x: bytes
    y: bytes
    sx: bytes
    sy: bytes
    sites: int


class Drawing(NamedTuple):
    size: int
    formula: bytes
    cuts: list[Cut]


def drawing(atoms, ends, feats):
    require(0 < len(atoms) <= 128, "unsupported drawing")
    counts = np.bincount(atoms[:, 0], minlength=len(ELEMENTS)).astype(np.int16)
    counts[ELEMENT_INDEX["H"]] += int(atoms[:, 2].sum())
    cuts = [
        Cut(k, a.tobytes(), b.tobytes(), sa.tobytes(), sb.tobytes(), sites)
        for k, a, b, sa, sb, sites in _separations(
            np.ascontiguousarray(atoms),
            np.ascontiguousarray(ends),
            np.ascontiguousarray(feats[:, 0]),
            np.ascontiguousarray(feats[:, 2]),
        )
    ]
    return Drawing(len(atoms), counts.tobytes(), cuts)


def graph_arrays(smiles):
    """One lookup per distinct drawing. Only the shared drawn store may parse a new SMILES."""
    store = graph_cache()
    unique = sorted(set(smiles))
    rows = store.rows(pl.Series(unique, dtype=pl.String), workers=1)
    require(len(rows) == len(unique) and np.all(rows >= 0), "unavailable drawn store")
    col = store.columns()
    result = {}
    for s, r in zip(unique, rows, strict=True):
        require(col["status"][r] == 0, "unusable drawn record")
        a = slice(*col["atom_off"][r : r + 2])
        b = slice(*col["bond_off"][r : r + 2])
        result[s] = col["atom"][a], col["bond"][b], col["bond_feat"][b]
    return result


def size(part):
    return int.from_bytes(part[:4], byteorder="little")


class Start(NamedTuple):
    key: str
    rank: int
    smiles: str


@dataclass
class Frontier:
    keys: set[str]
    formulas: set[bytes]
    exact: dict[bytes, set[tuple[int, bytes]]]
    skeletons: set[bytes]
    selected: set[bytes]
    branches: int


def propose(starts: list[Start], graphs: dict[str, Drawing]) -> Frontier:
    """Freeze a hole policy without labels. One reciprocal rank vote per key per core."""
    formulas, skeletons = set(), set()
    exact = defaultdict(set)
    votes = defaultdict(dict)
    keys = set()
    branches = 0
    seen = set()
    for key, rank, smiles in starts:
        g = graphs[smiles]
        keys.add(key)
        formulas.add(g.formula)
        for cut in g.cuts:
            skeletons.update((cut.sx, cut.sy))
            if not cut.x:
                continue
            if smiles not in seen:
                branches += cut.sites
            for part, other in ((cut.x, cut.y), (cut.y, cut.x)):
                exact[part].add((cut.order, other))
                if size(part) >= size(other):
                    votes[part][key] = max(votes[part].get(key, 0.0), 1 / rank)
        seen.add(smiles)
    ranked = sorted(votes, key=lambda p: (-sum(votes[p].values()), -size(p), p))
    return Frontier(keys, formulas, dict(exact), skeletons, set(ranked[:8]), branches)


def judge(frontier: Frontier, target: Drawing):
    """Presence of a legal decomposition witness, independent of how a decoder would score the products."""
    same = bridge = both = False
    half = three = selected = selected_three = False
    relaxed_half = relaxed_three = False
    changes = set()
    for cut in target.cuts:
        for skel in (cut.sx, cut.sy):
            if skel in frontier.skeletons:
                relaxed_half |= size(skel) * 2 >= target.size
                relaxed_three |= size(skel) * 4 >= target.size * 3
        if not cut.x:
            continue
        for core, replacement in ((cut.x, cut.y), (cut.y, cut.x)):
            if size(core) < size(replacement) or core not in frontier.exact:
                continue
            options = frontier.exact[core]
            half = True
            large = size(core) * 4 >= target.size * 3
            three |= large
            selected |= core in frontier.selected
            selected_three |= large and core in frontier.selected
            both |= replacement in frontier.exact
            if (cut.order, replacement) in options:
                same = True
                bridge |= cut.order == 1
            changes.update((old_order, old, cut.order, replacement) for old_order, old in options)
    return {
        "same_single": bridge,
        "same": same,
        "both": both,
        "core75": three,
        "core50": half,
        "eight75": selected_three,
        "eight50": selected,
        "skeleton75": relaxed_three,
        "skeleton50": relaxed_half,
        "start_formula": target.formula in frontier.formulas,
        "branches": frontier.branches,
    }, changes


def census():
    """Load the frozen archives and rank the projected fields, with no label access by the policy."""
    panel = population(DATA).with_row_index("qid_raw")
    writer, _, routes = bind(RELEASE, panel)
    mask = panel.filter("masked_c3")
    bind_ids = mask.select("uid", "id", "qid_raw")
    base = (
        pl.scan_parquet(checked(DATA / (REACH + "v32_rows.parquet"), SOURCES[REACH + "v32_rows.parquet"]))
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .select("uid", "mk", "smiles", "score")
        .join(bind_ids.select("uid").lazy(), on="uid", how="semi")
        .collect()
        .sort(["uid", "score", "mk", "smiles"], descending=[False, True, False, False])
        .unique(["uid", "mk"], keep="first", maintain_order=True)
        .with_columns(rank=pl.col("mk").cum_count().over("uid"))
    )
    require(base["score"].is_finite().all() and not base["score"].null_count(), "missing v32 score")
    issued = writer.rename({"metric_key": "mk"}).join(
        bind_ids, left_on="molecule_id", right_on="id", how="inner", validate="m:1"
    )
    slates = {}
    for name, rows in (("v32", base), ("v5", issued)):
        keys, starts = defaultdict(set), defaultdict(list)
        for uid, key, rank, smiles in (
            rows.sort("uid", "rank").select("uid", "mk", "rank", "smiles").iter_rows()
        ):
            require(key and smiles and rank == 1 + len(keys[uid]), "bad ranked row")
            keys[uid].add(key)
            if rank <= 16:
                starts[uid].append(Start(key, rank, smiles))
        slates[name] = keys, starts
    menus = defaultdict(set)
    for i, formula in routes.select("qid", "formula").iter_rows():
        menus[panel["uid"][i]].add(formula_vector(parse_formula(formula)).tobytes())
    return mask.select("uid", "family", "truth_key", "smiles"), slates, menus


def aggregate(records, witnesses):
    counts = Counter()
    branch = []
    for family, values, changes in records:
        counts.update({name: int(ok) for name, ok in values.items() if name != "branches"})
        counts["shared"] += int(any(witnesses[c] - {family} for c in changes))
        branch.append(values["branches"])
    if not records:
        return {"n": 0}
    return {
        "n": len(records),
        "families": len(set(row[0] for row in records)),
        **counts,
        "single_site_pairs_p50_p90": np.percentile(branch, [50, 90]).tolist(),
    }


def evaluate(mask, slates, menus, graphs):
    labels = defaultdict(set)
    summaries = defaultdict(list)
    reach = Counter()
    for uid, family, truth, smiles in mask.iter_rows():
        offers = {name: starts[uid] for name, (_, starts) in slates.items()}
        hit = {name: truth in keys[uid] for name, (keys, _) in slates.items()}
        right = {name: any(s.key == truth for s in starts[:1]) for name, starts in offers.items()}
        target = graphs[smiles]
        reach.update(hit)
        reach.update({"first_" + name: ok for name, ok in right.items()})
        reach["union"] += any(hit.values())
        reach["either_first"] += any(right.values())
        reach["in_menu"] += target.formula in menus[uid]
        for name in ("v32", "v5", "both"):
            reached = any(hit.values()) if name == "both" else hit[name]
            top = any(right.values()) if name == "both" else right[name]
            for k in (1, 4, 16):
                starts = [s for arm, rows in offers.items() if name in (arm, "both") for s in rows[:k]]
                frontier = propose(starts, graphs)
                # Use all prefixes as issued, including any correct answers. No truth-conditioned redraws.
                if reached and (top or k != 1):
                    continue
                require(truth not in frontier.keys, "unexpected correct start")
                diagnostic, edits = judge(frontier, target)
                diagnostic["v5_menu"] = target.formula in menus[uid]
                diagnostic["menu_core50"] = diagnostic["v5_menu"] and diagnostic["core50"]
                cell = "rank" if reached else "absent"
                summaries[f"{name}_{cell}_k{k}"].append((family, diagnostic, edits))
                if name != "both" and k == 1:
                    for change in edits:
                        labels[change].add(family)
    require((reach["v32"], reach["v5"], reach["union"]) == (193, 204, 225), "archive mismatch")
    print(json.dumps(dict(reach), sort_keys=True))
    for arm in sorted(summaries):
        print(arm, json.dumps(aggregate(summaries[arm], labels)))


def main():
    mask, slates, menus = census()
    smiles = [s.smiles for _, starts in slates.values() for query in starts.values() for s in query]
    print("frozen starts", len(smiles), "queries", len(mask), process(), flush=True)
    graphs = {s: drawing(*arrays) for s, arrays in graph_arrays(smiles + mask["smiles"].to_list()).items()}
    print(
        "distinct drawings",
        len(graphs),
        "splits",
        sum(len(g.cuts) for g in graphs.values()),
        process(),
        flush=True,
    )
    evaluate(mask, slates, menus, graphs)
    print(process())


if __name__ == "__main__":
    main()
