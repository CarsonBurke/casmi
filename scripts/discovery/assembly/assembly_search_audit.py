"""Post-lock inverse search. Enumerate only routes compatible with the exact answer skeleton."""

from __future__ import annotations

import json
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit

from casmi import receipt, usage
from casmi.chem import keys_sharing
from casmi.compile_cache import grant
from scripts.discovery.assembly_search import Search, boosted, mixed_routes
from scripts.discovery.assembly_search_index import restrict, sparse
from scripts.discovery.assembly_search_judge import ISSUED, ROOT, locked, masks
from scripts.discovery.assembly_search_run import DEST, postings
from scripts.discovery.cross_source_index import SITES
from scripts.discovery.cross_source_judge import exact, first, policy, read
from scripts.discovery.cross_source_judge import locked as pure_lock
from scripts.discovery.cross_source_judge import postings as terminals
from scripts.discovery.cross_source_mixed_index import DIRECT
from scripts.discovery.cross_source_mixed_judge import Witness, projection
from scripts.discovery.cross_source_mixed_run import expanded
from scripts.discovery.cross_source_search import evaluate, internal_evidence, ion_axis
from scripts.discovery.far_panel_replay import inputs, load
from scripts.discovery.far_proposer import INDEX_SHA, centroids, donor_cosines, product
from scripts.discovery.far_proposer_contacts import incidences, subset
from scripts.discovery.far_proposer_grammar import BASE, cuts, drawings, load_index, require, sha
from scripts.discovery.far_proposer_stress import eligible, partner, project_signal
from scripts.discovery.parent_rank import rescore
from scripts.discovery.parent_rank_run import model_index, models, signal
from scripts.discovery.ring_assembly import ring_product
from scripts.discovery.ring_assembly_bound import RingBound, legal
from scripts.discovery.ring_assembly_search import _positions, secondary

GRADE = "43b29b8150a04cec730aec4327a851ed357af9a38527a456ad87aec74453a6af"
ROUTES = ("bridge", "ring", "mixed", "pure")
FIELDS = (*ROUTES, "new_bridge", "new_mixed")
NONE = np.iinfo(np.int64).max


def local(mask):
    """Invert the exact physical subset. A removed drawing is never mapped to a surviving row."""
    return np.where(mask, np.cumsum(mask, dtype=np.int64) - 1, -1)


def unrestricted_mixed(witness, flags, splits):
    """Topology only. The original, independent judge checks mass windows and all legal witnesses."""
    for split in splits:
        for k in (0, 1):
            (left, other), (right, partner_atom) = split[k], split[1 - k]
            if not (
                (partner_atom in (2, 3) and other in (0, 4, 5)) or (partner_atom == 0 and other in (2, 3))
            ):
                continue
            for j in witness.s.get(left[1].tobytes(), ()):
                near = witness.seen[j]
                excluded = near >= 0 and flags[near] & DIRECT
                for i in witness.m.get(right[1].tobytes(), ()):
                    if flags[i] and not (excluded and flags[i] & DIRECT):
                        yield i, j


def atom_count(raw):
    return int(np.frombuffer(raw, np.uint32)[0])


def unrestricted_pure(spec, ends, widths, splits, size):
    choices = [
        set(idx for split in splits for part, _ in split for idx in index.get(part[1].tobytes(), ()))
        for index in ends
    ]
    for a in choices[0]:
        left = atom_count(spec.left[a])
        for b in choices[1]:
            for link in widths.get(size - left - atom_count(spec.right[b]), ()):
                yield (link * len(spec.left) + a) * len(spec.right) + b


def witnesses(panel, groups, table, extra, bits, matrix, spec, tables, actions, arms):
    """Local IDs reconstructed independently from each global dictionary and its owner mask."""
    mixed = Witness(extra, tables)
    measured = RingBound(table)
    owner, part = incidences(table)
    starts = np.flatnonzero(np.r_[True, np.diff(part) != 0])
    all_masks, assignment = np.unique(matrix, axis=0, return_inverse=True)
    flags, fold = projection(extra, bits, matrix)
    require(np.array_equal(fold, assignment), "assignment mismatch")
    base_map = [local(np.logical_or.reduceat(keep[owner], starts)) for keep in all_masks]
    mix_map = [local(active != 0) for active in flags]
    ends = terminals(tables)
    widths = defaultdict(list)
    widths[0].append(0)
    for k, link in enumerate(tables[2]["drawing"], 1):
        widths[atom_count(link)].append(k)
    pure, _ = exact(groups, panel, spec, tables, arms["query"]["legal"], actions)
    candidates = []
    for q, (scans, graph) in enumerate(zip(groups, drawings(panel["smiles"]), strict=True)):
        centres = centroids(scans)
        f = assignment[q]
        mapping = base_map[f]
        size = int(mapping.max()) + 1
        for a, b in measured.bridge(graph):
            if mapping[a] >= 0 and mapping[b] >= 0:
                code = int(mapping[a]) * size + int(mapping[b])
                smi = product(measured.parts[a], measured.parts[b])
                candidates.append((q, "bridge", code, legal(measured.mass, a, b, centres), smi))
        for (a, x), (b, y) in measured.ring(graph):
            if mapping[a] >= 0 and mapping[b] >= 0:
                pair = int(mapping[a]) * size + int(mapping[b])
                code = (pair << 24) | (x << 12) | y
                smi = ring_product(measured.parts[a], x, measured.parts[b], y)
                candidates.append((q, "ring", code, legal(measured.ring_mass, a, b, centres), smi))
        splits = list(cuts(graph, judge=True))
        _, legal_mixed = mixed.check(flags[f], splits, centres)
        possible = set(unrestricted_mixed(mixed, flags[f], splits))
        require(set(legal_mixed) <= possible, "missing matched route")
        for i, j in possible:
            code = int(mix_map[f][i]) * len(mixed.synthetic) + j
            smi = product(mixed.opened[i], mixed.synthetic[j])
            candidates.append((q, "mixed", code, (i, j) in legal_mixed, smi))
        for code in unrestricted_pure(spec, ends, widths, splits, len(graph[0])):
            candidates.append((q, "pure", code, code in pure[q], spec.write(code)))
    truth = panel["truth_key"].to_numpy().astype("S14")
    keys = keys_sharing(
        [v[-1] for v in candidates],
        panel["smiles"].to_list(),
        workers=grant(),
        groups=np.asarray([v[0] for v in candidates]),
        target_groups=np.arange(len(panel)),
    )
    matched = {role: [set() for _ in range(len(panel))] for role in ROUTES}
    possible = {role: np.zeros(len(panel), bool) for role in ROUTES}
    for (q, role, code, admitted, _), key in zip(candidates, keys, strict=True):
        if key and key == truth[q]:
            possible[role][q] = True
            if admitted:
                matched[role][q].add(code)
    counts = [sum(map(bool, matches)) for matches in matched.values()]
    print("topology-compatible routes", len(candidates), "matched", counts, usage.process(), flush=True)
    require(matched["pure"] == pure and counts == [89, 31, 78, 36], "support drift")
    return matched, possible, flags


def rank(scores, ids, winners):
    """Exact one-based rank before graph coalescing, counting ties by route ID."""
    hit = np.flatnonzero(np.isin(ids, list(winners)))
    require(set(ids[hit]) == winners, "missing route inside legal window")
    score = np.max(scores[hit])
    code = np.min(ids[hit[scores[hit] == score]])
    return int(1 + (scores > score).sum() + ((scores == score) & (ids < code)).sum())


@njit(cache=True)
def before_ring(scores, pairs, size, off, points, cut, first_code):
    count = 0
    for i, pair in enumerate(pairs):
        if scores[i] < cut:
            continue
        a, b = divmod(pair, size)
        for ia in range(off[a], off[a + 1]):
            x, left, atom = points[ia]
            for ib in range(off[b], off[b + 1]):
                y, right, other = points[ib]
                if left + right:
                    length = left + right + 2
                    penalty = 0.75 * max(5 - length, length - 6, 0) + 2 * (atom != 0 and other != 0)
                    score = scores[i] - penalty
                    code = (pair << 24) | (x << 12) | y
                    if score > cut or (score == cut and code < first_code):
                        count += 1
    return count


def site_index(all_parts, active):
    """Compact numerical view of exactly the site's graph distance, label and position."""
    points = []
    sizes = np.zeros(len(all_parts), np.int64)
    for i in np.flatnonzero(active):
        allowed = _positions(all_parts[i])
        sizes[i] = len(allowed)
        points.extend(allowed)
    return np.r_[0, np.cumsum(sizes)], np.asarray(points, dtype=np.int64)


def rank_ring(scores, pairs, parts, winners):
    top = []
    n = len(parts)
    for code in winners:
        pair = code >> 24
        i, j = divmod(pair, n)
        cost = next(v for x, y, v in secondary(parts[i], parts[j]) if (x << 12 | y) == (code & 0xFFFFFF))
        loc = np.flatnonzero(pairs == pair)
        require(len(loc) == 1, "unknown ring")
        top.append((-float(scores[loc[0]]) + cost, code))
    negative, code = min(top)
    selected = pairs[scores >= -negative]
    active = np.zeros(n, bool)
    active[selected // n] = True
    active[selected % n] = True
    off, points = site_index(parts, active)
    return 1 + before_ring(scores, pairs, n, off, points, -negative, code)


def raw_ranks(groups, table, extra, bits, matrix, spec, tables, wins, flags, frozen):
    source = signal()
    weights, masks = models()
    reverse = postings()
    contacts = partner()
    proof = json.loads((DEST / "issue.json").read_bytes())
    roster, fold = np.unique(matrix, axis=0, return_inverse=True)
    raw = {k: np.full(len(groups), NONE, np.int64) for k in FIELDS}
    with np.load(SITES) as archive:
        profiles = {k: archive[k] for k in archive}
    for idx, keep in enumerate(roster):
        active = [q for q in np.flatnonzero(fold == idx) if any(wins[k][q] for k in ROUTES)]
        if not active:
            continue
        controller = Search(
            subset(table, contacts, keep),
            subset(extra, bits, keep),
            tables,
            profiles,
            restrict(reverse, flags[idx] != 0),
            weights[model_index(masks, keep)],
        )
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp) / "signal.npz"
            project_signal(*source, keep, path)
            require(sha(path) == proof["groups"][idx]["fit"]["signal.npz"], "signal drift")
            import polars as pl

            cosine = donor_cosines(pl.concat([groups[q] for q in active]), path)
        base, mix = controller.bank, controller.mix
        for q, sim in zip(active, cosine, strict=True):
            x, y = ion_axis(groups[q])
            evidence = base.query(groups[q], sim)
            bonus = sparse(*controller.reverse, len(mix.mass), x, y)
            if wins["bridge"][q]:
                space = base.space(evidence, False)
                b = rescore(space, controller.weights)
                require(len(b) == frozen["bridge"][q], "bridge count")
                edited = boosted(b, space.pairs, len(base.mass), bonus[controller.existing], True)
                raw["bridge"][q] = rank(b, space.pairs, wins["bridge"][q])
                raw["new_bridge"][q] = rank(edited, space.pairs, wins["bridge"][q])
            if wins["ring"][q]:
                space = base.space(evidence, True)
                r = rescore(space, controller.weights)
                require(len(r) == frozen["ring"][q], "ring count")
                raw["ring"][q] = rank_ring(r, space.pairs, base.drawings, wins["ring"][q])
            if wins["mixed"][q]:
                m, ids = mixed_routes(mix, evidence[0], x, y, sim)
                require(len(m) == frozen["mixed"][q], "mixed count")
                edited = boosted(m, ids, len(mix.primitive), bonus, False)
                raw["mixed"][q] = rank(m, ids, wins["mixed"][q])
                raw["new_mixed"][q] = rank(edited, ids, wins["mixed"][q])
            if wins["pure"][q]:
                ids = spec.legal(evidence[0])
                side = [
                    internal_evidence(grid, x, y, w, loc, off) - cost
                    for (grid, w, loc, off), cost in zip(
                        spec.sites, (spec.left_penalty, spec.right_penalty), strict=True
                    )
                ]
                values = evaluate(
                    ids, evidence[0], x, y, spec.acid, spec.base, spec.link, *side, spec.link_penalty
                )
                raw["pure"][q] = rank(values, ids, wins["pure"][q])
    return raw


def profile(hits, mask):
    edges = (0, 5, 25, 128, 512, 2048, NONE - 1)
    return [
        int(((hits > lo) & (hits <= hi) & mask).sum()) for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    ]


def diagnostics(frame, prior, actions, wins, possible, raw, panel):
    from scripts.discovery.assembly_search import weave
    from scripts.discovery.assembly_union_judge import paid

    traces = {k: frame["codes_" + k].to_list() for k in FIELDS if k != "pure"}
    traces["pure"] = actions["query"]["ids"]
    ranks = {}
    for k, rows in traces.items():
        code = first(rows, wins[k.removeprefix("new_")])
        ranks[k] = np.where(code, code, NONE)
        prefix = 32 if k == "ring" else 512 if k == "pure" else 128
        require(np.all((ranks[k] <= raw[k]) | (raw[k] > prefix)), f"unexplained truncation {k}")
        if k == "pure":
            require(np.all((ranks[k] == raw[k]) | (raw[k] > prefix)), "pure ordering mismatch")

    def woven(k):
        ranks = []
        for q, rows in enumerate(traces[k]):
            full = weave(
                [b in wins["bridge"][q] for b in rows], [r in wins["ring"][q] for r in traces["ring"][q]]
            )
            ranks.append(full.index(True) + 1 if any(full) else NONE)
        return np.array(ranks)

    ranks["parent"] = woven("bridge")
    ranks["new_parent"] = woven("new_bridge")
    # Only 25-position listed candidates require a metric lookup; traces never materialize a deep product.
    lists = {k: frame[k].to_list() for k in (*FIELDS, "parent", "new_parent", "graph128", "distal")}
    lists["site"] = prior["query"]["site"]
    names = [sorted({v for rows in lists.values() for v in rows[q] if v}) for q in range(len(panel))]
    ids = np.repeat(np.arange(len(panel)), list(map(len, names)))
    values = [v for row in names for v in row]
    keys = keys_sharing(
        values, panel["smiles"].to_list(), workers=grant(), groups=ids, target_groups=np.arange(len(panel))
    )
    truth = panel["truth_key"].to_numpy().astype("S14")
    good = [set() for _ in panel["smiles"]]
    for i, name, key in zip(ids, values, keys, strict=True):
        if key and key == truth[i]:
            good[i].add(name)
    rr = {k: paid(rows, good)[0] for k, rows in lists.items()}
    for k, ranked in ranks.items():
        expected = np.where(ranked <= 25, 1 / ranked, 0)
        require(np.array_equal(expected, rr[k]), f"prefix witness mismatch {k}")
    logs = (rr["parent"] > 0) | (rr["pure"] > 0) | (rr["mixed"] > 0) | (rr["site"] > 0)
    available = np.minimum.reduce([raw[k] for k in ROUTES]) < NONE
    missing = available & ~logs
    require(available.sum() == 173 and missing.sum() == 73, "previous support drift")
    before = np.logical_or.reduce(list(possible.values()))
    old_deep = np.minimum.reduce([ranks[k] for k in ("parent", "mixed", "pure")]) <= 128
    new_deep = np.minimum.reduce([ranks[k] for k in ("new_parent", "new_mixed", "pure")]) <= 128
    either = old_deep | new_deep
    old25 = np.minimum.reduce([ranks[k] for k in ROUTES]) <= 25
    anydepth = np.minimum.reduce([ranks[k] for k in ROUTES]) <= 128
    original = np.minimum.reduce([raw[k] for k in ROUTES])
    revised = np.minimum.reduce([raw[k] for k in ("new_bridge", "new_mixed", "ring", "pure")])
    output = {}
    for pop, active in masks(panel).items():

        def n(mask, sel=active):
            return int((mask & sel).sum())

        failure = active & missing
        count = {
            "n": n(active),
            "before_mass": n(before),
            "after_mass": n(available),
            "mass_lost": n(before & ~available),
            "missing": n(missing),
            "old25": n(old25 & missing),
            "anydepth": n(anydepth & missing),
            "old_deep": n(old_deep & missing),
            "new_deep": n(new_deep & missing),
            "new_only": n(missing & ~old_deep & new_deep),
            "either_deep": n(either & missing),
            "no_deep": n(~either & missing),
            "fixed_depth128": n(old_deep),
            "changed_depth128": n(new_deep),
            "either_depth128": n(either),
            "only_control": n(logs & ~old_deep),
            "deep_to_25": n(missing & (rr["graph128"] > 0)),
            "distal_to_25": n(missing & (rr["distal"] > 0)),
            "old_raw_best": profile(original, failure),
            "new_raw_best": profile(revised, failure),
            "sources": {},
            "overlap": {},
        }
        for k in FIELDS:
            name = k.removeprefix("new_")
            count["sources"][k] = {
                "before": n(possible[name]),
                "available": n(raw[k] < NONE),
                "missing": n((raw[k] < NONE) & missing),
                "lost_mass": n(possible[name] & (raw[k] == NONE)),
                "raw_all": profile(raw[k], active),
                "raw_missing": profile(raw[k], failure),
                "prefix": profile(ranks[k], failure)[:3],
                "median_missing": float(np.median(raw[k][failure & (raw[k] < NONE)]))
                if n((raw[k] < NONE) & missing)
                else None,
            }
        for q in np.flatnonzero(failure):
            kinds = "+".join(k for k in ROUTES if raw[k][q] < NONE)
            count["overlap"][kinds] = count["overlap"].get(kinds, 0) + 1
        output[pop] = count
    return output


def main():
    scope = usage.Scope()
    frames, prior, release = locked()
    require(sha(ROOT / "grade.json") == GRADE, "changed base comparison")
    _, panel, _ = inputs(release["population"])
    raw = load("query/test.parquet")
    require(raw["molecule_id"].unique(maintain_order=True).equals(panel["opaque"]), "owner mismatch")
    groups = raw.partition_by("molecule_id", maintain_order=True)
    arms = pure_lock()
    actions = read(arms, len(panel))
    spec, tables = policy()
    table = load_index(BASE, INDEX_SHA)
    extra, bits = expanded()
    matrix = eligible(panel["opaque"], load("fit/owners.parquet")["molecule_id"])[0]["matched"]
    wins, possible, flags = witnesses(panel, groups, table, extra, bits, matrix, spec, tables, actions, arms)
    frame = frames["query"]
    frozen = {k: frame["n_" + k].to_numpy() for k in ROUTES}
    ranks = raw_ranks(groups, table, extra, bits, matrix, spec, tables, wins, flags, frozen)
    audit = diagnostics(frame, prior, actions, wins, possible, ranks, panel)
    result = {
        "issued": ISSUED,
        "grade": GRADE,
        "script": sha(Path(__file__)),
        "bounds": [5, 25, 128, 512, 2048, "inf"],
        "audit": audit,
        "process": usage.process(),
        "usage": scope.report(),
    }
    path = ROOT / "audit.json"
    receipt.write(path, result)
    print(sha(path), audit["all"], result["usage"], result["process"])


if __name__ == "__main__":
    main()
