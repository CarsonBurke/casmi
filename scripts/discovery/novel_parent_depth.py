"""Isolated, aggregate-only measured rank analysis on the previously exposed development grade."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from casmi import cache, usage
from casmi.compile_cache import grant
from casmi.e2s import isomers
from casmi.eval.transfer import checked
from casmi.inverse import local_parent as chemistry
from casmi.structure.digests import DigestStore
from scripts.discovery import inverse_writer as io
from scripts.discovery import novel_parent_grade as grade
from scripts.discovery import novel_parent_select as selected
from scripts.discovery import novel_witness as witness
from scripts.discovery import rel_completion_raw_shift_grade as shifted
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_novel_parent_depth_20261212")
PARENT = "14796c7df144d50f3b36dd323cae58387f108c642bb54d20bd6f1890db2e351c"
SHIFT = "69575d266f7ded5c9df03d9f6d250b53935a39e3b3bf403cbae7347f9b3908ff"
ORACLE = "d46bb503039eef51814829f31cb05971bbfd4ea1ff16829e7d7239102e19cf56"
DEPTHS = (16, 32, 64, 128, 256, 512, 1024, 4096)


def admitted(groups, data, columns, known):
    """Match exact parent certificates only on each role's signed permitted roster."""
    bank = DigestStore()
    bank.check()
    result = {}
    for role, rows in data.items():
        wanted = np.unique(
            np.concatenate(
                [
                    item[2]
                    for case, item in zip(known, groups, strict=True)
                    if case["role"] == role and item is not None
                ]
            )
        )
        identities = bank.identity[rows["sid"]]
        present = np.asarray(witness.lookup(identities, wanted[wanted > 0]), np.int64)
        lookup = {}
        for address in present:
            sid = rows["sid"][address]
            if columns["status"][sid]:
                continue
            parent = witness.edits.inputs(io.graph_arrays(columns, sid))
            code = chemistry.law.code(*parent)
            lookup.setdefault(identities[address], []).append((sid, code))
        result[role] = lookup
    return result


def permitted(known, group):
    physical = set()
    if group is None:
        return physical
    _, rows, keys, rules = group
    for j, k in enumerate(keys):
        for sid, code in known.get(k, ()):
            if np.array_equal(code, rows[j, : rows[j, -1]]):
                physical.add((int(sid), int(chemistry.INDEX.ravel()[rules[j]])))
    return physical


def shift_arms(meta):
    report = read_receipt(shifted.ROOT / "grade.json", SHIFT)
    arms = []
    with np.load(checked(shifted.ROOT / "grade.npz", report["sha"]), allow_pickle=False) as f:
        for role in grade.supply.ROLES:
            require(io.sha(f[role + "_owners"]) == meta["roles"][role]["roster"], "H shift owner mismatch")
            arms.append(
                np.column_stack(
                    [f[role + "_distinct"].any(1), f[role + "_screen"][:, 0], f[role + "_completion"].any(1)]
                )
            )
    return np.concatenate(arms)


def ranks(rows, ptr, ab, scores, flags, grid, rivals):
    """First/second order stats only within the exact signed query and deterministic tie order."""
    a, b = ab
    widths = np.diff(ptr[a : b + 1])
    route = np.repeat(np.arange(a, b), widths)
    origin = rows["off"][rows["parent"][a:b]] - ptr[a:b] + ptr[a]
    sid = rows["sid"][np.arange(len(route)) + np.repeat(origin, widths)]
    shift = rows["shift"][route]
    potential = np.array([s * len(chemistry.SHIFT) + t for s, t in rivals], np.int64)
    pair = sid.astype(np.int64) * len(chemistry.SHIFT) + shift
    good = np.flatnonzero(np.isin(pair, potential, kind="sort"))
    out = Counter()
    if not len(good):
        return out
    require(len(np.unique(sid[good])) == len(good), "repeated physical parent")
    value = scores[ptr[a] : ptr[b]]
    weighted = value + rows["evidence"][route]
    natural = (flags[sid] & (isomers.COCONUT | isomers.LOTUS)) != 0
    formula = (
        grid.formula[rows["groups"][rows["parent"][a:b]]].astype(np.int16)
        + chemistry.DELTA[rows["shift"][a:b]]
    )
    correct = (formula == formula[route[good[0]] - a]).all(1)
    require(correct[route[good] - a].all(), "different implied compositions")
    same = correct[route - a]
    out["routed"] = 1
    out["routed_two"] = len(good) >= 2
    out["routed_five"] = len(good) >= 5
    out["routed_np"] = natural[good].any()
    for name, x in (("measured", weighted), ("structure", value), ("known", np.where(same, value, -np.inf))):
        order = np.argsort(-x, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(1, len(order) + 1)
        first_two = np.sort(rank[good])[:2]
        for k in DEPTHS:
            out[f"{name}_{k}"] = first_two[0] <= k
            if len(first_two) > 1:
                out[f"{name}_pair_{k}"] = first_two[1] <= k
        if name != "measured":
            continue
        np_count = np.r_[0, natural[order].cumsum()]
        np_rank = np_count[rank[good]]
        for k in DEPTHS:
            extra = natural[good] & (np_rank <= np_count[min(k, len(order))] + k // 2)
            selected = (rank[good] <= k) | extra
            out[f"beam_{k}"] = selected.any()
            out[f"beam_pair_{k}"] = selected.sum() >= 2
            out[f"np_{k}"] = (natural[good] & (np_rank <= k)).any()
            out[f"np_pair_{k}"] = (natural[good] & (np_rank <= k)).sum() >= 2
    return out


def run():
    before = perf_counter()
    _, actual = grade.load(PARENT)
    oracle = read_receipt(witness.ROOT / "aggregate.json", ORACLE)
    meta, data, tape = selected.prices.load(selected.PIN)
    shifts = shift_arms(meta)
    columns = witness.ion_bridge_graph.columns()
    banned, cases, targets = witness.target_graphs(columns)
    grid = witness.observed_search.catalogue()
    _, flags = selected.inputs.public()
    loaded = perf_counter()
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        groups = list(pool.map(witness.reverse, targets))
    validated = admitted(groups, data, columns, cases)
    fitted = perf_counter()
    begin = start = 0
    layout = {}
    for role in grade.supply.ROLES:
        info = meta["roles"][role]
        require(io.sha(banned[role]) == info["mask"], "mask changed")
        stop = begin + info["cost"]
        price = tape[begin:stop]
        spans = np.searchsorted(data[role]["owner"], np.arange(info["n"] + 1))
        ptr = np.r_[0, np.diff(data[role]["off"])[data[role]["parent"]].cumsum()]
        require(len(price) == ptr[-1], "price length mismatch")
        layout[role] = (price, spans, ptr, start)
        begin = stop
        start += info["n"]
    out = {}
    for j, (case, group) in enumerate(zip(cases, groups, strict=True)):
        role, q = case["role"], case["case"]
        price, spans, ptr, offset = layout[role]
        i = q - offset
        rivals = permitted(validated[role], group)
        counts = ranks(data[role], ptr, spans[i : i + 2], price, flags, grid, rivals)
        eligible = len(rivals) > 0
        fresh = bool(actual["support_fresh"][q])
        prior = bool(actual["support_prior"][q])
        h, screen, complement = map(bool, shifts[q])
        counts.update(
            n=1,
            curated=eligible,
            actual=fresh,
            prior=prior,
            h=h,
            screen=screen,
            h_and_fresh=h and fresh,
            extra_vs_h=fresh and not h,
            extra_vs_both=fresh and not h and not prior,
            extra_vs_screen=fresh and not screen and not prior,
            extra_vs_distinct=fresh and not h and not complement,
            extra_vs_beam=fresh and not counts["beam_16"],
            missing_from_beam=counts["beam_16"] and not fresh,
            linked=prior or fresh or h,
            full_bound=counts["routed"] and not prior and not h,
            bound_128=counts["beam_128"] and not prior and not h,
            bound_512=counts["beam_512"] and not prior and not h,
        )
        for subset in (role, case["source"]):
            totals = out.setdefault(subset, Counter())
            totals.update({name: int(x) for name, x in counts.items()})
        if j % 32 == 0:
            cache.release_random()
    for source, row in out.items():
        require(row["curated"] == oracle["counts"][source]["curated"], "different curated ceiling")
        print(
            source,
            {
                key: row[key]
                for key in (
                    "n",
                    "curated",
                    "routed",
                    "beam_16",
                    "actual",
                    "beam_128",
                    "beam_pair_128",
                    "beam_512",
                    "beam_pair_512",
                    "extra_vs_both",
                    "extra_vs_screen",
                    "bound_512",
                )
            },
        )
    return dict(
        aggregate_only=True,
        oracle=True,
        allow_promotion=False,
        parent=PARENT,
        physical=selected.PIN,
        shift=SHIFT,
        oracle_reference=ORACLE,
        operator=io.digest(__file__),
        counts=out,
        load_s=loaded - before,
        verify_s=fitted - loaded,
        rank_s=perf_counter() - fitted,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = run()
    report.update(scope=scope.report(), process=usage.process())
    ROOT.mkdir(exist_ok=True)
    print({k: v for k, v in report.items() if k != "counts"})
    io.stamp(ROOT / "aggregate.json", report)
