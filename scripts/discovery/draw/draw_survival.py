"""Custody-only audit of two frozen 256-draw proposal arms.

All attempts are compared with the release *at their own route*. A draw can
witness both prefixes, but each has its own score cutoff. The only new chemistry
is a bounded, memoized check of otherwise unresolved answer opportunities.
No owner, generated spelling or score is written out.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import RDLogger

from casmi import chem, receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.structure.composition import composition_rings
from scripts.discovery import free_grade as grade
from scripts.discovery import free_resolve as resolve
from scripts.discovery import writer_grammar as grammar
from scripts.discovery.writer_offers import Inputs

RESOLUTION = "21bffec33ea0d78295dc5bbba14d3dc0afca25ebac8cde42c10d812aeb150a5a"
GRADE = "a6f6fa6dc25093e5238cf8b2d2166b3f8f756b4a4c00f9df4b8e265b76f74cc4"
GRAMMAR = "cecdaffd600ad2f810b285fee3bb0a198b4f1f3c7f819f3be584cc676ebe88a6"
DEST = Path("data/tmp/discovery_draw_survival_20261211/support.json")
CAP = 6000
SUBSET = np.array(resolve.PREFIX)
ROUTE = np.array(resolve.ROUTE)


@dataclass(frozen=True, slots=True)
class Record:
    key: str
    drawing: str
    formula: tuple


@dataclass(frozen=True, slots=True)
class Target:
    q: int
    ref: str
    canonical: str
    key: str
    formula: tuple
    pool: str
    union_miss: bool


@dataclass(frozen=True, slots=True)
class Draw:
    index: int
    literal: str
    formula: tuple


@dataclass(slots=True)
class Trial:
    target: Target
    arm: str
    depth: int
    present: bool
    attempts: int
    done: int
    offered: dict
    draws: list[Draw]


def lock():
    path = resolve.ROOT / f"grade_{RESOLUTION}.json"
    report = resolve.bound(path, GRADE)
    require(
        report["allow_promotion"] is False
        and report["schema"] == "casmi.discovery.free-grade.v1"
        and report["resolution"] == RESOLUTION
        and report["sources"]["judge"] == receipt.file_digest(Path(grade.__file__))["sha256"]
        and report["sources"]["resolve"] == receipt.file_digest(Path(resolve.__file__))["sha256"],
        "unbound grade",
    )
    issued = resolve.load(RESOLUTION)
    vocab, roster = resolve.inputs()
    return report, issued, vocab, roster


def targets(vocab, roster):
    proof = json.loads(checked(grammar.DEST, GRAMMAR).read_bytes())
    require(
        proof["source"] == receipt.file_digest(Path(grammar.__file__))
        and proof["teacher"] == grammar.BUNDLE_SHA
        and proof["release"] == grammar.WRITER,
        "unbound canonical traversals",
    )
    files = json.loads(checked(grammar.BUNDLE / "bundle.json", grammar.BUNDLE_SHA).read_bytes())["files"]
    pack = {}
    for name in ("m_sp", "sp_off", "sp_tok"):
        k = "context/" + name + ".npy"
        pack[name] = np.load(
            checked(grammar.BUNDLE / k, files[k]["sha256"]), mmap_mode="r", allow_pickle=False
        )
    masked, _ = grammar.roster(Inputs())
    require(masked["id"].equals(roster["molecule_id"].gather(masked["qid"])), "roster mismatch")
    result = {}
    for row in masked.iter_rows(named=True):
        require(
            row["canonical"]
            and row["truth_key"] == row["corrected"] == row["pack_key"]
            and row["source_smiles"] == row["smiles"]
            and resolve.signature(row["formula"]) == resolve.signature(row["packed_formula"]),
            "inconsistent target",
        )
        j = pack["m_sp"][row["owner"]]
        ids = pack["sp_tok"][slice(*pack["sp_off"][j : j + 2])]
        require(ids[0] == vocab.bos and ids[-1] == vocab.eos, "missing canonical")
        result[row["qid"]] = Target(
            row["qid"],
            row["smiles"],
            vocab.decode(ids),
            row["truth_key"],
            resolve.signature(row["formula"]),
            row["pool"],
            not row["v32_post"] and not row["offer"],
        )
    require(len(result) == 238 and sum(x.union_miss for x in result.values()) == 13, "wrong masked cohort")
    return result


def decode(vocab, seq, cache):
    code, eos, _ = seq.tobytes().partition(bytes([vocab.eos]))
    require(eos and code[0] == vocab.bos, "completed draw without full framing")
    if code not in cache:
        cache[code] = vocab.decode(seq)
    return cache[code]


def project(arm, raw, frames, roster, selected, vocab, known, cache):
    """Bind each published copy to the exact trajectory before matching any answer."""
    n = len(roster)
    require(raw.routes.equals(frames["routes"]), "changed routes")
    menus = resolve.formulas(raw.routes, n)
    positions = {name: q for q, name in enumerate(roster["molecule_id"])}
    offers = defaultdict(dict)
    for suffix, cap in resolve.BUDGETS.items():
        keys = frames["offers" + suffix]
        origins = frames["origins" + suffix]
        for (name, rank, key, printed, formula, _), (_, _, _, j, _, score) in zip(
            keys.iter_rows(), origins.iter_rows(), strict=True
        ):
            q = positions[name]
            if q not in selected:
                continue
            require(
                raw.done[q, j]
                and raw.scores[q, j] == score
                and np.isfinite(score)
                and (not suffix or SUBSET[j]),
                "wrong draw origin",
            )
            s = decode(vocab, raw.ids[q, j], cache)
            value = Record(key, printed, resolve.signature(formula))
            require(
                known.setdefault(s, value) == value
                and value.formula == resolve.signature(menus[q][ROUTE[j]]),
                "inconsistent physical draw record",
            )
            here = offers[q, cap]
            require(key not in here and rank == 1 + len(here), "inconsistent key order")
            here[key] = j
    trials = []
    for q, target in selected.items():
        menu = list(map(resolve.signature, menus[q]))
        scores = raw.scores[q]
        done = raw.done[q]
        good = np.flatnonzero(done & np.isfinite(scores))
        order = good[np.argsort(-scores[good], kind="stable")].tolist()
        draws = [Draw(j, decode(vocab, raw.ids[q, j], cache), menu[ROUTE[j]]) for j in order]
        for suffix, cap in resolve.BUDGETS.items():
            subset = SUBSET if suffix else np.ones(len(scores), bool)
            depth = int(subset.sum())
            compatible = np.array([sig == target.formula for sig in menu])
            trials.append(
                Trial(
                    target,
                    arm,
                    depth,
                    bool(compatible.any()),
                    int(compatible[ROUTE[subset]].sum()),
                    int(done[subset].sum()),
                    offers[q, cap],
                    [d for d in draws if subset[d.index]],
                )
            )
    return trials


def matches(t, known):
    for d in t.draws:
        r = known.get(d.literal)
        if r and r.key == t.target.key and r.formula == d.formula:
            yield d


def heavy(sig):
    return tuple((symbol, count) for symbol, count in sig if symbol != "H")


def pending(trials, known, held):
    """Only unresolved combinations of owner and literal need chemistry.

    A warm exclusion is conclusive. For cold inputs require the same heavy
    elements and full formula prompt before any new structure is parsed. A
    different H count with identical heavy elements needs its own upper bound.
    """
    want, other = set(), set()
    for t in trials:
        if next(matches(t, known), None):
            continue
        y = t.target
        for d in t.draws:
            if d.literal in known or held.get(d.literal, y.key) != y.key:
                continue
            if d.formula == y.formula:
                want.add((y, d.literal))
            elif heavy(d.formula) == heavy(y.formula):
                other.add((y, d.literal))
    return want, other


def text_filter(pairs):
    """chem.keys_sharing stage one. Unknown text signatures never exclude a pair."""
    if not pairs:
        return set()
    names = sorted({s for _, s in pairs} | {y.ref for y, _ in pairs})
    c, r = composition_rings(pl.Series("smiles", names))
    table = dict(zip(names, zip(c, r, strict=True), strict=True))

    def possible(a, b):
        return (a[0] == 0 or b[0] == 0 or a[0] == b[0]) and (a[1] < 0 or b[1] < 0 or a[1] == b[1])

    return {(y, s) for y, s in pairs if possible(table[y.ref], table[s])}


def skeleton_filter(pairs, stats, limit):
    """Stage two on distinct survivors using the shared certificate store."""
    if not pairs:
        return set(), set()
    names = sorted({s for _, s in pairs} | {y.ref for y, _ in pairs})
    store = chem.Skeletons()
    held = dict(store.held(pl.Series("smiles", names)).iter_rows())
    cold = sorted(set(names) - held.keys())
    # Admit the reference signatures first. Overflow is retained as unresolved.
    references = {y.ref for y, _ in pairs}
    cold.sort(key=lambda s: s not in references)
    selected = cold[:limit]
    stats.update(skeletons=len(names), held_skeletons=len(held), new_skeletons=len(selected))
    print("skeleton budget", stats, flush=True)
    if selected:
        held.update(zip(selected, store.values(selected), strict=True))
    possible, unknown = set(), set()
    for y, s in pairs:
        if s not in held or not held.get(y.ref):
            unknown.add((y, s))
        elif held[y.ref] == held[s]:
            possible.add((y, s))
    return possible, unknown


def describe(pairs, known, held, store):
    """Single parse per surviving literal, using exactly the issuance resolver."""
    requests = defaultdict(set)
    for y, s in pairs:
        requests[s].add(y.formula)
    jobs = [(s, held.get(s), requests[s]) for s in sorted(requests)]
    new, uncertain = {}, set()
    for start in range(0, len(jobs), 64):
        records, _ = resolve.describe(jobs[start : start + 64])
        for s, (key, drawn, formula) in records.items():
            require(s not in known, "duplicate chemistry")
            if drawn and s not in held:
                new[s] = key
            elif formula and not drawn and s not in held:
                # The resolver skips metric identity if the actual formula
                # cannot earn a slot. Raw pre-cleanup identity is unknown here.
                uncertain.add(s)
            key = held.get(s, key)
            known[s] = Record(key, drawn, resolve.signature(formula))
    if new:
        store.add(list(new), {"key": np.array(list(new.values()), dtype=chem.KEY)})
    return len(new), uncertain


def audit(trials, known, limit=CAP):
    """Bound work before any new key, and retain unresolved incidence by owner."""
    store = chem.MetricKeys()
    literals = sorted({d.literal for t in trials for d in t.draws})
    held = {
        s: k.decode("ascii")
        for s, k in store.held(pl.Series("smiles", literals, dtype=pl.String)).iter_rows()
    }
    require(all(held.get(s) == value.key for s, value in known.items()), "origin key missing or changed")
    stats = dict(literals=len(literals), cached=len(held), origins=len(known))
    # The signed literal, formula and key already certify this physical record.
    for t in trials:
        y = t.target
        r = known.setdefault(y.ref, Record(y.key, y.canonical, y.formula))
        require(
            r.key == y.key and r.formula == y.formula and held.get(y.ref, y.key) == y.key,
            "reference identity conflict",
        )
    want, _ = pending(trials, known, held)
    warm = {(y, s) for y, s in want if s in held}
    stats["warm_extra"] = len({s for _, s in warm})
    describe(warm, known, held, store)
    cold, other = pending(trials, known, held)
    require(all(s not in held for _, s in cold), "unresolved warm candidate")
    nearby = text_filter(cold)
    stats.update(
        unresolved_questions=len({y for y, _ in cold}),
        cold_literals=len({s for _, s in cold}),
        ring_survivors=len({s for _, s in nearby}),
    )
    possible, unknown = skeleton_filter(nearby, stats, limit)
    names = sorted({s for _, s in possible})
    selected = set(names[:limit])
    unknown.update((y, s) for y, s in possible if s not in selected)
    stats.update(cold_after_skeleton=len(names), new_key_upper=len(selected), limit=limit)
    print("key budget", stats, flush=True)
    n, uncertain = describe({(y, s) for y, s in possible if s in selected}, known, held, store)
    require(n <= len(selected) <= limit, "new key cap exceeded")
    stats.update(
        new_keys=n, formula_skipped=len(uncertain), deferred_pairs=len(unknown), h_only_pairs=len(other)
    )
    # A cold H-only route was never accepted for a new key computation.
    source = {(y, s) for y, s in other if s not in known or s in uncertain}
    return held, stats, unknown | source, uncertain


def outcome(t, known, held, unknown, uncertain):
    y = t.target
    accepted = list(matches(t, known))
    published = y.key in t.offered
    positions = {d.index: k for k, d in enumerate(t.draws)}
    if published:
        require(accepted and t.offered[y.key] == accepted[0].index, "earlier eligible answer than issuance")
    elif accepted:
        require(
            len(t.offered) == t.depth // 16
            and positions[accepted[0].index] > positions[next(reversed(t.offered.values()))],
            "unpublished eligible answer at or above cutoff",
        )
    eligible = bool(accepted)
    upper = eligible or any((y, d.literal) in unknown for d in t.draws)
    answer = [
        d
        for d in t.draws
        if held.get(d.literal) == y.key or (d.literal in known and known[d.literal].key == y.key)
    ]
    before = bool(answer)
    # Formula-skipped chemistry could still possess the right raw key.
    raw_upper = before or upper or any(d.literal in uncertain for d in t.draws)
    literal = any(d.literal == y.ref for d in t.draws)
    canonical = any(d.literal == y.canonical for d in t.draws)
    best = accepted[0] if accepted else None
    return dict(
        owners=1,
        menu=t.present,
        attempts=t.depth,
        matching_attempts=t.attempts,
        completed=t.done,
        finite_completed=len(t.draws),
        eligible_attempts_with_matching_prompt=sum(d.formula == y.formula for d in t.draws),
        literal=literal,
        canonical=canonical,
        warm_key=any(held.get(d.literal) == y.key for d in t.draws),
        warm_noncanonical=any(held.get(d.literal) == y.key and d.literal != y.canonical for d in t.draws),
        raw_key=before,
        raw_key_upper=raw_upper,
        valid=eligible,
        valid_upper=upper,
        canonical_valid=any(d.literal == y.canonical for d in accepted),
        noncanonical_only_valid=eligible and all(d.literal != y.canonical for d in accepted),
        best_reprints_canonical=best is not None and known[best.literal].drawing == y.canonical,
        best_other_drawing=best is not None and known[best.literal].drawing != y.canonical,
        valid_outside_menu=eligible and not t.present,
        lost_before_any_key=not raw_upper and t.present,
        lost_at_cleanup=before and not upper,
        unresolved_cleanup=not eligible and raw_upper and not before,
        lost_at_prefix=eligible and not published,
        published=published,
    )


def summarize(trials, known, held, unknown, uncertain):
    by_owner = defaultdict(dict)
    for t in trials:
        by_owner[t.target][t.arm, t.depth] = outcome(t, known, held, unknown, uncertain)
    output = {}
    views = {
        "c3": lambda y: True,
        "NP97": lambda y: y.pool == "np",
        "e180": lambda y: y.pool == "e180",
        "c3_union_miss": lambda y: y.union_miss,
    }
    for group, test in views.items():
        rows = [values for y, values in by_owner.items() if test(y)]
        totals = {}
        for arm in resolve.ARMS:
            for depth in (128, 256):
                count = Counter()
                for values in rows:
                    smaller, bigger = values[arm, 128], values[arm, 256]
                    require(not smaller["valid"] or bigger["valid"], "draw prefix not nested")
                    count.update(values[arm, depth])
                totals[f"{arm}{depth}"] = dict(count)
        for depth in (128, 256):
            pair = Counter()
            for v in rows:
                a, b = v["native", depth], v["free", depth]
                pair.update(
                    dict(
                        native_only=a["valid"] and not b["valid_upper"],
                        free_only=b["valid"] and not a["valid_upper"],
                        both=a["valid"] and b["valid"],
                        union=a["valid"] or b["valid"],
                        union_upper=a["valid_upper"] or b["valid_upper"],
                        published_union=a["published"] or b["published"],
                    )
                )
            totals[f"pair{depth}"] = dict(pair)
        output[group] = totals
    return output


def verify(report, values):
    for name, tables in values.items():
        expected = report["summaries"][name]
        for arm in resolve.ARMS:
            received = tables[f"{arm}256"]
            cell = expected["arms"][arm]
            require(
                received["owners"] == expected["n"]
                and received["published"] == cell["reached"]
                and received["menu"] == cell["formula"]["any"],
                "grade drift",
            )
        for depth, label in [(128, "mix"), (256, "ceiling")]:
            require(
                tables[f"pair{depth}"]["published_union"] == expected["arms"][label]["reached"],
                "grade prefix drift",
            )


def run():
    report, issued, vocab, roster = lock()
    selected = targets(vocab, roster)
    trials, known, cache = [], {}, {}
    for arm in resolve.ARMS:
        raw = resolve.tape(resolve.ROOT / arm, len(roster))
        trials.extend(project(arm, raw, issued[arm], roster, selected, vocab, known, cache))
        del raw
    del cache
    require(len(trials) == 4 * len(selected), "incomplete paired trial")
    held, stats, unknown, uncertain = audit(trials, known)
    results = summarize(trials, known, held, unknown, uncertain)
    verify(report, results)
    return dict(
        population="Masked C3 development, judge only",
        allow_promotion=False,
        source=receipt.file_digest(Path(__file__)),
        grade=GRADE,
        resolution=RESOLUTION,
        grammar=GRAMMAR,
        budget=stats,
        results=results,
    )


def main():
    require(not DEST.exists(), "support already measured")
    RDLogger.DisableLog("rdApp.*")
    with usage.Scope(whole=True) as scope:
        output = run()
    output.update(scope=scope.report(), process=usage.process())
    DEST.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(DEST, output)
    print("support", receipt.file_digest(DEST), output["scope"], output["process"])
    for name in ("c3", "c3_union_miss"):
        print(name, output["results"][name])


if __name__ == "__main__":
    main()
