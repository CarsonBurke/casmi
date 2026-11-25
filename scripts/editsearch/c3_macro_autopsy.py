"""Late structural edit witnesses for unreached C3 queries on guarded founder slates."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import (
    _build_wire,
    _certificate,
    _members,
    _Record,
    _unpack,
    prepare_parents,
)
from casmi.absent.macro_exchange import load_bank
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.chem import ELEMENTS, hill
from casmi.compile_cache import grant
from casmi.generate.delta import COMPOSED, DIRECT, ZERO, Delta, counts, graph_counts, subtract
from casmi.generate.switch import Graph, fingerprint, fp_tanimoto
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_evolve_witness import _signature, _target_bridges
from scripts.editsearch.c3_neighbor import C3, SIZES
from scripts.editsearch.c3_neighbor_beam import _init, _slates
from scripts.editsearch.c3_neighbor_inputs import KEY
from scripts.editsearch.c3_neighbor_w1 import w1_truths

FORMAT = "c3-macro-autopsy-v1"
K32_REFERENCE = Path("tmp/c3_neighbor_widen_20261125/read")
MAX_MOTIF = 18
MIN_CORE = 3
LOCAL_MAX_MOTIF = 16
LOCAL_MIN_CORE = 6
H2 = counts("H2")
WITNESSES = ("append", "drop", "swap", "local_swap", "relocate", "ring_open", "ring_close", "bridge")
MotifKey = tuple[int, int, bytes]
BankBinding = tuple[Path, str]


@dataclass(frozen=True, slots=True)
class Port:
    capped: bytes
    anchored: bytes
    motif: bytes
    local: bool
    motif_key: MotifKey


@dataclass(frozen=True, slots=True)
class Features:
    record: _Record
    formula: Delta
    fp: np.ndarray
    exact: bytes
    ports: tuple[Port, ...]


def _port_parts(record: _Record) -> tuple[Port, ...]:
    """Make capped core, anchored core and motif signatures for eligible single bonds."""
    graph = record.graph
    by_atoms = {(cut.outside, cut.root): cut for cut in record.cuts}
    ports = []
    for cut in record.cuts:
        removed = cut.mask.bit_count()
        if not 1 <= removed <= MAX_MOTIF or len(graph) - removed < MIN_CORE:
            continue
        reverse = by_atoms[cut.root, cut.outside]
        atoms = _members(reverse.mask)
        root = atoms.index(cut.outside)
        inside = Graph(graph.element[atoms], graph.hs[atoms], graph.bonds[np.ix_(atoms, atoms)])
        anchored = reverse.rooted or _certificate(inside, root)
        cap_h = inside.hs.copy()
        cap_h[root] += 1
        capped = _certificate(Graph(inside.element, cap_h, inside.bonds))
        motif = _signature(record, cut)
        if capped and anchored and motif is not None:
            local = len(atoms) >= LOCAL_MIN_CORE and 2 * len(atoms) >= len(graph) and removed <= LOCAL_MAX_MOTIF
            key = cut.formula, int(graph.element[cut.outside]), motif[1]
            ports.append(Port(capped, anchored, motif[1], local, key))
    return tuple(ports)


@lru_cache(maxsize=256)
def _features(wire: bytes) -> Features:
    record = _unpack(wire)
    g = record.graph
    return Features(record, graph_counts(g), fingerprint(g.element, g.hs, g.bonds), _certificate(g),
                    _port_parts(record))


@lru_cache(maxsize=128)
def _open_rings(wire: bytes) -> frozenset[bytes]:
    """Cut one cyclic single bond and cap both ports with hydrogen."""
    record = _features(wire).record
    g = record.graph
    bridges = {(c.outside, c.root) for c in record.cuts}
    results = set()
    first, second = np.nonzero(np.triu(g.bonds == 1, 1))
    for a, b in zip(first.tolist(), second.tolist(), strict=True):
        if (a, b) in bridges:
            continue
        bonds, hydrogens = g.bonds.copy(), g.hs.copy()
        bonds[a, b] = bonds[b, a] = 0
        hydrogens[[a, b]] += 1
        results.add(_certificate(Graph(g.element, hydrogens, bonds)))
    return frozenset(results)


def _witnesses(truth_wire: bytes, founder_wire: bytes, bank: frozenset[MotifKey] | None = None) -> set[str]:
    truth, founder = _features(truth_wire), _features(founder_wire)
    found = set()
    if not truth.exact or not founder.exact or truth.exact == founder.exact:
        return found
    if any(port.capped == founder.exact for port in truth.ports):
        found.add("append")
    if any(port.capped == truth.exact for port in founder.ports):
        found.add("drop")
    motifs, local_motifs, sites = defaultdict(set), defaultdict(set), defaultdict(set)
    bank_motifs = defaultdict(set)
    for port in truth.ports:
        motifs[port.anchored].add(port.motif)
        if port.local:
            local_motifs[port.anchored].add(port.motif)
            if bank is not None and port.motif_key in bank:
                bank_motifs[port.anchored].add(port.motif)
        sites[port.capped, port.motif].add(port.anchored)
    complete = {"local_swap", "relocate", "bank_swap"} if bank_motifs else {"local_swap", "relocate"}
    for port in founder.ports:
        if any(motif != port.motif for motif in motifs.get(port.anchored, ())):
            found.add("swap")
        if port.local and any(motif != port.motif for motif in local_motifs.get(port.anchored, ())):
            found.add("local_swap")
            if any(motif != port.motif for motif in bank_motifs.get(port.anchored, ())):
                found.add("bank_swap")
        if any(site != port.anchored for site in sites.get((port.capped, port.motif), ())):
            found.add("relocate")
        if complete <= found:
            break
    delta = subtract(truth.formula, founder.formula)
    if delta == H2 and truth.exact in _open_rings(founder_wire):
        found.add("ring_open")
    if delta == tuple(-x for x in H2) and founder.exact in _open_rings(truth_wire):
        found.add("ring_close")
    return found


def _bridge(truth: Features, wires: dict[str, bytes]) -> bool:
    """Determine whether distinct founders supply both exact rooted truth fragments."""
    targets = _target_bridges(truth.record)
    if not targets:
        return False
    slots = {signature: set() for pair in targets for signature in pair}
    forms = {signature[0] for signature in slots}
    for key, wire in wires.items():
        record = _features(wire).record
        for cut in record.cuts:
            if cut.formula in forms and (signature := _signature(record, cut)) in slots:
                choices = slots[signature]
                if len(choices) < 2:
                    choices.add(key)
    return any(slots[a] and slots[b] and len(slots[a] | slots[b]) > 1 for a, b in targets)


FORMULA_CLASSES = {
    counts("C6H10O5"): "hexosyl",
    counts("C5H8O4"): "pentosyl",
    counts("C6H10O4"): "deoxyhexosyl",
    counts("C6H8O6"): "uronosyl",
    counts("C5H8"): "prenyl",
    counts("CH2"): "methylation",
    counts("O"): "oxygenation",
    counts("CH2O"): "methyl_and_oxygen",
    H2: "hydrogenation",
}


def _formula_class(delta: Delta) -> str:
    if delta == ZERO:
        return "same_formula"
    for sign, suffix in ((1, "_add"), (-1, "_drop")):
        signed = tuple(sign * x for x in delta)
        if signed in FORMULA_CLASSES:
            return FORMULA_CLASSES[signed] + suffix
        values = {e: n for e, n in zip(ELEMENTS, signed, strict=True) if n}
        carbon = values.get("C", 0)
        hydrogen = values.get("H", 0)
        if (set(values) <= {"C", "H", "O"} and values.get("O") == 1 and 2 <= carbon <= MAX_MOTIF - 1
                and 0 <= hydrogen <= 2 * carbon - 2 and hydrogen % 2 == 0):
            return "acyl_compatible" + suffix
    return "other"


def _signed_formula(delta: Delta) -> str:
    add = {e: n for e, n in zip(ELEMENTS, delta, strict=True) if n > 0}
    drop = {e: -n for e, n in zip(ELEMENTS, delta, strict=True) if n < 0}
    return ("+" + hill(add) if add else "") + ("-" + hill(drop) if drop else "") or "0"


@cache
def _elementary_deltas() -> frozenset[Delta]:
    # COMPOSED is built from pairs of elementary deltas. Each member is an
    # allowed first leg. Exchanges only enter the one-step bucket via DIRECT.
    return frozenset(a for first in COMPOSED.values() for a in first)


@lru_cache(maxsize=4096)
def _formula_tier(delta: Delta) -> int | None:
    if delta == ZERO:
        return 0
    if delta in DIRECT:
        return 1
    if delta in COMPOSED:
        return 2
    if any(subtract(delta, first) in COMPOSED for first in _elementary_deltas()):
        return 3
    return None


def _prior_pairs(distance: Path, slate: Path, truth_path: Path) -> tuple[pl.DataFrame, dict[str, Path]]:
    stamp, slate_stamp = distance / "read.json", slate / "slates.json"
    audit, meta = read_json(stamp), read_json(slate_stamp)
    require_digest(slate_stamp, audit["inputs"]["slates"])
    require_digest(truth_path, audit["inputs"]["c3_truths"])
    old_seeds = require_digest(slate / "seeds.parquet", meta["outputs"]["seeds.parquet"])
    old_pairs = require_digest(distance / "pairs.parquet", audit["outputs"]["pairs.parquet"])
    ids = [*KEY, "source", "rank", "mkey"]
    columns = ("edit_distance", "mcs_truth_fraction", "mcs_truth_fraction_upper", "mcs_canceled")
    pairs = (
        pl.read_parquet(old_pairs, columns=[*ids, *columns])
        .join(pl.read_parquet(old_seeds, columns=[*ids, "smiles"]), on=ids, validate="1:1")
        .group_by(*KEY, "mkey", "smiles")
        .agg(pl.col("edit_distance").filter(pl.col("edit_distance").is_between(1, 2)).min(),
             pl.col("mcs_truth_fraction").max(), pl.col("mcs_truth_fraction_upper").min(), pl.col("mcs_canceled").any())
    )
    return pairs, {"prior_read": stamp, "prior_slates": slate_stamp}


def _baseline(baseline: Path, slate: Path, queries: pl.DataFrame, arm: str | None) -> tuple[pl.DataFrame, Path, str]:
    stamp = baseline / "read.json"
    meta = read_json(stamp)
    require_digest(slate, meta["inputs"]["slates"])
    columns = [*KEY, "pool", "arm", "raw_reach_all"]
    rows = pl.read_parquet(require_digest(baseline / "per_query.parquet", meta["outputs"]["per_query.parquet"]),
                           columns=columns).cast({"qid": pl.Int64})
    if arm is None:
        single = rows["arm"].unique().to_list()
        if len(single) != 1:
            raise ValueError("an autopsy of a multi-arm baseline requires --arm")
        arm = single[0]
    rows = rows.filter(pl.col("arm") == arm).sort(*KEY)
    if (not rows.select(*KEY, "pool").equals(queries.select(*KEY, "pool").sort(*KEY))
            or rows["raw_reach_all"].null_count() or rows.schema["raw_reach_all"] != pl.Boolean):
        raise ValueError("baseline must provide one exact support verdict per guarded query")
    return rows, stamp, arm


def _archival_k32(root: Path, old_slate: Path, queries: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Path]]:
    stamp = root / "read.json"
    meta = read_json(stamp)
    draws_path = require_digest(root.parent / "wide/draws.json", meta["inputs"]["draws"])
    prior = require_digest(old_slate / "slates.json", meta["inputs"]["baseline"])
    draws = read_json(draws_path)
    require_digest(prior, draws["inputs"]["baseline"])
    columns = [*KEY, "subset", "arm", "rank", "found"]
    result = (pl.read_parquet(require_digest(root / "per-query.parquet", meta["outputs"]["per-query.parquet"]),
                              columns=columns).filter(pl.col("arm") == "k32").sort(*KEY))
    w1 = queries.filter(pl.col("panel") == "w1").select(*KEY, "pool", "subset").sort(*KEY)
    counts = [row for row in meta["config"]["summary"] if row["arm"] == "k32" and row["pool"] == "all"]
    if (not result.select(*KEY, "subset").equals(w1.select(*KEY, "subset"))
            or not result["found"].equals(result["rank"].is_not_null())
            or len(counts) != 1 or len(w1) != counts[0]["queries"] or result["found"].sum() != counts[0]["reach"]):
        raise ValueError("archived K32 coverage does not bind the complete masked W1 cohort")
    return w1.select(*KEY, "pool").with_columns(raw_reach_all=result["found"]), {
        "archival_k32_read": stamp, "archival_k32_draws": draws_path,
    }


@lru_cache(maxsize=1)
def _bank_lookup(path: Path, manifest_sha256: str) -> frozenset[MotifKey]:
    """Read the exact indexed bank once per worker, keeping just its key tuples."""
    if receipt.file_digest(path / "bank.json")["sha256"] != manifest_sha256:
        raise ValueError("sealed motif bank manifest changed after admission")
    bank = load_bank(path)
    return frozenset((formula, host, motif.certificate) for (formula, host), group in bank.index.items() for motif in group)


def _task(task: tuple[dict, list[dict], dict[str, bytes | None], BankBinding | None]) -> tuple[dict, dict]:
    query, rows, wires, binding = task
    bank = _bank_lookup(*binding) if binding else None
    truth_wire = _build_wire(query["smiles"])
    row = {k: query[k] for k in (*KEY, "pool", "observed_matches", "formula_status", "served_miss", "archival_k32_miss")}
    row |= {"supported_truth": truth_wire is not None, "n_founders": len(rows), "n_graphs": 0, "nearest_source": None,
            "nearest_tanimoto": None, "nearest_formula_delta": None, "nearest_formula_class": None,
            "nearest_formula_tier": None, "nearest_mcs": None, "nearest_mcs_upper": None,
            "nearest_mcs_canceled": None, "three_formula_only": False, "prior_pairs": 0, "prior_edit": None,
            "families": []}
    row.update(dict.fromkeys(WITNESSES, False))
    if bank is not None:
        row["bank_swap"] = False
    pair_count = 0
    if truth_wire is not None:
        truth = _features(truth_wire)
        nearest, families, viable = None, set(), {}
        for seed in rows:
            wire = wires[seed["smiles"]]
            if wire is None:
                continue
            viable[seed["mkey"]] = wire
            founder = _features(wire)
            delta = subtract(truth.formula, founder.formula)
            tier = _formula_tier(delta)
            similarity = fp_tanimoto(truth.fp, founder.fp)
            if nearest is None or similarity > nearest:
                nearest = similarity
                row.update(nearest_source=seed["source"], nearest_tanimoto=similarity,
                           nearest_formula_delta=_signed_formula(delta), nearest_formula_class=_formula_class(delta),
                           nearest_formula_tier=tier, nearest_mcs=seed["mcs_truth_fraction"],
                           nearest_mcs_upper=seed["mcs_truth_fraction_upper"], nearest_mcs_canceled=seed["mcs_canceled"])
            witnesses = _witnesses(truth_wire, wire, bank)
            row.update(dict.fromkeys(witnesses, True))
            if witnesses:
                families.add(_formula_class(delta))
            row["three_formula_only"] |= tier == 3
            edit = seed["edit_distance"]
            previous = row["prior_edit"]
            if edit is not None and (previous is None or edit < previous):
                row["prior_edit"] = edit
            pair_count += seed["mcs_canceled"] is not None
        row.update(n_graphs=len(viable), prior_pairs=pair_count, families=sorted(families),
                   bridge=_bridge(truth, viable) if len(viable) >= 2 else False)
    return row, usage.process()


def _summary(q: pl.DataFrame, per: pl.DataFrame) -> list[dict]:
    result = []
    for (pool,), scope in q.sort("pool").group_by("pool", maintain_order=True):
        n = len(scope)
        rows = per.filter(pl.col("pool") == pool)
        have = (pl.col("n_graphs") > 0) & pl.col("supported_truth")
        correct = pl.col("observed_matches")
        exact = pl.any_horizontal(*WITNESSES)
        bank_counts = [pl.col("bank_swap").sum(), (pl.col("bank_swap") & correct).sum().alias("bank_swap_at_observed_formula")
                       ] if "bank_swap" in per.columns else []
        report = rows.select(
            *[pl.col(name).sum() for name in WITNESSES],
            *bank_counts,
            supported=have.sum(), observed_formula_matches=correct.sum(),
            no_issued_formula=(pl.col("formula_status") == "missing").sum(),
            wrong_issued_formula=(pl.col("formula_status") == "wrong").sum(),
            no_founder_at_correct_formula=(correct & (pl.col("n_founders") == 0)).sum(),
            unsupported_at_correct_formula=(correct & (pl.col("n_founders") > 0) & ~have).sum(),
            analyzed_at_correct_formula=(correct & have).sum(),
            prior_edit_le2=pl.col("prior_edit").is_not_null().sum(),
            formula_three_possible=pl.col("three_formula_only").sum(),
            mapped_nearest=pl.col("nearest_mcs").is_not_null().sum(),
            nearest_mcs_median=pl.col("nearest_mcs").median(), nearest_mcs_upper_median=pl.col("nearest_mcs_upper").median(),
            nearest_tanimoto_median=pl.col("nearest_tanimoto").median(), prior_pairs=pl.col("prior_pairs").sum(),
            any_exact=exact.sum(),
            any_exact_at_observed_formula=(exact & correct).sum(),
            local_swap_at_observed_formula=(pl.col("local_swap") & correct).sum(),
            exact_without_reused_two_step=(exact & pl.col("prior_edit").is_null()).sum(),
        ).row(0, named=True)
        result.append(
            {"pool": pool, "queries": n, "baseline_hits": int(scope["raw_reach_all"].sum()),
             "misses": len(rows), **report,
             "nearest_common_deltas": dict(Counter(rows["nearest_formula_delta"].drop_nulls()).most_common(12)),
             "nearest_formula_classes": dict(sorted(Counter(rows["nearest_formula_class"].drop_nulls()).items())),
             "exact_witness_formula_classes": dict(sorted(Counter(x for xs in rows["families"] for x in xs).items()))},
        )
    return result


def audit(data: Path, slate: Path, baseline: Path, distance: Path, distance_slate: Path, out: Path,
          arm: str | None = None, k32_read: Path | None = None, bank: Path | None = None) -> dict:
    with usage.Scope() as scope:
        queries, seeds, veto, seal = _slates(data, slate)
        if (dict(queries.group_by("pool").len().iter_rows()) != SIZES
                or queries.select(*KEY).is_duplicated().any()
                or set(seeds["source"]) - {"db_w1_historical", "db_mass_window", "spectral", "spectral_delta"}):
            raise ValueError("autopsy requires the full guarded served-only slate")
        q, baseline_stamp, actual_arm = _baseline(baseline, seal, queries, arm)
        truth_path = _truth_path(data / C3)
        prior, paths = _prior_pairs(distance, distance_slate, truth_path)
        k32, k32_paths = _archival_k32(k32_read or data / K32_REFERENCE, distance_slate, queries)
        paths |= k32_paths
        binding = None
        if bank is not None:
            manifest = bank / "bank.json"
            meta = read_json(manifest)
            require_digest(seal, meta["inputs"]["slates"])
            table = require_digest(bank / "motifs.parquet", meta["outputs"]["motifs.parquet"])
            paths |= {"motif_bank": manifest, "motif_bank_rows": table}
            binding = bank, receipt.file_digest(manifest)["sha256"]
        seeds = seeds.join(prior, on=[*KEY, "mkey", "smiles"], how="left", validate="m:1", maintain_order="left")
        clean = pl.read_parquet(truth_path).filter(pl.col("panel") == "clean_z").select(*KEY, "pool", "mkey", "smiles", "formula")
        w1 = w1_truths(data, queries.filter(pl.col("panel") == "w1"), binding=read_json(seal)["config"]["w1"])
        truths = pl.concat([clean, w1.select(clean.columns)], how="vertical_relaxed").sort(*KEY)
        if (not truths.select(*KEY, "pool").equals(q.select(*KEY, "pool"))
                or seeds["mkey"].is_in(truths["mkey"].implode()).any()
                or not truths["mkey"].is_in(veto.implode()).all()):
            raise ValueError("late truths and the complete served founder embargo disagree")
        misses = (
            q.select(*KEY, "pool", served_miss=~pl.col("raw_reach_all")).join(
                k32.select(*KEY, archival_k32_miss=~pl.col("raw_reach_all")), on=KEY, how="left", validate="1:1"
            ).with_columns(pl.col("archival_k32_miss").fill_null(False))
            .filter(pl.col("served_miss") | pl.col("archival_k32_miss")).join(truths, on=[*KEY, "pool"], validate="1:1")
            .join(queries.select(*KEY, observed="formula"), on=KEY, validate="1:1")
            .with_columns(observed_matches=(pl.col("formula") == pl.col("observed")).fill_null(False))
            .with_columns(formula_status=pl.when(pl.col("observed").is_null() | (pl.col("observed") == ""))
                          .then(pl.lit("missing")).when(pl.col("observed_matches")).then(pl.lit("correct"))
                          .otherwise(pl.lit("wrong")))
        )
        founders = seeds.join(misses.select(*KEY), on=KEY, how="semi")
        groups = founders.partition_by(*KEY, as_dict=True)
        workers = min(grant(), 4)
        parent_wires = prepare_parents(founders["smiles"].unique(), min(workers, 2))

        def tasks():
            empty = founders.clear()
            for query in misses.iter_rows(named=True):
                batch = groups.get((query["panel"], query["qid"]), empty)
                records = batch.to_dicts()
                yield query, records, {r["smiles"]: parent_wires[r["smiles"]] for r in records}, binding

        used = usage.Workers()
        rows = []
        with mp.get_context("forkserver").Pool(workers, initializer=_init) as pool:
            for row, stats in pool.imap_unordered(_task, tasks(), chunksize=1):
                rows.append(row)
                used.add(stats)
        per = pl.DataFrame(rows, infer_schema_length=None).sort(*KEY)
        stats = _summary(q, per.filter("served_miss"))
        archival = _summary(k32, per.filter("archival_k32_miss"))[0]

    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as dest:
        per_path = dest / "per_query.parquet"
        per.write_parquet(per_path)
        meta = receipt.receipt({"slates": seal, "baseline": baseline_stamp, "clean_truths": truth_path, **paths}, {
            "format": FORMAT, "arm": actual_arm, "scope": scope.report(), "workers": used.report(),
            "truth_access": "late retrospective analysis only",
            "witness": "neutral Kekule atom, bond and H certificates, one single bridge or ring edge",
            "max_motif_heavy_atoms": MAX_MOTIF, "min_core_heavy_atoms": MIN_CORE,
            "local_swap_limits": {"max_replaced_heavy_atoms": LOCAL_MAX_MOTIF,
                                  "min_conserved_heavy_atoms": LOCAL_MIN_CORE, "min_conserved_fraction_each": .5},
            "formula_class": "signed elemental compatibility only",
            "three_leg_formula": "formula feasibility only, no structural path certificate",
            "previous_edits": "reused only for identical sealed seed drawings",
            "pools": stats, "archival_k32_w1": archival, "unique_miss_bags_analyzed": len(per),
        })
        meta["outputs"] = {per_path.name: receipt.file_digest(per_path)}
        receipt.write(dest / "read.json", meta)
    return meta


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    for name in ("slate", "baseline", "distance", "distance-slate", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--arm")
    cli.add_argument("--k32-read", type=Path)
    cli.add_argument("--bank", type=Path)
    args = cli.parse_args()
    info = audit(args.data.resolve(), args.slate.resolve(), args.baseline.resolve(), args.distance.resolve(),
                 args.distance_slate.resolve(), args.out.resolve(), args.arm, args.k32_read, args.bank)
    print({"pools": info["config"]["pools"], "archival_k32_w1": info["config"]["archival_k32_w1"]}, flush=True)


if __name__ == "__main__":
    main()
