"""Measure held-out attachment-site ranking on a frozen formula-exact C3 edit menu."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from math import log
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.absent.evolve import _unpack, prepare_parents
from casmi.absent.shift_seed import (
    Route,
    annotate,
    assemble,
    atom_site_scores,
    fragment_adduct,
    motif_index,
    routes,
)
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.analogs import TOL_DA, _clean
from casmi.chem import metric_keys
from casmi.generate.delta import counts, graph_counts
from casmi.generate.switch import to_smiles
from casmi.spectra import SpectrumStore
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_evolve_read import _truth_path
from scripts.editsearch.c3_inputs import ROOT
from scripts.editsearch.c3_mixed_pack import copy_guard
from scripts.editsearch.c3_shift_inputs import exact_mass, shift_pairs, signed
from scripts.editsearch.c3_shift_seed import _table

C3 = Path("tmp/c3_search_20261124/inputs")
FIT = Path("tmp/c3_formula_fit_20261125")
GUARD = Path("tmp/simdata_20261124/guard-v2")
ATLAS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
DIRECT = Path("tmp/c3_formula_rank_20261125/structures")
MACRO = Path("tmp/c3_macro_20261125")
FORMAT = "c3-site-benchmark-v1"
POOLS = {"z_np": 204, "z_other": 534}
DONORS, FORMULAS, ROUTE_CAP, SITE_CAP, DRAW_CAP = 16, 5, 384, 2, 25
RANKERS = ("prior", "atom", "shuffle")
ARMS = (*RANKERS, *(f"{arm}_pruned" for arm in RANKERS))
DIAGNOSTICS = (
    "n_donors", "n_readable_donors", "n_delta", "n_aligned", "n_feasible", "n_annotated",
    "n_site_variable", "n_routes", "n_frozen", "n_assembled", "n_overflow",
)
CANDIDATE_SCHEMA = {
    "qid": pl.Int64, "arm": pl.String, "rank": pl.Int64, "mkey": pl.String,
    "formula": pl.String, "smiles": pl.String, "score": pl.Float64,
}
WITNESS_SCHEMA = {
    "qid": pl.Int64, "mkey": pl.String, "formula": pl.String, "donor_rank": pl.Int64,
    "anchor": pl.Int64, "n_anchors": pl.Int64, "annotated": pl.Boolean,
    **{f"site_{arm}": pl.Int64 for arm in RANKERS},
}
FORMULA_COLUMNS = ("qid", "pool", "formula", "rank", "posterior")
DONOR_COLUMNS = ("qid", "rank", "mol_id", "lib_row", "query_row", "mkey", "smiles", "formula", "score")


@dataclass(frozen=True, slots=True)
class Donor:
    rank: int
    lib_row: int
    query_row: int
    smiles: str
    formula: str


@dataclass(frozen=True, slots=True)
class Ticket:
    donor: int
    formula: str
    route: Route
    prior: float
    atom: float
    shuffle: float
    ranks: tuple[int, ...]
    anchors: int
    annotated: bool

    @property
    def scores(self) -> tuple[float, ...]:
        return (self.prior, self.prior + self.atom, self.prior + self.shuffle)


def _bound(path: Path, inputs: dict) -> Path:
    return signed(path, inputs[str(path.resolve())])


def _output(path: Path, manifest: dict) -> Path:
    return signed(path, manifest["outputs"][path.name])


def _formulas(data: Path, queries: pl.DataFrame, c3: dict) -> tuple[pl.DataFrame, dict]:
    model = data / FIT / "fit/manifest.json"
    info = read_json(model)
    features = signed(data / FIT / "features/manifest.json", info["inputs"]["features"])
    feature_meta = read_json(features)
    if (info["config"]["format"] != "c3-formula-fit-v1" or feature_meta["config"]["ppm"] != 20
            or info["inputs"]["c3"] != c3 or feature_meta["inputs"]["c3"] != c3):
        raise ValueError("the fitted formula posterior must bind the native 20-ppm clean-z menu")
    ranks = _output(model.with_name("ranks.parquet"), info)
    rows = (pl.scan_parquet(ranks).filter(arm="fitted").select(FORMULA_COLUMNS)
            .sort("qid", "rank").collect())
    if (any(rows.null_count().row(0))
            or rows.select("qid", "formula").is_duplicated().any()
            or rows.join(queries.select("qid", "pool"), on=["qid", "pool"], how="anti").height
            or not rows["posterior"].is_finite().all()
            or not rows["posterior"].is_between(0.0, 1.0, closed="right").all()
            or rows.filter(pl.col("rank") != pl.col("rank").cum_count().over("qid")).height):
        raise ValueError("the fitted formula posterior has invalid query membership, order or probability")
    return rows.filter(pl.col("rank") <= FORMULAS), {
        "formula_model": receipt.file_digest(model), "formula_features": info["inputs"]["features"],
        "formula_ranks": info["outputs"][ranks.name],
    }


def _corrected_keys(structures: pl.DataFrame, atlas_path: Path) -> pl.DataFrame:
    atlas = pl.scan_parquet(atlas_path).select("smiles", "metric_key").unique().collect()
    ready = structures.join(atlas, on="smiles", how="left", validate="m:1")
    missing = ready.filter(pl.col("metric_key").is_null())["smiles"].unique()
    if len(missing):
        resolved = missing.to_frame().with_columns(corrected=pl.Series(metric_keys(missing).astype(str)))
        ready = (ready.join(resolved, on="smiles", how="left", validate="m:1")
                 .with_columns(metric_key=pl.coalesce("metric_key", "corrected")).drop("corrected"))
    if not ready["metric_key"].str.contains(r"^[A-Z]{14}$").fill_null(False).all():
        raise ValueError("a donor's competition metric key could not be resolved")
    return ready


def _admission(data: Path) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, SpectrumStore, dict]:
    root = data / C3
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    c3_stamp = receipt.file_digest(manifest_path)
    panels_path = _bound(root / "panels.json", manifest["inputs"])
    panels = read_json(panels_path)
    analog_path = _bound(root / "analogs.json", manifest["inputs"])
    analog = read_json(analog_path)
    query_path = _output(root / "queries.parquet", panels)
    if panels["outputs"][query_path.name] != manifest["outputs"][query_path.name]:
        raise ValueError("the two clean-z receipts bind different acquisitions")
    key_path = _output(root / "guard_keys.parquet", panels)
    blocked_path = _output(root / "guard_rows.npy", panels)
    structure_path = data / "library/structures.parquet"
    index_path = data / "eval/analog_index/index.json"
    for path in (query_path, key_path, blocked_path, structure_path, index_path):
        _bound(path, analog["inputs"])
    queries = (pl.scan_parquet(query_path).filter(panel="clean_z").select("qid", "pool", "spectra")
               .sort("qid").collect())
    if dict(queries.group_by("pool").len().iter_rows()) != POOLS or queries["qid"].is_duplicated().any():
        raise ValueError("the full held clean-z query denominator is required")

    library_path = data / "library/spectra_store"
    definition = read_json(index_path)["definition"]
    for name, stamp in definition["inputs"].items():
        require_digest(library_path / name, stamp)
    library = SpectrumStore(library_path)
    if len(library) != definition["spectra"] or analog["config"]["top_k"] < DONORS:
        raise ValueError("the archived analogs and live store have different row geometry")

    donor_path = _output(root / "analogs.parquet", analog)
    # The alternate analog_delta lane used the owner's formula to retrieve.
    rows = (pl.scan_parquet(donor_path).filter(panel="clean_z", source="analog_any").filter("seed_ok")
            .filter(pl.col("rank") <= DONORS).select(DONOR_COLUMNS).sort("qid", "rank").collect())
    joined = rows.join(queries.select("qid", "spectra"), on="qid", how="left", validate="m:1")
    refs, scans = (rows[name].to_numpy() for name in ("lib_row", "query_row"))
    if (any(joined.null_count().row(0))
            or rows.select("qid", "mkey").is_duplicated().any()
            or rows.filter(pl.col("rank") != pl.col("rank").cum_count().over("qid")).height
            or not joined.select(pl.col("spectra").list.contains(pl.col("query_row")).all()).item()
            or any((at < 0).any() or (at >= len(library)).any() for at in (scans, refs))
            or not np.array_equal(library.mol_id[scans], rows["qid"].to_numpy())
            or not np.array_equal(library.mol_id[refs], rows["mol_id"].to_numpy())
            or not rows["score"].is_finite().all()):
        raise ValueError("an analog rank or physical spectrum address does not match its sealed owner")

    joint_path = data / GUARD / "manifest.json"
    joint = read_json(joint_path)
    if joint["format"] != 2:
        raise ValueError("the joint held-owner and series guard changed")
    key_outer = _output(joint_path.with_name("outer-keys.parquet"), joint)
    atlas = require_digest(data / ATLAS, joint["inputs"][str(ATLAS)])
    structures = (pl.scan_parquet(structure_path)
                  .select(pl.col("mol_id").cast(pl.Int64), "smiles", "formula", mkey=pl.col("key"))
                  .join(rows.select("mol_id").unique().lazy(), on="mol_id", how="semi").collect())
    rows = rows.join(_corrected_keys(structures, atlas), on=["mol_id", "smiles", "formula", "mkey"],
                     how="left", validate="m:1", maintain_order="left")
    if rows["metric_key"].null_count():
        raise ValueError("a donor's drawing, formula or legacy key differs from the signed reference")
    blocked = pl.concat([pl.read_parquet(key_path)["mkey"], pl.read_parquet(key_outer)["metric_key"]]).unique()
    original_rows = np.load(blocked_path, mmap_mode="r", allow_pickle=False)
    roots, held, copy = copy_guard(data, panels_path)
    if len(roots) != len(library):
        raise ValueError("the copy guard addresses a different physical library")
    forbidden = np.isin(refs, original_rows, kind="table") | np.isin(roots[refs], held, kind="table")
    donors = (rows.filter(~pl.Series(forbidden) & ~pl.col("mkey").is_in(blocked.implode())
                          & ~pl.col("metric_key").is_in(blocked.implode()))
              .unique(["qid", "metric_key"], keep="first", maintain_order=True).sort("qid", "rank"))
    formulas, bound_formulas = _formulas(data, queries, c3_stamp)
    return queries, formulas, donors, library, {
        "c3": c3_stamp, "panels": receipt.file_digest(panels_path), "analog": receipt.file_digest(analog_path),
        "analog_ranks": receipt.file_digest(donor_path), "original_rows": receipt.file_digest(blocked_path),
        "index": receipt.file_digest(index_path), "adduct_vocabulary": receipt.file_digest(library_path / "adducts.txt"),
        "joint_guard": receipt.file_digest(joint_path), "copy_guard": copy,
        "before_guard": len(rows), "after_guard": len(donors), **bound_formulas,
    }


def _site_ranks(menu: list[Route], real: np.ndarray, null: np.ndarray) -> dict[int, tuple[int, ...]]:
    costs = {}
    for route in menu:
        anchor = route.site.anchor
        removed = route.site.removed.bit_count()
        costs[anchor] = min(removed, costs.get(anchor, removed))
    scores = ({a: 0.0 for a in costs}, real, null)
    ranks = [dict() for _ in scores]
    for objective, rank in zip(scores, ranks, strict=True):
        for position, anchor in enumerate(
            sorted(costs, key=lambda a: (0.004 * costs[a] - objective[a], a)), 1
        ):
            rank[anchor] = position
    return {a: tuple(rank[a] for rank in ranks) for a in costs}


class Geometry:
    def __init__(self, library: SpectrumStore, wires: dict[str, bytes | None]):
        self.wires = wires

        @lru_cache(maxsize=4096)
        def ion(row: int) -> tuple[float, str, np.ndarray]:
            mz = float(library.precursor_mz[row])
            i = library.adduct_id[row]
            adduct = library.adducts.names[i] if i >= 0 else ""
            return mz, adduct, _clean(*library.peaks(row), mz)

        @lru_cache(maxsize=512)
        def record(drawing: str):
            wire = wires[drawing]
            return _unpack(wire) if wire else None

        self.ion = ion
        self.record = record

    def score(self, donor: Donor, menu: list[Route], direct, shifted, ref_adduct: str):
        anchors = tuple(sorted({route.site.anchor for route in menu}))
        return self.evidence(donor, anchors, direct, shifted, ref_adduct)

    def evidence(self, donor: Donor, anchors: tuple[int, ...], direct, shifted, ref_adduct: str):
        record = self.record(donor.smiles)
        right = null = np.zeros(len(record.graph))
        n_direct = len(direct)
        annotated = overflow = False
        if n_direct and len(shifted) and fragment_adduct(ref_adduct) is not None:
            table = _table(self.wires[donor.smiles])
            overflow = table.overflow
            masses = np.concatenate((direct.donor_mz, shifted.donor_mz))
            masks = annotate(table, ref_adduct, masses)
            annotated = any(masks[:n_direct]) and any(masks[n_direct:])
            if annotated:
                order = np.argsort(masses, kind="stable")
                offset = 1 + (donor.query_row + donor.lib_row) % (len(masses) - 1)
                scramble = np.empty(len(masses), dtype=np.int64)
                scramble[order] = np.roll(order, offset)
                weights = np.concatenate((direct.weight, shifted.weight))
                right, null = atom_site_scores(len(record.graph), masks, weights, n_direct, scramble, anchors=anchors)
        variable = bool(annotated and np.ptp(right[list(anchors)]) > 1e-8)
        return right, null, annotated, overflow, variable

    def propose(self, donors: list[Donor], formulas: list[tuple[str, float]]) -> tuple[Counter, list]:
        stats = Counter(n_donors=len(donors))
        records = [self.record(donor.smiles) for donor in donors]
        stats["n_readable_donors"] = sum(record is not None for record in records)
        motifs = None
        tickets = []
        for i, (donor, record) in enumerate(zip(donors, records, strict=True)):
            if record is None:
                continue
            q_mz, q_adduct, q_peaks = self.ion(donor.query_row)
            r_mz, r_adduct, r_peaks = self.ion(donor.lib_row)
            for formula, posterior in formulas:
                delta = exact_mass(formula) - exact_mass(donor.formula)
                if abs(delta) <= 2 * TOL_DA:
                    continue
                compatible, direct, shifted = shift_pairs(q_peaks, r_peaks, delta, q_mz - r_mz, q_adduct, r_adduct)
                if not compatible:
                    continue
                stats["n_delta"] += 1
                stats["n_aligned"] += bool(len(direct) and len(shifted))
                if motifs is None:
                    motifs = motif_index([record for record in records if record is not None])
                menu = routes(record, counts(formula), motifs)
                if not menu:
                    continue
                stats["n_feasible"] += 1
                stats["n_routes"] += len(menu)
                atom, shuffle, annotated, overflow, variable = self.score(donor, menu, direct, shifted, r_adduct)
                stats["n_annotated"] += annotated
                stats["n_site_variable"] += variable
                stats["n_overflow"] += overflow
                ranks = _site_ranks(menu, atom, shuffle)
                prior = log(posterior) + 0.18 / (1 + donor.rank)
                for route in menu:
                    anchor = route.site.anchor
                    tickets.append(Ticket(i, formula, route, prior - 0.004 * route.site.removed.bit_count(),
                                          float(atom[anchor]), float(shuffle[anchor]), ranks[anchor],
                                          len(ranks), annotated))
        frozen = sorted(tickets, key=lambda ticket: -ticket.prior)[:ROUTE_CAP]
        stats["n_frozen"] = len(frozen)
        for i, arm in enumerate(RANKERS):
            stats[f"assemble_{arm}_pruned"] = sum(ticket.ranks[i] <= SITE_CAP for ticket in frozen)
        assembled = []
        for ticket in frozen:
            graph = assemble(records[ticket.donor], ticket.route)
            if graph_counts(graph) != counts(ticket.formula):
                raise ValueError("the guarded graph edit is outside its issued formula")
            drawing = to_smiles(graph)
            if drawing is not None:
                assembled.append((ticket, donors[ticket.donor], drawing))
        stats["n_assembled"] = len(assembled)
        return stats, assembled


def _rank(qid: int, assembled: list, keys: dict[str, str]) -> tuple[list, list]:
    valid = [(ticket, donor, drawing, keys[drawing]) for ticket, donor, drawing in assembled if keys[drawing]]
    candidates = []
    for arm in ARMS:
        name = arm.removesuffix("_pruned")
        objective = RANKERS.index(name)
        entries = valid if name == arm else [row for row in valid if row[0].ranks[objective] <= SITE_CAP]
        ordered = sorted(entries, key=lambda row: (-row[0].scores[objective], row[3], row[2]))
        seen = set()
        for ticket, _, drawing, key in ordered:
            if key in seen:
                continue
            seen.add(key)
            candidates.append((qid, arm, len(seen), key, ticket.formula, drawing, ticket.scores[objective]))
            if len(seen) == DRAW_CAP:
                break
    witnesses = {
        (qid, key, ticket.formula, donor.rank, ticket.route.site.anchor, ticket.anchors, ticket.annotated, *ticket.ranks)
        for ticket, donor, _, key in valid
    }
    return candidates, sorted(witnesses)


def _baselines(data: Path, c3: dict) -> tuple[dict[str, Path], dict]:
    direct = data / DIRECT / "nomination.json"
    direct_meta = read_json(direct)
    macro = data / MACRO / "exchange/draws.json"
    macro_meta = read_json(macro)
    slates = signed(data / MACRO / "slates/slates.json", macro_meta["inputs"]["slates"])
    if (direct_meta["config"]["format"] != "c3-formula-reach-v1"
            or macro_meta["config"]["format"] != "c3-macro-benchmark-v1"
            or direct_meta["inputs"]["panel"] != c3 or read_json(slates)["inputs"]["c3"] != c3):
        raise ValueError("the historical direct or rooted-exchange baseline has a different held cohort")
    rows = {"direct": _output(direct.with_name("direct.parquet"), direct_meta),
            "macro": _output(macro.with_name("draws.parquet"), macro_meta)}
    seal = {"direct": receipt.file_digest(direct), "macro": receipt.file_digest(macro),
            **{f"{arm}_rows": receipt.file_digest(path) for arm, path in rows.items()}}
    return rows, seal


def propose(data: Path, out: Path) -> None:
    from scripts.editsearch.c3_beam import _init_worker

    with usage.Scope() as measured:
        queries, formulas, donors, library, binding = _admission(data)
        _, baseline = _baselines(data, binding["c3"])
        _init_worker()
        drawings = donors["smiles"].unique().sort().to_list()
        geometry = Geometry(library, prepare_parents(drawings, workers=1))
        donor_map = defaultdict(list)
        for qid, rank, ref, query, drawing, formula in donors.select(
            "qid", "rank", "lib_row", "query_row", "smiles", "formula"
        ).iter_rows():
            donor_map[qid].append(Donor(rank, ref, query, drawing, formula))
        menu = defaultdict(list)
        for qid, formula, posterior in formulas.select("qid", "formula", "posterior").iter_rows():
            menu[qid].append((formula, posterior))
        results = {}
        diag = []
        for qid, pool in queries.select("qid", "pool").iter_rows():
            stats, candidates = geometry.propose(donor_map[qid], menu[qid])
            results[qid] = candidates
            diag.append((qid, pool, len(menu[qid]), *(stats[col] for col in DIAGNOSTICS),
                         *(stats[f"assemble_{arm}_pruned"] for arm in RANKERS)))
        all_drawings = sorted({drawing for candidates in results.values() for _, _, drawing in candidates})
        keys = dict(zip(all_drawings, metric_keys(all_drawings).astype(str), strict=True)) if all_drawings else {}
        candidate_rows, witnesses = [], []
        for qid, candidates in results.items():
            issued, attested = _rank(qid, candidates, keys)
            candidate_rows.extend(issued)
            witnesses.extend(attested)
        tables = {
            "queries.parquet": queries,
            "formulas.parquet": formulas,
            "donors.parquet": donors,
            "diagnostics.parquet": pl.DataFrame(diag, schema={
                "qid": pl.Int64, "pool": pl.String, "formulas": pl.Int64, **dict.fromkeys(DIAGNOSTICS, pl.Int64),
                **{f"assemble_{arm}_pruned": pl.Int64 for arm in RANKERS},
            }, orient="row"),
            "proposals.parquet": pl.DataFrame(candidate_rows, schema=CANDIDATE_SCHEMA, orient="row"),
            "witnesses.parquet": pl.DataFrame(witnesses, schema=WITNESS_SCHEMA, orient="row"),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as stage:
        for name, table in tables.items():
            table.write_parquet(stage / name)
        info = receipt.receipt({"c3": data / C3 / "manifest.json",
                                "shift_input_code": Path(__file__).with_name("c3_shift_inputs.py")},
                               {"format": FORMAT, "parents": binding, "baseline": baseline, "pools": POOLS,
                                "scope": measured.report(), "routes": ROUTE_CAP, "site_cap": SITE_CAP,
                                "draw_cap": DRAW_CAP, "formula_cap": FORMULAS, "donor_cap": DONORS,
                                "arms": ARMS, "site_edit": "one-port H substitution or rooted deletion/exchange"})
        info["outputs"] = {name: receipt.file_digest(stage / name) for name in tables}
        receipt.write(stage / "proposals.json", info)
    print(f"{len(donors)}/{binding['before_guard']} guarded donor rows; {len(drawings)} donor drawings; "
          f"{len(witnesses)} formula-exact donor-site witnesses; {len(candidate_rows)} issued rows", flush=True)


def _late(data: Path, queries: pl.DataFrame) -> tuple[pl.DataFrame, Path]:
    path = _truth_path(data / C3)
    truths = (pl.scan_parquet(path).filter(panel="clean_z").select("qid", "pool", "formula", "mkey")
              .sort("qid").collect())
    if (not truths.select("qid", "pool").equals(queries.select("qid", "pool"))
            or not truths["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or truths["formula"].null_count()):
        raise ValueError("the late clean-z truth does not match every signed query")
    return truths.rename({"mkey": "truth_key", "formula": "truth_formula"}), path


def _endpoints(population: pl.DataFrame, columns: tuple[str, ...]) -> dict:
    site = population.filter(pl.col("site_atom").is_not_null())
    base = population["prior"].is_not_null()
    metrics = {}
    for arm in ARMS:
        ranks = population[arm]
        hit = ranks.is_not_null()
        metrics[arm] = {
            "hits": int(hit.sum()), "mrr_at_25": float((1.0 / ranks).fill_null(0).mean()),
            "gains_vs_fixed_prior": int((hit & ~base).sum()), "drops_vs_fixed_prior": int((~hit & base).sum()),
            "new_outside_direct": int((hit & ~population["direct"]).sum()),
            "new_outside_direct_and_macro": int((hit & ~population["direct"] & ~population["macro"]).sum()),
            "direct_union": int((hit | population["direct"]).sum()),
            "direct_macro_union": int((hit | population["direct"] | population["macro"]).sum()),
        }
    return {
        "queries": len(population), "issued_truth_formula": int(population["issued_truth_formula"].sum()),
        "direct_support": int(population["direct"].sum()), "macro_support": int(population["macro"].sum()),
        "attainable_in_frozen_menu": int(population["attainable"].sum()),
        "attainable_outside_direct": int((population["attainable"] & ~population["direct"]).sum()),
        "site_eligible_truths": len(site),
        "site_bag_coverage": {name: int((population[name] > 0).sum()) for name in columns},
        "work_by_stage": {name: int(population[name].sum()) for name in columns},
        "site_conditional": {
            arm: {"top1": int((site[f"site_{arm}"] <= 1).sum()), "top2": int((site[f"site_{arm}"] <= SITE_CAP).sum()),
                  "mean_first_witness_rank": site[f"site_{arm}"].mean()}
            for arm in RANKERS
        },
        "candidate_metrics": metrics,
    }


def _verify_arms(rows: pl.DataFrame, allowed: pl.DataFrame) -> None:
    bounds = rows.group_by("qid", "arm").agg(lo=pl.col("rank").min(), hi=pl.col("rank").max(), n=pl.len())
    fixed = rows.filter(pl.col("arm").is_in(RANKERS))
    if (any(rows.null_count().row(0)) or not rows["arm"].is_in(ARMS).all()
            or not rows["mkey"].str.contains(r"^[A-Z]{14}$").fill_null(False).all()
            or not rows["score"].is_finite().all()
            or rows.select("qid", "arm", "mkey").is_duplicated().any()
            or rows.select("qid", "arm", "rank").is_duplicated().any()
            or rows.join(allowed.select("qid", "formula"), on=["qid", "formula"], how="anti").height
            or bounds.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) | (pl.col("n") > DRAW_CAP)).height
            or fixed.group_by("qid").agg(arms=pl.col("arm").n_unique()).filter(pl.col("arms") != len(RANKERS)).height
            or bounds.filter(pl.col("arm").is_in(RANKERS)).group_by("qid")
                     .agg(widths=pl.col("n").n_unique()).filter(pl.col("widths") > 1).height):
        raise ValueError("the sealed proposal arms differ in candidate identity, formula membership or issue width")


def read(data: Path, stage: Path, out: Path) -> None:
    seal = stage / "proposals.json"
    meta = read_json(seal)
    c3 = receipt.file_digest(data / C3 / "manifest.json")
    if (meta["config"]["format"] != FORMAT or meta["inputs"]["c3"] != c3 or meta["config"]["arms"] != list(ARMS)
            or meta["config"]["routes"] != ROUTE_CAP or meta["config"]["site_cap"] != SITE_CAP
            or meta["config"]["draw_cap"] != DRAW_CAP):
        raise ValueError("the C3 site comparison is outside its frozen policy")
    with usage.Scope() as measured:
        names = ("queries", "formulas", "donors", "proposals", "diagnostics", "witnesses")
        paths = {name: _output(stage / f"{name}.parquet", meta) for name in names}
        queries, formulas, proposals, witnesses, diag = (
            pl.read_parquet(paths[name]) for name in ("queries", "formulas", "proposals", "witnesses", "diagnostics"))
        _verify_arms(proposals, formulas)
        references, baseline = _baselines(data, c3)
        if baseline != meta["config"]["baseline"]:
            raise ValueError("historical direct and macro references changed after the site proposal was sealed")
        late, truth_path = _late(data, queries)
        if not diag.sort("qid").select("qid", "pool").equals(late.select("qid", "pool")):
            raise ValueError("site diagnostics omit a held-out query")
        values = (diag.join(late.drop("pool"), on="qid", validate="1:1")
                  .join(formulas.select("qid", pl.col("formula").alias("truth_formula"),
                                        issued_truth_formula=pl.lit(True)),
                        on=["qid", "truth_formula"], how="left", validate="m:1")
                  .with_columns(pl.col("issued_truth_formula").fill_null(False)))
        truth_columns = late.select("qid", pl.col("truth_key").alias("mkey"),
                                    pl.col("truth_formula").alias("formula"))
        hits = proposals.join(truth_columns, on=["qid", "mkey", "formula"], how="semi")
        observed = witnesses.join(truth_columns, on=["qid", "mkey", "formula"], how="semi")
        values = (values.join(hits.group_by("qid").agg(
                        pl.col("rank").filter(pl.col("arm") == arm).min().alias(arm) for arm in ARMS),
                        on="qid", how="left", validate="1:1")
                  .join(observed.group_by("qid").agg(attainable=pl.lit(True)),
                        on="qid", how="left", validate="1:1")
                  .with_columns(pl.col("attainable").fill_null(False)))
        # All arms get the same finite target set. A rank is conditional on at least two candidate sites
        # and on both measured channels being fragment-annotated for that exact edit's witness.
        site = observed.filter(pl.col("annotated") & (pl.col("n_anchors") >= 2))
        site_summary = site.group_by("qid").agg(pl.col(f"site_{arm}").min() for arm in RANKERS)
        values = values.join(site_summary, on="qid", how="left", validate="1:1")
        for name, path in references.items():
            rows = pl.scan_parquet(path)
            if name == "macro":
                rows = rows.filter(panel="clean_z")
            matched = rows.select("qid", "mkey").collect().join(
                late.select("qid", mkey=pl.col("truth_key")), on=["qid", "mkey"], how="semi")
            values = (values.join(matched.select("qid").unique().with_columns(pl.lit(True).alias(name)),
                                  on="qid", how="left", validate="1:1")
                      .with_columns(pl.col(name).fill_null(False)))
        metrics = {pool: _endpoints(values.filter(pl.col("pool") == pool), DIAGNOSTICS + tuple(
            f"assemble_{arm}_pruned" for arm in RANKERS)) for pool in POOLS}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _sealed_directory(out) as folder:
        per_query = folder / "per_query.parquet"
        values.drop("truth_key", "truth_formula").sort("qid").write_parquet(per_query)
        info = receipt.receipt({"proposal": seal, "truth": truth_path},
                               {"format": FORMAT, "baseline": baseline, "pools": metrics,
                                "scope": measured.report()})
        info["outputs"] = {per_query.name: receipt.file_digest(per_query)}
        receipt.write(folder / "read.json", info)
    print({pool: {arm: metrics[pool]["candidate_metrics"][arm]["hits"] for arm in ARMS} for pool in POOLS},
          flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    for step in ("propose", "read"):
        command = sub.add_parser(step)
        command.add_argument("--data", type=Path, default=ROOT / "data")
        command.add_argument("--out", type=Path, required=True)
        if step == "read":
            command.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    if args.step == "propose":
        propose(args.data, args.out)
    else:
        read(args.data, args.stage, args.out)


if __name__ == "__main__":
    main()
