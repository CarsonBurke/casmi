"""Clean measured fit pairs and formula-/ion-matched spectral swaps from signed R25."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi.chem import parse_adduct
from casmi.data.mirrors import groups
from casmi.forward.refit import signed
from casmi.structure.graph import graph_cache
from scripts.modifinder_align.donors import DonorBank, V4_CORPUS
from scripts.modifinder_align.run import Fingerprints
from scripts.subspec.library import _read, _signed_digest

R25 = Path("tmp/iso_rag_20261125/wide-donors/fit-input")
R25_SHA = "ecb790144ab15bf9bef51a9ccc7dfbfbcb17c3f4c2bfaa3229d997ea6fee6311"
KEY = r"^[A-Z]{14}$"
TANI_CHUNK = 8192


@dataclass(frozen=True)
class FitRoster:
    queries: pl.DataFrame
    candidates: pl.DataFrame
    references: pl.DataFrame
    audit: dict
    inputs: list[Path]


def _archive(data: Path) -> tuple[dict[str, Path], Path]:
    root = data / R25
    manifest = _signed_digest(root / "input.json", R25_SHA)
    seal = _read(manifest)
    if seal["lane"] != "fit" or not seal["fit_requires_exclusion"] or seal["donor_width"] != 25:
        raise ValueError("the archived input is outside the registered R25 fit cohort")
    paths = {name: signed(root / table["path"], table["digest"])
             for name, table in seal["tables"].items() if name != "reference_structures"}
    paths.update({name: signed(root / name, seal["outputs"][name])
                  for name in ("blocked-fit-bags.parquet", "fit-copy-witnesses.parquet", "held-copy-witnesses.parquet")})
    return paths, manifest


def _copy_scope(data: Path, bank: DonorBank, paths: dict) -> tuple[np.ndarray, np.ndarray, pl.Series, dict, list[Path]]:
    root = data / V4_CORPUS
    seal = _read(root / "manifest.json")
    cp, kp = (signed(root / n, seal["outputs"][n]) for n in ("copy-components.npz", "blocked-keys.parquet"))
    bound = pl.read_parquet(kp)["metric_key"]
    size = len(bank.store)
    within = lambda a: (a >= 0) & (a < size)

    # The original physical prefixes have already been checked by DonorBank.
    # Re-close the additional registered R25 copies before exposing any role.
    lives = pl.read_parquet(paths["fit-copy-witnesses.parquet"])
    qr, rr = lives["query_row"].to_numpy(), lives["reference_row"].to_numpy()
    use = within(qr) & within(rr)
    with np.load(cp, allow_pickle=False) as comp:
        base_scan, base_root = comp["scan"], comp["root"]
        if not (within(base_scan).all() and within(base_root).all()):
            raise ValueError("V4 copy roots do not address the corpus acquisition coordinates")
        root_scan = groups(size, np.concatenate((base_scan, qr[use])), np.concatenate((base_root, rr[use])))
    held_raw = pl.read_parquet(paths["held-copy-witnesses.parquet"])["fit_row"].to_numpy()
    held_rows = held_raw[within(held_raw)]
    held_components = np.unique(root_scan[held_rows])
    veto_scans = np.isin(root_scan, held_components)
    held_owners = np.unique(bank.store.mol_id[veto_scans])
    extra_keys = bank.owners.filter(pl.col("mol_id").is_in(pl.Series(held_owners).cast(pl.Int64).implode()))["metric_key"]
    blocked_keys = pl.concat([bound, extra_keys]).unique()
    forbidden_ids = bank.owners.filter(pl.col("metric_key").is_in(blocked_keys.implode()))["mol_id"].to_numpy()
    allowed = bank._allowed & ~veto_scans & ~np.isin(bank.store.mol_id, forbidden_ids)
    return allowed, root_scan, blocked_keys, {
        "r25_fit_copy_links_in_corpus": int(use.sum()),
        "r25_held_copy_scans_in_corpus": int(np.unique(held_rows).size),
        "r25_held_copy_components": int(held_components.size),
        "r25_extra_key_veto": blocked_keys.n_unique() - bound.n_unique(),
        "additionally_excluded_measured_scans": int(bank._allowed.sum() - allowed.sum()),
    }, [cp, kp]


def _valid_scans(ids: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    valid = (ids >= 0) & (ids < len(allowed))
    valid[valid] &= allowed[ids[valid]]
    return valid


def _equivalent_adduct(archived: str, physical: str) -> bool:
    if archived == physical:
        return True
    left = parse_adduct(archived) if archived else None
    right = parse_adduct(physical) if physical else None
    return (left is not None and right is not None and left.n_mol == right.n_mol
            and left.charge == right.charge and dict(left.delta) == dict(right.delta))


def _base_pairs(bank: DonorBank, paths: dict, allowed: np.ndarray, copy: np.ndarray
                ) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    store = bank.store
    fit = pl.read_parquet(paths["bags"]).rename({"qid": "archived_qid", "bag_id": "qid"})
    deny = pl.read_parquet(paths["blocked-fit-bags.parquet"]).rename({"bag_id": "qid"})
    if fit["truth_key"].n_unique() != len(fit) or fit["split"].unique().to_list() != ["fit"]:
        raise ValueError("the archived fit bags no longer bind one independent metric key per measured owner")
    valid_bag = fit.join(deny, on="qid", how="anti")
    bindings = valid_bag.select("qid", pl.col("spectra").alias("query_row")).explode("query_row").drop_nulls()
    tape = pl.read_parquet(paths["donors"]).rename({
        "bag_id": "qid", "lib_row": "scan", "sim": "similarity",
    }).select("qid", "query_row", "scan", "key", "formula", "rank", "similarity")
    number = len(tape)
    tape = tape.join(bindings, on=["qid", "query_row"], how="semi")
    qr, dr = tape["query_row"].to_numpy(), tape["scan"].to_numpy()
    measured = _valid_scans(qr, allowed) & _valid_scans(dr, allowed)
    tape = tape.filter(pl.Series(measured))
    qr, dr = tape["query_row"].to_numpy(), tape["scan"].to_numpy()
    same_key_check = tape.join(valid_bag.select("qid", "truth_key", qmol="mol_id"), on="qid", validate="m:1")
    if not np.array_equal(store.mol_id[same_key_check["query_row"].to_numpy()], same_key_check["qmol"].to_numpy()):
        raise ValueError("an archived R25 query points to a different measured owner")
    tape = tape.with_columns(mol_id=pl.Series(store.mol_id[dr], dtype=pl.Int64),
                             root=pl.Series(copy[dr]),
                             different_copy=pl.Series(copy[qr] != copy[dr]))
    tape = tape.join(bank.owners.select("mol_id", "smiles", "packed_row", "metric_key",
                                       packed_formula="formula"), on="mol_id", validate="m:1", how="left")
    if (tape["metric_key"].null_count() or not tape["key"].equals(tape["metric_key"], check_names=False)
            or not tape["formula"].equals(tape["packed_formula"], check_names=False)):
        raise ValueError("an archived R25 reference no longer agrees with the signed V4 identity atlas")
    tape = (tape.drop("metric_key", "packed_formula").filter("different_copy")
            .join(valid_bag.select("qid", "truth_key"), on="qid", validate="m:1")
            .filter(pl.col("key") != pl.col("truth_key")).drop("different_copy", "truth_key"))
    qr, dr = tape["query_row"].to_numpy(), tape["scan"].to_numpy()
    ion_q, ion_r = store.adduct_id[qr], store.adduct_id[dr]
    ce_q = np.isfinite(store.ce[qr]).any(axis=1)
    ce_r = np.isfinite(store.ce[dr]).any(axis=1)
    shift = np.abs(store.precursor_mz[qr] - store.precursor_mz[dr]) > .5
    tape = tape.with_columns(same_ion=pl.Series(ion_q == ion_r), mass_shift=pl.Series(shift),
                             both_ce=pl.Series(ce_q & ce_r))

    query = (tape.select("qid", qscan="query_row").unique()
             .join(valid_bag.drop("spectra"), on="qid", validate="1:1")
             .join(bank.owners.select("mol_id", truth_smiles="smiles", key_bound="metric_key",
                                      formula_bound="formula"), on="mol_id", validate="m:1", how="left"))
    if query.filter(~pl.col("key_bound").eq_missing(pl.col("truth_key")) |
                    ~pl.col("formula_bound").eq_missing(pl.col("truth_formula")) |
                    pl.col("truth_smiles").is_null()).height:
        raise ValueError("an archived fit truth differs from its signed measured identity")
    qs = query["qscan"].to_numpy()
    query = query.select("qid", "qscan", "group", "truth_key", "truth_formula", "truth_smiles", "mol_id", "adduct")
    query = query.with_columns(
        ion=pl.Series(store.adduct_id[qs]),
        library=pl.Series(store.lib_id[qs]),
        root=pl.Series(copy[qs]),
        precursor=pl.Series(store.precursor_mz[qs]),
        spectra=pl.col("qscan").implode().over("qid"),
        family=pl.col("group"),
    )
    observed = np.asarray(store.adducts.names)[store.adduct_id[qs]]
    recorded = query["adduct"].to_list()
    equivalent = np.fromiter((_equivalent_adduct(origin, raw) for origin, raw in zip(recorded, observed, strict=True)),
                             dtype=np.bool_, count=len(query))
    discrepant = [(a, str(b)) for a, b, ok in zip(recorded, observed, equivalent, strict=True) if not ok]
    physical_pairs = len(tape)
    query = query.with_columns(pl.Series("adduct", observed)).filter(pl.Series(equivalent))
    tape = tape.join(query.select("qid"), on="qid", how="semi")
    useful = tape.filter(pl.col("same_ion") & pl.col("mass_shift"))
    return query, tape, {
        "r25_archived_bags": fit.height,
        "r25_archived_pairs": number,
        "strict_v4_both_roles_pairs": int(measured.sum()),
        "copy_distinct_key_distinct_pairs": physical_pairs,
        "query_adduct_conflict_bags": len(discrepant),
        "query_adduct_conflict_examples": [list(pair) for pair in list(dict.fromkeys(discrepant))[:6]],
        "matched_adduct_roster_pairs": tape.height,
        "copy_distinct_bags": query.height,
        "same_ion_shift_pairs": useful.height,
        "same_ion_shift_bags": useful["qid"].n_unique(),
        "same_ion_shift_both_ce_pairs": int(useful["both_ce"].sum()),
        "directed_owner_pairs": (tape.join(query.select("qid", "truth_key"), on="qid", validate="m:1")
                                   .select(pl.struct("truth_key", "key").n_unique()).item()),
    }


def _rivals(queries: pl.DataFrame, paths: dict, forbidden: pl.Series) -> pl.DataFrame:
    rows = pl.scan_parquet(paths["candidates"]).select(
        pl.col("bag_id").alias("qid"), "row", "key", "formula", "origin", "is_true", "rank")
    drawings = pl.scan_parquet(paths["drawings"])
    q = queries.select("qid", "truth_key", "truth_formula", "truth_smiles")
    return (rows.filter(
                pl.col("origin").is_in(["switch1", "same_formula"]) & ~pl.col("is_true")
                & pl.col("key").str.contains(KEY) & ~pl.col("key").is_in(forbidden.implode()))
            .join(q.lazy(), on="qid", validate="m:1")
            .filter((pl.col("formula") == pl.col("truth_formula")) & (pl.col("key") != pl.col("truth_key")))
            .join(drawings, on="row", validate="m:1")
            .sort("qid", "rank", "key")
            .unique(["qid", "key"], keep="first", maintain_order=True).collect())


def _swap_menu(queries: pl.DataFrame, tape: pl.DataFrame, bank: DonorBank,
               allowed: np.ndarray, copy: np.ndarray) -> pl.DataFrame:
    store = bank.store
    rows = np.flatnonzero(allowed)
    pmz = store.precursor_mz
    scan_info = pl.DataFrame({
        "swap_scan": rows, "swap_root": copy[rows], "mol_id": np.asarray(store.mol_id[rows], dtype=np.int64),
        "ion": store.adduct_id[rows], "swap_library": store.lib_id[rows], "swap_pmz": pmz[rows],
        "peak_count": store.peak_off[rows + 1] - store.peak_off[rows],
    })
    scan_info = scan_info.join(bank.owners.select("mol_id", swap_key="metric_key", swap_smiles="smiles",
                                                 truth_formula="formula"), on="mol_id", validate="m:1")
    source = queries.select("qid", "truth_key", "truth_smiles", "truth_formula", "ion", "root", "library", "precursor")
    available = (
        scan_info.join(source.select("truth_formula", "ion").unique(), on=["truth_formula", "ion"], how="semi")
        .sort(["peak_count", "swap_scan"], descending=[True, False])
        .unique(["truth_formula", "ion", "swap_key", "swap_library"], keep="first")
    )
    combos = source.join(available, on=["truth_formula", "ion"], how="inner")
    tolerance = pl.max_horizontal(pl.lit(.012), pl.col("precursor") * 20.e-6)
    # A swapped query must not become a donor's own spectrum or an admitted copy.
    return (combos.filter(
                (pl.col("truth_key") != pl.col("swap_key")) & (pl.col("root") != pl.col("swap_root"))
                & ((pl.col("precursor") - pl.col("swap_pmz")).abs() <= tolerance))
            .join(tape.select("qid", swap_key="key").unique(), on=["qid", "swap_key"], how="anti")
            .join(tape.select("qid", swap_root="root").unique(), on=["qid", "swap_root"], how="anti")
            .select("qid", "truth_smiles", "swap_smiles", "swap_scan", "swap_key", "swap_root", "swap_library",
                    same_library=pl.col("library") == pl.col("swap_library")))


def _row_tanimoto(table: pl.DataFrame, book: Fingerprints, left: str, right: str) -> np.ndarray:
    x = np.fromiter((book.rows.get(s, -1) for s in table[left]), np.int64, count=len(table))
    y = np.fromiter((book.rows.get(s, -1) for s in table[right]), np.int64, count=len(table))
    ans = np.full(len(table), -1., dtype=np.float32)
    support = np.flatnonzero((x >= 0) & (y >= 0))
    for start in range(0, len(support), TANI_CHUNK):
        part = support[start:start + TANI_CHUNK]
        ax, ay = book.bits[x[part]], book.bits[y[part]]
        both = np.bitwise_count(ax & ay).sum(axis=1, dtype=np.int32)
        either = np.bitwise_count(ax | ay).sum(axis=1, dtype=np.int32)
        ans[part] = both / np.maximum(1, either)
    return ans


def fit_roster(data: Path, bank: DonorBank, *, cap: int | None = 8192, negatives: int = 11,
               references: int = 4, require_swap: bool = True) -> FitRoster:
    """Count the clean archive and prepare bounded, same-formula contrasts for DiffSpec."""
    if (cap is not None and cap < 1) or not 7 <= negatives <= 15 or not 1 <= references <= 25:
        raise ValueError("the fit needs 8–16 candidates and 1–25 measured references per group")
    paths, manifest = _archive(data)
    allowed, copy, forbidden, audit, copy_inputs = _copy_scope(data, bank, paths)
    q, tape, pair_audit = _base_pairs(bank, paths, allowed, copy)
    audit.update(pair_audit)
    q = q.join(tape.group_by("qid").agg(pl.col("similarity").max().alias("best_sim")), on="qid", validate="1:1")
    rival = _rivals(q, paths, forbidden)
    graph = graph_cache()
    names = pl.concat([rival["smiles"], q["truth_smiles"].rename("smiles")]).unique()
    graph_bind = graph.found(names)
    status = graph.columns()["status"][graph_bind["row"].to_numpy()]
    present = graph_bind.filter(pl.Series(status == 0)).select("smiles")
    q = q.join(present.rename({"smiles": "truth_smiles"}), on="truth_smiles", how="semi")
    rival = rival.join(present, on="smiles", how="semi").join(q.select("qid"), on="qid", how="semi")
    enough = rival.group_by("qid").len().filter(pl.col("len") >= 7).select("qid")
    q = q.join(enough, on="qid", how="semi")
    rival = rival.join(enough, on="qid", how="semi")
    audit.update({"unique_graph_drawings_requested": names.n_unique(), "unique_cached_graph_drawings": len(present),
                  "graph_generation": graph.generation(), "bags_with_at_least_seven_cached_rivals": q.height})
    swapping = _swap_menu(q, tape, bank, allowed, copy)
    audit.update({"available_swap_scan_pairs": swapping.height, "bags_with_distinct_formula_ion_swap": swapping["qid"].n_unique()})
    # Fingerprints only choose hard training rivals and physical swap partners. They never enter the scorer.
    fp_names = set(pl.concat([q["truth_smiles"], rival["smiles"], swapping["swap_smiles"]]).unique())
    fp = Fingerprints(fp_names)
    swaps = (swapping.with_columns(swap_tani=pl.Series(_row_tanimoto(swapping, fp, "truth_smiles", "swap_smiles")))
             .sort(["qid", "same_library", "swap_tani", "swap_scan"], descending=[False, True, True, False])
             .unique("qid", keep="first", maintain_order=True)
             .select("qid", "swap_scan", "swap_key", "swap_root", "swap_tani", "same_library"))
    q = q.join(swaps, on="qid", how="inner" if require_swap else "left", validate="1:1")
    if cap is not None:
        q = q.with_columns(_mix=pl.col("truth_key").hash(seed=20261126)).sort("_mix", "qid").head(cap).drop("_mix")
    q = q.sort("qid")
    ids = q.select("qid")
    rival = rival.join(ids, on="qid", how="semi")
    rival = (rival.with_columns(_tani=pl.Series(_row_tanimoto(rival, fp, "truth_smiles", "smiles")),
                                _switch=pl.col("origin") == "switch1")
             .sort(["qid", "_switch", "_tani", "rank", "key"], descending=[False, True, True, False, False])
             .group_by("qid", maintain_order=True).head(negatives)
             .with_columns(slot=pl.col("key").cum_count().over("qid").cast(pl.Int64)))
    cand = pl.concat([
        q.select("qid", key="truth_key", smiles="truth_smiles", formula="truth_formula",
                 is_true=pl.lit(True), slot=pl.lit(0, pl.Int64), origin=pl.lit("truth")),
        rival.select("qid", "key", "smiles", "formula", "is_true", "slot", "origin"),
    ]).sort("qid", "slot").with_columns(ik14=pl.col("key"))
    take = (tape.join(ids, on="qid", how="semi")
            .sort(["qid", "rank", "scan"], descending=False)
            .group_by("qid", maintain_order=True).head(references)
            .select("qid", "query_row", "scan", "key", "smiles", "formula", "packed_row", "mol_id",
                    "similarity", "rank", "same_ion", "mass_shift", "both_ce"))
    if (not len(q) or cand["key"].is_in(forbidden.implode()).any()
            or take["key"].is_in(forbidden.implode()).any() or q["truth_key"].is_in(forbidden.implode()).any()
            or q["swap_key"].is_in(forbidden.implode()).fill_null(False).any()):
        raise ValueError("the training roster is empty or exposed a forbidden exact metric key")
    if len(q) != take["qid"].n_unique() or (cand.group_by("qid").len()["len"] < 8).any():
        raise ValueError("a selected clean query lacks its registered candidates or reference")
    audit.update({
        "fit_bags": len(q),
        "fit_candidate_rows": len(cand),
        "fit_switch1_rows": cand.filter(pl.col("origin") == "switch1").height,
        "fit_same_formula_db_rows": cand.filter(pl.col("origin") == "same_formula").height,
        "fit_reference_rows": len(take),
        "fit_same_ion_shift_references": take.filter(pl.col("same_ion") & pl.col("mass_shift")).height,
        "fit_swap_same_library": int(q["same_library"].fill_null(False).sum()),
        "fit_swap_median_tanimoto": q.filter(pl.col("swap_tani") >= 0)["swap_tani"].median(),
        "fingerprints": fp.audit,
        "different_copy_and_metric_roles": True,
    })
    return FitRoster(q, cand, take, audit, [manifest, *paths.values(), *copy_inputs])
