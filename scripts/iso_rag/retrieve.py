"""Retrieve the same certified spectral donors for identical native acquisitions."""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import polars as pl

from casmi.analogs import K_SPECTRA, AnalogIndex, search_analogs
from casmi.chem import parse_adduct
from casmi.isoformer.library_pack import MAX_DONOR_WIDTH, MAX_DONORS
from casmi.spectra import LIB_ALIASES, SpectrumStore


def donor_width_fields(width: int) -> dict[str, int]:
    if type(width) is not int or not MAX_DONORS <= width <= MAX_DONOR_WIDTH:
        raise ValueError(f"donor width must be an integer in [{MAX_DONORS}, {MAX_DONOR_WIDTH}]")
    return {"donor_width": width, "peak_width": MAX_DONORS} if width > MAX_DONORS else {}


def extend_donors(prefix: pl.DataFrame, tail: pl.DataFrame, width: int, *, group: str, key: str) -> pl.DataFrame:
    """Append guarded, ordered analogs without displacing a peak slot or filling a legacy padding slot."""
    if not donor_width_fields(width):
        return prefix
    full = prefix.group_by(group).len().filter(pl.col("len") == MAX_DONORS).select(group)
    suffix = (tail.join(full, on=group, how="semi", maintain_order="left")
              .join(prefix.select(group, key), on=(group, key), how="anti", maintain_order="left")
              .unique([group, key], keep="first", maintain_order=True)
              .group_by(group, maintain_order=True).head(width - MAX_DONORS)
              .with_columns(rank=(pl.col(key).cum_count().over(group) + MAX_DONORS - 1).cast(prefix.schema["rank"]),
                            exact_eligible=pl.lit(False))
              .select(prefix.columns).cast(prefix.schema))
    return pl.concat([prefix, suffix]).sort(group, "rank")


def _physical(rows, size: int, name: str) -> np.ndarray:
    out = np.asarray(rows)
    if not out.size and out.ndim == 1:
        return np.empty(0, np.int64)
    if out.ndim != 1 or out.dtype.kind not in "iu" or out.min() < 0 or out.max() >= size:
        raise ValueError(f"{name} must be physical row indices in [0, {size})")
    return out.astype(np.int64, copy=False)


def _group_bags(bags, copy_exclusions, query_size, library_size, same_store):
    bags = bags.select("bag_id", "spectra").sort("bag_id")
    copies = copy_exclusions.select("bag_id", "exclude_spectra")
    if (any(bags.null_count().row(0)) or any(copies.null_count().row(0))
            or bags["bag_id"].is_duplicated().any() or copies["bag_id"].is_duplicated().any()
            or set(bags["bag_id"]) != set(copies["bag_id"])):
        raise ValueError("every frozen bag requires exactly one signed physical copy exclusion list")
    veto = dict(copies.iter_rows())
    grouped: dict[tuple[int, ...], tuple[int, set[int]]] = {}
    bag_ids, qids = [], []
    for bag_id, spectra in bags.iter_rows():
        scans = tuple(_physical(spectra, query_size, "query scans").tolist())
        if len(scans) != len(set(scans)):
            raise ValueError("a frozen query repeats a native physical spectrum")
        if scans not in grouped:
            grouped[scans] = (len(grouped), set(scans if same_store else ()))
        qid, blocked = grouped[scans]
        blocked.update(_physical(veto[bag_id], library_size, "copy exclusions").tolist())
        bag_ids.append(bag_id)
        qids.append(qid)
    queries = pl.DataFrame(
        [(qid, scans, sorted(blocked)) for scans, (qid, blocked) in grouped.items()],
        schema={"qid": pl.Int64, "spectra": pl.List(pl.Int64), "exclude_spectra": pl.List(pl.Int64)}, orient="row",
    )
    members = pl.DataFrame({"bag_id": bag_ids, "qid": qids}, schema={"bag_id": bags.schema["bag_id"], "qid": pl.Int64})
    return queries, members


def _exact_eligible(hits, query_store, reference_store, exact, tolerance, cross_adduct):
    qrows, rows = (hits[name].to_numpy() for name in ("query_row", "lib_row"))
    certified = exact[rows] & reference_store.high_res[rows]
    qad, rad = query_store.adduct_id[qrows], reference_store.adduct_id[rows]
    eligible = np.zeros(len(rows), dtype=bool)
    consider = np.flatnonzero(certified & (qad >= 0) & (rad >= 0))
    if not len(consider):
        return eligible
    qrow, rrow = qrows[consider], rows[consider]
    # Native query and library stores may number the same collection differently.
    qlib = query_store.meta["lib"].gather(qrow).replace(LIB_ALIASES)
    rlib = reference_store.meta["lib"].gather(rrow).replace(LIB_ALIASES)
    independent = qlib.is_not_null() & rlib.is_not_null() & (qlib != rlib)
    same_polarity = query_store.meta["mode"].gather(qrow) == reference_store.meta["mode"].gather(rrow)
    qnames, rnames = np.asarray(query_store.adducts.names), np.asarray(reference_store.adducts.names)
    qi, ri = qad[consider], rad[consider]
    delta = query_store.precursor_mz[qrow] - reference_store.precursor_mz[rrow]
    consistent = (qnames[qi] == rnames[ri]) & (np.abs(delta) <= tolerance)
    if cross_adduct:
        def offsets(names):
            ions = [parse_adduct(name) for name in names]
            return np.array([ion.neutral_mass(0) if ion and ion.n_mol == 1 and abs(ion.charge) == 1
                             else np.nan for ion in ions])

        consistent |= np.abs(delta + offsets(qnames)[qi] - offsets(rnames)[ri]) <= tolerance
    eligible[consider] = consistent & (independent & same_polarity).fill_null(False).to_numpy()
    return eligible


def retrieve_donors(
    bags: pl.DataFrame,
    copy_exclusions: pl.DataFrame,
    query_store: SpectrumStore,
    reference_store: SpectrumStore,
    index: AnalogIndex,
    structures: pl.DataFrame,
    *,
    allowed_rows: Sequence[int] | np.ndarray,
    exact_rows: Sequence[int] | np.ndarray,
    width: int = 4,
    search_depth: int = 32,
    workers: int = 1,
    precursor_da: float = .02,
    cross_adduct: bool = False,
    prefix_depth: int | None = None,
) -> pl.DataFrame:
    """Measured retrieval over signed sources, with no candidate or truth inputs.

    The caller binds the index to the physical reference store and supplies
    authorized row allowlists and complete copy closures per bag. Exact rows
    must already belong to the authorized donor universe. Restrictions that
    depend on the query belong in its exclusion list. The exact bit then
    requires a cross-collection compatible winning acquisition. The optional
    carrier correction compares reported singly charged monomer adducts in
    the same polarity. Ties use
    physical rows and candidates never influence rank, deduplication, or
    membership. The paired present/absent bags of one acquisition share all
    the same slots even if their supplied veto lists are different. A
    single-pivot builder can retain membership in its original shortlist at
    `prefix_depth` when retrieving deeper in the same Flash search.
    """
    if not 1 <= width <= search_depth <= K_SPECTRA:
        raise ValueError(f"require 1 <= width <= search_depth <= {K_SPECTRA}")
    if not math.isfinite(precursor_da) or precursor_da <= 0:
        raise ValueError("precursor tolerance must be positive and finite")
    same_store = query_store.path.resolve() == reference_store.path.resolve()
    if same_store and len(query_store) != len(reference_store):
        raise ValueError("shared query and library paths have inconsistent row spaces")
    size = len(reference_store)
    allowed = np.zeros(size, dtype=bool)
    exact = np.zeros(size, dtype=bool)
    allowed[_physical(allowed_rows, size, "authorized reference rows")] = True
    exact[_physical(exact_rows, size, "independent reference rows")] = True
    if (exact & ~allowed).any():
        raise ValueError("the independent reference lane must be authorized for retrieval")

    queries, members = _group_bags(bags, copy_exclusions, len(query_store), size, same_store)
    queries = queries.filter(pl.col("spectra").list.len() > 0)
    if prefix_depth is not None and (not 1 <= prefix_depth <= search_depth
                                     or (queries["spectra"].list.len() != 1).any()):
        raise ValueError("a nested Flash prefix requires one pivot per query and a valid search depth")
    if queries.height and allowed.any():
        hits = search_analogs(queries, query_store, index, workers=workers, k_analogs=search_depth,
                              rows=True, query_rows=True, exclude_index_rows=np.flatnonzero(~allowed))
    else:
        hits = pl.DataFrame(schema={"qid": pl.Int64, "mol_id": pl.Int64, "sim": pl.Float32,
                                    "lib_row": pl.Int64, "query_row": pl.Int64})
    lib_rows = _physical(hits["lib_row"].to_numpy(), size, "returned library hits")
    _physical(hits["query_row"].to_numpy(), len(query_store), "returned query hits")
    if not allowed[lib_rows].all() or not np.array_equal(reference_store.mol_id[lib_rows], hits["mol_id"].to_numpy()):
        raise ValueError("analog index returned an unauthorized row or the wrong physical library owner")
    hits = hits.join(queries, on="qid", how="left", validate="m:1")
    admitted = (pl.col("spectra").list.contains(pl.col("query_row"))
                & ~pl.col("exclude_spectra").list.contains(pl.col("lib_row"))
                & pl.col("sim").is_finite() & (pl.col("sim") > 0))
    if not hits.select(admitted.fill_null(False).all()).item():
        raise ValueError("analog index returned an excluded or unbound physical acquisition")

    owners = structures.select(pl.col("mol_id").cast(pl.Int64), key="metric_key", formula="formula")
    hits = hits.join(owners, on="mol_id", how="left", validate="m:1")
    if not hits.select(((pl.col("key").str.len_bytes() == 14) &
                        (pl.col("formula").str.len_bytes() > 0)).fill_null(False).all()).item():
        raise ValueError("retrieved library owner has no corrected metric key or formula")
    ordered = hits.sort("qid", "sim", "lib_row", "query_row", descending=[False, True, False, False])
    if prefix_depth is not None:
        # Published Flash rows are ascending in physical order within each
        # polarity. At one pivot the narrower search differs only by truncation.
        ordered = ordered.with_columns(in_prefix=pl.col("lib_row").cum_count().over("qid") <= prefix_depth)
    unique = (ordered.unique(["qid", "key"], keep="first", maintain_order=True)
              .group_by("qid", maintain_order=True).head(width)
              .with_columns(rank=pl.col("lib_row").cum_count().over("qid") - 1))
    ranked = unique.with_columns(
        exact_eligible=pl.Series(_exact_eligible(unique, query_store, reference_store, exact, precursor_da,
                                                  cross_adduct)),
    )
    return (members.join(ranked, on="qid", how="inner", validate="m:m")
            .select("bag_id", "lib_row", "key", "formula", "rank", "exact_eligible", "query_row", "sim",
                    *(["in_prefix"] if prefix_depth is not None else []))
            .sort("bag_id", "rank"))
