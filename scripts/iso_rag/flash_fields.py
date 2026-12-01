"""Project signed Flash similarity and literal metric identity onto Iso-RAG slots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from scripts.iso_rag.donor_signal_audit import checked, read

KEY = ("bag_id", "row")
EPSILON = 4 * np.finfo(np.float32).eps


def _check_values(scores: np.ndarray) -> np.ndarray:
    if not np.isfinite(scores).all() or np.any((scores <= 0) | (scores > 1 + EPSILON)):
        raise ValueError("recorded Flash similarities must be finite and in (0, 1] up to rounding")
    return np.minimum(scores, 1).astype(np.float32, copy=False)


def _compute_missing_flash(
    query_rows: np.ndarray,
    lib_rows: np.ndarray,
    query_store_path: Path,
    reference_store_path: Path,
) -> np.ndarray:
    """Compute exact hybrid Flash-Entropy similarity for (query_row, lib_row) pairs absent from the analog archive.

    Uses the exact same `_clean` preprocessing and `FlashEntropySearchCore.search_hybrid(ms2_tolerance_in_da=TOL_DA)`
    as `casmi.analogs.search_analogs`, achieving 0.00e+00 max diff against archived Flash scores.
    """
    if len(query_rows) == 0:
        return np.zeros(0, dtype=np.float32)
    from ms_entropy.entropy_search.flash_entropy_search_core import FlashEntropySearchCore

    from casmi.analogs import MAX_TOL_DA, TOL_DA, _clean
    from casmi.spectra import SpectrumStore

    qstore = SpectrumStore(query_store_path)
    rstore = SpectrumStore(reference_store_path)
    u_ref = np.unique(lib_rows)
    ref_to_i: dict[int, int] = {}
    specs: list[dict] = []
    for r in u_ref:
        pk = _clean(*rstore.peaks(int(r)), float(rstore.precursor_mz[r]))
        if len(pk) > 0:
            ref_to_i[int(r)] = len(specs)
            specs.append({"precursor_mz": float(rstore.precursor_mz[r]), "peaks": pk})
    if not specs:
        return np.zeros(len(query_rows), dtype=np.float32)
    core = FlashEntropySearchCore(max_ms2_tolerance_in_da=MAX_TOL_DA)
    core.build_index(specs)

    u_q = np.unique(query_rows)
    q_sims: dict[int, np.ndarray | None] = {}
    for q in u_q:
        qpk = _clean(*qstore.peaks(int(q)), float(qstore.precursor_mz[q]))
        if len(qpk) == 0:
            q_sims[int(q)] = None
        else:
            q_sims[int(q)] = core.search_hybrid(
                precursor_mz=float(qstore.precursor_mz[q]), peaks=qpk, ms2_tolerance_in_da=TOL_DA
            )
    out = np.zeros(len(query_rows), dtype=np.float32)
    for idx, (q, r) in enumerate(zip(query_rows, lib_rows, strict=True)):
        sims = q_sims[int(q)]
        ri = ref_to_i.get(int(r))
        if sims is not None and ri is not None:
            v = float(sims[ri])
            if np.isfinite(v) and v > 0.0:
                out[idx] = min(v, 1.0)
    return out


def _w1_scores(
    donors,
    bags,
    candidates,
    spec,
    coverage: Path,
    peak_width: int,
    *,
    recover_missing: bool = True,
) -> tuple[np.ndarray, dict]:
    archive_digest = spec["donor_source"]
    archive = read(checked(coverage, archive_digest))
    if archive["panel"] != "w1":
        raise ValueError("W1 Flash recovery requires the signed W1 analog archive")
    path = checked(coverage.with_name("donors.parquet"), archive["donors"])
    hits = pl.read_parquet(path, columns=["qid", "lib_row", "query_row", "sim", "metric_key"])
    lookup = candidates.select("bag_id", "qid").unique()
    ledger = (donors.join(lookup, on="bag_id", how="left", validate="m:1", maintain_order="left")
              .join(bags, on="bag_id", validate="m:1", maintain_order="left")
              .join(hits.cast({"qid": candidates.schema["qid"]}), on=("qid", "lib_row"), how="left",
                    suffix="_flash", validate="m:1", maintain_order="left"))
    known = ledger.filter(pl.col("sim_flash").is_not_null())
    if not known.select((pl.col("spectra").list.contains(pl.col("query_row_flash"))
                         & (pl.col("key") == pl.col("metric_key"))).fill_null(False).all()).item():
        raise ValueError("W1 archived winner is outside the signed bag or has a different metric key")
    tail = ledger.filter((pl.col("rank") >= peak_width) & pl.col("qid").is_not_null())
    if not tail.select(((pl.col("query_row") == pl.col("query_row_flash"))
                        & (pl.col("sim") == pl.col("sim_flash"))).fill_null(False).all()).item():
        raise ValueError("W1 tail disagrees with its archived Flash winner or similarity")
    score = np.zeros(ledger.height, dtype=np.float32)
    matched = ledger["sim_flash"].is_not_null().to_numpy()
    score[matched] = _check_values(known["sim_flash"].to_numpy())

    recovered_nonzero = 0
    recovered_total = 0
    stores = spec.get("stores", {})
    if recover_missing and "query_store" in stores and "reference_store" in stores:
        missing_mask = (~matched) & ledger["qid"].is_not_null().to_numpy()
        if missing_mask.any():
            q_rows = ledger["query_row"].to_numpy()[missing_mask]
            r_rows = ledger["lib_row"].to_numpy()[missing_mask]
            recovered = _compute_missing_flash(
                q_rows,
                r_rows,
                Path(stores["query_store"]["path"]),
                Path(stores["reference_store"]["path"]),
            )
            score[missing_mask] = recovered
            recovered_total = int(missing_mask.sum())
            recovered_nonzero = int(np.count_nonzero(recovered))

    return score, {"kind": "w1-guarded-flash-archive", "archive": archive_digest, "donors": archive["donors"],
                   "matched_prefix": known.filter(pl.col("rank") < peak_width).height,
                   "matched_tail": tail.height,
                   "recovered_missing_prefix": recovered_total,
                   "recovered_missing_nonzero": recovered_nonzero,
                   "unmapped_candidate_empty_slots": ledger["qid"].null_count()}


def _direct_source(spec):
    if spec.get("lane") == "fit":
        return "strict-fit-flash"
    if "held_reference" in spec.get("inputs", {}):
        return "independent-held-flash"
    if "donor_receipt" in spec.get("parents", {}):
        # Both C3 analog_any and the deeper clean-z archive store search_analogs.sim.
        return "clean-z-guarded-flash"
    if spec.get("exact_library") == {} and {"analog_guard", "donor_source"} <= spec.keys():
        return "guarded-external-eval-flash"
    raise ValueError("no authenticated Flash score semantics for this donor input")


def flash_fields(
    spec_path: Path, sidecar: Path, *, w1_coverage: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read [bag, donor] Flash and [candidate, donor] metric-key equality in sidecar order.

    For W1, supply the signed eval-pack.json for the guarded analog archive.
    A zero Flash score denotes an unmeasured slot or an aligned W1 donor absent
    from that archive. Literal key equality remains defined for masked donors.
    """
    spec, manifest = read(spec_path), read(sidecar / "manifest.json")
    origin = receipt.file_digest(spec_path)
    if spec["format"] != "iso-rag-input-v1" or origin != manifest["inputs"].get("origin"):
        raise ValueError("sidecar does not bind the supplied signed donor input")
    width, peak_width = spec.get("donor_width", 4), spec.get("peak_width", 4)
    wide = manifest["format"] == "iso-rag-sidecar-v2"
    if (manifest["format"] not in ("iso-rag-sidecar-v1", "iso-rag-sidecar-v2")
            or type(width) is not int or type(peak_width) is not int
            or not 1 <= width <= 25 or not 1 <= peak_width <= min(width, 4)
            or wide != (peak_width < width)
            or (manifest["width"], manifest.get("peak_width", manifest["width"])) != (width, peak_width)):
        raise ValueError("signed donor and peak widths differ")
    source_proof = {"input": origin, "sidecar": receipt.file_digest(sidecar / "manifest.json"),
                    "tables": {}, "arrays": {}, "width": width, "peak_width": peak_width}

    def table(role, name, columns):
        bound = spec["tables"][role]
        digest = bound["digest"]
        if digest != manifest["inputs"].get(name):
            raise ValueError(f"sidecar addresses a different {role} ledger")
        source_proof["tables"][name] = digest
        return pl.read_parquet(checked(spec_path.parent / bound["path"], digest), columns=columns)

    def array(name):
        digest = manifest["outputs"][name]
        source_proof["arrays"][name] = digest
        return np.load(checked(sidecar / name, digest), mmap_mode="r", allow_pickle=False)

    w1 = bool(spec.get("exact_library"))
    if w1 != (w1_coverage is not None):
        raise ValueError("W1 Flash recovery requires its signed eval-pack.json argument")
    bags = table("bags", "bags.parquet", ["bag_id", "spectra"]).sort("bag_id")
    candidates = table("candidates", "lists_s3.parquet", [*KEY, "key", *(["qid"] if w1 else [])]).sort(*KEY)
    donors = table("donors", "donors.parquet", [
        "bag_id", "lib_row", "query_row", "key", "rank", "sim", "exact_eligible",
    ]).filter(pl.col("rank") < width).sort("bag_id", "rank")
    bag_ids, candidate_keys = array("bag_ids.npy"), array("candidate_keys.npy")
    authorized = array("same_key.npy")
    shape = (len(bag_ids), width)
    if wide:
        presence = array("donor_present.npy")
    else:
        features = array("donor.npy")
        if features.ndim != 3 or features.shape[:2] != shape:
            raise ValueError("legacy donor measurements do not match the signed axes")
        presence = (features != 0).any(axis=-1)
    if (not np.array_equal(bag_ids, bags["bag_id"].to_numpy())
            or not np.array_equal(candidate_keys, candidates.select(*KEY).to_numpy())
            or presence.shape != shape or presence.dtype != bool
            or authorized.shape != (len(candidates), width) or authorized.dtype != bool
            or bags["bag_id"].is_duplicated().any() or candidates.select(*KEY).is_duplicated().any()
            or not candidates["bag_id"].is_in(bags["bag_id"].implode()).all()):
        raise ValueError("sidecar axes do not bind the signed bag and candidate ledgers")
    if (not all(t.select((pl.col("key").str.len_bytes() == 14).fill_null(False).all()).item()
                for t in (candidates, donors))
            or donors.null_count().sum_horizontal().item()
            or any(donors.select("bag_id", name).is_duplicated().any() for name in ("lib_row", "key"))
            or not (donors["rank"] == donors.select(pl.int_range(pl.len()).over("bag_id")).to_series()).all()
            or (donors["lib_row"] < 0).any()
            or donors.filter((pl.col("rank") >= peak_width) & pl.col("exact_eligible")).height):
        raise ValueError("invalid signed donor ranks, physical rows, or corrected metric keys")
    bound = donors.join(bags, on="bag_id", how="left", validate="m:1")
    if not bound.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item():
        raise ValueError("donor's reported query acquisition is outside its signed bag")

    donor_bags = np.searchsorted(bag_ids, donors["bag_id"].to_numpy())
    candidate_bags = np.searchsorted(bag_ids, candidates["bag_id"].to_numpy())
    ranks = donors["rank"].to_numpy()
    donor_keys = np.full(shape, b"", dtype="S14")
    donor_keys[donor_bags, ranks] = donors["key"].to_numpy().astype("S14")
    bearing = np.bincount(candidate_bags, minlength=len(bag_ids)) > 0
    if np.any(presence & ~((donor_keys != b"") & bearing[:, None])):
        raise ValueError("the measured donor mask addresses an unsigned physical slot")
    if w1:
        raw, proof = _w1_scores(donors, bags, candidates, spec, w1_coverage, peak_width)
    else:
        proof = {"kind": _direct_source(spec), "donors": source_proof["tables"]["donors.parquet"]}
        raw = _check_values(donors["sim"].to_numpy())
    flash = np.zeros(shape, dtype=np.float32)
    flash[donor_bags, ranks] = raw
    flash[~presence] = 0

    exact = np.zeros(shape, dtype=bool)
    exact[donor_bags, ranks] = donors["exact_eligible"].to_numpy()
    keys = candidates["key"].to_numpy().astype("S14")
    literal = np.empty(authorized.shape, dtype=bool)
    for start in range(0, len(keys), 32768):
        chunk = slice(start, start + 32768)
        at = candidate_bags[chunk]
        pairs = donor_keys[at] == keys[chunk, None]
        if not np.array_equal(authorized[chunk], pairs & exact[at]):
            raise ValueError("authorized identity is inconsistent with the signed literal donor keys")
        literal[chunk] = pairs
    source_proof.update(flash=proof, measured_flash_slots=int(np.count_nonzero(flash)),
                        measured_slots_without_flash=int((presence & (flash == 0)).sum()),
                        literal_pairs=int(literal.sum()))
    return flash, literal, source_proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="original signed input.json")
    parser.add_argument("--sidecar", type=Path, required=True, help="signed sidecar directory")
    parser.add_argument("--w1-coverage", type=Path, help="guarded W1 eval-pack.json")
    args = parser.parse_args()
    _, _, result = flash_fields(args.input, args.sidecar, w1_coverage=args.w1_coverage)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
