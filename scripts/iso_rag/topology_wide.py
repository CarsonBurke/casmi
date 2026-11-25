"""Build a label-free sparse R25 topology companion to the signed W1 slate."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.e2s.kpack import PackedStore, rows_id
from casmi.isoformer.library import MAX_LIBRARY_DONORS, MAX_PEAK_DONORS, PAIR_FEATURES
from scripts.iso_rag.topology_sidecar import (
    CANDIDATE,
    CELL,
    DONOR,
    EXACT_ARM,
    RAG,
    SignedInputs,
    bind_witnesses,
    pack_exact,
    pack_sites,
)

BAG_CAP = 64
BAG_PROBE_CAP = 12
PAIR_CAP = 2
MIN_TANIMOTO = 0.45


class WideInputs(SignedInputs):
    """Bind the guarded physical parent and independent exact scan comparator."""

    def __init__(self, data: Path):
        root = data / RAG
        self.base = root / "v4-flash-sidecars/w1-r25"
        self.origin = root / "wide-donors/w1-input"
        self.exact = root / "e2e-full-scan-c1-overlay"
        self.inputs = {}
        self.parent = self.read("base", self.base / "manifest.json")
        self.scans = self.read("full_scan_receipt", self.exact / "read.json")
        self.spec = self.read("origin", self.origin / "input.json", self.parent["inputs"]["origin"])
        if (
            self.parent["format"] != "iso-rag-sidecar-v3"
            or (self.parent["width"], self.parent["peak_width"]) != (MAX_LIBRARY_DONORS, MAX_PEAK_DONORS)
            or self.scans["inputs"]["sidecar"] != self.inputs["base"]
            or self.scans["inputs"]["spec"] != self.inputs["origin"]
        ):
            raise ValueError("the exact comparator must bind the native W1 R25 parent and origin")


def midpoint_bags(n_bags: int) -> np.ndarray:
    """Choose one signed bag position at each equal-sized ID stratum midpoint."""
    strata = min(BAG_CAP, n_bags)
    if strata == 0:
        return np.empty(0, dtype=np.int64)
    return ((2 * np.arange(strata, dtype=np.int64) + 1) * n_bags) // (2 * strata)


def select_pairs(
    tanimoto: np.ndarray,
    flash: np.ndarray,
    present: np.ndarray,
    own: np.ndarray,
    ok: np.ndarray,
    stratum: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Take top guarded pairs with physical rank rotation before global refill.

    Returned candidate indices are relative to the bag. The eligibility mask
    retains full candidate×donor coverage for the outcome receipt.
    """
    if (
        not np.isfinite(tanimoto).all()
        or not np.isfinite(flash).all()
        or (tanimoto < 0).any() or (tanimoto > 1).any()
        or (flash < 0).any() or (flash > 1).any()
    ):
        raise ValueError("signed Morgan and Flash similarity must lie in [0, 1]")
    eligible = (
        ok[:, None] & present[None, :] & (flash[None, :] > 0) & ~own & (tanimoto >= MIN_TANIMOTO)
    )
    cell, rank = np.nonzero(eligible)
    confidence = flash[rank].astype(np.float64) ** 4 * tanimoto[cell, rank]
    order = np.lexsort((rank, cell, -confidence))
    ranked = np.column_stack((cell[order], rank[order]))
    picked: set[tuple[int, int]] = set()
    counts = np.zeros(len(tanimoto), dtype=np.int64)

    def take(c: int, r: int) -> bool:
        if counts[c] >= PAIR_CAP or (c, r) in picked:
            return False
        picked.add((c, r))
        counts[c] += 1
        return True

    width = len(flash)
    for offset in range(width):
        r = (offset + stratum) % width
        for c in ranked[ranked[:, 1] == r, 0]:
            if take(c, r):
                break
        if len(picked) == BAG_PROBE_CAP:
            break
    if len(picked) < BAG_PROBE_CAP:
        for c, r in ranked:
            take(c, r)
            if len(picked) == BAG_PROBE_CAP:
                break
    return np.asarray(sorted(picked), dtype=np.int64).reshape(-1, 2), eligible


def nominate(
    bag_ids: np.ndarray,
    candidate_keys: np.ndarray,
    ok: np.ndarray,
    pairs: np.ndarray,
    flash: np.ndarray,
    present: np.ndarray,
    literal: np.ndarray,
) -> tuple[np.ndarray, dict]:
    sparse = []
    sample = midpoint_bags(len(bag_ids))
    cells_read = eligible_pairs = eligible_candidates = 0
    for stratum, bag_index in enumerate(sample):
        start, end = np.searchsorted(candidate_keys[:, 0], bag_ids[bag_index], side="left"), np.searchsorted(
            candidate_keys[:, 0], bag_ids[bag_index], side="right"
        )
        slate = slice(start, end)
        selected, eligible = select_pairs(
            pairs[slate, :, 0], flash[bag_index], present[bag_index], literal[slate], ok[slate], stratum,
        )
        selected[:, 0] += start
        sparse.append(selected)
        cells_read += int(end - start)
        eligible_pairs += int(eligible.sum())
        eligible_candidates += int(eligible.any(axis=1).sum())
    chosen = np.concatenate(sparse) if sparse else np.empty((0, 2), dtype=np.int64)
    return chosen, {
        "sampled_bag_ids": bag_ids[sample].tolist(),
        "sampled_native_candidates": cells_read,
        "eligible_pair_count": eligible_pairs,
        "eligible_candidate_count": eligible_candidates,
        "probe_count": len(chosen),
        "probed_candidate_count": len(np.unique(chosen[:, 0])),
        "probes_by_rank": np.bincount(chosen[:, 1], minlength=MAX_LIBRARY_DONORS).tolist(),
    }


def certify_sites(
    selected: pl.DataFrame, graph: PackedStore,
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Reuse the native graph validator and mapper on a compact probe axis."""
    selected = selected.sort("cell", "rank")
    compact = selected.drop("cell", "rank").with_row_index("cell").with_columns(pl.lit(0).alias("rank"))
    cores, modified, valid = pack_sites(compact, graph, len(selected), 1)
    keep = valid[:, 0]
    rows = selected.filter(pl.Series(keep))
    keys = np.ascontiguousarray(rows.select("cell", "rank").to_numpy(), dtype=np.int64)
    return rows, keys, cores[keep, 0], modified[keep, 0]


def build(source: WideInputs) -> tuple[dict[str, np.ndarray], dict]:
    from scripts.iso_rag.topology_wide_peaks import pack_wide_peaks

    width = MAX_LIBRARY_DONORS
    candidates = source.table("candidates", "lists_s3.parquet", [*CANDIDATE, "ok"]).sort(CELL).with_row_index("cell")
    bags = source.table("bags", "bags.parquet", ["bag_id", "spectra"]).sort("bag_id")
    bag_ids, candidate_keys, pairs, flash, present, exact, literal = (
        source.array(role) for role in ("bag_ids", "candidate_keys", "pair", "flash_entropy",
                                        "donor_present", "same_key", "same_metric_key")
    )
    if (
        bag_ids.dtype != np.int64 or candidate_keys.dtype != np.int64
        or not np.array_equal(bag_ids, bags["bag_id"].to_numpy())
        or not np.array_equal(candidate_keys, candidates.select(*CELL).to_numpy())
        or bags["bag_id"].is_duplicated().any() or bags["bag_id"].null_count()
        or candidates.select(*CELL).is_duplicated().any() or candidates["ok"].null_count()
        or not candidates["bag_id"].is_in(bags["bag_id"].implode()).all()
        or present.shape != (len(bags), width) or flash.shape != present.shape
        or pairs.shape != (len(candidates), width, PAIR_FEATURES)
        or any(x.shape != (len(candidates), width) for x in (exact, literal))
        or any(x.dtype != bool for x in (present, exact, literal))
    ):
        raise ValueError("signed W1 feature arrays and native candidate or bag ledger axes differ")
    candidate_bags = np.searchsorted(bag_ids, candidate_keys[:, 0])
    exact_path = source.checked(
        "full_scan_features", source.exact / "exact-features.parquet", source.scans["inputs"]["exact_features"]
    )
    exact_features = pl.read_parquet(exact_path, columns=[*CANDIDATE, EXACT_ARM])
    prefix = MAX_PEAK_DONORS
    score, exact_valid = pack_exact(exact_features, candidates, exact[:, :prefix], present[:, :prefix], candidate_bags)

    probes, report = nominate(bag_ids, candidate_keys, candidates["ok"].to_numpy(), pairs, flash, present, literal)
    donors = source.table(
        "donors", "donors.parquet", ["bag_id", "rank", "lib_row", "key", "formula"]
    ).rename({"key": "donor_key", "formula": "donor_formula"})
    roster = pl.DataFrame(
        {
            "bag_id": candidate_keys[probes[:, 0], 0], "rank": probes[:, 1],
            "row": candidate_keys[probes[:, 0], 1],
        }
    ).cast({"bag_id": donors.schema["bag_id"], "rank": donors.schema["rank"], "row": candidates.schema["row"]})
    roster = roster.join(donors.select(*DONOR), on=("bag_id", "rank"), how="left", validate="m:1")
    selected = bind_witnesses(roster, donors, candidates, literal, present, candidate_bags)

    ref = source.table("reference_structures", "reference_structures.parquet", ["mol_id", "metric_key", "formula", "smiles"])
    reference = pl.read_parquet(
        source.store("reference_store", "meta.parquet"), columns=["mol_id", "adduct_id", "precursor_mz"],
    )
    physical = selected["lib_row"].to_numpy()
    if (physical < 0).any() or (physical >= len(reference)).any():
        raise ValueError("a selected physical donor lies outside the signed reference store")
    drawings = source.table("drawings", "drawings.parquet", ["row", "smiles"])
    selected = (
        selected.with_columns(pl.Series("mol_id", reference["mol_id"].to_numpy()[physical], dtype=ref.schema["mol_id"]))
        .join(
            ref.rename({"smiles": "ref_draw"}),
            left_on=("mol_id", "donor_key", "donor_formula"),
            right_on=("mol_id", "metric_key", "formula"),
            how="left", validate="m:1",
        )
        .join(drawings, on="row", how="left", validate="m:1")
    )
    if selected["smiles"].null_count() or selected["ref_draw"].null_count():
        raise ValueError("a selected pair lacks its signed native drawing or measured reference owner")
    graph_path = source.store("graph", "packed.json").parent
    if not rows_id(graph_path):
        raise ValueError("topology requires a native packed graph row-order identifier")
    mapped, site_keys, cores, modified = certify_sites(selected, PackedStore(graph_path))
    ions, values = pack_wide_peaks(source, mapped, bags, reference)
    measured_slots = set(zip(ions[:, 0], ions[:, 3], strict=True))
    measured_sites = np.asarray([
        (bag, rank) in measured_slots for bag, rank in mapped.select("bag_id", "rank").iter_rows()
    ], dtype=bool)
    mcs_only_count = len(site_keys)
    mcs_only_candidate_count = len(np.unique(site_keys[:, 0]))
    site_keys, cores, modified = (array[measured_sites] for array in (site_keys, cores, modified))
    return {
        "site_keys": site_keys, "mcs_core": cores, "mcs_modified": modified,
        "exact_scan_score": score, "exact_scan_valid": exact_valid,
        "ion_keys": ions, "ion": values,
    }, {
        **report, "native_candidates": len(candidates), "bag_cap": BAG_CAP, "bag_probe_cap": BAG_PROBE_CAP,
        "pair_cap": PAIR_CAP, "minimum_tanimoto": MIN_TANIMOTO, "site_count": len(site_keys),
        "site_candidate_count": len(np.unique(site_keys[:, 0])),
        "mcs_only_count": mcs_only_count, "mcs_only_candidate_count": mcs_only_candidate_count,
        "sites_by_rank": np.bincount(site_keys[:, 1], minlength=width).tolist(),
        "tail_site_count": int((site_keys[:, 1] >= prefix).sum()),
        "exact_scan_valid": int(exact_valid.sum()), "exact_scan_pool": EXACT_ARM,
        "ion_count": len(ions), "tail_ion_count": int((ions[:, 3] >= prefix).sum()),
        "shifted_ion_count": int((values[:, 1] > 0).sum()),
        "ions_by_rank": np.bincount(ions[:, 3], minlength=width).tolist(),
    }


def run(data: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    source = WideInputs(data)
    with usage.Scope() as scope:
        arrays, report = build(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix=".topology-wide-") as tmp:
            stage = Path(tmp) / "arrays"
            stage.mkdir()
            outputs = {}
            for name, values in arrays.items():
                path = stage / f"{name}.npy"
                np.save(path, values, allow_pickle=False)
                outputs[path.name] = receipt.file_digest(path)
            report["usage"] = scope.report()
            manifest = {
                "format": "iso-rag-topology-v2", "purpose": "diagnostic", "config": report,
                "base_sha256": source.inputs["base"]["sha256"], "inputs": source.inputs, "outputs": outputs,
                "source": receipt.source_digests(), "versions": receipt.versions(),
            }
            receipt.write(stage / "manifest.json", manifest)
            stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.data.resolve(), args.out.resolve())["config"], flush=True)


if __name__ == "__main__":
    main()
