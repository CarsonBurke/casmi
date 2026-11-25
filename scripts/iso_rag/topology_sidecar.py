"""Project guarded W1 edit-site and full exact-scan diagnostics to native library rows."""

from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from rdkit import Chem

from casmi import receipt, usage
from casmi.analog_ctx.diffspec import mcs_sites
from casmi.analogs import TOL_DA
from casmi.chem import MONOISOTOPIC
from casmi.e2s.kpack import PackedStore, rows_id
from casmi.isoformer.library import MAX_LIBRARY_DONORS, MAX_PEAK_DONORS, PEAK_FEATURES, PEAK_FIELDS
from casmi.isoformer.library_exact import CANDIDATE
from casmi.molstore import atom_features, bond_features
from casmi.spectra import AdductVocab

RAG = Path("tmp/iso_rag_20261125")
CELL = ("bag_id", "row")
DONOR = ("bag_id", "rank", "lib_row", "donor_key")
EXACT_ARM = "prefix_owners_full"
MAX_WITNESSES = 132
NEUTRAL = PEAK_FIELDS.index("shifted_sqrt_i")
LOSS = PEAK_FIELDS.index("neutral_loss_sqrt_i")


class SignedInputs:
    """Read the needed byte ranges through the two receipts and their shared parent."""

    def __init__(self, data: Path):
        root = data / RAG
        self.base = root / "v4-flash-sidecars/w1-r25"
        self.origin = root / "wide-donors/w1-input"
        self.diff = root / "diffspecnet-w1-ab"
        self.exact = root / "e2e-full-scan-c1-overlay"
        self.inputs = {}
        self.parent = self.read("base", self.base / "manifest.json")
        self.local = self.read("localization_receipt", self.diff / "read.json")
        self.scans = self.read("full_scan_receipt", self.exact / "read.json")
        self.spec = self.read("origin", self.origin / "input.json", self.parent["inputs"]["origin"])
        if (
            self.parent["format"] != "iso-rag-sidecar-v3"
            or (self.parent["width"], self.parent["peak_width"]) != (MAX_LIBRARY_DONORS, MAX_PEAK_DONORS)
            or any(r["inputs"]["sidecar"] != self.inputs["base"] for r in (self.local, self.scans))
            or self.local["inputs"]["origin"] != self.inputs["origin"]
            or self.scans["inputs"]["spec"] != self.inputs["origin"]
        ):
            raise ValueError("diagnostics must bind the same native W1 R25 parent and origin")

    def checked(self, role: str, path: Path, expected: dict | None = None) -> Path:
        digest = receipt.file_digest(path)
        if expected is not None and digest != expected:
            raise ValueError(f"signed topology source changed: {path}")
        self.inputs[role] = digest
        return path

    def read(self, role: str, path: Path, expected: dict | None = None) -> dict:
        return json.loads(self.checked(role, path, expected).read_text())

    def array(self, role: str) -> np.ndarray:
        name = f"{role}.npy"
        return np.load(
            self.checked(name, self.base / name, self.parent["outputs"][name]),
            mmap_mode="r", allow_pickle=False,
        )

    def table(self, role: str, name: str, columns: list[str]) -> pl.DataFrame:
        item = self.spec["tables"][role]
        if item["digest"] != self.parent["inputs"][name]:
            raise ValueError(f"origin and parent {role} bindings differ")
        return pl.read_parquet(self.checked(role, self.origin / item["path"], item["digest"]), columns=columns)

    def store(self, role: str, name: str) -> Path:
        store = self.spec["stores"][role]
        namespace = "spectra" if role == "packed" else role
        key = f"{namespace}/{name}"
        if store["files"][name] != self.parent["inputs"][key]:
            raise ValueError(f"origin and parent {key} bindings differ")
        return self.checked(key, self.origin / store["path"] / name, store["files"][name])


def pack_exact(
    features: pl.DataFrame,
    candidates: pl.DataFrame,
    exact_key: np.ndarray,
    present: np.ndarray,
    candidate_bags: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Require the native candidate key and a measured exact-eligible prefix owner."""
    addressed = features.join(
        candidates.select(*CANDIDATE, "cell", "ok"),
        on=CANDIDATE, how="left", validate="1:1",
    )
    if (addressed["cell"].null_count() or not addressed["ok"].all(ignore_nulls=False)
            or not addressed.select(pl.col(EXACT_ARM).drop_nulls().is_between(0., 1.).all()).item()):
        raise ValueError("full-scan evidence has a foreign native candidate or invalid cosine")
    measured = addressed.filter(pl.col(EXACT_ARM).is_not_null())
    cells = measured["cell"].to_numpy()
    if not (exact_key[cells] & present[candidate_bags[cells]]).any(axis=1).all():
        raise ValueError("full-scan evidence has no measured exact-eligible prefix owner")
    score = np.zeros(len(candidates), dtype=np.float32)
    valid = np.zeros(len(candidates), dtype=bool)
    score[cells] = measured[EXACT_ARM].to_numpy()
    valid[cells] = True
    return score, valid


def bind_witnesses(
    roster: pl.DataFrame,
    donors: pl.DataFrame,
    candidates: pl.DataFrame,
    literal_key: np.ndarray,
    present: np.ndarray,
    candidate_bags: np.ndarray,
) -> pl.DataFrame:
    """Keep the measured physical donor slot and withhold candidate-own-key analogs."""
    joined = (
        roster.join(donors, on=DONOR, how="left", validate="m:1")
        .join(candidates.select(*CANDIDATE, "cell", "ok"), on=CELL, how="left", validate="m:1")
    )
    if (
        joined.select(*CELL, "rank").is_duplicated().any()
        or joined["donor_formula"].null_count()
        or joined["cell"].null_count()
        or not joined["ok"].all(ignore_nulls=False)
    ):
        raise ValueError("localization witnesses do not bind distinct physical candidate/donor rows")
    cells, slots = (joined[name].to_numpy() for name in ("cell", "rank"))
    if (
        (joined["key"] == joined["donor_key"]).any()
        or literal_key[cells, slots].any()
        or not present[candidate_bags[cells], slots].all()
    ):
        raise ValueError("localization needs a measured donor with a different literal candidate key")
    return joined


def pack_sites(witnesses: pl.DataFrame, graph: PackedStore, cells: int, width: int) -> tuple:
    """MCS bits are indexed by the original drawn atom order, checked against the packed graph."""
    core = np.zeros((cells, width, 2), dtype=np.int64)
    modified = np.zeros_like(core)
    valid = np.zeros((cells, width), dtype=bool)

    @cache
    def parsed(smiles):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"invalid signed drawing: {smiles!r}")
        return molecule

    @cache
    def native(row, smiles):
        molecule = parsed(smiles)
        bonds, values = bond_features(molecule)
        native_bonds, native_values = graph.bond_arrays(row)
        if (
            not np.array_equal(graph.atoms(row), atom_features(molecule))
            or not np.array_equal(native_bonds, bonds)
            or not np.array_equal(native_values, values)
        ):
            raise ValueError(f"signed drawing and packed graph disagree on the native atom order for row {row}")
        return molecule

    @cache
    def mapped(candidate, donor):
        return mcs_sites(candidate, donor)

    for cell, slot, row, draw, reference in witnesses.select(
        "cell", "rank", "row", "smiles", "ref_draw"
    ).iter_rows():
        if not 0 <= row < len(graph):
            raise ValueError(f"localization witness addresses an unknown native graph row {row}")
        sites = mapped(native(row, draw), parsed(reference))
        if sites is not None and any(sites[0].core):
            core[cell, slot], modified[cell, slot] = sites[0]
            valid[cell, slot] = True
    return core, modified, valid


def physical_shift(
    precursor: np.ndarray,
    carrier: np.ndarray,
    water: np.ndarray,
    carrier_peak: np.ndarray,
    loss_peak: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpret the signed alignment lanes only when they distinguish an edit from water loss."""
    tolerance = 2 * TOL_DA
    carrier_delta = carrier[:, 0] - carrier[:, 1]
    neutral_delta = precursor[:, 0] - precursor[:, 1] - carrier_delta
    if not (np.isfinite(carrier_delta).all() and np.isfinite(neutral_delta).all()):
        raise ValueError("a measured shift lacks physical precursor or carrier metadata")
    same_carrier = np.abs(carrier_delta) <= tolerance
    if (carrier_peak & same_carrier).any():
        raise ValueError("a carrier-adjusted peak addresses carriers inside the same mass window")
    interpretable = (water[:, 0] == water[:, 1]) & (np.abs(neutral_delta) > tolerance)
    loss_is_shift = loss_peak & same_carrier & interpretable
    shifted = (carrier_peak & interpretable) | loss_is_shift
    return loss_is_shift, np.where(shifted, neutral_delta, 0.)


def pack_shifts(
    source: SignedInputs,
    selected: pl.DataFrame,
    reference: pl.DataFrame,
    bag_ids: np.ndarray,
    candidate_bags: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve each peak through its query acquisition and the measured physical donor slot."""
    keys, peak = source.array("peak_keys"), source.array("peak")
    width = valid.shape[1]
    if keys.shape != (len(peak), 3) or peak.shape != (len(keys), width, PEAK_FEATURES):
        raise ValueError("physical peak rows do not match the signed aligned width")
    peak_bags = np.searchsorted(bag_ids, keys[:, 0])
    if (peak_bags >= len(bag_ids)).any() or not np.array_equal(bag_ids[peak_bags], keys[:, 0]):
        raise ValueError("an aligned peak has a foreign bag")
    active = np.zeros((len(bag_ids), width), dtype=bool)
    np.logical_or.at(active, candidate_bags, valid)
    neutral_hit, loss_hit = peak[..., NEUTRAL] > 0, peak[..., LOSS] > 0
    peak_idx, slot = np.nonzero(active[peak_bags] & (neutral_hit | loss_hit))
    loss_is_shift = np.zeros((len(keys), width), dtype=bool)
    delta = np.zeros((len(keys), width), dtype=np.float32)
    if not len(peak_idx):
        return loss_is_shift, delta

    signed_slots = selected.select("bag_id", "rank", "lib_row").unique()
    donor_rows = np.full_like(active, -1, dtype=np.int64)
    donor_rows[np.searchsorted(bag_ids, signed_slots["bag_id"].to_numpy()), signed_slots["rank"].to_numpy()] = (
        signed_slots["lib_row"].to_numpy()
    )
    qrow, drow = keys[peak_idx, 1], donor_rows[peak_bags[peak_idx], slot]
    if (drow < 0).any() or (qrow < 0).any():
        raise ValueError("a measured shift addresses an unknown physical scan")
    q_adduct, q_precursor, q_carrier = (
        np.load(source.store("packed", name), mmap_mode="r", allow_pickle=False)
        for name in ("adduct_id.npy", "precursor_mz.npy", "carrier_mass.npy")
    )
    qv, dv = (
        AdductVocab(source.store(name, "adducts.txt").read_text().splitlines())
        for name in ("query_store", "reference_store")
    )
    if (qrow >= len(q_adduct)).any() or q_adduct.shape != q_precursor.shape or q_adduct.shape != q_carrier.shape:
        raise ValueError("an aligned query acquisition is outside the signed spectrum store")
    qi, di = q_adduct[qrow], reference["adduct_id"].to_numpy()[drow]
    if (qi < 0).any() or (di < 0).any() or (qi >= len(qv)).any() or (di >= len(dv)).any():
        raise ValueError("an aligned acquisition lacks a signed adduct")
    if not np.array_equal(q_carrier[qrow], qv.carrier_mass[qi], equal_nan=True):
        raise ValueError("packed query carrier and signed adduct vocabulary differ")

    def true_carrier(vocab, indices):
        masses = vocab.carrier_mass[indices]
        # Packed spectra use NaN for the default proton carrier.
        return np.where(np.isnan(masses), vocab.charge[indices] * MONOISOTOPIC["H"], masses)

    loss_is_shift[peak_idx, slot], delta[peak_idx, slot] = physical_shift(
        np.column_stack((q_precursor[qrow], reference["precursor_mz"].to_numpy()[drow])),
        np.column_stack((true_carrier(qv, qi), true_carrier(dv, di))),
        np.column_stack((qv.water[qi], dv.water[di])),
        neutral_hit[peak_idx, slot],
        loss_hit[peak_idx, slot],
    )
    return loss_is_shift, delta


def build(source: SignedInputs) -> tuple[dict[str, np.ndarray], dict]:
    width = source.parent["peak_width"]
    candidates = (
        source.table("candidates", "lists_s3.parquet", [*CANDIDATE, "ok"])
        .sort(CELL).with_row_index("cell")
    )
    bags = source.table("bags", "bags.parquet", ["bag_id"]).sort("bag_id")
    bag_ids, candidate_keys = source.array("bag_ids"), source.array("candidate_keys")
    present, exact_key, literal_key = (source.array(name) for name in ("donor_present", "same_key", "same_metric_key"))
    candidate_bags = np.searchsorted(bag_ids, candidates["bag_id"].to_numpy())
    if (
        not np.array_equal(bag_ids, bags["bag_id"].to_numpy())
        or not np.array_equal(candidate_keys, candidates.select(*CELL).to_numpy())
        or bags["bag_id"].is_duplicated().any()
        or candidates.select(*CELL).is_duplicated().any()
        or not candidates["bag_id"].is_in(bags["bag_id"].implode()).all()
        or present.shape != (len(bag_ids), source.parent["width"])
        or any(x.shape != (len(candidates), source.parent["width"]) for x in (exact_key, literal_key))
        or any(x.dtype != bool for x in (present, exact_key, literal_key))
    ):
        raise ValueError("signed masks and native W1 candidate or bag ledger axes differ")

    exact_path = source.checked(
        "full_scan_features", source.exact / "exact-features.parquet", source.scans["inputs"]["exact_features"]
    )
    exact_features = pl.read_parquet(exact_path, columns=[*CANDIDATE, EXACT_ARM])
    score, exact_valid = pack_exact(
        exact_features, candidates, exact_key[:, :width], present[:, :width], candidate_bags,
    )
    local_path = source.checked(
        "localization", source.diff / "localization.parquet", source.local["inputs"]["localization"]
    )
    roster = pl.read_parquet(local_path, columns=[*DONOR, "row", "mapped"])
    if not 0 < len(roster) <= MAX_WITNESSES or len(roster) != source.local["config"]["pairs"]:
        raise ValueError("localization roster exceeds the fixed W1 diagnostic scope")
    prefix = roster.filter(pl.col("rank") < width)
    donors = source.table(
        "donors", "donors.parquet", ["bag_id", "rank", "lib_row", "key", "formula"]
    ).rename({"key": "donor_key", "formula": "donor_formula"})
    selected = bind_witnesses(prefix, donors, candidates, literal_key, present, candidate_bags).filter("mapped")

    ref = source.table("reference_structures", "reference_structures.parquet", ["mol_id", "metric_key", "formula", "smiles"])
    reference = pl.read_parquet(
        source.store("reference_store", "meta.parquet"), columns=["mol_id", "adduct_id", "precursor_mz"],
    )
    owners = reference["mol_id"]
    physical = selected["lib_row"].to_numpy()
    if (physical < 0).any() or (physical >= len(owners)).any():
        raise ValueError("localization witness lies outside the signed reference store")
    drawings = source.table("drawings", "drawings.parquet", ["row", "smiles"])
    selected = (
        selected.with_columns(pl.Series("mol_id", owners.to_numpy()[physical], dtype=ref.schema["mol_id"]))
        .join(
            ref.rename({"smiles": "ref_draw"}),
            left_on=("mol_id", "donor_key", "donor_formula"),
            right_on=("mol_id", "metric_key", "formula"),
            how="left", validate="m:1",
        )
        .join(drawings, on="row", how="left", validate="m:1")
    )
    if selected["smiles"].null_count() or selected["ref_draw"].null_count():
        raise ValueError("localization witness lacks its signed candidate drawing or measured reference owner")
    graph_path = source.store("graph", "packed.json").parent
    if not rows_id(graph_path):
        raise ValueError("topology requires a native packed graph row-order identifier")
    core, modified, valid = pack_sites(selected, PackedStore(graph_path), len(candidates), width)
    loss_is_shift, delta = pack_shifts(source, selected, reference, bag_ids, candidate_bags, valid)
    return {
        "mcs_core": core, "mcs_modified": modified, "mcs_valid": valid,
        "exact_scan_score": score, "exact_scan_valid": exact_valid,
        "loss_is_neutral_shift": loss_is_shift, "neutral_delta": delta,
    }, {
        "native_candidates": len(candidates), "source_witnesses": len(roster), "prefix_witnesses": len(prefix),
        "mcs_recomputed": len(selected), "mcs_valid": int(valid.sum()), "full_scan_source_rows": len(exact_features),
        "exact_scan_valid": int(exact_valid.sum()), "exact_scan_pool": EXACT_ARM,
        "loss_shift_peaks": int(loss_is_shift.sum()), "all_shift_peaks": int(np.count_nonzero(delta)),
    }


def run(data: Path, out: Path) -> dict:
    if out.exists():
        raise FileExistsError(out)
    source = SignedInputs(data)
    with usage.Scope() as scope:
        arrays, report = build(source)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix=".topology-") as tmp:
            stage = Path(tmp) / "arrays"
            stage.mkdir()
            outputs = {}
            for role, array in arrays.items():
                path = stage / f"{role}.npy"
                np.save(path, array, allow_pickle=False)
                outputs[path.name] = receipt.file_digest(path)
            report["usage"] = scope.report()
            manifest = {
                "format": "iso-rag-topology-v1", "purpose": "diagnostic",
                "base_sha256": source.inputs["base"]["sha256"], "outputs": outputs,
                "inputs": source.inputs, "config": report, "source": receipt.source_digests(),
                "versions": receipt.versions(),
            }
            receipt.write(stage / "manifest.json", manifest)
            stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.data.resolve(), args.out.resolve())
    print(result["config"], flush=True)


if __name__ == "__main__":
    main()
