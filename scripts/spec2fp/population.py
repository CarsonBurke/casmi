"""Bind previously annotated acquisitions to the joint Spec2FP fit embargo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.spectra import LIB_INDEX, SpectrumStore
from scripts.analog_ctx.coverage import PANELS_INPUT, SIMDATA, checked, panel_inputs, reference_guard

ANNOTATED = Path("tmp/writer_lossless_20261123/wpack2_p128")
GUARD = SIMDATA / "guard-v2"
KEY_ARCHIVE = "tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet"
PACK_INPUTS = ("peak_off", "p_mz", "p_w", "p_n", "p_alt", "p_kind", "p_err", "s_adduct", "s_ce", "s_mol",
               "s_pmz", "m_formula")


def physical_map(corpus: SpectrumStore, pack: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Verify physical owner, precursor and adduct identity before accepting any pack row."""
    scans = pl.read_parquet(pack / "spectra.parquet").with_row_index("pack_row")
    owners = pl.read_parquet(pack / "molecules.parquet").select("mol_id", "key", "formula")
    index = scans["spec_id"].to_numpy()
    mol = scans["mol"].to_numpy()
    if (len(index) == 0 or index.min() < 0 or index.max() >= len(corpus) or (np.diff(index) <= 0).any()
            or mol.min() < 0 or mol.max() >= len(owners)):
        raise ValueError("the writer sidecar does not index distinct physical corpus rows and in-range pack owners")
    if not np.array_equal(corpus.mol_id[index], owners["mol_id"].to_numpy()[mol]):
        raise ValueError("the annotated spectrum owners differ from the measured corpus")
    if not np.array_equal(np.load(pack / "s_mol.npy", mmap_mode="r"), mol):
        raise ValueError("the compact acquisition owner array disagrees with the physical row table")
    if not np.array_equal(np.load(pack / "s_adduct.npy", mmap_mode="r"), corpus.adduct_id[index]):
        raise ValueError("the archived annotations have different adducts from the measured acquisitions")
    archived = np.load(pack / "s_pmz.npy", mmap_mode="r")
    if not np.array_equal(archived, corpus.precursor_mz[index].astype(archived.dtype)):
        raise ValueError("the archived precursor array does not address the same measured acquisitions")
    offsets = np.load(pack / "peak_off.npy", mmap_mode="r")
    raw_counts = corpus.peak_off[index + 1] - corpus.peak_off[index]
    cap = int(json.loads((pack / "build.json").read_text())["peaks_kept"])
    counts = np.diff(offsets)
    if (len(offsets) != len(scans) + 1 or offsets[0] != 0
            or not np.array_equal(raw_counts, scans["n_raw_peaks"])
            or not np.array_equal(counts, np.minimum(raw_counts, cap))):
        raise ValueError("the annotated peak offsets differ from the physical spectrum counts")
    scans = scans.with_columns(n_peaks=pl.Series(counts, dtype=pl.UInt16))
    return scans.rename({"spec_id": "spec_row", "mol": "pack_mol"}), owners


def cohort(scans: pl.DataFrame, corpus: SpectrumStore, role_rows: np.ndarray, blocked: np.ndarray,
           mkeys: pl.Series, outer: pl.Series, np_owner: np.ndarray, role: str) -> tuple[pl.DataFrame, dict]:
    if (role_rows.ndim != 1 or role_rows.dtype.kind not in "iu" or not len(role_rows)
            or role_rows[0] < 0 or role_rows[-1] >= len(corpus) or (np.diff(role_rows) <= 0).any()):
        raise ValueError(f"{role}: invalid or repeated physical row indices")
    released_owners = corpus.mol_id[role_rows]
    if mkeys.gather(released_owners).is_in(outer.implode()).any():
        raise ValueError(f"{role}: the signed source admits a held-out exact metric key")
    raw = scans.filter(pl.col("spec_row").is_in(pl.Series(role_rows).implode()))
    spec = raw["spec_row"].to_numpy()
    retained = ~blocked[spec]
    actual = spec[retained]
    owner = corpus.mol_id[actual]
    e180 = corpus.lib_id[actual] == LIB_INDEX["enveda-180"]
    stratum = np.where(e180, "e180", np.where(np_owner[owner], "public_np", "public_other"))
    table = raw.filter(pl.Series(retained)).select("spec_row", "pack_row", "pack_mol", "n_peaks").with_columns(
        mol_id=pl.Series(owner), stratum=pl.Series(stratum), split=pl.lit(role),
    )
    counts = (table.group_by("stratum").agg(scans=pl.len(), owners=pl.col("mol_id").n_unique(),
                                          peaks=pl.col("n_peaks").sum(), median_peaks=pl.col("n_peaks").median())
              .sort("stratum").to_dicts())
    return table, {"guarded_source_scans": len(role_rows), "in_annotated_store": len(raw),
                   "excluded_copy_or_series_scans": int((~retained).sum()), "admitted_scans": len(table),
                   "admitted_owners": int(np.unique(owner).size), "strata": counts}


def build(data: Path, out: Path, workers: int) -> dict:
    guard = data / GUARD
    pack = data / ANNOTATED
    manifest_path = guard / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != 2:
        raise ValueError("the Spec2FP population requires the signed guard v2")
    corpus = SpectrumStore(data / "corpus/spectra_store")
    checked(corpus.path / "meta.parquet", manifest["inputs"]["corpus/spectra_store/meta.parquet"])
    archive = checked(data / KEY_ARCHIVE, manifest["inputs"][KEY_ARCHIVE])
    identities = pl.read_parquet(archive, columns=["mol_id", "metric_key", "formula"])
    if (not np.array_equal(identities["mol_id"], np.arange(len(identities))) or identities["metric_key"].null_count()
            or (identities["metric_key"].str.len_bytes() != 14).any()):
        raise ValueError("corrected corpus metric keys are incomplete or unordered")

    scans, owners = physical_map(corpus, pack)
    if identities["formula"].gather(owners["mol_id"]).ne(owners["formula"]).any():
        raise ValueError("the archived subformula counts were generated under a different precursor formula")
    annotations = {field: (pack / (field + ".npy")).stat() for field in PACK_INPUTS}
    pack_stamp = {name: {"bytes": s.st_size, "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}
                  for name, s in annotations.items()}
    inputs = {}
    panels = {name: panel_inputs(data, name, inputs) for name in PANELS_INPUT}
    library = SpectrumStore(data / "library/spectra_store")
    _, blocked, extra = reference_guard(data, library, panels, workers)
    if len(blocked) < len(corpus):
        raise ValueError("copy embargo does not address the full measured corpus prefix")

    outer = pl.read_parquet(checked(guard / "outer-keys.parquet", manifest["outputs"]["outer-keys.parquet"]))["metric_key"]
    anchor_name = "e2s/isomers/anchors/own.npy"
    own = np.load(checked(data / anchor_name, manifest["inputs"][anchor_name]), mmap_mode="r")
    flags_path = data / "e2s/isomers/flags.npy"
    flags = np.load(flags_path, mmap_mode="r")
    np_owner = (own >= 0) & ((flags[own] & (COCONUT | LOTUS)) != 0)
    if len(np_owner) != len(identities):
        raise ValueError("natural-product anchors address another measured owner population")

    tables = {}
    results = {}
    for split in ("fit", "selection"):
        name = f"{split}-scans.npy"
        path = checked(guard / name, manifest["outputs"][name])
        role_rows = np.load(path, allow_pickle=False)
        tables[split], results[split] = cohort(scans, corpus, role_rows, blocked, identities["metric_key"],
                                              outer, np_owner, split)
    fit_keys = identities["metric_key"].gather(tables["fit"]["mol_id"].unique())
    selection_keys = identities["metric_key"].gather(tables["selection"]["mol_id"].unique())
    if selection_keys.is_in(fit_keys.implode()).any():
        raise ValueError("fit and internal selection share a metric-equivalent owner")
    if not len(tables["fit"]):
        raise ValueError("the annotation archive contains no eligible training acquisitions")

    for split, table in tables.items():
        table.write_parquet(out / f"{split}.parquet")
    return {"format": 1, "results": results, "guard": receipt.file_digest(manifest_path), "extra_embargo": extra,
            "held_panels": inputs, "np_flags": receipt.file_digest(flags_path),
            "writer_pack": {"build": receipt.file_digest(pack / "build.json"),
                            "spectra": receipt.file_digest(pack / "spectra.parquet"),
                            "molecules": receipt.file_digest(pack / "molecules.parquet"), "arrays": pack_stamp},
            "sources": receipt.source_digests(), "outputs": {p.name: receipt.file_digest(p) for p in out.glob("*.parquet")}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".population-") as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        with usage.Scope() as scope:
            result = build(args.data.resolve(), stage, grant())
        result["usage"] = scope.report()
        receipt.write(stage / "population.json", result)
        stage.rename(args.out)
    print(json.dumps(result["results"], indent=2), flush=True)


if __name__ == "__main__":
    main()
