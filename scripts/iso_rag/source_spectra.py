"""Inventory approved public spectra releases against the cleaned CASMI corpus.

Read MassSpecGym drawings and record metadata without loading its peak columns.
Only traceable HMDB experimental records and the explicitly admitted GNPS
depositors' archive enter the physical-copy comparison.
"""

from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import parse_adduct
from casmi.compile_cache import grant
from casmi.data import corpus, enveda180, gnps, hmdb, massbank
from casmi.data.domains import HIGH_RES, instrument_domain
from casmi.data.mirrors import is_copy, pairs_with
from casmi.spectra import SpectrumStore

MSG_PATHS = {
    "massspecgym_v1": "massspecgym/MassSpecGym.tsv",
    "massspecgym_v1_5": "massspecgym/MassSpecGym1.5.tsv",
}
GNPS_PATH = "gnps2/GNPS-NIST14-MATCHES/GNPS-NIST14-MATCHES.mgf"
GNPS_FIRST_DOWNLOAD = "gnps_nist14_matches/GNPS-NIST14-MATCHES.mgf"
ENV_PATH = "enveda180_zenodo/enveda-180-filtered.parquet"
FIT_PATH = "competition/train.parquet"
LMSD_SPECTRA = "lipidmaps/standards_spectra-2026-11-24.json"
LMSD_STRUCTURES = "lipidmaps/lipidmaps_ids_cc0-2026-11-24.tsv"
HMDB_PATH = "hmdb/msms_experimental/hmdb_experimental_msms_spectra.zip"
HMDB_STRUCTURES = "hmdb/structures.zip"
MASSBANK_MSP = "massbank/MassBank_NISTformat.msp"
MASSBANK_CATALOG = "massbank/MassBank.json"
MONA_PATH = "mona/MoNA-export-LC-MS-MS_Spectra-msp.zip"
SOURCES = (*MSG_PATHS, "gnps_nist14_matches", "lipidmaps_standards",
           "hmdb_experimental", "enveda180", "competition_train")
ACQUISITION = {
    "precursor_mz": pl.Float64, "mode": pl.String, "adduct": pl.String,
    "n_peaks": pl.UInt32, "admissible_ms2": pl.Boolean, "copy_of_corpus": pl.Boolean,
}
BASE = {
    "source": pl.String, "record_id": pl.String, "smiles": pl.String,
    "ik14": pl.String, "formula": pl.String, "metric_key": pl.String, "n_records": pl.UInt32,
    "provenance": pl.String, "refusal": pl.String,
}
FORMAT = "iso-rag-public-spectral-sources-v1"
COPY_BATCH = 2048


def ledger(frame: pl.DataFrame, source: str, provenance: str | pl.Expr) -> pl.DataFrame:
    """Keep source membership separate from measured independent reference coverage."""
    frame = frame.with_columns(
        source=pl.lit(source), provenance=pl.lit(provenance) if isinstance(provenance, str) else provenance,
    )
    defaults = {"n_records": 1}
    return frame.select(
        *(pl.col(name).cast(dtype) if name in frame else pl.lit(defaults.get(name), dtype=dtype).alias(name)
          for name, dtype in (BASE | ACQUISITION).items()),
    )


def msg_metadata(path: Path, source: str) -> pl.DataFrame:
    rows = (pl.scan_csv(path, separator="\t", infer_schema=False)
            .select(record_id="identifier", smiles="smiles", ik14=pl.col("inchikey").str.slice(0, 14),
                    formula="formula", precursor_mz=pl.col("precursor_mz").cast(pl.Float64), adduct="adduct")
            .collect(engine="streaming"))
    return ledger(rows.with_columns(
        mode=pl.when(pl.col("adduct").str.ends_with("+")).then(pl.lit("positive"))
        .when(pl.col("adduct").str.ends_with("-")).then(pl.lit("negative")),
        refusal=pl.lit("no_per_record_upstream_acquisition_lineage"),
    ), source, "official_MSG_structure_labels")


def msg_overlap(v1: pl.DataFrame, v15: pl.DataFrame) -> dict:
    fields = ["record_id", "ik14", "formula", "precursor_mz", "adduct", "smiles"]
    if (v1["record_id"].null_count() or v15["record_id"].null_count()
            or not v1["record_id"].is_unique().all() or not v15["record_id"].is_unique().all()):
        raise ValueError("MassSpecGym accessions must be non-null and unique within each version")
    matched = v1.select(fields).join(v15.select(fields), on="record_id", validate="1:1", suffix="_v15")
    return {
        "shared_accessions": matched.height, "v1_only": v1.height - matched.height,
        "v1_5_only": v15.height - matched.height,
    } | {f"{field}_changed": matched.select(
        (~pl.col(field).eq_missing(pl.col(f"{field}_v15"))).sum(),
    ).item() for field in fields[1:]}


def _peaks(rows: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arrays = rows.select("ms2_mzs", "ms2_normalized_intensities").to_arrow()
    mz, intensity = (arrays.column(i).combine_chunks() for i in range(2))
    off = mz.offsets.to_numpy().astype(np.int64, copy=False)
    if not np.array_equal(off, intensity.offsets.to_numpy()):
        raise ValueError("mismatched fragment and intensity counts in the licensed source")
    return corpus.clean_peaks(off, mz.values.to_numpy(), intensity.values.to_numpy(), rows["precursor_mz"].to_numpy())


def _corpus_copies(store: SpectrumStore, mz, intensity, off, precursor, mode) -> np.ndarray:
    """The project's equal-count physical copy rule, across structure labels."""
    found = np.zeros(len(precursor), dtype=bool)
    for start in range(0, len(precursor), COPY_BATCH):
        stop = min(start + COPY_BATCH, len(precursor))
        a, b = int(off[start]), int(off[stop])
        p = pairs_with(store, mz[a:b], intensity[a:b], off[start:stop + 1] - a,
                       precursor[start:stop], mode[start:stop])
        copy = is_copy(p, n_min=1) & (p["a"] < len(store))
        found[start + p["b"][copy] - len(store)] = True
    return found


def admitted_spectra(records: pl.DataFrame, source: str, provenance: str | pl.Expr,
                     store: SpectrumStore) -> pl.DataFrame:
    """Check all authorized spectra against corpus admissibility and the physical mirror predicate."""
    records = records.with_row_index("_row")
    ions = {
        name: i.charge for name in records["adduct"].unique().drop_nulls()
        if (i := parse_adduct(name)) is not None and i.n_mol == 1 and abs(i.charge) == 1
    }
    domains = {
        name: instrument_domain(name) for name in records["instrument_type"].unique().drop_nulls()
    }
    modes = {name: "positive" if charge > 0 else "negative" for name, charge in ions.items()}
    checked = records.filter(
        pl.col("admissible") & pl.col("normalized_smiles").is_not_null()
        & pl.col("precursor_mz").is_finite() & (pl.col("precursor_mz") > 0)
        & pl.col("ionization_mode").is_in(["positive", "negative"])
        & pl.col("adduct").is_in(list(ions))
        & (pl.col("adduct").replace_strict(modes, default=None) == pl.col("ionization_mode"))
        & pl.col("instrument_type").replace_strict(domains, default="unknown").is_in(HIGH_RES)
    )
    counts = np.zeros(records.height, dtype=np.uint32)
    good = np.zeros(records.height, dtype=bool)
    copies: list[bool | None] = [None] * records.height
    if checked.height:
        off, mz, intensity = _peaks(checked)
        n = np.diff(off)
        provided = checked["_row"].to_numpy()
        counts[provided] = n
        keep = corpus.precise_mz(off, mz) & (n > 0)
        good[provided[keep]] = True
        if keep.any():
            # Drop non-usable peaks once, before the mirror search.
            mask = np.repeat(keep, n)
            compressed = np.r_[0, np.cumsum(n[keep], dtype=np.int64)]
            kept = _corpus_copies(store, mz[mask], intensity[mask], compressed,
                                  checked["precursor_mz"].to_numpy()[keep],
                                  checked["ionization_mode"].to_numpy()[keep])
            for row, copied in zip(provided[keep], kept, strict=True):
                copies[row] = bool(copied)
    # Rejected HMDB copies cannot seed identities through a disallowed reference.
    allowed = pl.col("admissible")
    return ledger(records.select(
        record_id="accession", smiles=pl.when(allowed).then(pl.col("normalized_smiles")),
        ik14=pl.when(allowed).then(pl.col("inchikey14")),
        formula=pl.when(allowed).then(pl.col("molecular_formula")),
        precursor_mz=pl.when(allowed).then(pl.col("precursor_mz")),
        mode=pl.when(allowed).then(pl.col("ionization_mode")),
        adduct=pl.when(allowed).then(pl.col("adduct")),
        n_peaks=pl.Series(counts), admissible_ms2=pl.Series(good), copy_of_corpus=pl.Series(copies),
        refusal=pl.coalesce("refusal", pl.when(~pl.Series(good)).then(pl.lit("not_usable_high_res_ms2"))),
        _origin=provenance if isinstance(provenance, pl.Expr) else pl.lit(provenance),
    ), source, pl.col("_origin"))


def lipidmaps_records(spectra: Path, structures: Path) -> pl.DataFrame:
    labels = pl.read_csv(structures, separator="\t", infer_schema=False).select(
        "lm_id", "obsolete_id", "smiles", inchikey14=pl.col("inchi_key").str.slice(0, 14),
    )
    current = labels.select("lm_id", "smiles", "inchikey14").unique()
    alias = (labels.drop_nulls("obsolete_id").rename({"lm_id": "current_id", "obsolete_id": "lm_id"})
             .join(current.select("lm_id"), on="lm_id", how="anti")
             .select("lm_id", "smiles", "inchikey14").unique())
    # Ancillary submission and chromatographic fields mix strings with
    # structured objects. Read only the documented fields used by this audit.
    entries = json.loads(spectra.read_text())
    records = []
    for row in entries:
        peaks = row["spectra"] or []
        records.append((
            str(row["id"]), row["lm_id"], row["ion_mode"], row["adduct"], row["instrument"],
            float(row["mz"]) if row["mz"] else None,
            [float(peak["mz"]) for peak in peaks], [float(peak["intensity"]) for peak in peaks],
        ))
    schema = {name: pl.String for name in ("id", "lm_id", "ion_mode", "adduct", "instrument")} | {
        "mz": pl.Float64, "ms2_mzs": pl.List(pl.Float64), "ms2_normalized_intensities": pl.List(pl.Float64),
    }
    rows = (pl.DataFrame(records, schema=schema, orient="row")
            .join(pl.concat([current, alias]), on="lm_id", how="left", validate="m:1", maintain_order="left"))
    mode = pl.col("ion_mode").str.to_lowercase().replace({"postitive": "positive"})
    adduct = (pl.col("adduct").str.replace_all(" ", "").replace({"[M.Cl]-": "[M+Cl]-", "[M.]+": "[M]+"}))
    return rows.select(
        accession=pl.col("id").cast(pl.String), normalized_smiles="smiles", inchikey14="inchikey14",
        molecular_formula=pl.lit(None, dtype=pl.String), precursor_mz=pl.col("mz").cast(pl.Float64, strict=False),
        adduct=adduct, ionization_mode=mode, instrument_type="instrument",
        ms2_mzs="ms2_mzs", ms2_normalized_intensities="ms2_normalized_intensities",
        admissible=pl.lit(True),
        refusal=pl.when(pl.col("smiles").is_null()).then(pl.lit("no_bound_LMSD_drawing")),
    )


def enveda_metadata(path: Path, data: Path, store: SpectrumStore) -> tuple[pl.DataFrame, int]:
    # Only add acquisitions of owners absent from the competition Enveda
    # collection, following the established release adaptor.
    known = (pl.scan_parquet(data / "raw" / FIT_PATH).filter(ingest_lib="enveda-180")
             .select("inchikey14").unique().collect(engine="streaming")["inchikey14"].drop_nulls())
    release = enveda180.read_release(path, known, list(store.adducts.names))
    extra = admitted_spectra(release.with_columns(refusal=pl.lit(None, dtype=pl.String)), "enveda180",
                             "zenodo_measured_MS2_owner_outside_competition_enveda", store)
    existing = (pl.scan_parquet(path).select(record_id="title", smiles="smiles",
                                        ik14=pl.col("inchikey").str.slice(0, 14), formula="formula")
                .filter(pl.col("ik14").is_in(known.implode())).collect(engine="streaming"))
    untouched = ledger(existing.with_columns(refusal=pl.lit("owner_already_in_competition_enveda")),
                       "enveda180", "zenodo_owner_already_in_competition_enveda")
    return pl.concat([untouched, extra]), extra.height


def competition_metadata(data: Path) -> tuple[pl.DataFrame, dict]:
    raw = data / "raw" / FIT_PATH
    keep = pl.scan_parquet(data / "corpus/spectra.parquet").select("high_res", corpus_id="spec_id")
    source = (pl.scan_parquet(raw).with_row_index("row")
              .select("row", smiles="normalized_smiles", ik14="inchikey14", formula="molecular_formula")
              .join(keep, left_on="row", right_on="corpus_id", how="left", coalesce=False)
              .group_by("smiles", "ik14", "formula").agg(
                  record_id=pl.col("row").min(), n_records=pl.len(), retained=pl.col("corpus_id").is_not_null().sum(),
                  retained_high_res=pl.col("high_res").fill_null(False).sum(),
              ).collect(engine="streaming"))
    stats = {"raw_rows": source["n_records"].sum(), "corpus_rows": source["retained"].sum()}
    cooked = ledger(source.filter(pl.col("retained_high_res") > 0).with_columns(
        n_records=pl.col("retained_high_res"), admissible_ms2=pl.lit(True), copy_of_corpus=pl.lit(True),
    ), "competition_train", "source_of_existing_corpus")
    low_res = ledger(source.filter(pl.col("retained") > pl.col("retained_high_res")).with_columns(
        n_records=pl.col("retained") - pl.col("retained_high_res"), admissible_ms2=pl.lit(False),
        copy_of_corpus=pl.lit(True), refusal=pl.lit("retained_corpus_not_high_res"),
    ), "competition_train", "source_of_existing_corpus")
    rejected = ledger(source.filter(pl.col("n_records") > pl.col("retained")).with_columns(
        n_records=pl.col("n_records") - pl.col("retained"), admissible_ms2=pl.lit(False),
        refusal=pl.lit("outside_cleaned_corpus"),
    ), "competition_train", "raw_train_structure_labels")
    return pl.concat([cooked, low_res, rejected]), stats


def summarize(table: pl.DataFrame) -> dict:
    physical = table.filter("admissible_ms2")
    copy = physical.filter("copy_of_corpus")
    new = physical.filter(pl.col("copy_of_corpus") == False)  # noqa: E712
    return {
        "source_rows": table["n_records"].sum(),
        "records": table.height,
        "labeled_ik14": table["ik14"].drop_nulls().n_unique(),
        "usable_high_res_ms2": physical["n_records"].sum(),
        "physical_copy_rows": copy["n_records"].sum(),
        "usable_no_equal_count_corpus_copy": new["n_records"].sum(),
        "refusals": dict(table.drop_nulls("refusal").group_by("refusal").agg(
            pl.col("n_records").sum(),
        ).iter_rows()),
    }


def extract(data: Path, out: Path, only: list[str]) -> dict:
    inputs, checks, summary, outputs = {}, {}, {}, {}
    raw = data / "raw"
    physical = {"gnps_nist14_matches", "lipidmaps_standards", "hmdb_experimental", "enveda180"}
    corpus_dir = data / "corpus/spectra_store"
    stamp = cache(receipt.file_digest)
    store = SpectrumStore(corpus_dir) if physical.intersection(only) else None
    if store is not None:
        meta = pl.read_parquet(data / "corpus/spectra.parquet", columns=["spec_id", "mol_id", "mode", "precursor_mz"])
        if not meta.equals(store.meta.select(meta.columns).cast(meta.schema)):
            raise ValueError("physical corpus store is not in cleaned corpus parquet row order")
        inputs["corpus_parquet"] = stamp(data / "corpus/spectra.parquet")
        inputs["corpus_store"] = {name: stamp(corpus_dir / name) for name in
                                  ("meta.parquet", "mz.npy", "intensity.npy", "peak_off.npy", "adducts.txt")}
        del meta
    msg = {}
    for source in only:
        if source in MSG_PATHS:
            paths = [raw / MSG_PATHS[source]]
            part = msg_metadata(paths[0], source)
            msg[source] = part.select("record_id", "ik14", "formula", "precursor_mz", "adduct", "smiles")
        elif source == "competition_train":
            paths = [raw / FIT_PATH, data / "corpus/spectra.parquet"]
            part, checks[source] = competition_metadata(data)
        elif source == "gnps_nist14_matches":
            archive = raw / GNPS_PATH
            declared = archive.with_name("SOURCE.json")
            registered = json.loads(declared.read_text())
            if (registered["library"] != archive.parent.name
                    or stamp(archive) != {name: registered[name] for name in ("sha256", "bytes")}):
                raise ValueError("the GNPS depositor archive differs from its public download receipt")
            paths = [archive, declared]
            previous = raw / GNPS_FIRST_DOWNLOAD
            if previous.is_file():
                checks[source] = {"identical_first_download": stamp(previous) == stamp(archive)}
                paths.append(previous)
            rec = gnps.read_release([archive], adduct_spellings=list(store.adducts.names), workers=grant())
            part = admitted_spectra(rec, source, "GNPS_public_depositor_measurement_matching_label", store)
        elif source == "lipidmaps_standards":
            paths = [raw / LMSD_SPECTRA, raw / LMSD_STRUCTURES]
            rec = lipidmaps_records(*paths)
            part = admitted_spectra(rec, source, "LIPID_MAPS_measured_standards_CC_BY_4", store)
        elif source == "hmdb_experimental":
            paths = [raw / f for f in (HMDB_PATH, HMDB_STRUCTURES, MASSBANK_MSP, MASSBANK_CATALOG, MONA_PATH)]
            mb = massbank.read_release(paths[2], paths[3], adduct_spellings=list(store.adducts.names))
            rec = hmdb.read_release(paths[0], paths[1], massbank=mb, mona_path=paths[4],
                                    adduct_spellings=list(store.adducts.names))
            checks[source] = hmdb.admissibility(rec)
            del mb
            part = admitted_spectra(rec, source, pl.concat_str("source", "source_id", separator=":",
                                                              ignore_nulls=True), store)
        elif source == "enveda180":
            paths = [raw / ENV_PATH, raw / FIT_PATH]
            part, tested = enveda_metadata(paths[0], data, store)
            checks[source] = {"owner_outside_competition_enveda_rows_physically_screened": tested}
        else:
            raise ValueError(f"unapproved source name {source}")
        inputs[source] = {str(p.relative_to(data)): stamp(p) for p in paths}
        summary[source] = summarize(part)
        file = out / f"{source}.parquet"
        part.write_parquet(file)
        outputs[file.name] = receipt.file_digest(file)
    if len(msg) == 2:
        checks["massspecgym_accession_overlap"] = msg_overlap(msg["massspecgym_v1"], msg["massspecgym_v1_5"])
    return {"format": FORMAT, "inputs": inputs, "outputs": outputs, "summary": summary, "checks": checks,
            "copy_rule": "n_min=1 equal-count corpus mirror; no external query copy claims; nullable when unmeasured",
            "source": receipt.source_digests()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=SOURCES)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".source-spectra-") as scratch:
        target = Path(scratch) / "sources"
        target.mkdir()
        with usage.Scope() as scope:
            result = extract(args.data.resolve(), target, list(dict.fromkeys(args.only)))
        result["usage"] = scope.report()
        receipt.write(target / "manifest.json", result)
        target.replace(args.out)


if __name__ == "__main__":
    main()
