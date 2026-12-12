"""Build the serving reference library (`casmi.data.library`, which describes it) from the corpus and public
releases: MassBank's (`casmi.data.massbank`), with `--enveda180` the Enveda-180 Zenodo release's molecules the
competition file lacks (`casmi.data.enveda180`), with `--hmdb` HMDB's experimental MS/MS (`casmi.data.hmdb`), and with
`--gnps` GNPS's admitted libraries (`casmi.data.gnps`).

An added spectrum passes the corpus's cleaning and filters (`casmi.data.corpus`: peaks, a parsable singly charged
single-molecule ion, a tandem-MS instrument), is MS2 with an ion mode matching its adduct, has a single-component
structure of the corpus's elements, and a precursor within `PRECURSOR_PPM` (or `PRECURSOR_DA` for nominal-mass
records) of that structure's ion; a release that asks for it (`high_res_only`) keeps only high-resolution spectra
(`corpus.usable`'s `high_res`). It is dropped as a duplicate (`duplicates`) when it repeats a spectrum of its
structure: the same peaks (`peak_hash`) as a corpus spectrum or an earlier record, or, against the corpus, the same
mode and precursor (within `DUP_PRECURSOR_DA`) with binned cosine >= `DUP_COSINE` (the data survey's near duplicate)
or the same mode with entropy similarity >= `casmi.eval.library.MIRROR_SIM` (the same measurement deposited twice,
which for a C1 query spectrum would be its mirror: no added spectrum is a mirror of any corpus spectrum). It is dropped
as a copy (`copies`) when it is a copy of a corpus spectrum of any structure under `casmi.data.mirrors`' rule: the
library holds that acquisition already, and a second label on it is a conflicting one. Records of one compound at
several collision energies are kept, as the corpus keeps them; one acquisition a release files under several
structures (GNPS's multiplexed-synthesis isomers) is kept under each.

Releases are read in a fixed order and their records concatenated, so adding a release leaves the earlier ones' store
rows, spec ids and mol ids where they were.

    uv run python -m casmi.data.library_build [--enveda180] [--hmdb] [--gnps [DIR]] [--out DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit, prange

from casmi.data import corpus, enveda180, gnps, hmdb, massbank, massspecgym, mirrors, mona
from casmi.data.library import ADDED, RECEIPT, STORE, STRUCTURES
from casmi.eval.library import MIRROR_SIM
from casmi.receipt import file_digest
from casmi.spectra import CORPUS, LIBRARY, SpectrumStore, build_spectrum_store
from casmi.spectral import entropy_similarity

PRECURSOR_PPM = 20.0
PRECURSOR_DA = 0.5  # records whose precursor m/z is given to at most one decimal (nominal-mass instruments)
DUP_BIN_DA = 0.02
DUP_COSINE = 0.9
DUP_PRECURSOR_DA = 0.02
DUP_CHUNK = 1 << 16  # added rows per pass of the duplicate test (memory: their pairs)
HASH_MIN_INTENSITY = 0.01


def peak_hash(mz: np.ndarray, intensity: np.ndarray) -> str | None:
    """Identity of a peak list: its m/z at 0.01 Da of the peaks at >= 1 % of the base peak (the data survey's)."""
    if len(mz) == 0 or intensity.max() <= 0:
        return None
    kept = np.sort(np.round(np.asarray(mz, np.float64)[intensity / intensity.max() >= HASH_MIN_INTENSITY], 2))
    return hashlib.blake2b(kept.tobytes(), digest_size=10).hexdigest()


@njit(cache=True)
def _binned(mz, intensity, width):
    """sqrt intensities summed per m/z bin of `width` (peaks sorted by m/z), with the bins."""
    bins = np.floor(mz / width).astype(np.int64)
    out_bins = np.empty(len(mz), np.int64)
    out = np.zeros(len(mz))
    k = -1
    for i in range(len(mz)):
        if k < 0 or bins[i] != out_bins[k]:
            k += 1
            out_bins[k] = bins[i]
        out[k] += np.sqrt(max(intensity[i], 0.0))
    return out_bins[: k + 1], out[: k + 1]


@njit(cache=True)
def binned_cosine(mz_a, in_a, mz_b, in_b, width):
    """Cosine of two m/z-sorted spectra's sqrt intensities in m/z bins of `width`."""
    ba, va = _binned(mz_a, in_a, width)
    bb, vb = _binned(mz_b, in_b, width)
    na, nb = np.sqrt((va * va).sum()), np.sqrt((vb * vb).sum())
    if na == 0 or nb == 0:
        return 0.0
    dot, i, j = 0.0, 0, 0
    while i < len(ba) and j < len(bb):
        if ba[i] == bb[j]:
            dot += va[i] * vb[j]
            i += 1
            j += 1
        elif ba[i] < bb[j]:
            i += 1
        else:
            j += 1
    return dot / (na * nb)


@njit(parallel=True, cache=True)
def _pair_similarity(qa, qb, mz_q, in_q, off_q, mz_l, in_l, off_l, width):
    n = len(qa)
    cosine, entropy = np.zeros(n), np.zeros(n)
    for t in prange(n):
        a, b = qa[t], qb[t]
        ma, ia = mz_q[off_q[a]:off_q[a + 1]], in_q[off_q[a]:off_q[a + 1]]
        mb, ib = mz_l[off_l[b]:off_l[b + 1]], in_l[off_l[b]:off_l[b + 1]]
        cosine[t] = binned_cosine(ma, ia, mb, ib, width)
        entropy[t] = entropy_similarity(ma, ia, mb, ib, 0.01, 10.0, 1e9)
    return cosine, entropy


def _peaks(table: pa.Table) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mz, intensity = table.column("mz").combine_chunks(), table.column("intensity").combine_chunks()
    off = mz.offsets.to_numpy().astype(np.int64)
    return off - off[0], mz.values.to_numpy().astype(np.float64), intensity.values.to_numpy().astype(np.float32)


def duplicates(added: pa.Table, reference: SpectrumStore) -> np.ndarray:
    """Whether each corpus-format row of `added` repeats a spectrum of its structure (mol_id) in `reference`, or has
    the peaks of an earlier row of `added` (module docstring)."""
    meta = pl.from_arrow(added.drop_columns(["mz", "intensity"])).with_row_index("a")
    off, mz, intensity = _peaks(added)
    hashes = [peak_hash(mz[off[i]:off[i + 1]], intensity[off[i]:off[i + 1]]) for i in range(added.num_rows)]
    meta = meta.with_columns(pl.Series("hash", hashes, pl.String))
    repeated = pl.col("hash").is_not_null() & ~pl.struct("mol_id", "hash").is_first_distinct()
    duplicate = meta.select(repeated.alias("repeated"))["repeated"].to_numpy().copy()

    ref = (reference.meta.with_row_index("r").select("r", pl.col("mol_id").cast(pl.UInt32), "mode", "precursor_mz")
           .join(meta.select(pl.col("mol_id").cast(pl.UInt32)).unique(), on="mol_id", how="semi"))
    ref_hash = {(m, peak_hash(*reference.peaks(r))) for r, m in zip(ref["r"].to_list(), ref["mol_id"].to_list(), strict=True)}
    duplicate |= np.array([(m, h) in ref_hash and h is not None
                           for m, h in zip(meta["mol_id"].to_list(), hashes, strict=True)], bool)

    # Every added row against its structure's reference rows of its mode, DUP_CHUNK added rows at a time: a structure
    # can hold hundreds of reference spectra (MSn trees), so all pairs at once are tens of millions.
    query = meta.select("a", pl.col("mol_id").cast(pl.UInt32), "mode")
    ref = ref.select("r", "mol_id", "mode")
    precursor_q, precursor_r = meta["precursor_mz"].to_numpy(), reference.precursor_mz
    ref_mz, ref_intensity = np.asarray(reference.mz), np.asarray(reference.intensity)
    for start in range(0, query.height, DUP_CHUNK):
        pairs = query.slice(start, DUP_CHUNK).join(ref, on=["mol_id", "mode"])
        if not pairs.height:
            continue
        a, r = pairs["a"].to_numpy().astype(np.int64), pairs["r"].to_numpy().astype(np.int64)
        del pairs
        cosine, entropy = _pair_similarity(a, r, mz, intensity, off, ref_mz, ref_intensity, reference.peak_off,
                                           DUP_BIN_DA)
        near = (np.abs(precursor_q[a] - precursor_r[r]) <= DUP_PRECURSOR_DA) & (cosine >= DUP_COSINE)
        duplicate[a[near | (entropy >= MIRROR_SIM)]] = True
    return duplicate


def copies(added: pa.Table, reference: SpectrumStore) -> np.ndarray:
    """Whether each corpus-format row of `added` is a copy (`casmi.data.mirrors`' rule) of a `reference` row of any
    structure: the reference holds that acquisition already, under its label or another. Spectra of fewer peaks than
    the rule's `N_MIN` are held to the rest of it: such a copy cannot be told from an independent acquisition of the
    ion, but it reads the same, so it would add nothing but a second label (GNPS 2026-11-20: all 29 added spectra of
    1-3 peaks repeat a corpus row's peaks, none of the 212 longer ones does)."""
    off, mz, intensity = _peaks(added)
    has = np.diff(off) > 0
    rows = np.flatnonzero(has)
    meta = pl.from_arrow(added.select(["precursor_mz", "mode"]))
    pairs = mirrors.pairs_with(reference, mz, intensity, np.concatenate([[0], off[rows + 1]]),
                               meta["precursor_mz"].to_numpy()[rows], meta["mode"].to_numpy()[rows])
    copy = mirrors.is_copy(pairs, n_min=1) & (pairs["a"] < len(reference))
    out = np.zeros(added.num_rows, bool)
    out[rows[pairs["b"][copy] - len(reference)]] = True
    return out


def _nominal(precursor_mz: pl.Expr) -> pl.Expr:
    """Precursor m/z given to at most one decimal."""
    return ((precursor_mz * 10).round(6) % 1) == 0


def additions(records: pl.DataFrame, corpus_structures: pl.DataFrame, reference: SpectrumStore, workers: int
              ) -> tuple[pa.Table, pl.DataFrame, dict]:
    """The admissible new spectra of `records` (the releases' `read_release` rows, one release after another, each in
    its order) as corpus-format rows (spec ids after the corpus's, `release_row` the position in `records`), the new
    structures (mol ids after the corpus's) and the count left after each filter."""
    counts = {"records": records.height}
    records = records.with_row_index("row").with_columns(
        pl.col("normalized_smiles").str.contains(".", literal=True).alias("mixture"),
        ion_mode_ok=massbank.ion_mode_consistent(records),
        release=pl.col("row").min().over("ingest_lib"))
    peaks = ("ms2_mzs", "ms2_normalized_intensities")  # filters and joins run on the rest: they would copy the peaks
    selected = records.drop(*peaks).filter(pl.col("admissible"))
    counts["admissible"] = selected.height
    selected = selected.filter(pl.col("spectrum_type") == "MS2")
    counts["ms2"] = selected.height
    selected = selected.filter(pl.col("ion_mode_ok") & pl.col("normalized_smiles").is_not_null() & ~pl.col("mixture"))
    counts["single_structure_mode_consistent"] = selected.height

    # Structures: corpus identities keep their mol id; new metric keys follow in key order, release after release
    # (a key belongs to the first release that records it).
    spellings = selected.group_by("normalized_smiles", "inchikey14").agg(pl.len().alias("n"), pl.col("release").min())
    per_smiles = corpus.build_structures(spellings, workers)
    known = corpus_structures.select("key", "mol_id")
    release = per_smiles.group_by("key").agg(pl.col("release").min())
    new = (corpus.identities(per_smiles).join(known, on="key", how="anti").join(release, on="key")
           .sort("release", "key").drop("release").with_row_index("mol_id", offset=corpus_structures.height))
    keys = pl.concat([known.with_columns(pl.col("mol_id").cast(pl.UInt32)), new.select("key", "mol_id")])
    smiles_to_mol = per_smiles.select("normalized_smiles", "key").unique("normalized_smiles", keep="first").join(keys, on="key").drop("key")
    masses = pl.concat([corpus_structures.select("mol_id", pl.col("mass").alias("mol_mass")).cast({"mol_id": pl.UInt32}),
                        new.select("mol_id", pl.col("mass").alias("mol_mass"))])
    meta = corpus.acquisition(
        records.drop(*peaks).join(smiles_to_mol, on="normalized_smiles", how="left", maintain_order="left"), masses)

    lists = records.select("ms2_mzs", "ms2_normalized_intensities", "precursor_mz").to_arrow()
    mzl, inl = lists.column("ms2_mzs").combine_chunks(), lists.column("ms2_normalized_intensities").combine_chunks()
    offsets = mzl.offsets.to_numpy().astype(np.int64)
    precursor = records["precursor_mz"].fill_null(0.0).to_numpy()  # no precursor: no peak survives
    offsets, mz, intensity = corpus.clean_peaks(offsets - offsets[0], mzl.values.to_numpy(), inl.values.to_numpy(), precursor)
    del lists, mzl, inl
    meta = meta.with_columns(pl.Series("n_peaks", np.diff(offsets)), pl.Series("precise_mz", corpus.precise_mz(offsets, mz)))
    keep = corpus.usable(meta.join(selected.select("row"), on="row", how="semi", maintain_order="left"))
    counts["corpus_filters"] = keep.height
    if "high_res_only" in keep.columns:
        keep = keep.filter(pl.col("high_res") | ~pl.col("high_res_only").fill_null(False))
        counts["high_res_required"] = keep.height
    tolerance = pl.when(_nominal(pl.col("precursor_mz"))).then(PRECURSOR_DA).otherwise(PRECURSOR_PPM * pl.col("theo") * 1e-6)
    keep = keep.filter((pl.col("precursor_mz") - pl.col("theo")).abs() <= tolerance)
    counts["precursor_consistent"] = keep.height

    added = corpus.spectra_table(keep, offsets, mz, intensity)
    for name in ("accession", "contributor", "license"):
        added = added.append_column(name, keep[name].to_arrow())
    duplicate = duplicates(added, reference)
    added = added.filter(pa.array(~duplicate))
    counts["not_duplicate"] = added.num_rows
    added = added.filter(pa.array(~copies(added, reference)))
    counts["new"] = added.num_rows
    # New identities without an added spectrum are dropped; the rest are renumbered, so row i stays mol id i.
    mol_id = pl.from_arrow(added.select(["mol_id"]))["mol_id"]
    new = (new.filter(pl.col("mol_id").is_in(mol_id.unique().implode()))
           .rename({"mol_id": "first_mol_id"}).with_row_index("mol_id", offset=corpus_structures.height))
    renumbered = dict(zip(new["first_mol_id"], new["mol_id"], strict=True))
    added = added.set_column(added.schema.get_field_index("mol_id"), "mol_id",
                             mol_id.replace(renumbered).to_arrow())
    # Spec ids continue past the corpus's, as mol ids do, so spec_id keys (`casmi.data.lineage`) stay unambiguous.
    first_spec_id = int(reference.meta["spec_id"].max()) + 1
    added = added.append_column("release_row", added.column("spec_id")).set_column(
        added.schema.get_field_index("spec_id"), "spec_id",
        pa.array(np.arange(first_spec_id, first_spec_id + added.num_rows), added.schema.field("spec_id").type))
    counts["new_structures"] = new.height
    return added, new.drop("first_mol_id"), counts


def structure_table(corpus_structures: pl.DataFrame, new: pl.DataFrame, added: pl.DataFrame,
                    ik14: pl.DataFrame) -> pl.DataFrame:
    """Library structures: the corpus's rows (InChIKey14s, libs and spectrum counts extended by the additions), then
    the new ones. `added` has the added spectra's mol_id and lib; `ik14` (mol_id, inchikey14) their records' keys."""
    extra = (added.group_by("mol_id").agg(pl.len().alias("n_added"), pl.col("lib").unique().alias("added_libs"))
             .join(ik14.group_by("mol_id").agg(pl.col("inchikey14").unique().alias("added_ik14s")), on="mol_id", how="left"))
    columns = corpus_structures.columns
    new = new.with_columns(n_spectra_raw=pl.lit(0, pl.UInt32), n_spectra=pl.lit(0, pl.UInt32),
                           libs=pl.lit([], pl.List(pl.String)), train_ik14s=pl.lit([], pl.List(pl.String)))
    both = pl.concat([corpus_structures, new.select(columns)], how="vertical_relaxed")
    return (both.join(extra.cast({"mol_id": both.schema["mol_id"]}), on="mol_id", how="left", maintain_order="left")
            .with_columns(
                train_ik14s=pl.concat_list(pl.col("train_ik14s").fill_null([]), pl.col("added_ik14s").fill_null([]))
                .list.drop_nulls().list.unique(maintain_order=True),
                libs=pl.concat_list(pl.col("libs").fill_null([]), pl.col("added_libs").fill_null([])).list.unique(maintain_order=True),
                n_spectra=pl.col("n_spectra") + pl.col("n_added").fill_null(0),
                n_spectra_raw=pl.col("n_spectra_raw") + pl.col("n_added").fill_null(0),
            ).select(columns))


def _concat_npy(parts: list[np.ndarray], out: Path, chunk: int = 1 << 26) -> None:
    """Write arrays (one dtype, matching trailing shape) end to end without holding them in memory."""
    total = sum(len(p) for p in parts)
    target = np.lib.format.open_memmap(out, mode="w+", dtype=parts[0].dtype, shape=(total, *parts[0].shape[1:]))
    at = 0
    for part in parts:
        for s in range(0, len(part), chunk):
            block = part[s:s + chunk]
            target[at:at + len(block)] = block
            at += len(block)
    target.flush()
    del target


def write_store(reference: Path, added: Path, out: Path) -> None:
    """The store of `reference`'s rows followed by those of corpus-format `added` (in `reference`'s adduct
    vocabulary)."""
    vocab = (reference / "adducts.txt").read_text().split("\n")
    staged = out.parent / f".{out.name}.added"
    build_spectrum_store(added, staged, vocab=vocab)
    a, b = SpectrumStore(reference), SpectrumStore(staged)
    out.mkdir(parents=True)
    _concat_npy([a.mz, b.mz], out / "mz.npy")
    _concat_npy([a.intensity, b.intensity], out / "intensity.npy")
    _concat_npy([a.ce, b.ce], out / "ce.npy")
    np.save(out / "peak_off.npy", np.concatenate([a.peak_off, b.peak_off[1:] + a.peak_off[-1]]))
    pl.concat([a.meta, b.meta.cast(a.meta.schema)]).write_parquet(out / "meta.parquet")
    shutil.copyfile(reference / "adducts.txt", out / "adducts.txt")
    shutil.rmtree(staged)


def build(records: pl.DataFrame, out: Path = LIBRARY, corpus_root: Path = CORPUS, workers: int = 16,
          inputs: dict | None = None, provenance_audit: dict | None = None) -> dict:
    """Write the library (module docstring) to `out`, replacing any previous one once complete; the receipt, which
    records `inputs` (e.g. the release files' digests).

    `corpus_root` may be `CORPUS` or an existing library (e.g. `data/library_gnps`), in which case existing rows,
    mol_ids, spec_ids, and `spectra.parquet` additions are preserved and extended cleanly."""
    corpus_structures = pl.read_parquet(corpus_root / STRUCTURES)
    if not (corpus_structures["mol_id"].to_numpy() == np.arange(corpus_structures.height)).all():
        raise ValueError(f"{corpus_root / STRUCTURES} is not indexed by mol id")
    reference = SpectrumStore(corpus_root / STORE)
    added, new, counts = additions(records, corpus_structures, reference, workers)
    added = added.append_column("store_row", pa.array(np.arange(added.num_rows, dtype=np.int64) + len(reference)))

    staging = out.with_name(f".{out.name}.staging")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    step_added_path = staging / ".step_added.parquet"
    pq.write_table(added, step_added_path, compression="zstd")
    write_store(corpus_root / STORE, step_added_path, staging / STORE)

    base_receipt = json.loads((corpus_root / RECEIPT).read_text()) if (corpus_root / RECEIPT).exists() else None
    base_added_path = corpus_root / ADDED
    if base_receipt is not None and base_added_path.exists():
        base_tbl = pq.read_table(base_added_path)
        combined_added = pa.concat_tables([base_tbl, added.cast(base_tbl.schema)])
        pq.write_table(combined_added, staging / ADDED, compression="zstd")
        step_added_path.unlink()
        del base_tbl, combined_added
    else:
        step_added_path.rename(staging / ADDED)

    added_meta = pl.from_arrow(added.select(["mol_id", "lib", "release_row"]))
    ik14 = added_meta.join(records.with_row_index("release_row").cast({"release_row": added_meta.schema["release_row"]})
                           .select("release_row", "inchikey14"), on="release_row")
    table = structure_table(corpus_structures, new, added_meta, ik14.select("mol_id", "inchikey14"))
    table.write_parquet(staging / STRUCTURES)
    library = SpectrumStore(staging / STORE)
    assert len(library) == len(reference) + added.num_rows and table.height == corpus_structures.height + new.height
    assert table.select(pl.col("key").is_unique().all()).item(), "one row per metric key"
    assert (table["mol_id"].to_numpy() == np.arange(table.height)).all(), "row i is mol id i"
    assert library.mol_id.max() < table.height, "every spectrum's structure is in the table"
    spec_ids = library.meta["spec_id"]
    assert not spec_ids.slice(len(reference)).is_in(spec_ids.head(len(reference)).implode()).any(), \
        "added spec ids are disjoint from the corpus's"

    all_added_meta = pl.read_parquet(staging / ADDED, columns=["lib", "high_res", "mode"])
    receipt = {
        "format": 3,
        "corpus": base_receipt["corpus"] if base_receipt else {
            "structures": corpus_structures.height, "spectra": len(reference),
            "files": {name: file_digest(corpus_root / name) for name in (STRUCTURES, f"{STORE}/meta.parquet")},
        },
        "first_added_row": base_receipt["first_added_row"] if base_receipt else len(reference),
        "first_new_mol_id": base_receipt["first_new_mol_id"] if base_receipt else corpus_structures.height,
        "first_added_spec_id": base_receipt["first_added_spec_id"] if base_receipt else int(reference.meta["spec_id"].max()) + 1,
        "added": {
            "by_lib": dict(all_added_meta.group_by("lib", maintain_order=True).len().iter_rows()),
            "spectra": all_added_meta.height,
            "new_structures": table.height - (base_receipt["corpus"]["structures"] if base_receipt else corpus_structures.height),
            "high_res": int(all_added_meta["high_res"].sum()),
            "by_mode": dict(all_added_meta.group_by("mode").len().iter_rows()),
        },
        "filters": counts,
        "inputs": (base_receipt.get("inputs", {}) | (inputs or {})) if base_receipt else inputs,
    }
    if base_receipt is not None:
        receipt["base_library"] = {
            "path": str(corpus_root),
            "structures": corpus_structures.height,
            "spectra": len(reference),
            "step_added_by_lib": dict(added_meta.group_by("lib", maintain_order=True).len().iter_rows()),
            "step_added_spectra": added.num_rows,
            "step_new_structures": new.height,
            "step_high_res": int(pl.from_arrow(added.select(["high_res"]))["high_res"].sum()),
        }
    if provenance_audit is not None:
        receipt["provenance_audit"] = provenance_audit
    (staging / RECEIPT).write_text(json.dumps(receipt, indent=1) + "\n")
    previous = out.with_name(f".{out.name}.previous")
    shutil.rmtree(previous, ignore_errors=True)
    if out.exists():
        out.rename(previous)
    staging.rename(out)
    shutil.rmtree(previous, ignore_errors=True)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=CORPUS,
                    help="base corpus or existing library (e.g. data/library_gnps) to extend")
    ap.add_argument("--skip-massbank", action="store_true",
                    help="skip reading MassBank (when --base already includes it)")
    ap.add_argument("--msp", type=Path, default=massbank.MSP)
    ap.add_argument("--catalog", type=Path, default=massbank.CATALOG)
    ap.add_argument("--enveda180", type=Path, nargs="?", const=enveda180.PARQUET,
                    help="also add the Enveda-180 Zenodo release's molecules the competition file lacks")
    ap.add_argument("--hmdb", type=Path, nargs="?", const=hmdb.ZIP,
                    help="also add HMDB's experimental MS/MS (after MassBank and Enveda-180)")
    ap.add_argument("--mona", type=Path, nargs="?", const=mona.ZIP,
                    help="also add strictly open-licensed, Zero-NIST MoNA LC-MS/MS spectra")
    ap.add_argument("--massspecgym", type=Path, nargs="?", const=massspecgym.TSV,
                    help="also add MassSpecGym v1.5 MIT-licensed high-res MS/MS spectra")
    ap.add_argument("--gnps", type=Path, nargs="?", const=gnps.RAW,
                    help="also add GNPS's admitted libraries (`casmi.data.gnps`; after HMDB): a directory of downloads")
    ap.add_argument("--gnps-libraries", nargs="*", default=None,
                    help="only these of the GNPS downloads (directory names; default every admitted one)")
    ap.add_argument("--out", type=Path, default=LIBRARY)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    t0 = time.time()
    spellings = pl.read_parquet(CORPUS / STORE / "meta.parquet", columns=["adduct"])["adduct"].value_counts(sort=True)
    spellings = spellings["adduct"].to_list()
    parts: list[pl.DataFrame] = []
    inputs: dict = {}
    audit: dict = {}
    mb_records: pl.DataFrame | None = None
    if not args.skip_massbank or args.hmdb:
        mb_records = massbank.read_release(args.msp, args.catalog, spellings)
        audit["massbank"] = massbank.admissibility(mb_records)
        if not args.skip_massbank:
            print(json.dumps(audit["massbank"], indent=1), flush=True)
            parts.append(mb_records)
            inputs |= {"msp": file_digest(args.msp), "catalog": file_digest(args.catalog)}
    if args.enveda180:
        known = pl.read_parquet(corpus.RAW, columns=["inchikey14"])["inchikey14"].unique()
        env_df = enveda180.read_release(args.enveda180, known, spellings)
        parts.append(env_df)
        inputs["enveda180"] = file_digest(args.enveda180)
        audit["enveda180"] = {"records": env_df.height, "admissible": env_df.height, "license": enveda180.LICENSE}
        print(f"enveda180: {env_df.height} records", flush=True)
    if args.hmdb:
        release = hmdb.read_release(args.hmdb, massbank=mb_records, adduct_spellings=spellings)
        audit["hmdb"] = hmdb.admissibility(release)
        print(json.dumps(audit["hmdb"], indent=1), flush=True)
        parts.append(release)
        inputs |= {"hmdb": file_digest(args.hmdb), "hmdb_structures": file_digest(hmdb.STRUCTURES),
                   "mona": file_digest(hmdb.MONA)}
    if args.mona:
        mona_df, mona_audit = mona.read_release(args.mona, spellings)
        audit["mona"] = mona_audit
        print(json.dumps(mona_audit, indent=1), flush=True)
        parts.append(mona_df)
        inputs["mona"] = file_digest(args.mona)
    if args.massspecgym:
        msg_df, msg_audit = massspecgym.read_release(args.massspecgym, spellings)
        audit["massspecgym"] = msg_audit
        print(json.dumps(msg_audit, indent=1), flush=True)
        parts.append(msg_df)
        inputs["massspecgym"] = file_digest(args.massspecgym)
    if args.gnps:
        paths = gnps.library_files(args.gnps)
        paths = [p for p in paths if (p.parent.name in args.gnps_libraries if args.gnps_libraries is not None
                                      else gnps.LIBRARIES.get(p.parent.name) == gnps.ADMIT)]
        release = gnps.read_release(paths, spellings, workers=args.workers)
        audit["gnps"] = gnps.admissibility(release)
        print(json.dumps(audit["gnps"], indent=1), flush=True)
        parts.append(release)
        sources = gnps.receipts(args.gnps)
        inputs["gnps"] = {p.parent.name: {k: sources[p.parent.name][k] for k in ("url", "sha256", "bytes")}
                          for p in paths}
    records = pl.concat(parts, how="diagonal_relaxed")
    receipt = build(records, args.out, corpus_root=args.base, workers=args.workers, inputs=inputs,
                    provenance_audit=audit)
    print(json.dumps(receipt["added"] | {"filters": receipt["filters"]}, indent=1))
    print(f"library written to {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
