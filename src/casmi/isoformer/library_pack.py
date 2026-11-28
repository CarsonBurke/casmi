"""Pack measured spectral donors in IsoFormer's native evidence row spaces."""
from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import fields
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.analogs import _clean
from casmi.chem import (
    formula_vector,
    keys_sharing,
    morgan_cache,
    pack_morgan,
    parse_adduct,
    parse_formula,
    tanimoto,
)
from casmi.data.library import STORE_FILES
from casmi.e2s.kpack import PackedSpectra, rows_id
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES
from casmi.isoformer.library_data import SPECTRA_INPUTS, LibrarySidecar
from casmi.isoformer.library_peaks import Ion, align_prepared_reference, prepare_reference, reference_cosines
from casmi.spectra import SpectrumStore

MAX_DONORS = 4
MAX_DONOR_WIDTH = 25
DONOR_COLUMNS = ("bag_id", "lib_row", "key", "formula", "rank", "exact_eligible")
REFERENCE_COLUMNS = ("mol_id", "smiles", "formula", "metric_key")


def _table(frame, columns, keys):
    projected = frame.select(*columns)
    if any(projected.null_count().row(0)) or projected.select(pl.struct(keys).is_duplicated().any()).item():
        raise ValueError(f"missing fields or duplicate keys on {', '.join(keys)}")
    return projected


def _keys(frame, *names):
    return np.ascontiguousarray(frame.select(*names).to_numpy(), dtype=np.int64)


@lru_cache(maxsize=8192)
def _formula(text: str) -> np.ndarray:
    counts = parse_formula(text)
    if not counts or not 0 < sum(counts.values()) < (1 << 15) or any(n <= 0 for n in counts.values()):
        raise ValueError(f"unsupported elemental counts: {text!r}")
    return formula_vector(counts)


def _check_spectra(packed, raw, scans):
    if len(packed.off) != len(raw) + 1 or packed.kept.shape != (len(raw),):
        raise ValueError("native packed spectra and the signed raw query store have different row spaces")
    if len(scans) and (min(scans) < 0 or max(scans) >= len(raw)):
        raise ValueError("a frozen bag scan is outside the native query store")
    packed.check(scans)
    adduct = raw.adduct_id[scans]
    if (adduct < 0).any() or not all(np.array_equal(native[scans], source, equal_nan=True) for native, source in (
        (packed.adduct_id, adduct),
        (packed.precursor_mz, raw.precursor_mz[scans]),
        (packed.lib_id, raw.lib_id[scans]),
        (packed.domain_id, raw.domain_id[scans]),
        (packed.charge, raw.adducts.charge[adduct]),
        (packed.carrier_mass, raw.adducts.carrier_mass[adduct]),
    )):
        raise ValueError("native packed scan metadata does not bind the signed raw query rows")


def _peak_width(width: int, peak_width: int | None) -> int:
    if type(width) is not int or not 1 <= width <= MAX_DONOR_WIDTH:
        raise ValueError(f"donor width must be an integer in [1, {MAX_DONOR_WIDTH}]")
    max_peaks = min(width, MAX_DONORS)
    if peak_width is None:
        return max_peaks
    if type(peak_width) is not int or not 1 <= peak_width <= max_peaks:
        raise ValueError(f"peak donor width must be an integer in [1, {max_peaks}]")
    return peak_width


def _donor_slots(donors, width, peak_width):
    slots = pl.int_range(pl.len()).over("bag_id")
    donors = donors.sort("bag_id", "rank", "lib_row").filter(slots < width)
    if peak_width < width and donors.filter((slots >= peak_width) & pl.col("exact_eligible")).height:
        raise ValueError("donor-only tail slots cannot authorize exact-key evidence")
    return donors


def _donors(donors, reference_structures, raw, bags, width, peak_width):
    d = _table(donors, DONOR_COLUMNS, ("bag_id", "lib_row"))
    if d["exact_eligible"].dtype != pl.Boolean:
        raise ValueError("exact_eligible must explicitly authorize independent identity per donor")
    if not d["bag_id"].is_in(bags["bag_id"].implode()).all():
        raise ValueError("donor slate contains a bag outside the frozen roster")
    if len(d) and (d["lib_row"].min() < 0 or d["lib_row"].max() >= len(raw)):
        raise ValueError("donor points outside its signed physical library")
    if (d["key"].str.len_bytes() != 14).any():
        raise ValueError("each donor requires a corrected metric key")
    d = _donor_slots(d, width, peak_width)
    structures = _table(reference_structures, REFERENCE_COLUMNS, ("mol_id",))
    owner = raw.mol_id[d["lib_row"].to_numpy().astype(np.int64)]
    d = (d.with_columns(pl.Series("mol_id", owner, dtype=structures.schema["mol_id"]))
         .join(structures, on="mol_id", validate="m:1", how="left", maintain_order="left"))
    if (d["smiles"].null_count() or not (d["key"] == d["metric_key"]).all()
            or not (d["formula"] == d["formula_right"]).all()):
        raise ValueError("donor formula or corrected key does not match its physical library owner")
    return d


def _fingerprints(candidates, donors, workers):
    smiles = pl.concat((candidates["smiles"], donors["smiles"])).unique().sort()
    store = morgan_cache()
    rows = store.rows(smiles, workers=workers)
    if (rows < 0).any():
        raise ValueError("a signed drawing cannot be resolved to its shared Morgan row")
    index, _, offsets = store.arrays()
    return dict(zip(smiles, pack_morgan(index, offsets, rows), strict=True))


def _scan_to_ion(raw, row: int) -> tuple[str, Ion]:
    i = int(raw.adduct_id[row])
    if i < 0:
        raise ValueError(f"scan {row} has no recorded adduct")
    name = raw.adducts.names[i]
    adduct = parse_adduct(name)
    charge = int(raw.adducts.charge[i])
    precursor = float(raw.precursor_mz[row])
    carrier = float(raw.adducts.carrier_mass[i])
    if not (adduct and charge and np.isfinite(precursor) and precursor > 0):
        raise ValueError(f"scan {row} has no usable precursor ion")
    return name, Ion(precursor, charge, carrier, adduct.n_mol == 1)


def _scan_peaks(packed, row: int):
    native = slice(packed.off[row], packed.off[row + 1])
    return packed.mz[native], packed.w[native]


def build_sidecar(
    bags: pl.DataFrame,
    candidates: pl.DataFrame,
    drawings: pl.DataFrame,
    donors: pl.DataFrame,
    reference_structures: pl.DataFrame,
    packed: PackedSpectra,
    query_store: SpectrumStore,
    reference_store: SpectrumStore,
    *,
    width: int = MAX_DONORS,
    peak_width: int | None = None,
    workers: int = 1,
) -> LibrarySidecar:
    """Build one (possibly sharded) native slate projection from an admitted donor roster."""
    peak_width = _peak_width(width, peak_width)
    bags = _table(bags, ("bag_id", "spectra"), ("bag_id",)).sort("bag_id")
    candidates = _table(candidates, ("bag_id", "row", "key", "formula"), ("bag_id", "row")).sort("bag_id", "row")
    drawings = _table(drawings, ("row", "smiles"), ("row",))
    candidates = candidates.join(drawings, on="row", how="left", validate="m:1", maintain_order="left")
    if candidates["smiles"].null_count() or not candidates["bag_id"].is_in(bags["bag_id"].implode()).all():
        raise ValueError("a native candidate is not bound to the frozen bag and drawing roster")
    donors = _donors(donors, reference_structures, reference_store, bags, width, peak_width)
    scans = bags["spectra"].explode(empty_as_null=False).unique().sort()
    if scans.null_count() or bags["spectra"].list.eval(pl.element().is_duplicated()).list.any().any():
        raise ValueError("frozen bag scans must be unique and non-null within each bag")
    if len(scans) and (scans[0] < 0 or scans[-1] >= len(query_store)):
        raise ValueError("a frozen bag scan is outside the native query store")
    bearing = pl.col("bag_id").is_in(candidates["bag_id"].unique().implode())
    readable = bags.filter(bearing)["spectra"].explode(empty_as_null=False).unique().sort()
    _check_spectra(packed, query_store, readable.to_numpy())
    B, C = bags.height, candidates.height
    donor_a = np.zeros((B, width, DONOR_FEATURES), np.float32)
    donor_present = np.zeros((B, width), bool) if peak_width < width else None
    pair_a = np.zeros((C, width, PAIR_FEATURES), np.float32)
    same_key = np.zeros((C, width), bool)
    scan_keys, scan_sizes, peak_keys, peak_a, peak_valid, direct_a = [], [], [], [], [], []
    donor_groups = donors.partition_by("bag_id", as_dict=True)
    candidate_groups = candidates.with_row_index("cell").partition_by("bag_id", as_dict=True)
    observed_rosters = {}
    for bag, spectra in bags.iter_rows():
        refs = donor_groups.get((bag,))
        roster = tuple(refs.select("lib_row", "exact_eligible").iter_rows()) if refs is not None else ()
        if observed_rosters.setdefault(tuple(spectra), roster) != roster:
            raise ValueError("identical measured queries have different physical donor slots")
    usable_donors = donors.filter(bearing)
    covered = usable_donors["bag_id"].unique().implode()
    fps = (_fingerprints(candidates.filter(pl.col("bag_id").is_in(covered)), usable_donors, workers)
           if usable_donors.height else {})

    @lru_cache(maxsize=1024)
    def donor_scan(row):
        name, ion = _scan_to_ion(reference_store, row)
        peak = _clean(*reference_store.peaks(row), ion.mz)
        return name, prepare_reference(peak[:, 0], np.sqrt(peak[:, 1]), ion)

    for b, (bag, query_rows) in enumerate(bags.iter_rows()):
        # Keep the bag in the signed denominator. The native geometry has
        # no packed acquisitions to project when it has no nominated cells.
        cand = candidate_groups.get((bag,))
        if cand is None:
            continue
        refs = donor_groups.get((bag,))
        ref_rows = refs.select("lib_row", "smiles", "formula", "key", "exact_eligible").rows() if refs is not None else ()
        if ref_rows:
            rows = cand["cell"].to_numpy()
            rc = len(ref_rows)
            fp_c = np.stack([fps[s] for s in cand["smiles"]])
            fp_d = np.stack([fps[s] for _, s, _, _, _ in ref_rows])
            c_counts = np.stack([_formula(f) for f in cand["formula"]])
            d_counts = np.stack([_formula(f) for _, _, f, _, _ in ref_rows])
            pair_a[rows, :rc, 0] = tanimoto(fp_c, fp_d)
            pair_a[rows, :rc, 1:] = c_counts[:, None] - d_counts[None, :]
            same_key[rows, :rc] = ((cand["key"].to_numpy()[:, None] == [key for _, _, _, key, _ in ref_rows])
                                   & [exact for _, _, _, _, exact in ref_rows])
        best = [(-1.0, -1.0, -1)] * len(ref_rows)
        for q in sorted(query_rows):
            qm, qw = _scan_peaks(packed, q)
            scan_keys.append((bag, q))
            scan_sizes.append(len(qm))
            if not ref_rows or not len(qm):
                continue
            q_name, q_ion = _scan_to_ion(query_store, q)
            query = prepare_reference(qm, qw, q_ion)
            p = np.zeros((len(qm), peak_width, PEAK_FEATURES), np.float16)
            v = np.zeros((len(qm), peak_width), bool)
            dmasks = np.zeros_like(v)
            for r, (row, *_) in enumerate(ref_rows):
                d_name, donor = donor_scan(row)
                if r < peak_width:
                    alignment = align_prepared_reference(query, donor)
                    p[:, r], v[:, r], dmasks[:, r] = alignment.peak, alignment.valid, alignment.direct
                    cosine, modified, matching = alignment.cosine, alignment.modified_cosine, alignment.matched_ions
                    present = v[:, r].any()
                else:
                    cosine, modified, matching = reference_cosines(query, donor)
                    present = matching > 0
                anchor = (modified, cosine, matching)
                if present and anchor > best[r]:
                    best[r] = anchor
                    if donor_present is not None:
                        donor_present[b, r] = True
                    # CE units are absent from the signed SpectrumStore. Leave that coordinate neutral.
                    donor_a[b, r] = (cosine, modified, np.log1p(matching) / 5, (q_ion.mz - donor.ion.mz) / 100,
                                     q_name == d_name, 0)
            keep = np.flatnonzero(v.any(axis=1))
            if len(keep):
                peak_keys.append(np.column_stack((np.full(len(keep), bag), np.full(len(keep), q), keep)))
                peak_a.append(p[keep])
                peak_valid.append(v[keep])
                direct_a.append(dmasks[keep])

    def cat(values, shape, dtype):
        return np.concatenate(values, axis=0) if values else np.zeros(shape, dtype=dtype)

    return LibrarySidecar(
        bags["bag_id"].to_numpy().astype(np.int64), donor_a, _keys(candidates, "bag_id", "row"), pair_a, same_key,
        np.asarray(scan_keys, dtype=np.int64).reshape(-1, 2), np.asarray(scan_sizes, dtype=np.int32),
        cat(peak_keys, (0, 3), np.int64), cat(peak_a, (0, peak_width, PEAK_FEATURES), np.float16),
        cat(peak_valid, (0, peak_width), bool), cat(direct_a, (0, peak_width), bool),
        **({"donor_present": donor_present} if donor_present is not None else {}),
    )


def write_sidecar(out: Path, sidecar: LibrarySidecar, binding: dict) -> dict:
    """Publish numeric columns and their digests together in a new output directory."""
    if sidecar.topology is not None:
        raise ValueError("write native library topology as a separate signed companion")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".stage-") as tmp:
        stage = Path(tmp) / "arrays"
        stage.mkdir()
        outputs = {}
        for f in fields(LibrarySidecar):
            array = getattr(sidecar, f.name)
            if array is None:
                continue
            file = stage / f"{f.name}.npy"
            np.save(file, array, allow_pickle=False)
            outputs[file.name] = receipt.file_digest(file)
        manifest = {"format": "iso-rag-sidecar-v1", "inputs": binding, "outputs": outputs,
                    "width": sidecar.donor.shape[1], "source": receipt.source_digests(),
                    "versions": receipt.versions()}
        if getattr(sidecar, "flash_entropy", None) is not None:
            manifest.update(format="iso-rag-sidecar-v3", peak_width=sidecar.peak.shape[1])
        elif getattr(sidecar, "donor_present", None) is not None:
            manifest.update(format="iso-rag-sidecar-v2", peak_width=sidecar.peak.shape[1])
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def _live_drawings(rows: pl.DataFrame, proposals: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    keys = ["qid", "ik14"]
    proposed = proposals.select(*keys, "smiles").cast(rows.select(keys).schema)
    ordered = rows.join(proposed, on=keys, how="left", validate="1:1", maintain_order="left")
    if ordered["smiles"].null_count() or ordered["formula"].null_count():
        raise ValueError("each counted nominee must bind a physical drawing and a formula")
    drawing_rows = ordered.select("row", "formula", "smiles").unique(maintain_order=True)
    if drawing_rows["row"].is_duplicated().any():
        raise ValueError("different nominee drawings or formulas address one packed graph row")
    return ordered, drawing_rows.select("row", "smiles").sort("row")


def _physical_digest(store: SpectrumStore, rows: np.ndarray) -> dict:
    """Bind the measured donor rows read by the packer, without hashing unused library peaks."""
    h = hashlib.sha256()
    rows = np.unique(np.asarray(rows, dtype="<i8"))
    counts = store.peak_off[rows + 1] - store.peak_off[rows]
    for array, dtype in ((rows, "<i8"), (counts, "<i8"), (store.precursor_mz[rows], "<f8"),
                         (store.mol_id[rows], "<i8"), (store.adduct_id[rows], "<i8")):
        h.update(np.asarray(array, dtype=dtype).tobytes())
    h.update(json.dumps(store.adducts.names, separators=(",", ":")).encode())
    for row in rows:
        mz, intensity = store.peaks(int(row))
        h.update(np.asarray(mz, dtype="<f8").tobytes())
        h.update(np.asarray(intensity, dtype="<f4").tobytes())
    return {"sha256": h.hexdigest(), "rows": len(rows), "peaks": int(counts.sum())}


def _require_live_query_peaks(packed: PackedSpectra, raw: SpectrumStore, scans: np.ndarray) -> None:
    from casmi.omni.serve import FWD_V2_PACKING

    _check_spectra(packed, raw, scans)
    for scan in scans:
        qm, qw, _ = PackedSpectra._peaks(raw, int(scan), FWD_V2_PACKING["max_peaks"],
                                       FWD_V2_PACKING["intensity_power"], False, 0, 0)
        native, weights = _scan_peaks(packed, scan)
        if not np.array_equal(native, qm) or not np.array_equal(weights, qw):
            raise ValueError("the raw measured peaks differ from the counted native query acquisition")


def pack_live_library(
    table: Path,
    slate: Path,
    proposals: pl.DataFrame,
    query_store: SpectrumStore,
    reference_store: SpectrumStore,
    reference_structures: pl.DataFrame,
    donors: pl.DataFrame,
    output: Path,
    workers: int,
    *,
    retrieval_receipt: dict | None = None,
    donor_width: int = MAX_DONORS,
    peak_width: int | None = None,
) -> dict[str, Path | str]:
    """Pack only evidence attached to selected live candidates and their counted scans.

    The supplied donor ledger comes from the live spectral retrieval and copy guard.
    Candidate drawings contribute structure features after the donor slots are fixed.
    The returned paths and manifest digest are the shared scorer's library inputs.
    """
    from casmi.isoformer.serve import KEY, MAX_CANDIDATES, select_slate
    from casmi.omni.startup import file_identity

    peak_width = _peak_width(donor_width, peak_width)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    spectrum_dir = table / "spectra"
    graph_dir = table / "packed"
    native = {f"native/{name}": table / name for name in ("table.parquet", "queries.parquet", "build.json")}
    native.update({"nomination": slate, "graph/packed.json": graph_dir / "packed.json"})
    native.update({f"spectra/{name}": spectrum_dir / name for name in SPECTRA_INPUTS})
    if (spectrum_dir / "packed.json").is_file():
        native["spectra/packed.json"] = spectrum_dir / "packed.json"
    stable = set(native.values()) | {
        store.path / name for store in (query_store, reference_store) for name in STORE_FILES
    }
    stamp = {path: file_identity(path) for path in stable}
    row_id = rows_id(graph_dir)
    built = json.loads(native["native/build.json"].read_text())
    if not row_id or built.get("rows_id") != row_id:
        raise ValueError("live table and native graph pack have different row identities")
    if built.get("store") and Path(built["store"]).resolve() != query_store.path.resolve():
        raise ValueError("the live spectrum store differs from the native query source")

    candidates = pl.read_parquet(native["native/table.parquet"], columns=[*KEY, "formula", "row", "ok"])
    queries = pl.read_parquet(native["native/queries.parquet"], columns=["qid", "spectra"])
    rows, _, _ = select_slate(candidates, queries, pl.read_parquet(slate), False, max_candidates=MAX_CANDIDATES)
    bags = (queries.cast({"qid": rows.schema["qid"]}).join(rows.select("qid").unique(), on="qid", how="semi")
            .rename({"qid": "bag_id"}).with_columns(pl.col("spectra").list.sort()).sort("bag_id"))
    ordered, drawings = _live_drawings(rows, proposals)
    ordered = ordered.with_row_index("rank").with_columns(bag_id=pl.col("qid"))

    donors = donors.cast({"bag_id": bags.schema["bag_id"]}).join(
        bags.select("bag_id"), on="bag_id", how="semi",
    )
    donors = _donor_slots(donors, donor_width, peak_width)
    if (donors["lib_row"].null_count() or not donors.schema["lib_row"].is_integer()
            or (len(donors) and (donors["lib_row"].min() < 0 or donors["lib_row"].max() >= len(reference_store)))):
        raise ValueError("a live donor lies outside its physical library")
    donor_rows = donors["lib_row"].to_numpy().astype(np.int64)
    owners = np.unique(reference_store.mol_id[donor_rows])
    refs = reference_structures.select(*REFERENCE_COLUMNS)
    refs = refs.filter(pl.col("mol_id").is_in(pl.Series(owners, dtype=refs.schema["mol_id"]).implode())).sort("mol_id")
    packed = PackedSpectra.load(spectrum_dir)
    scans = bags["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    _require_live_query_peaks(packed, query_store, scans)
    if (stamp[query_store.path / "mz.npy"][:2] == stamp[reference_store.path / "mz.npy"][:2]
            and np.intersect1d(donor_rows, scans).size):
        raise ValueError("a live donor is one of the query acquisitions")

    # Exact-key evidence needs keys only where a qualified donor could share one.
    distinct = ordered.unique(["bag_id", "row"], keep="first", maintain_order=True)
    exact = donors.filter("exact_eligible")
    exact_owners = reference_store.mol_id[exact["lib_row"].to_numpy()]
    targets = (exact.with_columns(pl.Series("mol_id", exact_owners, dtype=refs.schema["mol_id"]))
               .join(refs.select("mol_id", "smiles"), on="mol_id", how="inner", validate="m:1"))
    if targets.height:
        keys = keys_sharing(distinct["smiles"], targets["smiles"], workers,
                            groups=distinct["bag_id"].to_numpy(), target_groups=targets["bag_id"].to_numpy())
        metric = pl.Series("key", keys, dtype=pl.Binary).cast(pl.String)
    else:
        metric = pl.Series("key", [""] * len(distinct), dtype=pl.String)
    distinct = distinct.with_columns(metric)
    lists = ordered.join(distinct.select("bag_id", "row", "key"), on=["bag_id", "row"], how="left",
                         validate="m:1", maintain_order="left")
    lists = lists.select("bag_id", *KEY, "row", "formula", "ok", "rank", "key")
    evidence = build_sidecar(bags, distinct, drawings, donors, refs, packed, query_store, reference_store,
                             width=donor_width, peak_width=peak_width, workers=workers)

    frames = {"bags.parquet": bags, "lists_s3.parquet": lists, "drawings.parquet": drawings,
              "donors.parquet": donors, "reference_structures.parquet": refs}
    binding = {role: receipt.file_digest(path) for role, path in native.items()}
    binding.update({"measured_queries": _physical_digest(query_store, scans),
                    "measured_donors": _physical_digest(reference_store, donor_rows)})
    if retrieval_receipt is not None:
        binding["retrieval"] = retrieval_receipt
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".live-library-") as tmp:
        stage = Path(tmp) / "library"
        inputs = stage / "input"
        inputs.mkdir(parents=True)
        for name, frame in frames.items():
            path = inputs / name
            frame.write_parquet(path)
            binding[name] = receipt.file_digest(path)
        write_sidecar(stage / "sidecar", evidence, binding)
        if any(file_identity(path) != before for path, before in stamp.items()):
            raise ValueError("a native or measured spectrum input changed while packing live library evidence")
        stage.rename(output)
    sidecar = output / "sidecar"
    return {"library_sidecar": sidecar, "library_inputs": output / "input",
            "library_sha": receipt.file_digest(sidecar / "manifest.json")["sha256"]}
