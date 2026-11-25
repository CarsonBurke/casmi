"""Pack certified spectral donors onto a frozen candidate and acquisition slate."""
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import fields
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analogs import _clean
from casmi.chem import formula_vector, morgan_cache, pack_morgan, parse_adduct, parse_formula, tanimoto
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra, rows_id
from casmi.isoformer.library import DONOR_FEATURES, PAIR_FEATURES, PEAK_FEATURES
from casmi.isoformer.library_data import SPECTRA_INPUTS, LibrarySidecar
from casmi.isoformer.library_peaks import Ion, align_reference
from casmi.omni.startup import file_identity
from casmi.spectra import SpectrumStore

FORMAT = "iso-rag-input-v1"
MAX_DONORS = 4
TABLES = {
    "bags": ("bags.parquet", ("bag_id", "spectra")),
    "candidates": ("lists_s3.parquet", ("bag_id", "row", "key", "formula")),
    "drawings": ("drawings.parquet", ("row", "smiles")),
    "donors": ("donors.parquet", ("bag_id", "lib_row", "key", "formula", "rank", "exact_eligible")),
    "reference_structures": ("reference_structures.parquet", ("mol_id", "smiles", "formula", "metric_key")),
}
STORE_FILES = ("mz.npy", "intensity.npy", "peak_off.npy", "meta.parquet", "adducts.txt", "ce.npy")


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


def _donors(donors, reference_structures, raw, bags, width):
    d = _table(donors, ("bag_id", "lib_row", "key", "formula", "rank", "exact_eligible"), ("bag_id", "lib_row"))
    if d["exact_eligible"].dtype != pl.Boolean:
        raise ValueError("exact_eligible must explicitly authorize independent identity per donor")
    if not d["bag_id"].is_in(bags["bag_id"].implode()).all():
        raise ValueError("donor slate contains a bag outside the frozen roster")
    if len(d) and (d["lib_row"].min() < 0 or d["lib_row"].max() >= len(raw)):
        raise ValueError("donor points outside its signed physical library")
    if (d["key"].str.len_bytes() != 14).any():
        raise ValueError("each donor requires a corrected metric key")
    d = d.sort("bag_id", "rank", "lib_row").filter(pl.int_range(pl.len()).over("bag_id") < width)
    structures = _table(reference_structures, ("mol_id", "smiles", "formula", "metric_key"), ("mol_id",))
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
    workers: int = 1,
) -> LibrarySidecar:
    """Build one (possibly sharded) native slate projection from an admitted donor roster."""
    if not 1 <= width <= MAX_DONORS:
        raise ValueError(f"donor width must be in [1, {MAX_DONORS}]")
    bags = _table(bags, ("bag_id", "spectra"), ("bag_id",)).sort("bag_id")
    candidates = _table(candidates, ("bag_id", "row", "key", "formula"), ("bag_id", "row")).sort("bag_id", "row")
    drawings = _table(drawings, ("row", "smiles"), ("row",))
    candidates = candidates.join(drawings, on="row", how="left", validate="m:1", maintain_order="left")
    if candidates["smiles"].null_count() or not candidates["bag_id"].is_in(bags["bag_id"].implode()).all():
        raise ValueError("a native candidate is not bound to the frozen bag and drawing roster")
    donors = _donors(donors, reference_structures, reference_store, bags, width)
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
        return name, ion, peak[:, 0], np.sqrt(peak[:, 1])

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
            p = np.zeros((len(qm), width, PEAK_FEATURES), np.float16)
            v = np.zeros((len(qm), width), bool)
            dmasks = np.zeros_like(v)
            for r, (row, *_) in enumerate(ref_rows):
                d_name, d_ion, dm, dw = donor_scan(row)
                alignment = align_reference(qm, qw, q_ion, dm, dw, d_ion)
                p[:, r], v[:, r], dmasks[:, r] = alignment.peak, alignment.valid, alignment.direct
                anchor = (alignment.modified_cosine, alignment.cosine, alignment.matched_ions)
                if v[:, r].any() and anchor > best[r]:
                    best[r] = anchor
                    # CE units are absent from the signed SpectrumStore. Leave that coordinate neutral.
                    donor_a[b, r] = (alignment.cosine, alignment.modified_cosine,
                                     np.log1p(alignment.matched_ions) / 5, (q_ion.mz - d_ion.mz) / 100,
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
        cat(peak_keys, (0, 3), np.int64), cat(peak_a, (0, width, PEAK_FEATURES), np.float16),
        cat(peak_valid, (0, width), bool), cat(direct_a, (0, width), bool),
    )


def write_sidecar(out: Path, sidecar: LibrarySidecar, binding: dict) -> dict:
    """Publish numeric columns and their digests together in a new output directory."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".stage-") as tmp:
        stage = Path(tmp) / "arrays"
        stage.mkdir()
        outputs = {}
        for f in fields(LibrarySidecar):
            file = stage / f"{f.name}.npy"
            array = getattr(sidecar, f.name)
            np.save(file, array, allow_pickle=False)
            outputs[file.name] = receipt.file_digest(file)
        manifest = {"format": "iso-rag-sidecar-v1", "inputs": binding, "outputs": outputs,
                    "width": sidecar.donor.shape[1], "source": receipt.source_digests(),
                    "versions": receipt.versions()}
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


def _identified(path: Path) -> tuple[Path, tuple[int, ...]]:
    resolved = path.resolve()
    return resolved, tuple(file_identity(resolved))


def _pack_input(spec_path: Path, out: Path, fingerprint, open_store, workers: int) -> dict:
    bound = {}

    def require_current():
        for path, identity in bound.items():
            if _identified(path) != identity:
                raise ValueError(f"signed source changed while packing: {path}")

    def digest(path):
        identity = _identified(path)
        if bound.setdefault(path, identity) != identity:
            raise ValueError(f"signed source changed while packing: {path}")
        return fingerprint(*identity)

    def checked(path, expected):
        if digest(path) != expected:
            raise ValueError(f"input differs from the signed manifest: {path}")
        return path

    inputs = {"origin": digest(spec_path)}
    spec = json.loads(spec_path.read_text())
    if spec["format"] != FORMAT:
        raise ValueError("another iso-rag input format")
    root = spec_path.parent
    blocked = spec.get("blocked_fit_bags")
    if blocked is not None:
        checked(root / blocked["path"], blocked["digest"])
        inputs["blocked-fit-bags.parquet"] = blocked["digest"]
    tables = []
    for role, (binding, columns) in TABLES.items():
        table = spec["tables"][role]
        tables.append(pl.read_parquet(checked(root / table["path"], table["digest"]), columns=columns))
        inputs[binding] = table["digest"]
    dirs = {}
    for role, names in (("packed", SPECTRA_INPUTS), ("query_store", STORE_FILES), ("reference_store", STORE_FILES),
                        ("graph", ("packed.json",))):
        location = spec["stores"][role]
        path = root / location["path"]
        prefix = "spectra" if role == "packed" else role
        descriptor = ("packed.json",) if role == "packed" and (path / "packed.json").exists() else ()
        for name in (*names, *descriptor):
            checked(path / name, location["files"][name])
            inputs[f"{prefix}/{name}"] = location["files"][name]
        dirs[role] = path
    graph_rows = rows_id(dirs["graph"])
    if not isinstance(graph_rows, str) or not graph_rows.strip():
        raise ValueError("signed graph descriptor requires a nonempty rows_id")
    raw = [open_store(dirs[role].resolve(), tuple(bound[dirs[role] / name] for name in STORE_FILES))
           for role in ("query_store", "reference_store")]
    sidecar = build_sidecar(*tables, PackedSpectra.load(dirs["packed"]), *raw, workers=workers)
    require_current()
    write_sidecar(out, sidecar, inputs)
    return {"bags": len(sidecar.bag_ids), "candidates": len(sidecar.candidate_keys),
            "sparse_peaks": len(sidecar.peak_keys)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", required=True, help="signed input inventory; repeat for shards")
    parser.add_argument("--out", type=Path, action="append", required=True, help="output for the corresponding input")
    args = parser.parse_args()
    if len(args.input) != len(args.out) or len(set(p.resolve() for p in args.out)) != len(args.out):
        parser.error("provide one distinct --out per --input in the same order")

    @cache
    def fingerprint(path, identity):
        result = receipt.file_digest(path)
        if tuple(file_identity(path)) != identity:
            raise ValueError(f"signed source changed while hashing: {path}")
        return result

    @cache
    def open_store(path, _files):
        return SpectrumStore(path)

    workers = grant()
    with usage.Scope() as scope:
        shards = [{"out": str(out), **_pack_input(source, out, fingerprint, open_store, workers)}
                  for source, out in zip(args.input, args.out, strict=True)]
    result = shards[0] if len(shards) == 1 else {"shards": shards}
    if len(shards) == 1:
        result.pop("out")
    print(json.dumps(result | {"usage": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
