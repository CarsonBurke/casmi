"""Bind joint held scans to the frozen W1 reference and recompute reference evidence."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

KEYS = ("qid", "ik14")
PANELS = ("enveda-series", "np-series")
IDENTITY = ("spec_id", "mol_id")
PREFIX_COLUMNS = (*IDENTITY, "high_res", "mode", "precursor_mz")
PEAKS = ("peak_off.npy", "mz.npy", "intensity.npy")
MASK_FILES = ("usable.npy", "exclude-mols.npy")
SUPPLEMENT_FILE = "held-reference-scans.parquet"


def digest(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(), "bytes": stream.tell()}


def signed(path: Path, expected: dict) -> Path:
    if digest(path) != expected:
        raise ValueError(f"frozen input changed: {path}")
    return path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def veto_rows(path: Path, reference: pl.DataFrame, expected: dict) -> np.ndarray:
    """Return physical ordinals only after verifying their original serving identities."""
    rows = pl.read_parquet(signed(path, expected), columns=["spectrum_row", *IDENTITY])
    ordinals = rows["spectrum_row"].to_numpy()
    if (ordinals.dtype.kind not in "iu" or (ordinals < 0).any()
            or (ordinals >= len(reference)).any() or (ordinals[1:] <= ordinals[:-1]).any()):
        raise ValueError(f"invalid or unordered reference ordinals: {path}")
    identity = rows.select(IDENTITY)
    if not identity.equals(reference[ordinals].select(IDENTITY).cast(identity.schema)):
        raise ValueError(f"reference ordinals disagree with their original identities: {path}")
    return ordinals


def prefix_matches(released: Path, serving: Path) -> bool:
    old, current = (np.load(path, mmap_mode="r") for path in (released, serving))
    if old.ndim != 1 or current.ndim != 1 or old.dtype != current.dtype or len(old) > len(current):
        return False
    old, current = old.view(np.uint8), current.view(np.uint8)
    stride = 1 << 24
    return all(np.array_equal(old[i:i + stride], current[i:min(i + stride, len(old))])
               for i in range(0, len(old), stride))


def withheld_owners(released: pl.DataFrame, keep: np.ndarray) -> np.ndarray:
    """A W1 library owner survives if it has any retained released acquisition."""
    owners = released["mol_id"].to_numpy()
    return np.setdiff1d(np.unique(owners[~keep]), np.unique(owners[keep]))


def ensure_search_compatible(frozen: Path) -> dict:
    """The reused index, cleaning and native search constants have the same interpretation."""
    from casmi import analogs

    def definitions(path: Path) -> dict:
        wanted = {"_clean", "_index", "MODES", "TOL_DA", "MAX_TOL_DA", "K_SPECTRA", "K_ANALOGS"}
        result = {}
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name in wanted:
                result[node.name] = ast.dump(node)
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in wanted:
                    result[name] = ast.dump(node.value)
        if result.keys() != wanted:
            raise ValueError(f"incomplete native search definitions: {path}")
        return result

    current = Path(analogs.__file__)
    if definitions(current) != definitions(frozen):
        raise ValueError("masked analogue search has drifted from the released search format or constants")
    return {"frozen": digest(frozen), "current": digest(current)}


def mount_index(data: Path, out: Path, released: pl.DataFrame, release_sha: str) -> dict:
    """Expose the signed W1 projection to the current masked index reader without copying arrays."""
    overlay = data / "kaggle/casmi-overlay-v10-guided-entropy-pipefast"
    header = overlay / "casmi-overlay.json"
    binding = read_json(header)["entropy_reference"]
    if binding["assets_sha256"] != release_sha:
        raise ValueError("the W1 entropy projection binds a different released corpus")
    projection = overlay / "data/analog_reference"
    complete = projection / "complete.json"
    projection_sig = digest(complete)
    if projection_sig["sha256"] != binding["receipt_sha256"]:
        raise ValueError("the signed W1 entropy projection receipt changed")
    manifest = read_json(complete)
    metrics = manifest["metrics"]
    if metrics["raw_spectra"] != len(released):
        raise ValueError("the analogue projection and released metadata disagree on scan count")
    index_source = signed(data / "e2s/seeds/index.json", {
        "sha256": metrics["source_index_receipt_sha256"],
        "bytes": (data / "e2s/seeds/index.json").stat().st_size,
    })
    versions = read_json(index_source)["definition"]["versions"]
    if any(importlib.metadata.version(name) != version for name, version in versions.items()):
        raise ValueError("the current analogue runtime differs from the indexed runtime")
    release_module = data / "kaggle/casmi-overlay-v10-guided/src/casmi/analogs.py"
    search_source = ensure_search_compatible(release_module)
    files = manifest["outputs"]
    for name, expected in files.items():
        signed(projection / name, expected)
    generation = projection_sig["sha256"]
    mount = out / "index/versions" / generation
    mount.mkdir(parents=True)
    for mode, size in metrics["indexed"].items():
        rows = np.load(projection / mode / "rows.npy", mmap_mode="r")
        mols = np.load(projection / mode / "mols.npy", mmap_mode="r")
        info = read_json(projection / mode / "information.json")
        if (len(rows) != len(mols) or len(rows) != size["spectra"]
                or len(rows) != info["total_spectra_num"] or info["total_peaks_num"] != size["peaks"]
                or (rows < 0).any() or (rows >= len(released)).any() or (rows[1:] <= rows[:-1]).any()):
            raise ValueError(f"invalid signed {mode} projection slots")
        selected = released[rows]
        if (not np.array_equal(mols, selected["mol_id"].to_numpy()) or not selected["high_res"].all()
                or not (selected["mode"] == mode).all()):
            raise ValueError(f"{mode} analogue ordinals do not address the released corpus")
        (mount / mode).symlink_to(projection / mode, target_is_directory=True)
    marker = mount / "complete"
    marker.write_text(generation + "\n")
    index = out / "index/index.json"
    index.write_text(json.dumps({"generation": generation, "files": {
        **{name: entry["bytes"] for name, entry in files.items() if "/" in name},
        "complete": marker.stat().st_size,
    }}) + "\n")
    return {"header": digest(header), "projection": projection_sig, "search_source": search_source,
            "versions": versions, "descriptor": digest(index), "indexed": metrics["indexed"]}


def prepare(data: Path, supplement: Path | None, out: Path) -> dict:
    guard = data / "bench/series-guard/v2/manifest.json"
    guard_sig = digest(guard)
    joint = read_json(guard)
    serving = data / "library/spectra_store"
    serving_sig = joint["reference"]
    meta = "meta.parquet"
    reference = pl.read_parquet(signed(serving / meta, serving_sig), columns=PREFIX_COLUMNS)
    vetoes = [(guard.parent / SUPPLEMENT_FILE, joint["outputs"][SUPPLEMENT_FILE])]
    processed_sigs = {}
    reference_files = {meta: serving_sig}
    for arm in PANELS:
        path = data / "bench" / arm / "processed-guard-v2/manifest.json"
        split = data / "bench" / arm / "v1/manifest.json"
        split_sig = digest(split)
        processed = read_json(path)
        if (split_sig not in joint["panels"].values() or processed["split"] != split_sig
                or processed["sparse_guard"] != guard_sig or processed["guard_kind"] != "shared"):
            raise ValueError(f"processed-copy audit binds a different guard or panel: {path}")
        for name, entry in processed["reference"].items():
            if name in reference_files and reference_files[name] != entry:
                raise ValueError(f"processed-copy reference changed: {path} {name}")
            reference_files[name] = entry
        filename = "extra-reference-scans.parquet"
        vetoes.append((path.parent / filename, processed["outputs"][filename]))
        processed_sigs[arm] = digest(path)
    if supplement is not None:
        supplemental = read_json(supplement)
        inputs = supplemental["inputs"]
        if inputs["guard"] != guard_sig or inputs["reference"] != serving_sig:
            raise ValueError("supplement binds a different joint guard or serving reference")
        audits = {Path(path).parent.name: entry for path, entry in inputs["processed"].items()}
        if len(inputs["processed"]) != len(audits) or audits != processed_sigs:
            raise ValueError("supplement binds different processed-copy audits")
        vetoes.append((supplement.parent / SUPPLEMENT_FILE, supplemental["outputs"][SUPPLEMENT_FILE]))

    assets = data / "kaggle/assets"
    release = assets / "casmi-release.json"
    release_sig = digest(release)
    files = read_json(release)["files"]
    corpus_dir = assets / "data/corpus"
    corpus_store = corpus_dir / "spectra_store"
    released_files = {name: files[f"data/corpus/spectra_store/{name}"] for name in (meta, *PEAKS)}
    released = pl.read_parquet(signed(corpus_store / meta, released_files[meta]), columns=PREFIX_COLUMNS)
    if not released.equals(reference.head(len(released))):
        raise ValueError("serving reference does not start with the released W1 spectrum ordinals")
    for name in PEAKS:
        if not prefix_matches(signed(corpus_store / name, released_files[name]),
                              signed(serving / name, reference_files[name])):
            raise ValueError(f"serving reference does not preserve the released W1 peak prefix: {name}")
    library_structures = "data/corpus/structures.parquet"
    signed(assets / library_structures, files[library_structures])

    usable = np.ones(len(released), bool)
    counts = {}
    for path, expected in vetoes:
        rows = veto_rows(path, reference, expected)
        prefix = rows[rows < len(usable)]
        counts[str(path)] = {"total": len(rows), "released": len(prefix), "additional": int(usable[prefix].sum())}
        usable[prefix] = False
    exclude_mols = withheld_owners(released, usable)
    np.save(out / MASK_FILES[0], usable)
    np.save(out / MASK_FILES[1], exclude_mols)
    index = mount_index(data, out, released, release_sig["sha256"])
    return {"format": 1, "corpus": str(corpus_dir), "asset_release": release_sig,
            "released": released_files | {"structures.parquet": files[library_structures]},
            "serving": reference_files, "joint": guard_sig, "processed": processed_sigs,
            "supplement": digest(supplement) if supplement is not None else None,
            "adapter": digest(Path(__file__)), "index": index, "guard_rows": counts,
            "released_scans": len(usable), "retained_scans": int(usable.sum()),
            "excluded_library_owners": len(exclude_mols),
            "outputs": {name: digest(out / name) for name in MASK_FILES}}


def load_mask(reference: Path) -> tuple[np.ndarray, np.ndarray]:
    binding = read_json(reference / "manifest.json")
    if binding["format"] != 1 or binding["supplement"] is None:
        raise ValueError("native W1 evidence requires a reference bound to the supplemental guard")
    usable, exclude_mols = (np.load(signed(reference / name, binding["outputs"][name]), mmap_mode="r")
                            for name in MASK_FILES)
    return usable, exclude_mols


def test_inputs(test: Path) -> dict:
    paths = ("queries.parquet", *(f"spectra_store/{name}" for name in ("meta.parquet", *PEAKS)))
    return {name: digest(test / name) for name in paths}


def load_hits(path: Path, reference: Path, test: Path, development: dict | None = None) -> pl.DataFrame:
    """Check that a hit table was computed for these blinded acquisitions and this reference mask."""
    path = path / "analogs.parquet" if path.is_dir() else path
    binding = read_json(path.parent / "manifest.json")
    if binding["reference"] != digest(reference / "manifest.json") or binding["test"] != test_inputs(test):
        raise ValueError("analogue hits belong to a different reference or blinded acquisition set")
    if binding.get("development") != development:
        raise ValueError("analogue hits belong to another query role")
    return pl.read_parquet(signed(path, binding["outputs"][path.name]))


def search(reference: Path, test: Path, out: Path, workers: int, development_arm: str | None = None) -> dict:
    from casmi import analogs
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    binding = read_json(reference / "manifest.json")
    usable, _ = load_mask(reference)
    if digest(Path(analogs.__file__)) != binding["index"]["search_source"]["current"]:
        raise ValueError("masked analogue search changed after reference preparation")
    versions = binding["index"]["versions"]
    if any(importlib.metadata.version(name) != version for name, version in versions.items()):
        raise ValueError("the current analogue runtime differs from the prepared runtime")
    read = signed(reference / "index/index.json", binding["index"]["descriptor"])
    index = analogs.AnalogIndex.published(read.parent)
    qpath = test / "queries.parquet"
    store = SpectrumStore(test / "spectra_store")
    queries = read_queries(qpath).select("qid", "spectra")
    selection = {}
    if development_arm is not None:
        from incumbent_projection import development_ids

        if test.parents[1].name != development_arm:
            raise ValueError("the development arm must match the blinded panel")
        ids, development = development_ids(test.parents[3], development_arm, test)
        queries = queries.join(ids.to_frame(), on="qid", how="semi", maintain_order="left")
        selection["development"] = development
    result = analogs.search_analogs(queries, store, index, workers, rows=True,
                                  exclude_index_rows=np.flatnonzero(~usable))
    rows = result["lib_row"].to_numpy()
    if (rows < 0).any() or (rows >= len(usable)).any() or not usable[rows].all():
        raise ValueError("masked analogue search returned a held reference row")
    path = out / "analogs.parquet"
    result.write_parquet(path)
    return {"reference": digest(reference / "manifest.json"), "test": test_inputs(test), "results": len(result),
            "outputs": {path.name: digest(path)}, "adapter": digest(Path(__file__)), **selection}


@njit(cache=True, nogil=True)
def pack_morgan(idx, off, rows):
    """Gather the frozen Morgan CSR into its packed, big-endian bit order."""
    result = np.zeros((len(rows), 256), np.uint8)
    for pos in np.argsort(rows, kind="mergesort"):
        row = rows[pos]
        for i in range(off[row], off[row + 1]):
            bit = idx[i]
            result[pos, bit >> 3] |= 1 << (7 - (bit & 7))
    return result.view(np.uint64)


@njit(inline="always")
def _popcount(x):
    x -= (x >> np.uint64(1)) & np.uint64(0x5555555555555555)
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True, nogil=True)
def tanimoto_packed(left, right):
    counts = np.zeros(len(right), np.uint64)
    for j in range(len(right)):
        for word in range(right.shape[1]):
            counts[j] += _popcount(right[j, word])
    result = np.empty((len(left), len(right)), np.float64)
    for i in range(len(left)):
        left_bits = np.uint64(0)
        for word in range(left.shape[1]):
            left_bits += _popcount(left[i, word])
        for j in range(len(right)):
            overlap = np.uint64(0)
            for word in range(left.shape[1]):
                overlap += _popcount(left[i, word] & right[j, word])
            union = left_bits + counts[j] - overlap
            result[i, j] = overlap / union if union else 0.0
    return result


def cached_morgan(smiles: list[str], workers: int = 1, chunk: int = 8192) -> np.ndarray:
    from casmi.chem import MORGAN_BITS, morgan_cache

    cache = morgan_cache()
    rows = cache.rows(pl.Series("smiles", smiles, dtype=pl.String), workers=workers)
    indices, _, offsets = cache.arrays()
    packed = np.empty((len(rows), MORGAN_BITS // 64), np.uint64)
    for start in range(0, len(rows), chunk):
        end = min(start + chunk, len(rows))
        packed[start:end] = pack_morgan(indices, offsets, rows[start:end])
    return packed


def cpu_evidence(pool: pl.DataFrame, queries: pl.DataFrame, qstore, reference: Path,
                 hits: pl.DataFrame, *, workers: int) -> pl.DataFrame:
    """Run the deployed ranker's library and structural-analogue feature functions in its namespace."""
    from casmi import analogs, submit
    from casmi.spectra import SpectrumStore

    if pool.is_empty():
        return pool.select(KEYS)
    binding = read_json(reference / "manifest.json")
    usable, exclude_mols = load_mask(reference)
    corpus_dir = Path(binding["corpus"])
    corpus = SpectrumStore(corpus_dir / "spectra_store")
    if Path(submit.ROOT / "data/corpus").resolve() != corpus_dir or len(corpus) != len(usable):
        raise ValueError("the W1 runtime must mount the verified released corpus")
    candidates = pool.filter(pl.col("in_library")).select(*KEYS, "lib_mol_id")
    if np.isin(candidates["lib_mol_id"].to_numpy(), exclude_mols).any():
        raise ValueError("candidate retrieval admitted a fully held W1 library owner")
    hits = hits.join(queries.select("qid"), on="qid", how="semi", maintain_order="left")
    rows = hits["lib_row"].to_numpy()
    if (rows < 0).any() or (rows >= len(usable)).any() or not usable[rows].all():
        raise ValueError("structural-analogue features received held reference rows")
    library = submit.library_features(candidates, queries, qstore, corpus, usable)
    smiles = pl.read_parquet(corpus_dir / "structures.parquet", columns=["mol_id", "smiles"])
    original = analogs.morgan_fingerprints, analogs.pack_morgan, analogs.tanimoto, analogs._pool
    analogs.morgan_fingerprints = cached_morgan
    analogs.pack_morgan = pack_morgan
    analogs.tanimoto = tanimoto_packed
    analogs._pool = ThreadPoolExecutor
    try:
        structural = submit.analog_features(pool.select(*KEYS, "smiles"), hits,
                                            smiles.cast({"mol_id": pl.Int64}), workers)
    finally:
        analogs.morgan_fingerprints, analogs.pack_morgan, analogs.tanimoto, analogs._pool = original
    keys = pool.select(KEYS)
    if not structural.select(KEYS).equals(keys):
        raise ValueError("reference evidence changed the candidate ordering or identity")
    return keys.join(library, on=KEYS, how="left", maintain_order="left").hstack(structural.drop(KEYS))


def main() -> None:
    from casmi import receipt, usage

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--supplement", type=Path)
    analog = sub.add_parser("analogs")
    analog.add_argument("--reference", type=Path, required=True)
    analog.add_argument("--test", type=Path, required=True)
    analog.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    analog.add_argument("--development-arm", choices=("enveda-series", "np-series"))
    for phase in (prep, analog):
        phase.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".incumbent-reference-", dir=out.parent) as scratch:
        staging = Path(scratch) / "outputs"
        staging.mkdir()
        with usage.Scope(whole=True) as meter:
            if args.phase == "prepare":
                report = prepare(args.data.resolve(), args.supplement and args.supplement.resolve(), staging)
            else:
                report = search(args.reference.resolve(), args.test.resolve(), staging, args.workers, args.development_arm)
        report["usage"] = meter.report()
        receipt.write(staging / "manifest.json", report)
        staging.rename(out)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
