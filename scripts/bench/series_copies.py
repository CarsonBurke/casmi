"""Find processed copies of frozen panel owner spectra in the served reference."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi import receipt, usage
from casmi.cache import locked
from casmi.data.mirrors import ICOS, PREC, TOL, Mirrors, groups, is_copy

MIN_PEAKS = 8
WINDOW_CHECKS = 1 << 20


@dataclass(frozen=True)
class Reference:
    meta: pl.DataFrame
    precursor_mz: np.ndarray
    mz: np.ndarray
    intensity: np.ndarray
    peak_off: np.ndarray

    def __len__(self) -> int:
        return self.meta.height

    @classmethod
    def open(cls, path: Path) -> Reference:
        meta = pl.read_parquet(path / "meta.parquet", columns=["spec_id", "mol_id", "mode", "precursor_mz"])
        return cls(
            meta,
            meta["precursor_mz"].to_numpy(),
            np.load(path / "mz.npy", mmap_mode="r"),
            np.load(path / "intensity.npy", mmap_mode="r"),
            np.load(path / "peak_off.npy", mmap_mode="r"),
        )


@njit(cache=True)
def _contained_cosine(a, b, mz, intensity, offsets):
    """Use the smaller-list containment and whole-list norms of the C1 audit."""
    if offsets[a + 1] - offsets[a] > offsets[b + 1] - offsets[b]:
        a, b = b, a
    alo, ahi = offsets[a], offsets[a + 1]
    blo, bhi = offsets[b], offsets[b + 1]
    if ahi - alo < MIN_PEAKS or mz[blo] > mz[alo] + TOL or mz[bhi - 1] < mz[ahi - 1] - TOL:
        return 0.0

    dot = 0.0
    start = blo
    for i in range(alo, ahi):
        x = mz[i]
        lower = x - TOL
        if start < bhi and mz[start] < lower:
            start += np.searchsorted(mz[start:bhi], lower)
        if start == bhi or mz[start] > x + TOL:
            return 0.0
        best = start
        j = start + 1
        while j < bhi and mz[j] <= x + TOL:
            if abs(mz[j] - x) < abs(mz[best] - x):
                best = j
            j += 1
        dot += np.float64(intensity[i]) * np.float64(intensity[best])

    aa, bb = 0.0, 0.0
    for i in range(alo, ahi):
        value = np.float64(intensity[i])
        aa += value * value
    for i in range(blo, bhi):
        value = np.float64(intensity[i])
        bb += value * value
    return dot / max(np.sqrt(aa) * np.sqrt(bb), 1e-300)


@njit(cache=True, parallel=True)
def _scan(query, ref, lo, hi, out_off, mz, intensity, peak_off):
    scores = np.zeros(out_off[-1], np.float64)
    for q in prange(len(query)):
        base = out_off[q] - lo[q]
        for j in range(lo[q], hi[q]):
            score = _contained_cosine(query[q], ref[j], mz, intensity, peak_off)
            if score >= ICOS:
                scores[base + j] = score
    return scores


def _windows(query, ref, pmz, mz, intensity, peak_off, count_only):
    """Compare precursor-indexed rows from one polarity, bounded by one output block."""
    ref = ref[np.argsort(pmz[ref], kind="stable")]
    ref_pmz = pmz[ref]
    lo = np.searchsorted(ref_pmz, pmz[query] - PREC, side="left")
    hi = np.searchsorted(ref_pmz, pmz[query] + PREC, side="right")
    off = np.concatenate(([0], np.cumsum(hi - lo)))
    if count_only:
        return [], int(off[-1])
    first = 0
    hits = []
    while first < len(query):
        stop = np.searchsorted(off, off[first] + WINDOW_CHECKS, side="right") - 1
        stop = max(stop, first + 1)
        block_off = off[first : stop + 1] - off[first]
        scores = _scan(
            query[first:stop], ref, lo[first:stop], hi[first:stop], block_off, mz, intensity, peak_off
        )
        matches = np.flatnonzero(scores)
        q = np.searchsorted(block_off, matches, side="right") - 1
        r = lo[first + q] + (matches - block_off[q])
        hits.append(
            pl.DataFrame({"query_row": query[first + q], "reference_row": ref[r], "cosine": scores[matches]})
        )
        first = stop
    return hits, int(off[-1])


def audit(
    store: Reference, queries: np.ndarray, kept: np.ndarray, *, count_only: bool = False
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Score same-polarity pairs in precursor windows without storing pair indices."""
    pmz = np.asarray(store.precursor_mz, np.float64)
    mode = store.meta["mode"].cast(pl.Categorical).to_physical().to_numpy()
    valid = (
        (np.diff(store.peak_off) >= MIN_PEAKS)
        & np.isfinite(pmz)
        & store.meta["mode"].is_not_null().to_numpy()
    )
    queries = queries[valid[queries]]
    refs = np.flatnonzero(kept & valid)
    frames, checks = [], 0
    for m in np.unique(mode[queries]):
        hits, count = _windows(
            queries[mode[queries] == m],
            refs[mode[refs] == m],
            pmz,
            store.mz,
            store.intensity,
            store.peak_off,
            count_only,
        )
        frames.extend(hits)
        checks += count
    schema = {"query_row": pl.Int64, "reference_row": pl.Int64, "cosine": pl.Float64}
    witness = pl.concat(frames) if frames else pl.DataFrame(schema=schema)
    return witness, {
        "audited_query_scans": len(queries),
        "eligible_reference_scans": len(refs),
        "window_pairs": checks,
    }


def build(data: Path, split: Path, guard: Path, out: Path | None, *, joint: bool = False) -> dict:
    guard_manifest = guard / "manifest.json"
    binding = json.loads(guard_manifest.read_text())
    split_sig = receipt.file_digest(split / "manifest.json")
    store_path = data / "library/spectra_store"
    reference_sig = receipt.file_digest(store_path / "meta.parquet")
    if joint:
        if split_sig not in binding["panels"].values():
            raise ValueError("shared guard does not bind this panel")
        if binding["reference"] != reference_sig:
            raise ValueError("shared guard binds different served reference metadata")
        held_path = guard / "held-reference-scans.parquet"
    else:
        if binding["split"] != split_sig:
            raise ValueError("sparse copy guard binds a different panel")
        held_path = guard / "held-reference-scans-n1.parquet"
    frozen = json.loads((split / "manifest.json").read_text())
    signed = {split / name: frozen["outputs"][name] for name in ("queries.parquet", "scans.parquet")}
    signed[held_path] = binding["outputs"][held_path.name]
    for path, sig in signed.items():
        if receipt.file_digest(path) != sig:
            raise ValueError(f"frozen audit input changed: {path}")

    store = Reference.open(store_path)
    selected = pl.read_parquet(split / "queries.parquet", columns=["qid", "mol_id"])
    query_meta = (
        store.meta.with_row_index("query_row")
        .select("query_row", "spec_id", "mol_id")
        .join(selected.cast({"mol_id": store.meta.schema["mol_id"]}), on="mol_id", validate="m:1")
        .sort("query_row")
    )
    frozen_scans = pl.read_parquet(split / "scans.parquet", columns=["spectrum_row", "spec_id", "mol_id"])
    queries = query_meta["query_row"].to_numpy().astype(np.int64)
    held = pl.read_parquet(held_path, columns=["spectrum_row", "spec_id", "mol_id"]).sort("spectrum_row")
    ref = store.meta.select("spec_id", "mol_id")
    for frame in (frozen_scans, held):
        ids = frame.select("spec_id", "mol_id")
        if not ids.equals(ref[frame["spectrum_row"].to_numpy()].cast(ids.schema)):
            raise ValueError("panel scan IDs disagree with the served reference")
    kept = np.ones(len(store), bool)
    kept[held["spectrum_row"].to_numpy()] = False
    if kept[queries].any() or not np.isin(frozen_scans["spectrum_row"].to_numpy(), queries).all():
        raise ValueError("the serving guard does not withhold every selected acquisition")

    hits, counts = audit(store, queries, kept, count_only=out is None)
    report = {
        "split": split_sig,
        "sparse_guard": receipt.file_digest(guard_manifest),
        "guard_kind": "shared" if joint else "single-panel",
        "all_own_scans": len(queries),
        "base_veto": held.height,
        **counts,
    }
    if out is None:
        return report

    direct = hits["reference_row"].unique().sort().to_numpy()
    extra = direct
    if len(direct):
        mirror = Mirrors.open(store_path, data / "library/mirrors")
        pairs = mirror.pairs()
        copy = is_copy(pairs, n_min=1)
        component = groups(len(store), pairs["a"][copy], pairs["b"][copy])
        extra = np.flatnonzero(kept & np.isin(component, component[direct]))

    veto = ref[extra].with_columns(spectrum_row=pl.Series(extra), direct=pl.Series(np.isin(extra, direct)))
    query_rows, ref_rows = hits["query_row"].to_numpy(), hits["reference_row"].to_numpy()
    witness = (
        hits.with_columns(
            reference_spec_id=pl.Series(ref["spec_id"].gather(ref_rows)),
            reference_mol_id=pl.Series(ref["mol_id"].gather(ref_rows)),
            precursor_da=pl.Series(np.abs(store.precursor_mz[query_rows] - store.precursor_mz[ref_rows])),
            query_peaks=pl.Series(store.peak_off[query_rows + 1] - store.peak_off[query_rows]),
            reference_peaks=pl.Series(store.peak_off[ref_rows + 1] - store.peak_off[ref_rows]),
        )
        .join(
            query_meta.cast({"query_row": pl.Int64}).rename(
                {"spec_id": "query_spec_id", "mol_id": "query_mol_id"}
            ),
            on="query_row",
            validate="m:1",
        )
        .sort("query_row", "reference_row")
    )
    witness.write_parquet(out / "witnesses.parquet")
    veto.write_parquet(out / "extra-reference-scans.parquet")
    return report | {
        "reference": {
            "meta.parquet": reference_sig,
            **{
                name: receipt.file_digest(store_path / name)
                for name in ("peak_off.npy", "mz.npy", "intensity.npy")
            },
        },
        "copy_rule": {
            "minimum_smaller_peaks": MIN_PEAKS,
            "peak_da": TOL,
            "precursor_da": PREC,
            "minimum_whole_norm_cosine": ICOS,
            "same_polarity": True,
        },
        "scope": "all selected owners' served spectra against retained served rows; exact smaller-list containment",
        "witness_pairs": witness.height,
        "direct_rows": len(direct),
        "additional_n1_rows": len(extra) - len(direct),
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet"))},
        "source": receipt.source_digests(),
        "versions": receipt.versions((*receipt.VERSIONS, "numba")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "split"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Single-panel input directory with its sparse-copy guard.")
    source.add_argument("--guard", type=Path, help="Shared guard directory binding the requested panel.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument(
        "--count-only", action="store_true", help="Count eligible precursor pairs without scanning peaks."
    )
    args = parser.parse_args()
    data, split, guard = (p.resolve() for p in (args.data, args.split, args.guard or args.input))
    joint = args.guard is not None
    if args.count_only:
        with usage.Scope(whole=True, interval=0.05) as scope:
            report = build(data, split, guard, None, joint=joint)
        print(json.dumps(report | {"usage": scope.report()}, indent=2))
        return

    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")):
        if out.exists():
            raise FileExistsError(out)
        with tempfile.TemporaryDirectory(prefix=f".{out.name}.", dir=out.parent) as stage:
            with usage.Scope(whole=True, interval=0.05) as scope:
                report = build(data, split, guard, Path(stage), joint=joint)
            receipt.write(
                Path(stage) / "manifest.json", report | {"usage": scope.report(), "process": usage.process()}
            )
            Path(stage).rename(out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
