"""Build the lossless writer's 128-peak isotope-annotated sidecar pack (`wpack2_p128`) and the combined
holdout (`novel_z` + `series-guard/v2/held-corpus`: full `novel_z` holdout plus all 13,234 keys from
`series-guard/v2/held-corpus.parquet`, excluding all 500 `np500` truths, their Morgan >= 0.70 measured
neighbours, and held scaffolds from training; note `synth_near` is excluded for `novel_z` and exact keys
for `series-guard/v2`).

Run via cpujob (tight host RAM, 3 threads):
    scripts/host/cpujob --mem 4G --threads 3 --name writer-peaks128 -- \\
        .venv/bin/python scripts/aligned/build_peaks128.py \\
        --out data/tmp/writer_lossless_20261123/wpack2_p128 \\
        --holdout-out data/tmp/writer_lossless_20261123/holdout_z_np500.parquet \\
        --workers 3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import set_num_threads

from casmi import usage
from casmi.aligned.annotate import ALTS, annotate_spectra_iso
from casmi.aligned.holdout import NOVEL_Z, SCHEMA, Holdout
from casmi.aligned.pack import OUT as WPACK2
from casmi.aligned.pack import PEAKS_LOSSLESS, kept_peaks, peak_offsets
from casmi.inverse.annotate import N_ELEMENTS
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[2]
SERIES_GUARD = ROOT / "data/bench/series-guard/v2/held-corpus.parquet"
PEAK_FILES = {"peak_off.npy", "p_mz.npy", "p_w.npy", "p_n.npy", "p_alt.npy", "p_err.npy", "p_kind.npy", "build.json"}
CHUNK = 50_000  # ~3.4M peaks/chunk -> ~290 MB working RAM


def build_combined_holdout(out: Path, base: Path = NOVEL_Z, guard: Path = SERIES_GUARD) -> dict:
    """Union `novel_z.parquet` with `series-guard/v2/held-corpus.parquet` into one `Holdout`-compatible parquet.

    Keys already present in `novel_z` keep their exact rows; new keys from `series-guard` are appended as
    `kind='structure'` so `WriterPack._hold_out` removes their measured spectra, training molecule flags, prior
    rows, synthetic rows, and S1 selection queries.
    """
    nz = pl.read_parquet(base)
    hc = pl.read_parquet(guard)
    existing = set(nz.filter(pl.col("kind").is_in(["structure", "twin"]))["key"].to_list())
    hc_new = hc.filter(~pl.col("key").is_in(list(existing))).unique("key", maintain_order=True)
    n_new = hc_new.height
    extra = pl.DataFrame(
        {
            "key": hc_new["key"].cast(pl.String),
            "kind": pl.Series(["structure"] * n_new, dtype=pl.String),
            "mol_id": hc_new["mol_id"].cast(pl.Int64) if "mol_id" in hc_new.columns else pl.Series([-1] * n_new, dtype=pl.Int64),
            "cell": pl.Series(["np_series_guard"] * n_new, dtype=pl.String),
            "np_like": pl.Series([True] * n_new, dtype=pl.Boolean),
            "lib": pl.Series(["series_guard_v2"] * n_new, dtype=pl.String),
            "absent": pl.Series([False] * n_new, dtype=pl.Boolean),
            "db_skel": pl.Series([0] * n_new, dtype=pl.Int64),
            "acyclic": pl.Series([False] * n_new, dtype=pl.Boolean),
            "nn_train": pl.Series([0.0] * n_new, dtype=pl.Float64),
            "train_skel": pl.Series([False] * n_new, dtype=pl.Boolean),
            "series_train": pl.Series([False] * n_new, dtype=pl.Boolean),
            "nn_prior": pl.Series([0.0] * n_new, dtype=pl.Float64),
            "of": pl.Series([""] * n_new, dtype=pl.String),
            "why": pl.Series(["series_guard_v2"] * n_new, dtype=pl.String),
            "sim": pl.Series([0.0] * n_new, dtype=pl.Float64),
        },
        schema=SCHEMA,
    )
    combined = pl.concat([nz.cast(SCHEMA), extra])
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.write_parquet(out)
    h = Holdout.read(out)
    return {
        "out": str(out),
        "rows": combined.height,
        "added_guard_keys": n_new,
        "structures": len(h.structures),
        "prior": len(h.prior),
        "synth": len(h.synth),
        "sha256": h.digest,
    }


def build_peaks128(out: Path, base: Path = WPACK2, peaks: int = PEAKS_LOSSLESS, workers: int = 3) -> dict:
    """Build peak arrays at `cap = peaks` with `annotate_spectra_iso` for `base`'s exact spectra, symlinking all
    non-peak files from `base`."""
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    set_num_threads(workers)

    with usage.Scope() as scope:
        # Symlink all non-peak files from base wpack2 so WriterPack opens `out` directly with zero duplication.
        for item in sorted(base.iterdir()):
            if item.name in PEAK_FILES or item.name.startswith("."):
                continue
            dst = out / item.name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(item.resolve())

        spec_df = pl.read_parquet(base / "spectra.parquet", columns=["spec_id", "mol"])
        rows = spec_df["spec_id"].to_numpy().astype(np.int64)
        mol = spec_df["mol"].to_numpy().astype(np.int64)
        m_formula = np.load(base / "m_formula.npy", mmap_mode="r")
        s_adduct = np.load(base / "s_adduct.npy", mmap_mode="r")
        table = np.load(base / "adduct_deltas.npy")

        spectra = SpectrumStore()
        off = peak_offsets(spectra, rows, peaks=peaks)
        P = int(off[-1])
        np.save(out / "peak_off.npy", off)

        files = {
            k: np.lib.format.open_memmap(out / f"{k}.npy", "w+", dt, shape)
            for k, dt, shape in (
                ("p_mz", np.float32, (P,)),
                ("p_w", np.float32, (P,)),
                ("p_n", np.uint8, (P,)),
                ("p_alt", np.uint8, (P, ALTS, N_ELEMENTS)),
                ("p_err", np.int16, (P, ALTS)),
                ("p_kind", np.uint8, (P, ALTS)),
            )
        }

        hist = np.zeros(ALTS + 2, np.int64)
        kind_hist = np.zeros(6, np.int64)
        weight = np.zeros(3)  # total, any annotated, isotope-only annotated (best kind >= 2)
        for a in range(0, len(rows), CHUNK):
            b = min(a + CHUNK, len(rows))
            o = off[a : b + 1] - off[a]
            n = int(o[-1])
            mz, w = kept_peaks(spectra, rows[a:b], o, peaks=peaks)
            alt = np.zeros((n, ALTS, N_ELEMENTS), np.uint8)
            err = np.zeros((n, ALTS), np.int16)
            kind = np.zeros((n, ALTS), np.uint8)
            fit = np.zeros(n, np.uint8)
            chunk_formulas = np.ascontiguousarray(m_formula[mol[a:b]])
            chunk_deltas = np.ascontiguousarray(table[s_adduct[a:b]])
            annotate_spectra_iso(chunk_formulas, chunk_deltas, mz, o, alt, err, kind, fit)
            s = slice(int(off[a]), int(off[b]))
            for k, x in (("p_mz", mz), ("p_w", w), ("p_n", fit), ("p_alt", alt), ("p_err", err), ("p_kind", kind)):
                files[k][s] = x
            hist += np.bincount(np.minimum(fit, ALTS + 1), minlength=ALTS + 2)
            matched = fit > 0
            if matched.any():
                kind_hist += np.bincount(kind[matched, 0], minlength=6)
                iso_only = matched & (kind[:, 0] >= 2)
                weight += [float(w.sum()), float(w[matched].sum()), float(w[iso_only].sum())]
            else:
                weight[0] += float(w.sum())
            print(f"annotated {b}/{len(rows)} spectra ({P:,} peaks total), {time.monotonic() - start:.0f}s", flush=True)

        for f in files.values():
            f.flush()
        base_build = json.loads((base / "build.json").read_text())
        report = base_build | {
            "base_pack": str(base.resolve()),
            "spectra": len(rows),
            "peaks": P,
            "peaks_kept": peaks,
            "isotopes": True,
            "peaks_by_fits": hist.tolist(),
            "best_kind_hist": kind_hist.tolist(),
            "annotated_weight_share": float(weight[1] / max(weight[0], 1e-9)),
            "iso_only_weight_share": float(weight[2] / max(weight[0], 1e-9)),
            "workers": workers,
            "seconds": time.monotonic() - start,
            "main": usage.process(),
        }
    report["scope"] = scope.report()
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=WPACK2)
    ap.add_argument("--peaks", type=int, default=PEAKS_LOSSLESS)
    ap.add_argument("--workers", type=int, default=min(3, os.cpu_count() or 1))
    ap.add_argument("--holdout-out", type=Path, default=None)
    args = ap.parse_args()
    out = {}
    if args.holdout_out is not None:
        out["holdout"] = build_combined_holdout(args.holdout_out)
        print(json.dumps({"holdout": out["holdout"]}, indent=1), flush=True)
    out["peaks"] = build_peaks128(args.out, args.base, args.peaks, args.workers)
    print(json.dumps({"peaks_done": out["peaks"]["peaks"], "seconds": out["peaks"]["seconds"],
                      "annotated_weight_share": out["peaks"]["annotated_weight_share"],
                      "iso_only_weight_share": out["peaks"]["iso_only_weight_share"],
                      "best_kind_hist": out["peaks"]["best_kind_hist"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
