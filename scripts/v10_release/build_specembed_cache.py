"""Precompute & cache L2-normalized FP16 `SpecEmbed-ANN v1` embeddings for `data/library_gnps` (404k keys).

Outputs to `data/cache/specembed_ann_v1_library_gnps/`:
  - `embeddings.npy`: `(N_keys, 256)` float16 L2-normalized per-key bag embeddings (~206 MB).
  - `keys.parquet`: `(N_keys,)` table with `key`, `mol_id`, `rep_lib_row`, `pos_lib_row`, `neg_lib_row`.
  - `meta.json`: SHA-256 provenance, counts, timing, and peak VRAM/RSS telemetry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from casmi import usage  # noqa: E402
from casmi.analogs_embed import (  # noqa: E402
    adduct_neutral_offset_lut,
    load_specembed_checkpoint,
    pool_bag_embeddings,
)
from casmi.spectra import SpectrumStore  # noqa: E402
from scripts.analogs.train_eval_specembed_ann import _encode_store_rows  # noqa: E402


def _sha256_file(path: Path) -> dict[str, object]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "bytes": path.stat().st_size}


def build_cache(
    ckpt_path: Path,
    library_root: Path,
    out_dir: Path,
    device: torch.device,
    *,
    max_peaks: int = 96,
    max_scans_per_key: int = 8,
    batch_size: int = 4096,
) -> dict:
    t0 = time.monotonic()
    store = SpectrumStore(library_root / "spectra_store")
    structures = pl.read_parquet(
        library_root / "structures.parquet", columns=["mol_id", "key", "formula"]
    ).with_columns(pl.col("mol_id").cast(pl.Int64), pl.col("key").cast(pl.String))

    struct_clean = structures.filter(
        pl.col("key").is_not_null()
        & (pl.col("key").str.len_bytes() == 14)
        & pl.col("formula").is_not_null()
        & (pl.col("formula").str.len_bytes() > 0)
    )
    meta = (
        store.meta.with_row_index("lib_row")
        .with_columns(pl.col("lib_row").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64))
        .filter(
            pl.col("high_res").fill_null(False)
            & (pl.col("n_peaks") >= 2)
            & (pl.col("adduct_id") >= 0)
            & pl.col("precursor_mz").is_finite()
            & (pl.col("precursor_mz") > 0.0)
        )
        .join(struct_clean.select("mol_id", "key"), on="mol_id", how="inner")
    )

    # Cap to at most `max_scans_per_key` diverse scans per key (matching train/eval index exactly)
    meta_sel = (
        meta.sort(["key", "mode", "adduct", "n_peaks"], descending=[False, False, False, True])
        .with_columns(pl.int_range(0, pl.len()).over("key").alias("_rk"))
        .filter(pl.col("_rk") < max_scans_per_key)
    )

    # Representative scan per key overall, plus polarity-specific best scans (highest n_peaks)
    rep_all = (
        meta.sort(["key", "n_peaks", "lib_row"], descending=[False, True, False])
        .group_by("key", maintain_order=True)
        .agg(
            pl.col("mol_id").first().alias("mol_id"),
            pl.col("lib_row").first().alias("rep_lib_row"),
        )
    )
    rep_pos = (
        meta.filter(pl.col("mode") == "positive")
        .sort(["key", "n_peaks", "lib_row"], descending=[False, True, False])
        .group_by("key", maintain_order=True)
        .agg(pl.col("lib_row").first().alias("pos_lib_row"))
    )
    rep_neg = (
        meta.filter(pl.col("mode") == "negative")
        .sort(["key", "n_peaks", "lib_row"], descending=[False, True, False])
        .group_by("key", maintain_order=True)
        .agg(pl.col("lib_row").first().alias("neg_lib_row"))
    )

    key_df = (
        meta_sel.group_by("key", maintain_order=True)
        .agg(
            (pl.col("mode") == "positive").any().alias("has_pos"),
            (pl.col("mode") == "negative").any().alias("has_neg"),
            pl.len().cast(pl.Int32).alias("n_scans_used"),
        )
        .join(rep_all, on="key", how="inner")
        .join(rep_pos, on="key", how="left")
        .join(rep_neg, on="key", how="left")
        .with_columns(
            pl.col("pos_lib_row").fill_null(-1).cast(pl.Int64),
            pl.col("neg_lib_row").fill_null(-1).cast(pl.Int64),
        )
        .sort("key")
        .with_row_index("key_idx")
    )

    meta_sel = meta_sel.join(key_df.select("key", "key_idx"), on="key", how="inner")
    rows = meta_sel["lib_row"].to_numpy()
    kidx = meta_sel["key_idx"].to_numpy().astype(np.int64)

    adducts = list(store.adducts.names)
    add_off_lut, add_pol_lut = adduct_neutral_offset_lut(adducts)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, model_meta = load_specembed_checkpoint(ckpt_path, device)
    z_scans, g_scans = _encode_store_rows(
        model, store, rows, add_off_lut, add_pol_lut, device, max_peaks=max_peaks, batch_size=batch_size
    )
    z_key = pool_bag_embeddings(
        z_scans.to(device, dtype=torch.float32),
        g_scans.to(device, dtype=torch.float32),
        torch.from_numpy(kidx).to(device),
        n_bags=key_df.height,
    )
    z_np = z_key.to(torch.float16).cpu().numpy()
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )

    if not np.isfinite(z_np).all():
        raise RuntimeError(f"Non-finite embeddings generated: {int((~np.isfinite(z_np)).sum())}")
    # Verify exact mol_id binding for representative lib_rows
    rep_rows = key_df["rep_lib_row"].to_numpy()
    if not np.array_equal(store.mol_id[rep_rows], key_df["mol_id"].to_numpy()):
        raise RuntimeError("rep_lib_row -> mol_id mismatch in library_gnps")

    out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = out_dir / "embeddings.npy"
    keys_path = out_dir / "keys.parquet"
    np.save(emb_path, z_np)
    key_df.drop("key_idx").write_parquet(keys_path)

    wall_s = round(time.monotonic() - t0, 2)
    meta_out = {
        "format": "casmi-specembed-ann-cache-v1",
        "model": model_meta,
        "library_root": str(library_root),
        "n_keys": int(key_df.height),
        "n_scans_encoded": int(len(rows)),
        "max_peaks": int(max_peaks),
        "max_scans_per_key": int(max_scans_per_key),
        "dim": int(z_np.shape[1]),
        "dtype": str(z_np.dtype),
        "embeddings": _sha256_file(emb_path),
        "keys": _sha256_file(keys_path),
        "ckpt_digest": _sha256_file(ckpt_path),
        "structures_digest": _sha256_file(library_root / "structures.parquet"),
        "peak_vram_gib": peak_vram_gib,
        "wall_s": wall_s,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(json.dumps(meta_out, indent=2), flush=True)
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=_REPO_ROOT / "runs/analogs/specembed_ann_v1/best.pt")
    ap.add_argument("--library", type=Path, default=_REPO_ROOT / "data/library_gnps")
    ap.add_argument("--out", type=Path, default=_REPO_ROOT / "data/cache/specembed_ann_v1_library_gnps")
    ap.add_argument("--max-peaks", type=int, default=96)
    ap.add_argument("--max-scans-per-key", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with usage.Scope() as scope:
        meta = build_cache(
            args.ckpt,
            args.library,
            args.out,
            device,
            max_peaks=args.max_peaks,
            max_scans_per_key=args.max_scans_per_key,
            batch_size=args.batch_size,
        )
    meta["usage"] = scope.report()
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
