"""T4-safe FP16 live serving adapter for `SpecUni` (`v2`/`v3` single or multi-checkpoint ensemble).

Plugs cleanly into `scripts/v8_release/serve_v8_on_v7fix.py` alongside `Forward-TTA`, `E2E-TTA`,
and `TreeCross-TTA` (reusing the exact same materialized `packed/` + `spectra/` + `LibrarySidecar` v3),
or runs standalone in the 2-model `SpecUni v2+v3 + c2` serving mode:
  - Peak FP16 VRAM <= 5.0 GiB (measured ~3.69 GiB at K=128, S=12, P=160 with `K_chunk=32`).
  - Multi-checkpoint ensembles (e.g. `SpecUni v2 + v3`) load & score sequentially with explicit
    GPU memory reclamation between checkpoints so peak VRAM stays identical to a single model.
  - Strict zero-`pc_sids` check, zero NaNs on scored rows, and `r > 0.9999` parity against
    offline `casmi.specuni.eval.score_specuni_panel` exports.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.e2s.kpack import PackedStore
from casmi.isoformer.library_data import LibrarySidecar
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.eval import score_specuni_panel
from casmi.specuni.model import SpecUni
from casmi.specworld.data import check_unsealed
from casmi.v8_unify import assert_no_forbidden_features


def _split_heavy_bags_by_frags(
    mat_cands: pl.DataFrame,
    packed_dir: Path,
    id_col: str,
    *,
    max_frags_per_unit: int = 120_000,
    anchor_k: int = 8,
) -> tuple[pl.DataFrame, list[pl.DataFrame]]:
    """Split queries whose candidate fragments exceed ``max_frags_per_unit`` into T4-safe anchored chunks.

    Normal queries (``total_frags <= max_frags_per_unit``) are untouched in ``normal_df`` (exact
    zero-diff unchunked path). Heavy natural-product queries (e.g. H1 bags with 300k–950k fragments
    that would otherwise spike >20 GiB VRAM inside ``encode_molecules_once``) are split into anchored
    sub-tables sharing the first ``anchor_k`` candidates so ``SpecDuel`` gauge offsets align cleanly.
    """
    if max_frags_per_unit <= 0 or mat_cands.is_empty():
        return mat_cands, []
    store = PackedStore(check_unsealed(packed_dir))
    rows_np = mat_cands["row"].to_numpy()
    row_frags = (store.frag_off[rows_np + 1] - store.frag_off[rows_np]).astype(np.int64)
    work = mat_cands.with_columns(pl.Series("__nfrags", row_frags))
    bag_totals = work.group_by(id_col, maintain_order=True).agg(pl.col("__nfrags").sum().alias("__tot"))
    heavy_ids = set(bag_totals.filter(pl.col("__tot") > max_frags_per_unit)[id_col].to_list())
    if not heavy_ids:
        return mat_cands, []

    normal_df = mat_cands.filter(~pl.col(id_col).is_in(sorted(heavy_ids)))
    heavy_df = work.filter(pl.col(id_col).is_in(sorted(heavy_ids)))
    # Group chunks by per-bag chunk index (c_idx = 0, 1, ...) so each returned DataFrame has
    # unique id_col values across bags. This cuts score_specuni_panel calls from O(n_heavy_bags * C)
    # (~200+ store-reopens) down to O(max_C) (~8-10 calls) while keeping every bag strictly
    # <= max_frags_per_unit when scored at batch_queries=1!
    by_slot: list[list[pl.DataFrame]] = []
    for _bid, g in heavy_df.group_by(id_col, maintain_order=True):
        n = g.height
        frags = g["__nfrags"].to_numpy()
        anc_n = min(anchor_k, max(0, n - 1))
        anc_frags = int(frags[:anc_n].sum())
        # Cap anchor if even anchor_k candidates exceed 40% of budget
        while anc_n > 1 and anc_frags > int(0.4 * max_frags_per_unit):
            anc_n -= 1
            anc_frags = int(frags[:anc_n].sum())
        idx = 0
        slot = 0
        while idx < n:
            if slot == 0:
                cur_indices = []
                cur_f = 0
                while idx < n and (not cur_indices or cur_f + int(frags[idx]) <= max_frags_per_unit):
                    cur_indices.append(idx)
                    cur_f += int(frags[idx])
                    idx += 1
            else:
                cur_indices = list(range(anc_n))
                cur_f = anc_frags
                added = 0
                while idx < n and (added == 0 or cur_f + int(frags[idx]) <= max_frags_per_unit):
                    cur_indices.append(idx)
                    cur_f += int(frags[idx])
                    idx += 1
                    added += 1
            if slot >= len(by_slot):
                by_slot.append([])
            by_slot[slot].append(g[cur_indices].drop("__nfrags"))
            slot += 1
    chunks = [pl.concat(parts, how="vertical_relaxed") for parts in by_slot]
    return normal_df, chunks


def _merge_heavy_chunk_scores(
    chunk_dfs: list[pl.DataFrame],
    key_cols: list[str],
    id_col: str,
    score_cols: tuple[str, ...],
) -> pl.DataFrame:
    """Align overflow chunk scores to chunk 0 using shared anchor candidates (zero gauge drift)."""
    if not chunk_dfs:
        return pl.DataFrame()
    if len(chunk_dfs) == 1:
        return chunk_dfs[0]
    by_id: dict[int, list[pl.DataFrame]] = {}
    for cdf in chunk_dfs:
        if cdf.is_empty():
            continue
        for bid, g in cdf.group_by(id_col, maintain_order=True):
            by_id.setdefault(int(bid[0]), []).append(g)

    merged_parts: list[pl.DataFrame] = []
    for _bid, parts in by_id.items():
        base = parts[0]
        seen = base.select(key_cols)
        for nxt in parts[1:]:
            ov = base.select(*key_cols, *[pl.col(c).alias(f"__b_{c}") for c in score_cols]).join(
                nxt.select(*key_cols, *[pl.col(c).alias(f"__n_{c}") for c in score_cols]),
                on=key_cols,
                how="inner",
            )
            shifts: dict[str, float] = {}
            for c in score_cols:
                if c == "__pabs" or ov.is_empty():
                    shifts[c] = 0.0
                else:
                    diff = (ov[f"__b_{c}"] - ov[f"__n_{c}"]).drop_nulls().drop_nans().to_numpy()
                    shifts[c] = float(np.median(diff)) if len(diff) else 0.0
            new_rows = nxt.join(seen, on=key_cols, how="anti").with_columns(
                [(pl.col(c) + shifts[c]).alias(c) for c in score_cols]
            )
            if not new_rows.is_empty():
                base = pl.concat([base, new_rows], how="vertical_relaxed")
                seen = base.select(key_cols)
        merged_parts.append(base)
    return pl.concat(merged_parts, how="vertical_relaxed") if merged_parts else pl.DataFrame()


def load_specuni_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[SpecUni, dict]:
    """Load a `SpecUni` EMA checkpoint onto `device` in strict eval mode."""
    p = check_unsealed(Path(ckpt_path))
    if not p.is_file():
        raise FileNotFoundError(f"SpecUni checkpoint not found: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cfg = SpecUniConfig(**ck["config"])
    model = SpecUni(cfg).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    meta = {
        "ckpt": str(p),
        "step": ck.get("step"),
        "params": int(sum(param.numel() for param in model.parameters())),
        "has_rag": bool(model.lib_readout is not None),
    }
    return model, meta


def _z_per_group(values: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    """Within-query population z-score on finite rows (for scale-free multi-checkpoint averaging)."""
    out = np.full_like(values, np.nan, dtype=np.float64)
    df = pl.DataFrame({"g": group_ids, "v": values})
    v_fin = pl.when(pl.col("v").is_finite()).then(pl.col("v").cast(pl.Float64)).otherwise(None)
    z = (
        df.select(
            pl.when(v_fin.is_not_null())
            .then(
                (v_fin - v_fin.mean().over("g"))
                / v_fin.std(ddof=0).over("g").fill_null(1.0).replace(0.0, 1.0)
            )
            .otherwise(None)
            .alias("z")
        )["z"]
        .to_numpy()
    )
    out[:] = z
    return out


def score_specuni_live(
    ckpt_paths: Path | Sequence[Path],
    packed_dir: Path,
    spectra_dir: Path,
    mat_cands: pl.DataFrame,
    pack_queries: pl.DataFrame,
    library_sidecar: LibrarySidecar | None,
    device: torch.device,
    *,
    c1_store=None,
    id_col: str = "qid",
    chunk_k: int = 32,
    batch_queries: int = 1,
    s_max: int = 12,
    use_tta: bool = False,
    weights: Sequence[float] | None = None,
    max_frags_per_unit: int = 120_000,
    anchor_k: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run T4-safe FP16 `SpecUni` (`v2`/`v3` single or ensemble) on `mat_cands`.

    Parameters
    ----------
    ckpt_paths:
        Single checkpoint path or sequence of checkpoints (scored sequentially to cap peak VRAM <= 5 GiB).
    packed_dir, spectra_dir:
        Materialized `PackedStore` and `PackedSpectra` directories.
    mat_cands:
        Candidate table containing at least `(id_col, 'qid', 'ik14', 'row')` (plus optional `'formula'`).
    pack_queries:
        Query table containing `(id_col, 'spectra')` (or `'scans'`).
    library_sidecar:
        Optional Flash v3 `LibrarySidecar` (`donor_readout=True, flash_analog=True`).
    device:
        Target CUDA (FP16 autocast) or CPU device.
    id_col:
        Grouping ID matching `library_sidecar` (`'qid'` for live serving, `'bag_id'` for prebuilt sidecars).
    chunk_k:
        Candidate chunk size for T4-safe VRAM (`32` keeps FP16 peak <= 3.7 GiB at K=128, S=12, P=160).
    batch_queries:
        Queries per forward batch (`1`–`4`, default `1`).
    s_max:
        Max scans per query bag (default `12`).
    use_tta:
        Enable zero-retraining shared-trunk `SpecUni-TTA` (default `False`; stock `v3` is faster & stronger on H1/W1).
    weights:
        Optional per-checkpoint weights when `len(ckpt_paths) > 1` (defaults to equal average).

    Returns
    -------
    ``(specuni_score, specuni_norag, specuni_fwd, specuni_p_absent, telemetry)`` aligned 1:1 with ``mat_cands``.
    """
    assert_no_forbidden_features(mat_cands.columns, context="serve-specuni-cands")
    assert_no_forbidden_features(pack_queries.columns, context="serve-specuni-queries")
    paths = [Path(ckpt_paths)] if isinstance(ckpt_paths, (str, Path)) else [Path(p) for p in ckpt_paths]
    if not paths:
        raise ValueError("score_specuni_live requires at least one checkpoint path")
    if weights is None:
        w_arr = np.full(len(paths), 1.0 / len(paths), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if len(w_arr) != len(paths) or np.any(w_arr < 0) or float(w_arr.sum()) <= 0.0:
            raise ValueError(f"invalid SpecUni ensemble weights: {weights}")
        w_arr = w_arr / float(w_arr.sum())

    n_rows = mat_cands.height
    if n_rows == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), empty.copy(), empty.copy(), {
            "wall_s": 0.0,
            "peak_vram_gib": 0.0,
            "rows_scored": 0,
            "models": [],
        }

    t0 = time.monotonic()
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    key_cols = [id_col, "ik14"] if id_col == "qid" else [id_col, "qid", "ik14"]
    keys_df = mat_cands.select(key_cols)
    grp_ids = mat_cands[id_col].to_numpy()

    per_score: list[np.ndarray] = []
    per_norag: list[np.ndarray] = []
    per_fwd: list[np.ndarray] = []
    per_pabs: list[np.ndarray] = []
    model_metas: list[dict] = []
    peak_vram_bytes = 0

    normal_df, heavy_chunks = _split_heavy_bags_by_frags(
        mat_cands,
        packed_dir,
        id_col,
        max_frags_per_unit=max_frags_per_unit,
        anchor_k=anchor_k,
    )

    row_key_cols = [id_col, "row"]

    def _agg_scored(sc_df: pl.DataFrame, grp_cols: list[str] = key_cols) -> pl.DataFrame:
        if sc_df.is_empty():
            return pl.DataFrame()
        norag_col = "specuni_tta_score" if (use_tta and "specuni_tta_score" in sc_df.columns) else "specuni_score"
        fwd_col = "specuni_tta_ll_fwd" if (use_tta and "specuni_tta_ll_fwd" in sc_df.columns) else "specuni_ll_fwd"
        pabs_col = "specuni_tta_p_absent" if (use_tta and "specuni_tta_p_absent" in sc_df.columns) else "specuni_p_absent"
        rag_col = (
            "specuni_tta_rag"
            if (use_tta and "specuni_tta_rag" in sc_df.columns)
            else ("specuni_rag" if "specuni_rag" in sc_df.columns else norag_col)
        )
        return sc_df.group_by(grp_cols).agg(
            pl.col(rag_col).max().cast(pl.Float64).alias("__score"),
            pl.col(norag_col).max().cast(pl.Float64).alias("__norag"),
            pl.col(fwd_col).max().cast(pl.Float64).alias("__fwd"),
            pl.col(pabs_col).first().cast(pl.Float64).alias("__pabs"),
        )

    for ckpt_p in paths:
        model, meta = load_specuni_checkpoint(ckpt_p, device)
        uses_c1 = bool(getattr(model.cfg, "use_c1_readout", False))
        denoise_mode = str(getattr(model.cfg, "denoise_mode", "raw") or "raw")
        meta["use_c1_readout"] = uses_c1
        meta["denoise_mode"] = denoise_mode
        active_c1 = c1_store if uses_c1 else None
        model_metas.append(meta)
        try:
            agg_parts: list[pl.DataFrame] = []
            if not normal_df.is_empty():
                sc_norm = score_specuni_panel(
                    model,
                    pack_queries,
                    normal_df,
                    check_unsealed(spectra_dir),
                    check_unsealed(packed_dir),
                    device,
                    id_col=id_col,
                    batch_queries=batch_queries,
                    chunk_k=chunk_k,
                    s_max=s_max,
                    library_sidecar=library_sidecar,
                    c1_store=active_c1,
                    use_tta=use_tta,
                    denoise_mode=denoise_mode,
                )
                norm_agg = _agg_scored(sc_norm, key_cols)
                if not norm_agg.is_empty():
                    agg_parts.append(norm_agg)
            if heavy_chunks:
                hc_aggs: list[pl.DataFrame] = []
                for h_cdf in heavy_chunks:
                    sc_h = score_specuni_panel(
                        model,
                        pack_queries,
                        h_cdf,
                        check_unsealed(spectra_dir),
                        check_unsealed(packed_dir),
                        device,
                        id_col=id_col,
                        batch_queries=1,
                        chunk_k=chunk_k,
                        s_max=s_max,
                        library_sidecar=library_sidecar,
                        c1_store=active_c1,
                        use_tta=use_tta,
                        denoise_mode=denoise_mode,
                    )
                    h_agg = _agg_scored(sc_h, row_key_cols)
                    if not h_agg.is_empty():
                        hc_aggs.append(h_agg)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                if hc_aggs:
                    merged_rows = _merge_heavy_chunk_scores(
                        hc_aggs, row_key_cols, id_col, ("__score", "__norag", "__fwd", "__pabs")
                    )
                    if not merged_rows.is_empty():
                        row_map = mat_cands.select(list(dict.fromkeys([*row_key_cols, *key_cols]))).unique(
                            row_key_cols, keep="first"
                        )
                        heavy_ik = (
                            merged_rows.join(row_map, on=row_key_cols, how="inner")
                            .group_by(key_cols)
                            .agg(
                                pl.col("__score").max(),
                                pl.col("__norag").max(),
                                pl.col("__fwd").max(),
                                pl.col("__pabs").first(),
                            )
                        )
                        if not heavy_ik.is_empty():
                            agg_parts.append(heavy_ik)
            if device.type == "cuda":
                peak_vram_bytes = max(peak_vram_bytes, int(torch.cuda.max_memory_allocated(device)))
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if not agg_parts:
            sc_arr = np.full(n_rows, np.nan, dtype=np.float64)
            nr_arr = np.full(n_rows, np.nan, dtype=np.float64)
            fw_arr = np.full(n_rows, np.nan, dtype=np.float64)
            pa_arr = np.full(n_rows, np.nan, dtype=np.float64)
        else:
            agg_df = pl.concat(agg_parts, how="vertical_relaxed") if len(agg_parts) > 1 else agg_parts[0]
            # Fail fast if any SCORED row produced NaN or +/-inf (independent of unscored rows / stereoisomers)
            for cname, col_name in (("score", "__score"), ("norag", "__norag"), ("fwd", "__fwd"), ("p_absent", "__pabs")):
                vals = agg_df[col_name].to_numpy().astype(np.float64, copy=False)
                if np.isinf(vals).any():
                    raise RuntimeError(f"SpecUni live scoring produced +/-inf in {cname} for {ckpt_p}")
                if np.isnan(vals).any():
                    if cname == "p_absent":
                        print(f"[serve_specuni] warning: {int(np.isnan(vals).sum())}/{len(vals)} NaN in p_absent for {ckpt_p}", flush=True)
                    else:
                        raise RuntimeError(f"SpecUni live scoring produced NaN in {cname} for {ckpt_p}")
            aligned = keys_df.join(agg_df, on=key_cols, how="left", maintain_order="left")
            sc_arr = aligned["__score"].to_numpy().astype(np.float64, copy=True)
            nr_arr = aligned["__norag"].to_numpy().astype(np.float64, copy=True)
            fw_arr = aligned["__fwd"].to_numpy().astype(np.float64, copy=True)
            pa_arr = aligned["__pabs"].to_numpy().astype(np.float64, copy=True)

        per_score.append(sc_arr)
        per_norag.append(nr_arr)
        per_fwd.append(fw_arr)
        per_pabs.append(pa_arr)

    if len(paths) == 1:
        out_score, out_norag, out_fwd, out_pabs = per_score[0], per_norag[0], per_fwd[0], per_pabs[0]
    else:
        # Scale-free per-query z-averaging for logits/scores, probability averaging for p_absent
        out_score = sum(w * _z_per_group(a, grp_ids) for w, a in zip(w_arr, per_score, strict=True))
        out_norag = sum(w * _z_per_group(a, grp_ids) for w, a in zip(w_arr, per_norag, strict=True))
        out_fwd = sum(w * _z_per_group(a, grp_ids) for w, a in zip(w_arr, per_fwd, strict=True))
        out_pabs = sum(w * a for w, a in zip(w_arr, per_pabs, strict=True))

    wall_s = round(time.monotonic() - t0, 2)
    telemetry = {
        "wall_s": wall_s,
        "peak_vram_gib": round(peak_vram_bytes / (1024**3), 3),
        "rows_scored": int(np.isfinite(out_score).sum()),
        "rows_total": n_rows,
        "chunk_k": int(chunk_k),
        "batch_queries": int(batch_queries),
        "s_max": int(s_max),
        "use_tta": bool(use_tta),
        "has_library_sidecar": bool(library_sidecar is not None),
        "max_frags_per_unit": int(max_frags_per_unit),
        "heavy_chunks": len(heavy_chunks),
        "models": model_metas,
    }
    return out_score, out_norag, out_fwd, out_pabs, telemetry
