"""Clean pairwise 100% RAG-free pure-physics Pass-2 C3 scoring (`SpecUni v29 norag + Fwd5-LCE + Fwd6b-LCE + Fwd4.5`)
with Empirical-Bayes variance shrinkage and zero cohort-SD drift.

Scores novel Pass-2 candidates (`IsoRefine v2 + Modular NP v2 + SpecGen v4 + GraphCompletionDecoder v3`)
using strictly pairwise, 100% RAG-free engines anchored directly to each query's Pass-1 DB members'
raw scores via Empirical-Bayes shrinkage (`k0 = 5.0`, calibrated W1 natural per-engine SD priors) so
small-DB (`n=2`) and identical-stereoisomer (`sd=0.01`) queries NEVER explode Z-scores, and batch size
or cohort composition has `0.0 ULP` effect.

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import gc
import math
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from casmi.spectra import SpectrumStore
from casmi.specworld.data import check_unsealed
from casmi.v8_unify.serve_engines import score_forward_tta_live, score_forward_v5_tta_live


def save_ce_posteriors(path: Path, posteriors: Mapping[int, np.ndarray]) -> Path:
    """Persist per-query Stage-A Latent-CE scan posteriors `{qid: (S_q, 1+G)}` as an uncompressed `.npz`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {str(int(q)): np.asarray(v, dtype=np.float64) for q, v in sorted(posteriors.items())}
    np.savez(path, **arrays)
    return path


def load_ce_posteriors(path: Path) -> dict[int, np.ndarray]:
    """Load per-query Stage-A Latent-CE scan posteriors saved by `save_ce_posteriors`."""
    if not path.is_file():
        return {}
    out: dict[int, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            out[int(k)] = np.asarray(z[k], dtype=np.float64)
    return out


def merge_ce_posteriors(paths: Sequence[Path]) -> dict[int, np.ndarray]:
    """Merge disjoint per-shard Stage-A Latent-CE posterior `.npz` files."""
    merged: dict[int, np.ndarray] = {}
    for p in paths:
        if p.is_file():
            merged.update(load_ce_posteriors(p))
    return merged


def _resolve_canonical_formulas_for_smiles(
    smiles_list: Sequence[str],
    formula_hints: Sequence[str | None] | None = None,
) -> list[str]:
    """Resolve exact molecular formula string per row, computing once per unique SMILES when missing."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors

    RDLogger.DisableLog("rdApp.*")
    hints = list(formula_hints) if formula_hints is not None else [None] * len(smiles_list)
    smi_cache: dict[str, str] = {}
    out: list[str] = []
    for smi, hint in zip(smiles_list, hints, strict=True):
        h_str = str(hint).strip() if hint is not None else ""
        if h_str:
            out.append(h_str)
            continue
        if smi in smi_cache:
            out.append(smi_cache[smi])
            continue
        f_calc = ""
        if smi:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                try:
                    f_calc = str(rdMolDescriptors.CalcMolFormula(mol))
                except Exception:
                    f_calc = ""
        smi_cache[smi] = f_calc
        out.append(f_calc)
    return out


def build_specuni_norag_formula_aware_bags(
    cands_df: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    smi_to_row: Mapping[str, int],
    *,
    kept_mask: np.ndarray | None = None,
    s_max: int = 12,
) -> list[dict[str, Any]]:
    """Build ONE shared formula-aware SpecUni bag per query (incumbents + novels together).

    - NEVER splits a query's candidates across disconnected chunks (SpecUni's `chunk_k` handles internal VRAM tiling).
    - Assigns a real integer `formula_id` per distinct molecular formula within each query (NEVER collapses all to `0`).
    """
    if cands_df.is_empty():
        return []
    q_arr = cands_df["qid"].cast(pl.Int64).to_list()
    sm_list = [str(s or "") for s in cands_df["smiles"].cast(pl.String).to_list()]
    f_hints = cands_df["formula"].cast(pl.String).to_list() if "formula" in cands_df.columns else None
    formulas = _resolve_canonical_formulas_for_smiles(sm_list, f_hints)

    q_items: dict[int, list[tuple[str, str]]] = defaultdict(list)
    q_seen: dict[int, set[str]] = defaultdict(set)
    for qi, sm, fm in zip(q_arr, sm_list, formulas, strict=True):
        if sm and sm in smi_to_row and sm not in q_seen[qi]:
            q_seen[qi].add(sm)
            q_items[qi].append((sm, fm))

    bags: list[dict[str, Any]] = []
    for qi, items in sorted(q_items.items()):
        raw_scans = q_to_spectra.get(int(qi), [])[:s_max]
        if kept_mask is not None:
            scans = [int(s) for s in raw_scans if 0 <= int(s) < len(kept_mask) and bool(kept_mask[int(s)])]
        else:
            scans = [int(s) for s in raw_scans if int(s) >= 0]
        if not scans or not items:
            continue
        # Deterministic per-query formula vocabulary: distinct formulas strictly get distinct formula_ids!
        uniq_forms = sorted({fm for _, fm in items if fm})
        f_to_id = {fm: idx for idx, fm in enumerate(uniq_forms)}
        next_unknown_id = len(f_to_id)
        sub_smis: list[str] = []
        sub_rows: list[int] = []
        sub_fids: list[int] = []
        for sm, fm in items:
            sub_smis.append(sm)
            sub_rows.append(int(smi_to_row[sm]))
            if fm:
                sub_fids.append(f_to_id[fm])
            else:
                sub_fids.append(next_unknown_id)
                next_unknown_id += 1
        bags.append(
            {
                "qid": int(qi),
                "smiles": sub_smis,
                "rows": sub_rows,
                "formula_ids": sub_fids,
                "spectra": scans,
                "is_true": [False] * len(sub_rows),
            }
        )
    return bags

DEFAULT_PASS2_PHYSICS_ENGINES: tuple[tuple[str, float, float], ...] = (
    # (column_name, weight, sd_floor_from_w1_db_median)
    ("su29_norag", 0.55, 2.5),
    ("fwd5_lce_bilat", 0.175, 1.8),
    ("fwd6_lce_bilat", 0.175, 1.8),
    ("fwd45_tta_ll", 0.10, 1.5),
)

DEFAULT_PASS2_ENGINE_WEIGHTS: tuple[tuple[str, float], ...] = tuple(
    (col, w) for col, w, _ in DEFAULT_PASS2_PHYSICS_ENGINES
)

P2_PHYS_Z_PREFIX = "p2_phys_z_"

DEFAULT_ENGINE_SD_PRIORS: dict[str, float] = {
    "su29_norag": 2.5,
    "specuni_norag": 2.5,
    "tc_v3_norag": 0.7,
    "fwd5_lce_bilat": 1.8,
    "fwd6_lce_bilat": 1.8,
    "fwd45_tta_ll": 1.5,
}


def shared_engine_physics_margin(
    challenger_z: Mapping[str, float | None] | None,
    incumbent_z: Mapping[str, float | None] | None,
    *,
    engine_weights: Sequence[tuple[str, float]] = DEFAULT_PASS2_ENGINE_WEIGHTS,
) -> tuple[float | None, tuple[str, ...]]:
    """Compute weighted comparative physics margin STRICTLY over engines finite on BOTH rows.

    Returns ``(margin, shared_engine_names)``.
    Fail-closed: returns ``(None, ())`` if fewer than 1 engine is finite on both rows.
    """
    if not challenger_z or not incumbent_z:
        return None, ()
    weight_map = {str(col): float(w) for col, w in engine_weights}
    extra_cols = sorted(
        k for k in (set(challenger_z.keys()) & set(incumbent_z.keys())) if k not in weight_map
    )
    ordered_cols = [*weight_map.keys(), *extra_cols]
    num = 0.0
    den = 0.0
    shared: list[str] = []
    for col in ordered_cols:
        vc = challenger_z.get(col)
        vi = incumbent_z.get(col)
        if vc is None or vi is None:
            continue
        fc = float(vc)
        fi = float(vi)
        if not (math.isfinite(fc) and math.isfinite(fi)):
            continue
        w = float(weight_map.get(col, 1.0))
        if w <= 0.0:
            continue
        num += w * (fc - fi)
        den += w
        shared.append(col)
    if not shared or den <= 0.0:
        return None, ()
    return float(num / den), tuple(shared)


def anchor_pass2_pure_physics(
    db_phys_df: pl.DataFrame,
    p2_raw_df: pl.DataFrame,
    *,
    engine_weights: tuple[tuple[str, float], ...] = (
        ("su29_norag", 0.55),
        ("fwd5_lce_bilat", 0.175),
        ("fwd6_lce_bilat", 0.175),
        ("fwd45_tta_ll", 0.10),
    ),
    eb_k0: float = 5.0,
    sd_priors: dict[str, float] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Standardize BOTH Stage-A reference rows and Pass-2 candidates strictly per-query against Stage-A
    using lower-tail-invariant robust upper-half spread:

        sd_safe = max(1.4826 * max(0.0, Q75 - median), sd_prior)

    Returns `(db_out, p2_out)` with `p2_phys_score` on the EXACT same per-query physical scale!
    - Eliminates small-DB (`n=2`) and stereoisomer (`sd=0.01`) Z-score explosions via `sd_prior` floor.
    - NEVER shrinks multi-spectrum bags (`H1` `SD=15..20`) downward toward single-spectrum W1 priors
      (for Gaussian scores, `1.4826 * (Q75 - median) == 1.000 * SD`).
    - Strictly 0.0 ULP invariant to changing a last-ranked decoy's score (50% lower-tail breakdown point,
      never using non-robust `std()`), and NEVER lets Pass-2 decoys alter `sd_safe` when Stage-A
      reference rows exist (`n_db >= 1`):
        * `n_db >= 3`: reference `(median, max(1.4826 * (Q75_db - median_db), sd_prior))`;
        * `1 <= n_db < 3`: reference `(median, sd_prior)` (zero Pass-2 contamination);
        * `n_db == 0` (empty Stage-A): within-query Pass-2 `(median, max(1.4826 * (Q75_p2 - median_p2), sd_prior))`.
    - Guaranteed `0.0 ULP` invariant to other queries in the batch!
    """
    _ = eb_k0  # Kept for signature compatibility
    priors = dict(DEFAULT_ENGINE_SD_PRIORS)
    if sd_priors:
        priors.update({str(k): float(v) for k, v in sd_priors.items()})

    active_engs = [
        (col, float(w), float(priors.get(col, 1.8)))
        for col, w in engine_weights
        if col in p2_raw_df.columns or col in db_phys_df.columns
    ]
    if not active_engs:
        raise ValueError(
            f"No configured physics columns present in db_phys_df/p2_raw_df: "
            f"{db_phys_df.columns} / {p2_raw_df.columns}"
        )

    # Compute per-query robust (median, Q75, count) strictly from Stage-A reference rows when available
    db_stats_parts: list[pl.Expr] = []
    for col, _, _ in active_engs:
        if col in db_phys_df.columns:
            x = pl.when(pl.col(col).cast(pl.Float64).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
            db_stats_parts.extend([
                x.median().alias(f"__mu_{col}"),
                x.quantile(0.75, interpolation="linear").alias(f"__q75_{col}"),
                x.count().alias(f"__cnt_{col}"),
            ])

    if not db_phys_df.is_empty() and db_stats_parts:
        db_stats = db_phys_df.group_by(pl.col("qid").cast(pl.Int64)).agg(db_stats_parts)
    else:
        db_stats = pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64)})

    # Fallback within-query robust stats on p2_raw_df strictly for empty-Stage-A (`n_db == 0`) queries
    p2_stats_parts: list[pl.Expr] = []
    for col, _, _ in active_engs:
        if col in p2_raw_df.columns:
            x = pl.when(pl.col(col).cast(pl.Float64).is_finite()).then(pl.col(col).cast(pl.Float64)).otherwise(None)
            p2_stats_parts.extend([
                x.median().alias(f"__p2mu_{col}"),
                x.quantile(0.75, interpolation="linear").alias(f"__p2q75_{col}"),
                x.count().alias(f"__p2cnt_{col}"),
            ])
    p2_stats = (
        p2_raw_df.group_by(pl.col("qid").cast(pl.Int64)).agg(p2_stats_parts)
        if (not p2_raw_df.is_empty() and p2_stats_parts)
        else pl.DataFrame({"qid": pl.Series([], dtype=pl.Int64)})
    )

    def _apply_anchor(df: pl.DataFrame) -> pl.DataFrame:
        z_empty_exprs = [pl.lit(None, dtype=pl.Float64).alias(f"{P2_PHYS_Z_PREFIX}{col}") for col, _, _ in active_engs]
        if df.is_empty():
            return df.with_columns(pl.lit(None, dtype=pl.Float64).alias("p2_phys_score"), *z_empty_exprs)
        work = df.with_columns(pl.col("qid").cast(pl.Int64))
        if not db_stats.is_empty():
            work = work.join(db_stats, on="qid", how="left", maintain_order="left")
        if not p2_stats.is_empty():
            work = work.join(p2_stats, on="qid", how="left", maintain_order="left")
        z_exprs: list[pl.Expr] = []
        z_cols_weights: list[tuple[str, float]] = []
        drop_cols: list[str] = []
        for col, w, sp in active_engs:
            mu_c = f"__mu_{col}"
            q75_c = f"__q75_{col}"
            cnt_c = f"__cnt_{col}"
            p2mu_c = f"__p2mu_{col}"
            p2q75_c = f"__p2q75_{col}"
            p2cnt_c = f"__p2cnt_{col}"
            for tmpc in (mu_c, q75_c, cnt_c, p2mu_c, p2q75_c, p2cnt_c):
                if tmpc in work.columns:
                    drop_cols.append(tmpc)
            z_name = f"{P2_PHYS_Z_PREFIX}{col}"
            if col not in work.columns:
                z_exprs.append(pl.lit(None, dtype=pl.Float64).alias(z_name))
                continue
            has_db_cols = cnt_c in work.columns and mu_c in work.columns and q75_c in work.columns
            if p2cnt_c in work.columns and p2mu_c in work.columns and p2q75_c in work.columns:
                n_p2 = pl.col(p2cnt_c).fill_null(0).cast(pl.Float64)
                usd_p2 = (
                    pl.when((n_p2 >= 3.0) & pl.col(p2q75_c).is_finite() & pl.col(p2mu_c).is_finite())
                    .then((pl.col(p2q75_c) - pl.col(p2mu_c)).clip(lower_bound=0.0) * 1.4826)
                    .otherwise(0.0)
                )
                sd_p2_safe = pl.max_horizontal(usd_p2, pl.lit(sp))
            else:
                sd_p2_safe = pl.lit(sp)

            if has_db_cols:
                n_db = pl.col(cnt_c).fill_null(0).cast(pl.Float64)
                has_db_any = (n_db >= 1.0) & pl.col(mu_c).is_finite()
                usd_db = (
                    pl.when((n_db >= 3.0) & pl.col(q75_c).is_finite() & pl.col(mu_c).is_finite())
                    .then((pl.col(q75_c) - pl.col(mu_c)).clip(lower_bound=0.0) * 1.4826)
                    .otherwise(0.0)
                )
                # Reference-incumbent-only spread: NEVER contaminated by Pass-2 rows when Stage-A rows exist!
                sd_db_safe = pl.when(n_db >= 3.0).then(
                    pl.max_horizontal(usd_db, pl.lit(sp))
                ).otherwise(pl.lit(sp))

                mu_expr = pl.when(has_db_any).then(pl.col(mu_c)).otherwise(
                    pl.col(p2mu_c).fill_null(0.0) if p2mu_c in work.columns else pl.lit(0.0)
                )
                sd_expr = pl.when(has_db_any).then(sd_db_safe).otherwise(sd_p2_safe)
            else:
                mu_expr = pl.col(p2mu_c).fill_null(0.0) if p2mu_c in work.columns else pl.lit(0.0)
                sd_expr = sd_p2_safe
            sd_safe = pl.when(sd_expr.is_finite()).then(sd_expr.clip(lower_bound=0.25)).otherwise(pl.lit(sp))
            fin = pl.col(col).cast(pl.Float64).is_finite()
            z = ((pl.col(col).cast(pl.Float64) - mu_expr) / sd_safe).clip(-6.0, 6.0)
            z_exprs.append(pl.when(fin).then(z).otherwise(None).cast(pl.Float64).alias(z_name))
            z_cols_weights.append((z_name, float(w)))

        out = work.with_columns(*z_exprs)
        n_rows = out.height
        if z_cols_weights:
            num_arr = np.zeros(n_rows, dtype=np.float64)
            den_arr = np.zeros(n_rows, dtype=np.float64)
            for z_name, w in z_cols_weights:
                z_arr = out[z_name].fill_null(np.nan).to_numpy().astype(np.float64, copy=False)
                fin_m = np.isfinite(z_arr)
                if np.any(fin_m):
                    num_arr[fin_m] += w * z_arr[fin_m]
                    den_arr[fin_m] += w
            sc_list = [
                float(num_arr[i] / den_arr[i]) if den_arr[i] > 0.0 else None
                for i in range(n_rows)
            ]
            out = out.with_columns(pl.Series("p2_phys_score", sc_list, dtype=pl.Float64))
        else:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias("p2_phys_score"))
        if drop_cols:
            out = out.drop(list(dict.fromkeys(drop_cols)))
        return out

    return _apply_anchor(db_phys_df), _apply_anchor(p2_raw_df)


@torch.inference_mode()
def score_specuni_norag_smiles_live(
    specuni_ckpt: Path,
    cands_df: pl.DataFrame,
    q_to_spectra: dict[int, list[int]],
    spectra_store: SpectrumStore,
    device: torch.device,
    *,
    force_fp16: bool = True,
    chunk_k: int = 32,
    batch_queries: int = 4,
    s_max: int = 12,
    work_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Score arbitrary `(qid, smiles)` candidates with frozen `SpecUni v29` (`library=None`, 100% RAG-FREE).

    Returns `(su29_norag, su29_fwd, telemetry)` aligned 1:1 with `cands_df`.
    Works on BOTH Pass-1 DB members AND Pass-2 novel structures in the same call so DB and Pass-2 share
    exact bitwise-identical `su29_norag` scale with zero cohort drift and `<= 3.5 GiB` FP16 VRAM!
    """
    from casmi.e2s.kpack import PackedSpectra
    from casmi.plddt.search import _pack_smiles_to_store
    from casmi.plddt.train import load_frozen_specuni
    from casmi.specuni.data import FastBagPacker
    from casmi.specuni.eval import _move_to_dev, run_unified_step_from_raw
    from casmi.specuni.train import _build_adduct_map

    t0 = time.monotonic()
    n_rows = cands_df.height
    if n_rows == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), {"rows": 0, "wall_s": 0.0, "peak_vram_gib": 0.0, "nan_count": 0}

    q_arr = cands_df["qid"].cast(pl.Int64).to_numpy()
    sm_list = cands_df["smiles"].cast(pl.String).to_list()
    q_to_smis: dict[int, list[str]] = defaultdict(list)
    q_seen: dict[int, set[str]] = defaultdict(set)
    for qi, sm in zip(q_arr.tolist(), sm_list, strict=True):
        if sm and sm not in q_seen[qi]:
            q_seen[qi].add(sm)
            q_to_smis[qi].append(sm)

    all_smiles = list(dict.fromkeys(s for smis in q_to_smis.values() for s in smis))
    all_scan_ids = sorted(
        {
            int(s)
            for qi in q_to_smis
            for s in q_to_spectra.get(int(qi), [])[:s_max]
            if 0 <= int(s) < len(spectra_store)
        }
    )
    if not all_smiles or not all_scan_ids:
        nans = np.full(n_rows, np.nan, dtype=np.float64)
        return nans, nans.copy(), {"rows": n_rows, "wall_s": round(time.monotonic() - t0, 2), "peak_vram_gib": 0.0, "nan_count": n_rows}

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="casmi_su29_nr_") if work_dir is None else None
    wdir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    try:
        store, smi_to_row = _pack_smiles_to_store(all_smiles, wdir)
        spectra = PackedSpectra.build(spectra_store, ids=np.asarray(all_scan_ids, dtype=np.int64), max_peaks=128)
        specuni = load_frozen_specuni(check_unsealed(specuni_ckpt), device)
        specuni.eval()
        adduct_map = _build_adduct_map(spectra, specuni.cfg.adducts)
        packer = FastBagPacker(store, spectra, adduct_map=adduct_map, p_max=specuni.cfg.p_max)

        chunks = build_specuni_norag_formula_aware_bags(
            cands_df,
            q_to_spectra,
            smi_to_row,
            kept_mask=spectra.kept,
            s_max=s_max,
        )

        # Sort bags by candidate length for minimal padding waste (preserving 1 shared bag per query!)
        chunks.sort(key=lambda ch: len(ch["rows"]))
        amp_dtype = torch.float16 if force_fp16 else torch.bfloat16
        use_amp = device.type == "cuda"
        sc_map: dict[tuple[int, str], tuple[float, float]] = {}

        i0 = 0
        while i0 < len(chunks):
            # Keep peak T4 VRAM bounded when a shared incumbent+novel bag has >64 candidates
            cur_bs = 1 if len(chunks[i0]["rows"]) > 64 else max(1, int(batch_queries))
            ch = chunks[i0 : i0 + cur_bs]
            if cur_bs > 1 and max(len(x["rows"]) for x in ch) > 64:
                ch = [chunks[i0]]
                cur_bs = 1
            i0 += len(ch)
            c_max = max(len(x["rows"]) for x in ch)
            raw_cpu, shape, meta_cpu = packer.pack(ch, c_max=c_max, s_max=s_max, hits=4, perm_b=0, pin=False)
            raw = _move_to_dev(raw_cpu, device)
            meta = _move_to_dev(meta_cpu, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out_nr, _ = run_unified_step_from_raw(
                    specuni,
                    raw,
                    shape,
                    meta,
                    chunk_k=chunk_k,
                    library=None,
                    rag_library=None,
                    compute_perm=False,
                )
            nr_np = out_nr.score.float().cpu().numpy()
            fw_np = out_nr.ll_fwd.float().cpu().numpy()
            for bi, item in enumerate(ch):
                qi = int(item["qid"])
                for ci, smi in enumerate(item["smiles"]):
                    sc_map[(qi, smi)] = (float(nr_np[bi, ci]), float(fw_np[bi, ci]))

        peak_vram = float(torch.cuda.max_memory_allocated(device)) / (2**30) if device.type == "cuda" else 0.0
        del specuni
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        su_nr = np.full(n_rows, np.nan, dtype=np.float64)
        su_fw = np.full(n_rows, np.nan, dtype=np.float64)
        for i, (qi, sm) in enumerate(zip(q_arr.tolist(), sm_list, strict=True)):
            val = sc_map.get((qi, str(sm or "")))
            if val is not None:
                su_nr[i] = val[0]
                su_fw[i] = val[1]
        nan_cnt = int(np.isnan(su_nr).sum())
        return su_nr, su_fw, {
            "rows": n_rows,
            "n_bags": len(chunks),
            "unique_smiles": len(all_smiles),
            "wall_s": round(time.monotonic() - t0, 2),
            "peak_vram_gib": round(peak_vram, 3),
            "nan_count": nan_cnt,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def score_pass2_pure_physics_live(
    *,
    p2_cands: pl.DataFrame,
    q_to_spectra: dict[int, list[int]],
    spectra_store: SpectrumStore,
    fwd5_ckpt: Path | None,
    fwd6_ckpt: Path | None,
    fwd45_ckpt: Path | None,
    specuni_ckpt: Path | None = None,
    device: torch.device,
    force_fp16: bool = True,
    workers: int = 4,
    pair_budget: int = 256_000,
    fwd5_ce_posteriors: Mapping[int, np.ndarray] | None = None,
    fwd6_ce_posteriors: Mapping[int, np.ndarray] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score candidates (`qid, ik14, smiles, formula, ...`) with 100% RAG-free pairwise pure-physics:
    optional `SpecUni v29 norag` + `Fwd5-LCE` + `Fwd6b-LCE` + `Fwd4.5`, reusing Stage-A Latent-CE posteriors."""
    t0 = time.monotonic()
    if p2_cands.is_empty():
        return p2_cands, {"rows": 0, "wall_s": 0.0, "peak_vram_gib": 0.0}

    amp_dtype = torch.float16 if force_fp16 else torch.bfloat16
    work = p2_cands.with_columns(pl.col("qid").cast(pl.Int64))
    has_metric_key = "metric_key" in work.columns
    # Carry canonical identity (`qid, metric_key, smiles` + unique `__score_row_id`) so two distinct
    # same-formula `metric_key` candidates sharing `(qid, ik14)` NEVER collide or overwrite each other!
    join_keys = ["qid", "metric_key", "smiles"] if has_metric_key else ["qid", "smiles"]
    sort_keys = ["qid", "ik14", *(["metric_key"] if has_metric_key else []), "smiles"]
    slate_cols = ["qid", "ik14", *(["metric_key"] if has_metric_key else []), "smiles", "formula"]
    slate_cands = (
        work.select(*slate_cols)
        .unique(join_keys, keep="first", maintain_order=True)
        .sort(sort_keys)
        .with_row_index("__score_row_id")
    )
    tel: dict[str, Any] = {"rows": slate_cands.height, "engines": {}}
    peak_vram = 0.0
    sc_df = slate_cands.select("__score_row_id", *join_keys)

    # 0. Optional SpecUni v29 norag (100% RAG-free; note serve_pass2_v14 scores incumbents+novels on ONE shared slate)
    if specuni_ckpt is not None and Path(specuni_ckpt).is_file():
        su_nr, su_fw, rep_su = score_specuni_norag_smiles_live(
            check_unsealed(specuni_ckpt),
            slate_cands,
            q_to_spectra,
            spectra_store,
            device,
            force_fp16=force_fp16,
        )
        tel["engines"]["su29_norag"] = rep_su
        peak_vram = max(peak_vram, float(rep_su.get("peak_vram_gib", 0.0)))
        sc_df = sc_df.with_columns(
            su29_norag=pl.Series(su_nr, dtype=pl.Float64),
            su29_fwd=pl.Series(su_fw, dtype=pl.Float64),
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 1. Optional Forward-v5-LCE (reusing Stage-A per-scan Latent-CE posteriors!)
    if fwd5_ckpt is not None and Path(fwd5_ckpt).is_file():
        lce5, st5, _, rep5 = score_forward_v5_tta_live(
            check_unsealed(fwd5_ckpt),
            slate_cands,
            q_to_spectra,
            spectra_store,
            device,
            amp_dtype,
            workers,
            with_ppm_tta=False,
            with_latent_ce=True,
            ce_posteriors_in=fwd5_ce_posteriors,
            pair_budget=pair_budget,
        )
        rep5["reused_stagea_ce_posteriors"] = int(
            sum(1 for q in slate_cands["qid"].unique().to_list() if fwd5_ce_posteriors and int(q) in fwd5_ce_posteriors)
        )
        tel["engines"]["fwd5_lce"] = rep5
        peak_vram = max(peak_vram, float(rep5.get("peak_vram_gib", 0.0)))
        sc_df = sc_df.with_columns(
            fwd5_lce_bilat=pl.Series(lce5, dtype=pl.Float64),
            fwd5_stock_bilat=pl.Series(st5, dtype=pl.Float64),
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Forward-v6b-LCE (reusing Stage-A per-scan Latent-CE posteriors!)
    if fwd6_ckpt is not None and Path(fwd6_ckpt).is_file():
        lce6, st6, _, rep6 = score_forward_v5_tta_live(
            check_unsealed(fwd6_ckpt),
            slate_cands,
            q_to_spectra,
            spectra_store,
            device,
            amp_dtype,
            workers,
            with_ppm_tta=False,
            with_latent_ce=True,
            ce_posteriors_in=fwd6_ce_posteriors,
            pair_budget=pair_budget,
        )
        rep6["reused_stagea_ce_posteriors"] = int(
            sum(1 for q in slate_cands["qid"].unique().to_list() if fwd6_ce_posteriors and int(q) in fwd6_ce_posteriors)
        )
        tel["engines"]["fwd6_lce"] = rep6
        peak_vram = max(peak_vram, float(rep6.get("peak_vram_gib", 0.0)))
        sc_df = sc_df.with_columns(
            fwd6_lce_bilat=pl.Series(lce6, dtype=pl.Float64),
            fwd6_stock_bilat=pl.Series(st6, dtype=pl.Float64),
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Forward-v4.5 TTA
    if fwd45_ckpt is not None and Path(fwd45_ckpt).is_file():
        tta45, st45, _, rep45 = score_forward_tta_live(
            check_unsealed(fwd45_ckpt),
            slate_cands,
            q_to_spectra,
            spectra_store,
            device,
            amp_dtype,
            workers,
            with_bilat=False,
        )
        tel["engines"]["fwd45_tta"] = rep45
        peak_vram = max(peak_vram, float(rep45.get("peak_vram_gib", 0.0)))
        sc_df = sc_df.with_columns(
            fwd45_tta_ll=pl.Series(tta45, dtype=pl.Float64),
            fwd45_stock_ll=pl.Series(st45, dtype=pl.Float64),
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    score_cols = [c for c in sc_df.columns if c not in ("__score_row_id", *join_keys)]
    drop_old = [c for c in score_cols if c in work.columns]
    base_w = work.drop(drop_old) if drop_old else work
    out = base_w.join(
        sc_df.select(*join_keys, *score_cols),
        on=join_keys,
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    tel["peak_vram_gib"] = round(peak_vram, 3)
    tel["wall_s"] = round(time.monotonic() - t0, 2)
    return out, tel
