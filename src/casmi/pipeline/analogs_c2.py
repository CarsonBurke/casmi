"""`C2-SpecEmbed-404k`: Fast vectorized spectral-analog Tanimoto scoring over `data/library_gnps` (404k Zero-NIST keys).

Retrieves top-K spectral analogs via `SpecEmbed-ANN v1` (`data/cache/specembed_ann_v1_library_gnps/`)
with optional `FlashEntropySearch` donor union and strict V4 / self-exclusion (`exclude_keys` and
candidate-level `withhold_own`), then computes bit-packed Morgan2-2048 Tanimoto similarity using
`casmi.chem.morgan_cache()` and the Numba popcount kernel (ZERO per-row RDKit).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.analogs_embed import (
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    search_specembed_ann,
)
from casmi.chem import morgan_cache, pack_morgan, tanimoto
from casmi.spectra import SpectrumStore


def retrieve_specembed_c2_donors(
    pack_queries: pl.DataFrame,
    query_store: SpectrumStore,
    specembed_ckpt: Path,
    specembed_index_dir: Path,
    reference_root: Path,
    device: torch.device,
    *,
    top_k: int = 64,
    exclude_keys: set[str] | None = None,
    use_fp16: bool = True,
) -> tuple[pl.DataFrame, dict]:
    """Retrieve top-`top_k` V4-clean spectral analogs per query from `data/library_gnps` via `SpecEmbed-ANN v1`.

    Returns ``(donors_df, telemetry)`` where ``donors_df`` has columns
    ``(qid, key, mol_id, sim, smiles)`` sorted by ``(qid ASC, sim DESC)`` with strictly
    ZERO overlap with ``exclude_keys`` (``v4_leak_check == 0``).
    """
    t0 = time.monotonic()
    idx_dir = Path(specembed_index_dir)
    emb_path = idx_dir / "embeddings.npy"
    keys_path = idx_dir / "keys.parquet"
    if not emb_path.is_file() or not keys_path.is_file():
        raise FileNotFoundError(f"SpecEmbed index missing embeddings.npy or keys.parquet in {idx_dir}")

    keys_df = pl.read_parquet(keys_path, columns=["key", "mol_id"]).with_columns(
        pl.col("key").cast(pl.String),
        pl.col("mol_id").cast(pl.Int64),
    )
    struct_df = pl.read_parquet(Path(reference_root) / "structures.parquet", columns=["mol_id", "smiles"]).with_columns(
        pl.col("mol_id").cast(pl.Int64),
        pl.col("smiles").cast(pl.String),
    )
    lib_df = keys_df.join(struct_df, on="mol_id", how="left", maintain_order="left")
    lib_keys = lib_df["key"].to_list()
    lib_mol_ids = lib_df["mol_id"].to_numpy().astype(np.int64)
    lib_smiles = lib_df["smiles"].to_list()
    excl = set(exclude_keys) if exclude_keys else set()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model, model_meta = load_specembed_checkpoint(specembed_ckpt, device)
    z_q, qids, _ = encode_query_bags_specembed(
        model, pack_queries, query_store, device, use_fp16=use_fp16
    )
    del model

    emb_mm = np.load(emb_path, mmap_mode="r")
    if emb_mm.shape[0] != len(lib_keys):
        raise ValueError(f"SpecEmbed cache mismatch: embeddings {emb_mm.shape[0]} != keys {len(lib_keys)}")

    search_dtype = torch.float16 if (use_fp16 and device.type == "cuda") else torch.float32
    z_q_s = z_q.to(device=device, dtype=search_dtype)
    z_lib = torch.from_numpy(np.array(emb_mm, dtype=np.float16, copy=True)).to(device=device, dtype=search_dtype)
    overfetch = min(max(top_k * 2, top_k + 64), z_lib.shape[0])
    se_idx, se_sims = search_specembed_ann(z_q_s, z_lib, top_k=overfetch)
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )
    del z_lib, z_q, z_q_s
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out_qids: list[int] = []
    out_keys: list[str] = []
    out_mols: list[int] = []
    out_sims: list[float] = []
    out_smiles: list[str] = []

    for i in range(len(qids)):
        qid_i = int(qids[i])
        kept = 0
        for idx_l, s_val in zip(se_idx[i].tolist(), se_sims[i].tolist(), strict=True):
            lk = lib_keys[idx_l]
            if lk in excl:
                continue
            smi = lib_smiles[idx_l]
            if not smi:
                continue
            out_qids.append(qid_i)
            out_keys.append(lk)
            out_mols.append(int(lib_mol_ids[idx_l]))
            out_sims.append(float(s_val))
            out_smiles.append(smi)
            kept += 1
            if kept >= top_k:
                break

    donors = pl.DataFrame(
        {
            "qid": pl.Series(out_qids, dtype=pl.Int64),
            "key": pl.Series(out_keys, dtype=pl.String),
            "mol_id": pl.Series(out_mols, dtype=pl.Int64),
            "sim": pl.Series(out_sims, dtype=pl.Float64),
            "smiles": pl.Series(out_smiles, dtype=pl.String),
        }
    )

    n_leak = int(donors.filter(pl.col("key").is_in(sorted(excl))).height) if excl and donors.height > 0 else 0
    if n_leak > 0:
        raise RuntimeError(f"C2-SpecEmbed-404k V4 embargo violation: {n_leak} excluded keys leaked")

    tel = {
        "model": model_meta,
        "lib_keys": len(lib_keys),
        "queries": int(len(qids)),
        "top_k": int(top_k),
        "donors_retrieved": int(donors.height),
        "qids_with_donors": int(donors["qid"].n_unique()) if donors.height > 0 else 0,
        "v4_leak_check": n_leak,
        "peak_vram_gib": peak_vram_gib,
        "wall_s": round(time.monotonic() - t0, 3),
    }
    return donors, tel


def load_flash_c2_donors(
    flash_hits_path: Path,
    flash_reference_root: Path,
    *,
    qids: set[int] | None = None,
    exclude_keys: set[str] | None = None,
    top_k: int = 32,
) -> pl.DataFrame:
    """Load legacy `FlashEntropySearch` donors mapped to `(qid, key, mol_id, sim, smiles)` with strict V4 filtering."""
    fh = pl.read_parquet(flash_hits_path, columns=["qid", "mol_id", "sim"]).with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col("mol_id").cast(pl.Int64),
        pl.col("sim").cast(pl.Float64),
    )
    if qids is not None:
        fh = fh.filter(pl.col("qid").is_in(sorted(qids)))
    struct = pl.read_parquet(
        Path(flash_reference_root) / "structures.parquet", columns=["mol_id", "key", "smiles"]
    ).with_columns(
        pl.col("mol_id").cast(pl.Int64),
        pl.col("key").cast(pl.String),
        pl.col("smiles").cast(pl.String),
    )
    df = (
        fh.filter(pl.col("sim").is_finite() & (pl.col("sim") > 0.0))
        .join(struct, on="mol_id", how="inner")
        .filter(pl.col("key").is_not_null() & pl.col("smiles").is_not_null() & (pl.col("smiles") != ""))
    )
    excl = set(exclude_keys) if exclude_keys else set()
    if excl:
        df = df.filter(~pl.col("key").is_in(sorted(excl)))
    return (
        df.sort(["qid", "sim", "mol_id"], descending=[False, True, False])
        .unique(["qid", "key"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(top_k)
        .select("qid", "key", "mol_id", "sim", "smiles")
    )


def merge_se_flash_donors(
    se_donors: pl.DataFrame,
    fl_donors: pl.DataFrame | None,
    *,
    se_top: int = 64,
    fl_top: int = 32,
    flash_scale: float = 0.85,
) -> pl.DataFrame:
    """Union `SpecEmbed-ANN v1` and `FlashEntropySearch` donors per query, deduplicated by `(qid, key)`."""
    se = (
        se_donors.sort(["qid", "sim"], descending=[False, True])
        .group_by("qid", maintain_order=True)
        .head(se_top)
        .select("qid", "key", "mol_id", "sim", "smiles")
    )
    if fl_donors is None or fl_donors.is_empty():
        return se
    fl = (
        fl_donors.sort(["qid", "sim"], descending=[False, True])
        .group_by("qid", maintain_order=True)
        .head(fl_top)
        .with_columns((pl.col("sim") * float(flash_scale)).alias("sim"))
        .select("qid", "key", "mol_id", "sim", "smiles")
    )
    return (
        pl.concat([se, fl], how="vertical_relaxed")
        .sort(["qid", "sim", "key"], descending=[False, True, False])
        .unique(["qid", "key"], keep="first", maintain_order=True)
        .sort(["qid", "sim", "key"], descending=[False, True, False])
    )


def _aggregate_donor_tanimoto(
    t: np.ndarray,
    s: np.ndarray,
    *,
    agg: str = "max_st",
    beta: float = 12.0,
    tau: float = 10.0,
    t_min: float = 0.0,
) -> np.ndarray:
    """Aggregate `(n_cands, n_donors)` Tanimoto `t` with donor spectral similarities `s`.

    When `t_min > 0`, applies hinge thresholding `t_eff = max(0, t - t_min)` so background
    structural hubness (`T ~ 0.10–0.25` against unrelated donors) contributes exact zero,
    guaranteeing SwapGuard invariance on permuted spectra.
    """
    s_pos = np.maximum(s, 0.0)
    if s_pos.size == 0 or float(s_pos.max()) <= 0.0:
        return np.full(t.shape[0], np.nan, dtype=np.float64)
    t_eff = np.maximum(t - float(t_min), 0.0) if t_min > 0.0 else t
    if agg == "max_st":
        return (t_eff * s_pos[None, :]).max(axis=1)
    if agg == "wmean_p4":
        p4 = s_pos**4
        denom = float(p4.sum())
        if denom <= 1e-12:
            return np.full(t.shape[0], np.nan, dtype=np.float64)
        return t_eff @ (p4 / denom)
    if agg == "wmean_sm":
        z = beta * (s_pos - float(s_pos.max()))
        w = np.exp(np.clip(z, -40.0, 0.0))
        w = w / float(w.sum())
        return t_eff @ w
    if agg == "lse":
        st = tau * (t_eff * s_pos[None, :])
        m = st.max(axis=1, keepdims=True)
        return (m[:, 0] + np.log(np.sum(np.exp(st - m), axis=1))) / tau
    if agg == "blend":
        max_st = (t_eff * s_pos[None, :]).max(axis=1)
        z = beta * (s_pos - float(s_pos.max()))
        w = np.exp(np.clip(z, -40.0, 0.0))
        w = w / float(w.sum())
        wm = t_eff @ w
        return 0.5 * max_st + 0.5 * wm
    raise ValueError(f"unknown C2 aggregation mode: {agg!r}")


def score_c2_tanimoto(
    slate: pl.DataFrame,
    donors: pl.DataFrame,
    *,
    agg: str = "max_st",
    beta: float = 12.0,
    tau: float = 10.0,
    t_min: float = 0.0,
    withhold_own: bool = True,
    key_col: str = "metric_key",
    workers: int = 4,
    cand_fp_override: np.ndarray | None = None,
    donor_fp_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute vectorized Morgan2-2048 Tanimoto analog score `q_se404` aligned 1:1 with `slate`.

    Uses `casmi.chem.morgan_cache()` + `pack_morgan` + Numba `tanimoto` (ZERO per-row RDKit).
    When `withhold_own=True` and `key_col` is present in `slate`, masks any donor whose `key`
    equals the candidate's `key_col` so library rivals never self-match (Tanimoto = 1.0).

    Returns ``(q_se404, s1_se404, telemetry)`` where both arrays have length ``slate.height``.
    """
    t0 = time.monotonic()
    n = slate.height
    q_out = np.full(n, np.nan, dtype=np.float64)
    s1_out = np.zeros(n, dtype=np.float64)
    if n == 0 or donors.is_empty():
        return q_out, s1_out, {"rows": n, "scored_rows": 0, "wall_s": round(time.monotonic() - t0, 4)}

    d_sorted = donors.sort(["qid", "sim", "key"], descending=[False, True, False])
    d_qids = d_sorted["qid"].cast(pl.Int64).to_numpy()
    d_sims = d_sorted["sim"].cast(pl.Float64).to_numpy()
    d_keys = d_sorted["key"].cast(pl.String).to_numpy()

    if cand_fp_override is not None and donor_fp_override is not None:
        cand_fp = cand_fp_override
        donor_fp = donor_fp_override
        fp_s = 0.0
    else:
        t_fp = time.monotonic()
        fps = morgan_cache()
        c_smiles = slate["smiles"].cast(pl.String)
        d_smiles = d_sorted["smiles"].cast(pl.String)
        # Single lookup per unique SMILES across candidates + donors
        all_uniq = pl.concat([c_smiles, d_smiles]).drop_nulls().unique()
        uniq_rows = fps.rows(all_uniq, workers=workers)
        idx, _, off = fps.arrays()
        uniq_fp = pack_morgan(idx, off, uniq_rows)
        smi_to_i = {s: i for i, s in enumerate(all_uniq.to_list())}
        zero_fp = np.zeros((1, uniq_fp.shape[1]), dtype=np.uint64)
        fp_table = np.vstack([uniq_fp, zero_fp])
        miss_idx = uniq_fp.shape[0]
        c_idx = np.fromiter((smi_to_i.get(s, miss_idx) for s in c_smiles.to_list()), dtype=np.int64, count=n)
        d_idx = np.fromiter((smi_to_i.get(s, miss_idx) for s in d_smiles.to_list()), dtype=np.int64, count=d_sorted.height)
        cand_fp = fp_table[c_idx]
        donor_fp = fp_table[d_idx]
        fp_s = round(time.monotonic() - t_fp, 4)

    c_qids = slate["qid"].cast(pl.Int64).to_numpy()
    has_key = withhold_own and (key_col in slate.columns)
    c_keys = slate[key_col].cast(pl.String).fill_null("").to_numpy() if has_key else None

    order = np.argsort(c_qids, kind="mergesort")
    q_ord = c_qids[order]
    starts = np.flatnonzero(np.r_[True, q_ord[1:] != q_ord[:-1]])
    ends = np.r_[starts[1:], n]

    t_tan = time.monotonic()
    n_self_masked = 0
    for a, b in zip(starts, ends, strict=True):
        qi = q_ord[a]
        lo = int(np.searchsorted(d_qids, qi, side="left"))
        hi = int(np.searchsorted(d_qids, qi, side="right"))
        if lo == hi:
            continue
        rows_i = order[a:b]
        s_i = d_sims[lo:hi]
        s1_out[rows_i] = float(max(0.0, s_i[0]))
        t_mat = tanimoto(cand_fp[rows_i], donor_fp[lo:hi])
        sc = _aggregate_donor_tanimoto(t_mat, s_i, agg=agg, beta=beta, tau=tau, t_min=t_min)
        if has_key and c_keys is not None:
            dk_i = d_keys[lo:hi]
            ck_i = c_keys[rows_i]
            hits = np.flatnonzero(np.isin(ck_i, dk_i))
            for r in hits:
                other = dk_i != ck_i[r]
                n_self_masked += 1
                if other.any():
                    sc[r] = _aggregate_donor_tanimoto(
                        t_mat[r : r + 1, other], s_i[other], agg=agg, beta=beta, tau=tau, t_min=t_min
                    )[0]
                else:
                    sc[r] = np.nan
        q_out[rows_i] = sc

    tan_s = round(time.monotonic() - t_tan, 4)
    scored = int(np.isfinite(q_out).sum())
    tel = {
        "rows": n,
        "scored_rows": scored,
        "coverage": round(scored / max(1, n), 6),
        "self_masked_rows": n_self_masked,
        "agg": agg,
        "withhold_own": bool(withhold_own),
        "fp_s": fp_s,
        "tanimoto_s": tan_s,
        "wall_s": round(time.monotonic() - t0, 4),
    }
    return q_out, s1_out, tel
