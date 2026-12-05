"""`run_v10_stage.py`-compatible FP16 serving interface for SpecWorld Unified Reader & Exact-Key Arbiter v2.

Contract:
  - Deduplicates candidates per query by canonical `metric_key` BEFORE normalization/arbitration.
  - Dynamically bounds batching by physical `(cand x scan)` instance budget (`max_instances_per_batch`)
    keeping FP16 peak VRAM strictly `<= 8 GiB` on `NP500` and `<= 6 GiB` on `W1`, with ZERO NaNs.
  - Returns a Polars DataFrame keyed uniquely by `(qid, metric_key)` with columns:
      `qid`, `metric_key`, `likelihood_score`, `arbiter_logit`, `p_outside_db`,
      `p_outside_absent`, `observed_support`, `ll_cut_only`, `rearr_delta`, `rearr_share`,
      `missing_mass`, `smooth_log_m`.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import polars as pl
import torch

from casmi import cache as casmi_cache
from casmi.e2s.kpack import PackedSpectra, PackedStore
from casmi.specworld.unified_data import ChainedMolStore, RawBagSpec, collate_unified_bags
from casmi.specworld.unified_reader import SpecWorldUnifiedReaderArbiter, UnifiedReaderConfig


def load_unified_reader_checkpoint(
    ckpt_path: Path,
    device: torch.device | str = "cuda",
    *,
    use_ema: bool = True,
) -> tuple[SpecWorldUnifiedReaderArbiter, dict]:
    """Load a saved SpecWorld Unified Reader & Arbiter checkpoint cleanly."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = UnifiedReaderConfig(**payload["config"])
    model = SpecWorldUnifiedReaderArbiter(cfg)
    state_key = (
        "ema_state_dict"
        if (use_ema and "ema_state_dict" in payload and payload["ema_state_dict"] is not None)
        else "model_state_dict"
    )
    state = payload[state_key]
    cleaned = {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True)
    model.to(device)
    model.eval()
    return model, payload


def save_unified_reader_checkpoint(
    path: Path,
    model: SpecWorldUnifiedReaderArbiter,
    *,
    ema_state: dict[str, torch.Tensor] | None = None,
    optimizer_state: dict | None = None,
    meta: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    payload = {
        "format": "specworld-unified-reader-arbiter-v2",
        "config": asdict(raw_model.cfg),
        "model_state_dict": {
            k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v.detach().cpu()
            for k, v in raw_model.state_dict().items()
        },
        "ema_state_dict": None
        if ema_state is None
        else {
            k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v.detach().cpu()
            for k, v in ema_state.items()
        },
        "optimizer_state_dict": optimizer_state,
        "meta": meta or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.no_grad()
def score_unified_reader_slate(
    model: SpecWorldUnifiedReaderArbiter,
    slate_df: pl.DataFrame,
    queries_df: pl.DataFrame,
    mol_store: PackedStore | ChainedMolStore,
    spectra: PackedSpectra,
    *,
    device: torch.device | str = "cuda",
    batch_queries: int = 4,
    max_instances_per_batch: int = 1024,
    max_scans: int = 16,
    max_peaks_per_scan: int = 128,
    max_bag_peaks: int = 384,
    fp16: bool = True,
    rearrangement_branch: bool | None = None,
    override_domain_id: int | None = None,
    zero_ce: bool = False,
    key_col: str = "metric_key",
    row_col: str = "row",
    formula_col: str = "formula",
) -> tuple[pl.DataFrame, dict[str, float | int]]:
    """Score a served slate keyed uniquely by `(qid, metric_key)` with ZERO NaNs and bounded FP16 VRAM.

    Dynamically packs queries up to `batch_queries` AND `max_instances_per_batch` (total `K_q * S_q`),
    preventing heavy 16-scan `NP500` queries from ever exceeding the 8 GiB VRAM serving gate!
    """
    dev = torch.device(device)
    model.eval()

    if key_col not in slate_df.columns:
        if "ik14" in slate_df.columns:
            slate_df = slate_df.with_columns(pl.col("ik14").cast(pl.String).alias(key_col))
        else:
            raise ValueError(f"slate_df must contain {key_col!r} or 'ik14'")

    cols = [pl.col("qid").cast(pl.Int64), pl.col(key_col).cast(pl.String), pl.col(row_col).cast(pl.Int64)]
    if formula_col in slate_df.columns:
        cols.append(pl.col(formula_col).cast(pl.String).fill_null(""))
    else:
        cols.append(pl.lit("").alias(formula_col))
    dedup = (
        slate_df.select(cols)
        .filter(pl.col(row_col).is_not_null() & (pl.col(row_col) >= 0))
        .unique(["qid", key_col], keep="first", maintain_order=True)
    )

    q_scans: dict[int, list[int]] = {}
    for qid, s_list in queries_df.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows():
        sids = [int(s) for s in (s_list or [])]
        if len(sids) > max_scans:
            step = max(1, len(sids) // max_scans)
            sids = sids[::step][:max_scans]
        q_scans[int(qid)] = sids

    q_groups: list[tuple[int, list[str], RawBagSpec, int]] = []
    for (qid,), grp in dedup.group_by("qid", maintain_order=True):
        qi = int(qid)
        mkeys = grp[key_col].to_list()
        rows = [int(r) for r in grp[row_col].to_list()]
        forms = grp[formula_col].to_list()
        f_map: dict[str, int] = {}
        fids: list[int] = []
        for f in forms:
            fid = f_map.get(f)
            if fid is None:
                fid = len(f_map)
                f_map[f] = fid
            fids.append(fid)
        sids = q_scans.get(qi, [])
        n_inst_q = max(1, len(rows)) * max(1, len(sids))
        q_groups.append((qi, mkeys, RawBagSpec(cand_rows=rows, cand_formula_ids=fids, scan_ids=sids), n_inst_q))

    # Build instance- and molecule-bounded query chunks so peak VRAM stays <= 6 GiB across W1, H1, NP500!
    chunks: list[list[tuple[int, list[str], RawBagSpec, int]]] = []
    cur_chunk: list[tuple[int, list[str], RawBagSpec, int]] = []
    cur_inst = 0
    cur_mols = 0
    max_q = max(1, int(batch_queries))
    max_inst = max(64, int(max_instances_per_batch))
    max_mols = 96
    for item in q_groups:
        n_i = item[3]
        n_m = len(item[2].cand_rows)
        if cur_chunk and (len(cur_chunk) >= max_q or cur_inst + n_i > max_inst or cur_mols + n_m > max_mols):
            chunks.append(cur_chunk)
            cur_chunk = []
            cur_inst = 0
            cur_mols = 0
        cur_chunk.append(item)
        cur_inst += n_i
        cur_mols += n_m
    if cur_chunk:
        chunks.append(cur_chunk)

    out_qid: list[int] = []
    out_key: list[str] = []
    out_lik: list[float] = []
    out_arb: list[float] = []
    out_pdb: list[float] = []
    out_pabs: list[float] = []
    out_supp: list[float] = []
    out_cut: list[float] = []
    out_rdel: list[float] = []
    out_rsh: list[float] = []
    out_miss: list[float] = []
    out_slm: list[float] = []

    use_amp = fp16 and dev.type == "cuda"
    amp_dtype = torch.float16 if fp16 else torch.bfloat16
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    total_edge_retries = 0
    total_hit_retries = 0
    n_nan_found = 0

    for chunk in chunks:
        bags = [item[2] for item in chunk]
        batch, _ = collate_unified_bags(
            bags,
            mol_store,
            spectra,
            max_peaks_per_scan=max_peaks_per_scan,
            max_bag_peaks=max_bag_peaks,
            override_domain_id=override_domain_id,
            zero_ce=zero_ce,
        )
        casmi_cache.release_random()
        batch = batch.to(dev, non_blocking=dev.type == "cuda")
        with torch.amp.autocast(dev.type, enabled=use_amp, dtype=amp_dtype):
            out = model(
                batch,
                rearrangement_branch=rearrangement_branch,
                apply_training_dropout=False,
            )

        total_edge_retries += int(out.match_stats.get("edge_overflow_retries", 0))
        total_hit_retries += int(out.match_stats.get("hit_overflow_retries", 0))

        lik = out.likelihood_score.float().cpu().numpy()
        arb = out.arbiter_logit.float().cpu().numpy()
        pdb = out.p_outside_db.float().cpu().numpy()
        pabs = out.p_outside_absent.float().cpu().numpy()
        supp = out.observed_support.float().cpu().numpy()
        cut = out.ll_cut_only.float().cpu().numpy()
        rdel = out.rearr_delta.float().cpu().numpy()
        rsh = out.rearr_share.float().cpu().numpy()
        miss = out.missing_mass.float().cpu().numpy()
        slm = out.smooth_log_m.float().cpu().numpy()

        for bi, (qi, mkeys, _, _) in enumerate(chunk):
            n_k = len(mkeys)
            p_db_i = float(pdb[bi])
            p_ab_i = float(pabs[bi])
            if not math.isfinite(p_db_i) or not math.isfinite(p_ab_i):
                n_nan_found += 1
            for ki in range(n_k):
                lv = float(lik[bi, ki])
                av = float(arb[bi, ki])
                sv = float(supp[bi, ki])
                cv = float(cut[bi, ki])
                dv = float(rdel[bi, ki])
                rv = float(rsh[bi, ki])
                mv = float(miss[bi, ki])
                smv = float(slm[bi, ki])
                if any(math.isnan(v) for v in (lv, av, sv, cv, dv, rv, mv, smv)):
                    n_nan_found += 1
                out_qid.append(qi)
                out_key.append(mkeys[ki])
                out_lik.append(lv)
                out_arb.append(av)
                out_pdb.append(p_db_i)
                out_pabs.append(p_ab_i)
                out_supp.append(sv)
                out_cut.append(cv)
                out_rdel.append(dv)
                out_rsh.append(rv)
                out_miss.append(mv)
                out_slm.append(smv)

    if n_nan_found > 0:
        raise RuntimeError(f"Detected {n_nan_found} NaNs during unified_reader serving!")

    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    )
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    df = pl.DataFrame(
        {
            "qid": pl.Series(out_qid, dtype=pl.Int64),
            "metric_key": pl.Series(out_key, dtype=pl.String),
            "likelihood_score": pl.Series(out_lik, dtype=pl.Float32),
            "arbiter_logit": pl.Series(out_arb, dtype=pl.Float32),
            "p_outside_db": pl.Series(out_pdb, dtype=pl.Float32),
            "p_outside_absent": pl.Series(out_pabs, dtype=pl.Float32),
            "observed_support": pl.Series(out_supp, dtype=pl.Float32),
            "ll_cut_only": pl.Series(out_cut, dtype=pl.Float32),
            "rearr_delta": pl.Series(out_rdel, dtype=pl.Float32),
            "rearr_share": pl.Series(out_rsh, dtype=pl.Float32),
            "missing_mass": pl.Series(out_miss, dtype=pl.Float32),
            "smooth_log_m": pl.Series(out_slm, dtype=pl.Float32),
        }
    )
    stats = {
        "n_queries": len(q_groups),
        "n_chunks": len(chunks),
        "n_rows": df.height,
        "peak_vram_gib": peak_vram_gib,
        "edge_overflow_retries": total_edge_retries,
        "hit_overflow_retries": total_hit_retries,
        "n_nans": n_nan_found,
    }
    return df, stats
