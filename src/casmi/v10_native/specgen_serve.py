"""Production strictly-blind `SpecGen v4` serving, 2-formula adaptive decoding, and `C3`-gating for `v11`.

Zero oracle formula leakage, zero donor leakage, zero NIST, zero `pc_sids`, T4 FP16 / 5090 BF16 safe.

Architecture:
  1. `select_c3_gate_queries`: Selects the exact subset of queries that benefit from de novo
     generation (always empty-DB `m_cnt == 0`, plus high-suspicion queries ranked by composite
     `c3_score = -m1_su - w_margin * clip(m1_su - m2_su, 0, 3) + w_pabs * (p_absent - 0.5)`,
     capped by `max_frac` so `1,000q` Kaggle `2xT4` decode stays `< 10 min`). Non-gated DB-present
     queries keep their exact Pass-1 `SpecUni` `SetTransformer` scores (zero context perturbation).
  2. `plan_blind_formula_targets`: Reads strictly blind `FormulaHead ±20ppm` predictions (fallback
     legacy `f0` top-1 when absent). When `p_top1 < 0.75` and `p_top2 >= 0.10`, splits the query's
     decode budget across Top-1 + Top-2 blind formulas (`iso` 256+256 = 0% extra GPU time, or
     `expand` 512+256).
  3. `retrieve_specgen_v4_donors_blind`: Encodes query spectra with `SpecEmbed-ANN v2` and retrieves
     top-`K=4` strictly V4-clean donors from `SpecEmbedDonorStore` using ONLY the blind target
     formula for `heavy_formula_dice` reranking (optional blind Flash/analog interleaving), enforcing
     hard zero-leak exclusion (`exclude_keys` / `per_row_exclude_keys`).
  4. `decode_specgen_v4_blind`: Runs T4 FP16 / 5090 BF16 `GuidedDecodeWorkspace` (`FormulaConstrainedGrammar`
     v2) across configured temperatures (`T=1.0 U T=1.15`), canonicalizes & deduplicates unique
     `metric_key` candidates per query with balanced Top-1/Top-2 representation, and emits a
     `v10_native`-compatible `written` DataFrame.
  5. `inject_c3_gated_written` & `merge_c3_pass2_scores`: Replaces legacy `v7` `written` cleanly on
     `C3`-gated queries without touching Pass-1 `SetTransformer` scores on confident DB-present queries.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.aligned.wdata import hypothesis_rows
from casmi.aligned.writer import N_ELEMENTS, evidence_fields
from casmi.chem import ELEMENT_INDEX, ELEMENTS, parse_formula
from casmi.denovo.fast_decode import GuidedDecodeWorkspace
from casmi.device import cuda_autocast, inference_autocast_dtype
from casmi.specworld.data import check_unsealed
from casmi.v8_unify.replay import resolve_metric_keys
from casmi.writer.specgen import SpecUniTrunkWrapper
from casmi.writer.specgen_v4 import (
    SpecEmbedDonorStore,
    SpecGenWriterV4,
    apply_se_donor_dropout,
    fill_se_context_chunk,
)

DEFAULT_SPECGEN_V4_CKPT: str = "runs/specgen/v4_analog_maxrl/best.pt"
DEFAULT_SPECGEN_V4_DONOR_STORE: str = "data/cache/specgen_v4_donor_store_v4clean"
DEFAULT_SPECGEN_V4_SPECEMBED_CKPT: str = "runs/analogs/specembed_ann_v2/best.pt"
DEFAULT_SPECGEN_V4_SPECUNI_TRUNK: str = "runs/specuni/data10x_v1_c1rag/ema_stage2b.pt"
DEFAULT_FORMULA_HEAD_CKPT: str = "data/tmp/kaggle_c3_live_20261126/package-v7/engines/writer_v5/best_bf16.pt"
DEFAULT_FORMULA_INDEX_DIR: str = "data/tmp/kaggle_c3_live_20261126/package-v7/formula/index"

_HEAVY_COLS: tuple[int, ...] = tuple(i for i, e in enumerate(ELEMENTS) if e != "H")
_CTX_KEYS: tuple[str, ...] = (
    "c_idx",
    "c_tok",
    "c_formula",
    "c_feat",
    "p_analog",
    "se_q",
    "se_q_valid",
    "se_d",
    "se_sim",
    "se_dm",
    "se_d_valid",
)


@dataclass(frozen=True)
class C3GateConfig:
    """Shift-invariant `C3`-gate selecting queries where DB coverage is empty or weak.

    Composite suspicion score per query:
        `c3_score(q) = -m1_su - w_margin * clip(m1_su - m2_su, 0, margin_clip) + w_pabs * (p_absent - 0.5)`
    where `m1_su` / `m2_su` are the top-1 / top-2 `specuni_rag` scores among DB members (`~hyp`).
    Empty-DB queries (`m_cnt == 0`) are ALWAYS gated unconditionally; non-empty-DB queries passing
    any threshold are ranked by `c3_score` descending and capped at `max_frac` of all queries so
    Kaggle `2xT4` `1,000q` decode stays strictly `< 10 min`.
    """

    enabled: bool = True
    always_empty_db: bool = True
    w_margin: float = 0.50
    margin_clip: float = 3.0
    w_pabs: float = 1.50
    min_c3_score: float = -1.65
    high_p_absent: float = 0.65
    low_m1_su: float = 1.45
    max_frac: float | None = 0.25
    drop_legacy_written_ungated: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BlindFormulaPlanConfig:
    """Strictly blind 2-formula adaptive budget split configuration."""

    p_top1_split: float = 0.75
    p_top2_min: float = 0.10
    draws_per_temp: int = 512
    split_mode: str = "iso"  # "iso" (256+256 = 0% extra time), "expand" (512+256), or "top1_only"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BlindFormulaTarget:
    """One strictly blind `(qid, formula)` decode job planned from `FormulaHead` (or `f0` fallback)."""

    qid: int
    formula: str
    counts: np.ndarray  # int16[N_ELEMENTS]
    fh_rank: int  # 1 = Top-1, 2 = Top-2 split, 0 = f0 fallback
    fh_prob: float
    fh_logp: float
    draws_per_temp: int
    is_split: bool


@dataclass(frozen=True)
class SpecGenServeConfig:
    """Production serving config for T4-safe strictly blind `SpecGen v4` decoding."""

    temperatures: tuple[float, ...] = (1.0, 1.15)
    width: int = 256
    q_batch: int = 4
    encode_batch: int = 64
    graph_chunk: int = 23
    k_donors: int = 4
    donor_pool_k: int = 64
    donor_formula_w: float = 0.35
    k_written_with_db: int = 16
    k_written_empty_db: int = 48
    max_written_extract: int = 64
    strict_smiles: str = "constrained"
    seed: int = 0
    force_fp16: bool = False
    formula_plan: BlindFormulaPlanConfig = BlindFormulaPlanConfig()
    c3_gate: C3GateConfig = C3GateConfig()

    def to_dict(self) -> dict:
        return asdict(self)


def formula_to_counts_array(formula: str | None) -> np.ndarray | None:
    """Parse a Hill formula string into `int16[N_ELEMENTS]`, returning `None` if unsupported/empty."""
    if not formula:
        return None
    try:
        parsed = parse_formula(str(formula).strip())
    except Exception:
        return None
    if not parsed:
        return None
    arr = np.zeros(N_ELEMENTS, dtype=np.int16)
    total = 0
    for el, cnt in parsed.items():
        idx = ELEMENT_INDEX.get(el)
        if idx is None or int(cnt) <= 0 or int(cnt) >= (1 << 15):
            return None
        arr[idx] = int(cnt)
        total += int(cnt)
    # Require at least one heavy atom
    heavy = total - int(arr[ELEMENT_INDEX["H"]])
    if heavy <= 0 or total >= (1 << 15):
        return None
    return arr


def select_c3_gate_queries(
    scored_slate: pl.DataFrame,
    cfg: C3GateConfig | None = None,
    *,
    all_qids: Sequence[int] | None = None,
    score_col: str = "specuni_rag",
    pabs_col: str = "specuni_p_absent",
) -> tuple[list[int], pl.DataFrame, dict]:
    """Select the exact subset of queries to decode & inject with `SpecGen v4`.

    Deterministic, zero-oracle, shift-aware:
      - Always selects queries with `0` DB members (`m_cnt == 0`) when `cfg.always_empty_db=True`.
      - Computes composite `c3_score = -m1_su - w_margin * clip(m1_su - m2_su, 0, margin_clip) + w_pabs * (p_absent - 0.5)`.
      - Selects eligible non-empty-DB queries (`c3_score >= min_c3_score` or `p_absent >= high_p_absent`
        or `m1_su <= low_m1_su`), capped at `max_frac` of total queries ranked by `c3_score` descending.
    """
    c = cfg if cfg is not None else C3GateConfig()
    if all_qids is not None:
        q_universe = sorted({int(q) for q in all_qids})
    elif not scored_slate.is_empty():
        q_universe = sorted({int(q) for q in scored_slate["qid"].unique().to_list()})
    else:
        q_universe = []

    if not q_universe:
        empty = pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "m_cnt": pl.Int64,
                "m1_su": pl.Float64,
                "m2_su": pl.Float64,
                "margin_su": pl.Float64,
                "p_absent": pl.Float64,
                "c3_score": pl.Float64,
                "is_gated": pl.Boolean,
                "gate_reason": pl.String,
            }
        )
        return [], empty, {"n_total": 0, "n_gated": 0, "n_empty_db": 0, "gate_frac": 0.0}

    q_df = pl.DataFrame({"qid": pl.Series(q_universe, dtype=pl.Int64)})

    if not scored_slate.is_empty():
        sl = scored_slate.with_columns(pl.col("qid").cast(pl.Int64))
        has_hyp = "hyp" in sl.columns
        members = sl.filter(~pl.col("hyp")) if has_hyp else sl
        m_stats = (
            members.group_by("qid")
            .agg(
                m_cnt=pl.len().cast(pl.Int64),
                m1_su=pl.col(score_col).cast(pl.Float64).sort(descending=True).first(),
                m2_su=pl.col(score_col).cast(pl.Float64).sort(descending=True).slice(1, 1).first(),
            )
            if not members.is_empty()
            else pl.DataFrame(schema={"qid": pl.Int64, "m_cnt": pl.Int64, "m1_su": pl.Float64, "m2_su": pl.Float64})
        )
        if pabs_col in sl.columns:
            pa_stats = sl.group_by("qid").agg(
                p_absent=pl.col(pabs_col).cast(pl.Float64).first().clip(0.0, 1.0)
            )
        else:
            pa_stats = pl.DataFrame(schema={"qid": pl.Int64, "p_absent": pl.Float64})
        joined = q_df.join(m_stats, on="qid", how="left").join(pa_stats, on="qid", how="left")
    else:
        joined = q_df.with_columns(
            pl.lit(0, dtype=pl.Int64).alias("m_cnt"),
            pl.lit(None, dtype=pl.Float64).alias("m1_su"),
            pl.lit(None, dtype=pl.Float64).alias("m2_su"),
            pl.lit(1.0, dtype=pl.Float64).alias("p_absent"),
        )

    m_cnt = joined["m_cnt"].fill_null(0).to_numpy().astype(np.int64)
    m1_raw = joined["m1_su"].to_numpy().astype(np.float64)
    m2_raw = joined["m2_su"].to_numpy().astype(np.float64)
    pa_raw = joined["p_absent"].to_numpy().astype(np.float64)

    empty_mask = m_cnt == 0
    m1_eff = np.where(np.isfinite(m1_raw), m1_raw, -10.0)
    m2_eff = np.where(np.isfinite(m2_raw), m2_raw, m1_eff)
    margin = np.where(m_cnt >= 2, np.maximum(0.0, m1_eff - m2_eff), 0.0)
    pa_eff = np.where(np.isfinite(pa_raw), np.clip(pa_raw, 0.0, 1.0), np.where(empty_mask, 1.0, 0.5))

    c3_score = (
        -m1_eff
        - float(c.w_margin) * np.clip(margin, 0.0, float(c.margin_clip))
        + float(c.w_pabs) * (pa_eff - 0.5)
    )
    c3_score = np.where(empty_mask, 1e6, c3_score)

    n_total = len(q_universe)
    is_gated = np.zeros(n_total, dtype=bool)
    reasons = ["none"] * n_total

    if not c.enabled:
        is_gated[:] = True
        reasons = ["ungated_all"] * n_total
    else:
        if c.always_empty_db:
            for i in np.flatnonzero(empty_mask).tolist():
                is_gated[i] = True
                reasons[i] = "empty_db"

        elig = (~empty_mask) & (
            (c3_score >= float(c.min_c3_score))
            | (pa_eff >= float(c.high_p_absent))
            | (m1_eff <= float(c.low_m1_su))
        )
        elig_idx = np.flatnonzero(elig)
        if len(elig_idx) > 0:
            # Deterministic descending c3_score, tie-broken by qid ascending
            ord_e = sorted(elig_idx.tolist(), key=lambda idx: (-float(c3_score[idx]), q_universe[idx]))
            if c.max_frac is not None:
                budget_total = max(0, int(round(float(c.max_frac) * n_total)))
                budget_rem = max(0, budget_total - int(is_gated.sum()))
                ord_e = ord_e[:budget_rem]
            for i in ord_e:
                is_gated[i] = True
                tags: list[str] = []
                if c3_score[i] >= float(c.min_c3_score):
                    tags.append("c3_score")
                if pa_eff[i] >= float(c.high_p_absent):
                    tags.append("p_absent")
                if m1_eff[i] <= float(c.low_m1_su):
                    tags.append("low_m1")
                reasons[i] = "+".join(tags) if tags else "c3_score"

    gate_df = pl.DataFrame(
        {
            "qid": pl.Series(q_universe, dtype=pl.Int64),
            "m_cnt": pl.Series(m_cnt, dtype=pl.Int64),
            "m1_su": pl.Series(m1_eff, dtype=pl.Float64),
            "m2_su": pl.Series(m2_eff, dtype=pl.Float64),
            "margin_su": pl.Series(margin, dtype=pl.Float64),
            "p_absent": pl.Series(pa_eff, dtype=pl.Float64),
            "c3_score": pl.Series(c3_score, dtype=pl.Float64),
            "is_gated": pl.Series(is_gated, dtype=pl.Boolean),
            "gate_reason": pl.Series(reasons, dtype=pl.String),
        }
    )
    gated_qids = [q_universe[i] for i in range(n_total) if bool(is_gated[i])]
    stats = {
        "enabled": bool(c.enabled),
        "n_total": int(n_total),
        "n_gated": int(len(gated_qids)),
        "n_empty_db": int(empty_mask.sum()),
        "n_nonempty_gated": int(len(gated_qids) - int((is_gated & empty_mask).sum())),
        "gate_frac": round(len(gated_qids) / max(1, n_total), 4),
    }
    return gated_qids, gate_df, stats


def plan_blind_formula_targets(
    qids: Sequence[int],
    fh_df: pl.DataFrame,
    *,
    fallback_formulas: Mapping[int, str] | None = None,
    cfg: BlindFormulaPlanConfig | None = None,
) -> tuple[list[BlindFormulaTarget], dict]:
    """Plan strictly blind `(qid, formula)` decode targets from `FormulaHead ±20ppm` posteriors.

    Rules:
      - Always selects blind Top-1 supported formula from `fh_df` (fallback `fallback_formulas[qid]`
        when `fh_df` has no valid candidate for `qid`).
      - If `split_mode != "top1_only"` and a valid Top-2 formula exists with `p_top1 < p_top1_split`
        (default `0.75`) AND `p_top2 >= p_top2_min` (default `0.10`), schedules BOTH Top-1 and Top-2:
          - `split_mode="iso"`: `draws // 2` on Top-1 + `draws - draws // 2` on Top-2 (0% extra time!)
          - `split_mode="expand"`: `draws` on Top-1 + `draws // 2` on Top-2.
    """
    c = cfg if cfg is not None else BlindFormulaPlanConfig()
    if c.split_mode not in ("iso", "expand", "top1_only"):
        raise ValueError(f"Unsupported split_mode={c.split_mode!r}; expected 'iso', 'expand', or 'top1_only'")

    by_q: dict[int, list[tuple[int, str, float, float]]] = {}
    if not fh_df.is_empty():
        sub = fh_df.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("formula").cast(pl.String),
            pl.col("fh_rank").cast(pl.Int32),
            pl.col("fh_prob").cast(pl.Float64),
            pl.col("fh_logp").cast(pl.Float64),
        ).sort(["qid", "fh_rank", "fh_logp"], descending=[False, False, True])
        for q, fm, rk, pr, lp in sub.iter_rows():
            by_q.setdefault(int(q), []).append((int(rk), str(fm), float(pr), float(lp)))

    targets: list[BlindFormulaTarget] = []
    n_fh = 0
    n_fallback = 0
    n_split = 0
    n_skipped = 0
    draws = max(1, int(c.draws_per_temp))
    half_hi = max(1, draws // 2)
    half_lo = max(1, draws - half_hi)

    for q_raw in qids:
        q = int(q_raw)
        valid_cands: list[tuple[str, np.ndarray, int, float, float]] = []
        seen_f: set[str] = set()
        for rk, fm, pr, lp in by_q.get(q, []):
            if fm in seen_f:
                continue
            cnts = formula_to_counts_array(fm)
            if cnts is not None:
                seen_f.add(fm)
                valid_cands.append((fm, cnts, rk, pr, lp))
            if len(valid_cands) >= 2:
                break

        if not valid_cands:
            fb_fm = fallback_formulas.get(q) if fallback_formulas is not None else None
            cnts = formula_to_counts_array(fb_fm)
            if cnts is not None and fb_fm is not None:
                targets.append(
                    BlindFormulaTarget(
                        qid=q,
                        formula=str(fb_fm),
                        counts=cnts,
                        fh_rank=0,
                        fh_prob=float("nan"),
                        fh_logp=float("nan"),
                        draws_per_temp=draws,
                        is_split=False,
                    )
                )
                n_fallback += 1
            else:
                n_skipped += 1
            continue

        n_fh += 1
        f1, c1, _rk1, p1, lp1 = valid_cands[0]
        do_split = (
            c.split_mode != "top1_only"
            and len(valid_cands) >= 2
            and (p1 < float(c.p_top1_split))
            and (valid_cands[1][3] >= float(c.p_top2_min))
        )
        if do_split:
            f2, c2, _rk2, p2, lp2 = valid_cands[1]
            d1 = half_hi if c.split_mode == "iso" else draws
            d2 = half_lo if c.split_mode == "iso" else half_hi
            targets.append(
                BlindFormulaTarget(
                    qid=q, formula=f1, counts=c1, fh_rank=1, fh_prob=p1, fh_logp=lp1, draws_per_temp=d1, is_split=True
                )
            )
            targets.append(
                BlindFormulaTarget(
                    qid=q, formula=f2, counts=c2, fh_rank=2, fh_prob=p2, fh_logp=lp2, draws_per_temp=d2, is_split=True
                )
            )
            n_split += 1
        else:
            targets.append(
                BlindFormulaTarget(
                    qid=q, formula=f1, counts=c1, fh_rank=1, fh_prob=p1, fh_logp=lp1, draws_per_temp=draws, is_split=False
                )
            )

    stats = {
        "n_queries": len(qids),
        "n_targets": len(targets),
        "n_from_fh": n_fh,
        "n_from_fallback": n_fallback,
        "n_split_2formula": n_split,
        "split_frac": round(n_split / max(1, len(qids)), 4),
        "n_skipped": n_skipped,
        "split_mode": c.split_mode,
        "total_draws_per_temp": int(sum(t.draws_per_temp for t in targets)),
    }
    return targets, stats


@torch.no_grad()
def retrieve_specgen_v4_donors_blind(
    q_embs: np.ndarray,
    target_formulas: np.ndarray,
    donor_store: SpecEmbedDonorStore,
    *,
    k_retrieve: int = 4,
    pool_k: int = 64,
    formula_w: float = 0.35,
    exclude_keys: set[str] | None = None,
    per_row_exclude_keys: Sequence[str | None] | None = None,
    flash_donor_lists: Sequence[Sequence[int]] | None = None,
    device: torch.device | None = None,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strictly blind GPU FP16 `SpecEmbed-ANN v2` donor retrieval + blind-formula `heavy_formula_dice` rerank.

    ZERO oracle formula leakage: `target_formulas` must be strictly blind predicted formulas.
    Enforces hard zero-leakage exclusion for both global `exclude_keys` and `per_row_exclude_keys`.
    """
    t0 = time.monotonic()
    n = int(len(q_embs))
    k = max(1, int(k_retrieve))
    if n == 0:
        return np.zeros((0, k), dtype=np.int32), np.zeros((0, k), dtype=np.float32), {
            "n_targets": 0,
            "donor_leaks": 0,
            "wall_s": 0.0,
        }

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    donor_keys = donor_store.donor_keys
    key_to_idx: dict[str, int] | None = None
    global_excl_idx = np.empty(0, dtype=np.int64)
    if exclude_keys:
        key_to_idx = {key: i for i, key in enumerate(donor_keys)}
        global_excl_idx = np.asarray(
            sorted(key_to_idx[ek] for ek in exclude_keys if ek in key_to_idx), dtype=np.int64
        )
    row_excl_idx: np.ndarray | None = None
    if per_row_exclude_keys is not None:
        if len(per_row_exclude_keys) != n:
            raise ValueError(f"per_row_exclude_keys length {len(per_row_exclude_keys)} != {n}")
        if key_to_idx is None:
            key_to_idx = {key: i for i, key in enumerate(donor_keys)}
        row_excl_idx = np.asarray(
            [key_to_idx.get(ek, -1) if ek else -1 for ek in per_row_exclude_keys], dtype=np.int64
        )

    use_fp16 = dev.type == "cuda"
    d_dtype = torch.float16 if use_fp16 else torch.float32
    d_emb_t = torch.from_numpy(np.asarray(donor_store.donor_emb)).to(device=dev, dtype=d_dtype).T.contiguous()
    d_heavy = torch.from_numpy(np.asarray(donor_store.donor_formula)[:, _HEAVY_COLS].astype(np.float32)).to(dev)
    q_emb_t = torch.from_numpy(np.asarray(q_embs, dtype=np.float32)).to(device=dev, dtype=d_dtype)
    q_heavy_t = torch.from_numpy(np.asarray(target_formulas, dtype=np.float32)[:, _HEAVY_COLS]).to(dev)
    global_excl_t = torch.from_numpy(global_excl_idx).to(dev, dtype=torch.long) if len(global_excl_idx) > 0 else None

    eff_pool = min(max(k, int(pool_k)), int(donor_store.n_donors))
    nb_out = np.full((n, k), -1, dtype=np.int32)
    sim_out = np.zeros((n, k), dtype=np.float32)

    for start in range(0, n, max(1, int(chunk_size))):
        stop = min(start + max(1, int(chunk_size)), n)
        sims = torch.matmul(q_emb_t[start:stop], d_emb_t)  # (C, N_d)
        if global_excl_t is not None:
            sims.index_fill_(1, global_excl_t, -1e4)
        if row_excl_idx is not None:
            s_slice = row_excl_idx[start:stop]
            has_self = np.flatnonzero(s_slice >= 0)
            if len(has_self) > 0:
                r_t = torch.from_numpy(has_self).to(dev, dtype=torch.long)
                c_t = torch.from_numpy(s_slice[has_self]).to(dev, dtype=torch.long)
                sims[r_t, c_t] = -1e4

        vals, idx = torch.topk(sims, k=eff_pool, dim=-1, largest=True, sorted=True)
        if float(formula_w) > 0.0:
            qf = q_heavy_t[start:stop].unsqueeze(1)
            df = d_heavy[idx]
            inter = torch.minimum(qf, df).sum(dim=-1)
            denom = (qf.sum(dim=-1) + df.sum(dim=-1)).clamp(min=1.0)
            f_dice = (2.0 * inter) / denom
            score = vals.float() + float(formula_w) * f_dice
            # Never rank masked (-1e4) entries ahead of valid ones
            score = torch.where(vals.float() < -1e3, torch.full_like(score, -1e9), score)
            ord_r = torch.argsort(score, dim=-1, descending=True)[:, :k]
            idx = idx.gather(1, ord_r)
            vals = vals.gather(1, ord_r)
        else:
            idx = idx[:, :k]
            vals = vals[:, :k]

        idx_np = idx.cpu().numpy().astype(np.int32)
        vals_np = vals.float().cpu().numpy()
        bad = vals_np < -1e3
        idx_np[bad] = -1
        vals_np[bad] = 0.0
        nb_out[start:stop] = idx_np
        sim_out[start:stop] = vals_np

    del d_emb_t, d_heavy, q_emb_t, q_heavy_t, global_excl_t

    # Optional interleaving with blind Flash/modcos donor lists mapped into donor_store indices
    if flash_donor_lists is not None:
        if len(flash_donor_lists) != n:
            raise ValueError(f"flash_donor_lists length {len(flash_donor_lists)} != {n}")
        global_excl_set = set(global_excl_idx.tolist())
        donor_emb_mm = donor_store.donor_emb
        merged_nb = np.full((n, k), -1, dtype=np.int32)
        merged_sim = np.zeros((n, k), dtype=np.float32)
        for i in range(n):
            self_i = int(row_excl_idx[i]) if row_excl_idx is not None else -1
            se_row = nb_out[i].tolist()
            se_srow = sim_out[i].tolist()
            fl_row = [int(d) for d in flash_donor_lists[i]]
            seen: set[int] = set()
            md: list[int] = []
            ms: list[float] = []
            qe: np.ndarray | None = None
            for j in range(max(len(se_row), len(fl_row))):
                if len(md) >= k:
                    break
                if j < len(se_row):
                    d_se = int(se_row[j])
                    if 0 <= d_se < donor_store.n_donors and d_se != self_i and d_se not in global_excl_set and d_se not in seen:
                        seen.add(d_se)
                        md.append(d_se)
                        ms.append(float(se_srow[j]))
                if len(md) >= k:
                    break
                if j < len(fl_row):
                    d_fl = int(fl_row[j])
                    if 0 <= d_fl < donor_store.n_donors and d_fl != self_i and d_fl not in global_excl_set and d_fl not in seen:
                        seen.add(d_fl)
                        if qe is None:
                            qe = np.asarray(q_embs[i], dtype=np.float32)
                        md.append(d_fl)
                        ms.append(float(np.dot(qe, np.asarray(donor_emb_mm[d_fl], dtype=np.float32))))
            if md:
                merged_nb[i, : len(md)] = md
                merged_sim[i, : len(ms)] = ms
        nb_out, sim_out = merged_nb, merged_sim

    # Hard zero-leak post-check
    leaks = 0
    if exclude_keys or per_row_exclude_keys is not None:
        excl_g = exclude_keys or set()
        for i in range(n):
            ek_i = per_row_exclude_keys[i] if per_row_exclude_keys is not None else None
            for d_id in nb_out[i].tolist():
                if d_id >= 0:
                    dk = donor_keys[int(d_id)]
                    if dk in excl_g or (ek_i is not None and dk == ek_i):
                        leaks += 1
        if leaks > 0:
            raise RuntimeError(f"SpecGen v4 blind donor retrieval leaked {leaks} excluded donor keys!")

    return nb_out, sim_out, {
        "n_targets": n,
        "k_retrieve": k,
        "pool_k": eff_pool,
        "formula_w": float(formula_w),
        "n_global_excluded": int(len(global_excl_idx)),
        "donor_leaks": leaks,
        "used_flash_interleave": bool(flash_donor_lists is not None),
        "wall_s": round(time.monotonic() - t0, 3),
    }


def _extract_candidates_from_draws(
    vocab,
    targets: Sequence[BlindFormulaTarget],
    all_ids: Sequence[np.ndarray],
    all_scores: Sequence[np.ndarray],
    all_done: Sequence[np.ndarray],
    *,
    max_per_query: int = 64,
    workers: int = 4,
    source_tag: str = "specgen_v4",
) -> tuple[pl.DataFrame, dict]:
    """Deduplicate decoded token sequences across temperatures & Top-1/Top-2 formulas into a `written` DataFrame.

    When a query has BOTH Top-1 and Top-2 blind formulas decoded (`is_split=True`), preserves balanced
    representation proportional to `fh_prob` (guaranteeing at least `max(2, max_per_query // 4)` Top-2
    candidates if valid draws exist) while ranking within each formula by `score_cond` descending.
    """
    t0 = time.monotonic()
    n_targets = len(targets)
    if n_targets == 0:
        return _empty_written_df(), {"n_queries": 0, "n_rows": 0, "valid_draw_rate": 0.0, "extract_s": 0.0}

    pad_id = vocab.pad
    bos_id = vocab.bos
    eos_id = vocab.eos
    tokens = vocab.tokens

    # Step 1: Collect unique raw SMILES per (target_idx) with best score_cond across temperatures
    per_target_best: list[dict[str, float]] = [{} for _ in range(n_targets)]
    total_draws = 0
    total_done = 0
    for ids_arr, sc_arr, dn_arr in zip(all_ids, all_scores, all_done, strict=True):
        # ids_arr: (n_targets, draws_i, L)
        for ti in range(n_targets):
            dn_row = dn_arr[ti]
            sc_row = sc_arr[ti]
            id_row = ids_arr[ti]
            total_draws += int(len(dn_row))
            ok_idx = np.flatnonzero(dn_row & np.isfinite(sc_row))
            total_done += int(len(ok_idx))
            best_d = per_target_best[ti]
            for di in ok_idx.tolist():
                sc_v = float(sc_row[di])
                seq = id_row[di]
                chars: list[str] = []
                for tok in seq.tolist():
                    if tok == eos_id:
                        break
                    if tok in (bos_id, pad_id):
                        continue
                    chars.append(tokens[tok])
                smi = "".join(chars)
                if not smi:
                    continue
                prev = best_d.get(smi)
                if prev is None or sc_v > prev:
                    best_d[smi] = sc_v

    # Step 2: Pre-trim to top-(max_per_query + 32) unique raw SMILES per target before RDKit metric_key resolution
    pre_cap = max(max_per_query + 32, 80)
    trimmed_smiles: list[list[tuple[str, float]]] = []
    all_uniq_smi: set[str] = set()
    for ti in range(n_targets):
        items = sorted(per_target_best[ti].items(), key=lambda kv: -kv[1])[:pre_cap]
        trimmed_smiles.append(items)
        for s, _ in items:
            all_uniq_smi.add(s)

    if not all_uniq_smi:
        return _empty_written_df(), {
            "n_queries": len({t.qid for t in targets}),
            "n_rows": 0,
            "valid_draw_rate": round(total_done / max(1, total_draws), 4),
            "extract_s": round(time.monotonic() - t0, 2),
        }

    km = resolve_metric_keys(sorted(all_uniq_smi), workers=workers)

    # Step 3: Deduplicate by metric_key per (qid, fh_rank), then merge Top-1 & Top-2 cleanly per qid
    by_qid: dict[int, list[tuple[BlindFormulaTarget, list[tuple[str, str, float]]]]] = {}
    for ti, tgt in enumerate(targets):
        seen_mk: dict[str, tuple[str, float]] = {}
        for smi, sc_v in trimmed_smiles[ti]:
            mk = km.get(smi, "")
            if not mk:
                continue
            prev = seen_mk.get(mk)
            if prev is None or sc_v > prev[1]:
                seen_mk[mk] = (smi, sc_v)
        ranked_mk = sorted(((mk, smi, sc_v) for mk, (smi, sc_v) in seen_mk.items()), key=lambda x: -x[2])
        by_qid.setdefault(tgt.qid, []).append((tgt, ranked_mk))

    out_rows: list[dict] = []
    for qid in sorted(by_qid):
        groups = sorted(by_qid[qid], key=lambda pair: (pair[0].fh_rank if pair[0].fh_rank > 0 else 99))
        if len(groups) == 1:
            tgt, items = groups[0]
            chosen = [(tgt, mk, smi, sc_v) for mk, smi, sc_v in items[:max_per_query]]
        else:
            # 2-formula adaptive merge: reserve proportional quota for Top-2 (at least max(2, max_per_query // 4))
            # and interleave cleanly so both k=8/16 and k=48/64 see Top-2 candidates without starving Top-1!
            t1, items1 = groups[0]
            t2, items2 = groups[1]
            p_sum = max(1e-6, t1.fh_prob + t2.fh_prob)
            q2_share = max(0.25, min(0.50, t2.fh_prob / p_sum))
            # Weighted interleave: e.g. at share=0.25 -> 3 from f1, 1 from f2; at share=0.40 -> 3 from f1, 2 from f2
            seen_q: set[str] = set()
            chosen: list[tuple[BlindFormulaTarget, str, str, float]] = []
            i1 = i2 = 0
            c1 = c2 = 0
            while len(chosen) < max_per_query and (i1 < len(items1) or i2 < len(items2)):
                need_f2 = (i2 < len(items2)) and (
                    i1 >= len(items1) or (c1 >= 2 and (c2 / max(1, c1 + c2)) < q2_share)
                )
                if need_f2:
                    mk, smi, sc_v = items2[i2]
                    i2 += 1
                    if mk not in seen_q:
                        seen_q.add(mk)
                        chosen.append((t2, mk, smi, sc_v))
                        c2 += 1
                else:
                    mk, smi, sc_v = items1[i1]
                    i1 += 1
                    if mk not in seen_q:
                        seen_q.add(mk)
                        chosen.append((t1, mk, smi, sc_v))
                        c1 += 1

        for wrk, (tgt, mk, smi, sc_v) in enumerate(chosen, start=1):
            # Proposal release rank monotonically follows wrk so select_v10_native_slate keeps exact interleave order!
            rel_score = float(1000.0 - wrk)
            out_rows.append(
                {
                    "qid": int(qid),
                    "ik14": mk[:14],
                    "metric_key": mk,
                    "smiles": smi,
                    "formula": tgt.formula,
                    "written": True,
                    "member": False,
                    "hyp": True,
                    "generated": True,
                    "release": rel_score,
                    "a": float(sc_v),
                    "w_rank": int(wrk),
                    "fh_logp": float(tgt.fh_logp),
                    "fh_prob": float(tgt.fh_prob),
                    "fh_rank": int(tgt.fh_rank),
                    "specgen_score": float(sc_v),
                    "specgen_source": source_tag,
                }
            )

    df = pl.DataFrame(out_rows) if out_rows else _empty_written_df()
    return df, {
        "n_queries": len(by_qid),
        "n_rows": df.height,
        "unique_raw_smiles": len(all_uniq_smi),
        "valid_draw_rate": round(total_done / max(1, total_draws), 4),
        "extract_s": round(time.monotonic() - t0, 2),
    }


def _empty_written_df() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "qid": pl.Int64,
            "ik14": pl.String,
            "metric_key": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "written": pl.Boolean,
            "member": pl.Boolean,
            "hyp": pl.Boolean,
            "generated": pl.Boolean,
            "release": pl.Float64,
            "a": pl.Float64,
            "w_rank": pl.Int64,
            "fh_logp": pl.Float64,
            "fh_prob": pl.Float64,
            "fh_rank": pl.Int32,
            "specgen_score": pl.Float64,
            "specgen_source": pl.String,
        }
    )


def _formula_size_order(formulas: np.ndarray) -> np.ndarray:
    heavy = formulas.sum(1) - formulas[:, ELEMENT_INDEX["H"]]
    return np.argsort(-heavy, kind="stable")


@torch.inference_mode()
def decode_specgen_v4_blind(
    model: SpecGenWriterV4,
    trunk: SpecUniTrunkWrapper | None,
    source_pack,
    donor_store: SpecEmbedDonorStore,
    targets: Sequence[BlindFormulaTarget],
    spectra_by_qid: Mapping[int, np.ndarray],
    q_emb_by_qid: Mapping[int, np.ndarray],
    *,
    cfg: SpecGenServeConfig | None = None,
    exclude_keys: set[str] | None = None,
    per_qid_exclude_key: Mapping[int, str] | None = None,
    flash_donors_by_qid: Mapping[int, Sequence[int]] | None = None,
    zero_analog: bool = False,
    workers: int = 4,
    source_tag: str = "specgen_v4",
    raw_out_dir: Path | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Run strictly blind T4 FP16 / 5090 BF16 `SpecGen v4` decoding over planned `(qid, formula)` targets.

    ZERO oracle formula leakage, ZERO donor leakage, ZERO NaNs.
    Groups targets by `draws_per_temp` so one CUDA graph (`width=256, q_batch=4`) serves both
    full 512-draw (`rounds=2`) and 2-formula split 256-draw (`rounds=1`) targets with zero recompiles.
    """
    c = cfg if cfg is not None else SpecGenServeConfig()
    n = len(targets)
    if n == 0:
        return _empty_written_df(), {
            "n_targets": 0,
            "n_queries": 0,
            "decode_s": 0.0,
            "encode_s": 0.0,
            "donor_s": 0.0,
            "peak_vram_gib": 0.0,
            "nan_count": 0,
        }

    t_all = time.monotonic()
    device = next(model.parameters()).device
    dtype = torch.float16 if (c.force_fp16 and device.type == "cuda") else inference_autocast_dtype(device, fp32=False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    formulas_np = np.stack([t.counts for t in targets], axis=0).astype(np.int16)
    spectra_list = [spectra_by_qid[t.qid] for t in targets]
    q_embs_np = np.stack(
        [
            np.asarray(q_emb_by_qid[t.qid], dtype=np.float32)
            if t.qid in q_emb_by_qid
            else np.zeros(donor_store.d_emb, dtype=np.float32)
            for t in targets
        ],
        axis=0,
    )
    per_row_excl = (
        [per_qid_exclude_key.get(t.qid) for t in targets] if per_qid_exclude_key is not None else None
    )
    fl_lists = (
        [flash_donors_by_qid.get(t.qid, ()) for t in targets] if flash_donors_by_qid is not None else None
    )

    # 1. Strictly blind donor retrieval (uses ONLY blind target_formulas!)
    nb_arr, sim_arr, donor_stats = retrieve_specgen_v4_donors_blind(
        q_embs_np,
        formulas_np,
        donor_store,
        k_retrieve=c.k_donors,
        pool_k=c.donor_pool_k,
        formula_w=c.donor_formula_w,
        exclude_keys=exclude_keys,
        per_row_exclude_keys=per_row_excl,
        flash_donor_lists=fl_lists,
        device=device,
    )

    # 2. Encode all targets ONCE into (mem_cond, mask_cond, ctx_mem, ctx_mask)
    t_enc = time.monotonic()
    counts = torch.as_tensor(formulas_np, device=device)
    heavy = model.heavy(counts).to(torch.int32)
    hydrogens = counts[:, ELEMENT_INDEX["H"]]
    fields = evidence_fields(model.config)
    has_ctx = model.config.context > 0
    mem_all, mask_all, ctx_mem_all, ctx_mask_all = [], [], [], []
    enc_bs = max(1, int(c.encode_batch))

    for a in range(0, n, enc_bs):
        z = min(a + enc_bs, n)
        part = slice(a, z)
        rows = hypothesis_rows(source_pack, model.config, spectra_list[part], formulas_np[part])
        ctx_np = fill_se_context_chunk(
            rows,
            model.config,
            formulas_np[part],
            donor_store,
            q_embs_np[part],
            nb_arr[part],
            sim_arr[part],
        )
        ev_t = {k: torch.as_tensor(rows[k], device=device) for k in fields}
        ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in _CTX_KEYS}
        if zero_analog:
            ctx_t = apply_se_donor_dropout(ctx_t, 1.0, model.config.pad)
        with cuda_autocast(device, dtype, cache_enabled=False):
            qp, pv = trunk.encode_writer_evidence(ev_t) if trunk is not None else (None, None)
            mc, mkc, cm, cmk = model.encode_v4(counts[part], ev_t, ctx_t, qp, pv)
        if not torch.isfinite(mc).all():
            raise RuntimeError(f"SpecGen v4 encode_v4 produced nonfinite memory under dtype={dtype}")
        if cm is not None and not torch.isfinite(cm).all():
            raise RuntimeError(f"SpecGen v4 encode_v4 produced nonfinite ctx_mem under dtype={dtype}")
        mem_all.append(mc.clone())
        mask_all.append(mkc.clone())
        if has_ctx and cm is not None and cmk is not None:
            ctx_mem_all.append(cm.clone())
            ctx_mask_all.append(cmk.clone())

    mem_cond = torch.cat(mem_all, 0)
    mask_cond = torch.cat(mask_all, 0)
    ctx_mem = torch.cat(ctx_mem_all, 0) if ctx_mem_all else None
    ctx_mask = torch.cat(ctx_mask_all, 0) if ctx_mask_all else None
    encode_s = time.monotonic() - t_enc

    # 3. Group targets by rounds_needed so one GuidedDecodeWorkspace CUDA graph serves all targets
    L = model.config.max_len
    width = max(1, int(c.width))
    q_batch = max(1, int(c.q_batch))
    rounds_per_target = np.asarray([-(-t.draws_per_temp // width) for t in targets], dtype=np.int32)
    max_rounds = int(rounds_per_target.max())
    max_draws = max_rounds * width

    # Order targets by (rounds_needed, -heavy_atoms) for minimal early-exit waste inside each q_batch
    heavy_np = formulas_np.sum(1) - formulas_np[:, ELEMENT_INDEX["H"]]
    uniq_rounds = sorted({int(r) for r in rounds_per_target.tolist()})
    round_groups: list[tuple[int, np.ndarray]] = []
    for r_val in uniq_rounds:
        g_idx = np.flatnonzero(rounds_per_target == r_val)
        g_ord = g_idx[np.argsort(-heavy_np[g_idx], kind="stable")]
        round_groups.append((r_val, g_ord))

    t_dec = time.monotonic()
    all_ids: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    all_done: list[np.ndarray] = []
    temp_stats: dict[str, dict] = {}
    nan_count = 0

    for temp in c.temperatures:
        t_t0 = time.monotonic()
        ids_t = np.full((n, max_draws, L), model.vocab.pad, dtype=np.uint8)
        sc_t = np.full((n, max_draws), -np.inf, dtype=np.float32)
        dn_t = np.zeros((n, max_draws), dtype=bool)

        # Build workspace once per temperature (supports both GPU CUDA-graph and CPU unit tests)
        first_idx = torch.as_tensor(round_groups[0][1][: min(q_batch, len(round_groups[0][1]))], device=device)
        if len(first_idx) < q_batch:
            first_idx = torch.cat((first_idx, first_idx[-1:].expand(q_batch - len(first_idx))), 0)

        gws = GuidedDecodeWorkspace(
            model,
            model.vocab,
            mem_cond[first_idx],
            mask_cond[first_idx],
            None,
            None,
            model.token_atoms,
            width=width,
            length=L,
            guidance=0.0,
            temperature=float(temp),
            graph_chunk=int(c.graph_chunk),
            fp32=(dtype is None),
            autocast_dtype=dtype,
            ctx_mem=ctx_mem[first_idx] if ctx_mem is not None else None,
            ctx_mask=ctx_mask[first_idx] if ctx_mask is not None else None,
            use_prior=False,
            compact_cross=(q_batch > 1),
            grouped_cross=(q_batch > 1),
            strict_smiles=c.strict_smiles,
        )
        gws.rng.manual_seed(int(c.seed))

        try:
            for r_val, g_ord in round_groups:
                g_len = len(g_ord)
                r_draws = r_val * width
                gather = torch.as_tensor(g_ord, device=device)
                for a in range(0, g_len, q_batch):
                    z = min(a + q_batch, g_len)
                    bs = z - a
                    idx = gather[a:z]
                    if bs < q_batch:
                        idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), 0)
                    gws.update_memory(
                        mem_cond[idx],
                        mask_cond[idx],
                        None,
                        None,
                        ctx_mem[idx] if ctx_mem is not None else None,
                        ctx_mask[idx] if ctx_mask is not None else None,
                    )
                    b_ids, b_sc, _b_sp, b_dn = gws.sample_rounds(
                        heavy[idx], r_val, hydrogens=hydrogens[idx]
                    )
                    ids_blk = b_ids.numpy().reshape(q_batch, r_draws, L)[:bs]
                    sc_blk = b_sc.numpy().reshape(q_batch, r_draws)[:bs]
                    dn_blk = b_dn.numpy().reshape(q_batch, r_draws)[:bs]
                    nan_count += int(np.isnan(sc_blk[dn_blk]).sum())
                    dst = g_ord[a:z]
                    ids_t[dst, :r_draws] = ids_blk
                    sc_t[dst, :r_draws] = sc_blk
                    dn_t[dst, :r_draws] = dn_blk
        finally:
            gws.close()
            del gws
            if device.type == "cuda":
                torch.cuda.empty_cache()

        t_sec = time.monotonic() - t_t0
        t_tag = f"t{int(round(temp * 100)):03d}"
        temp_stats[t_tag] = {
            "temperature": float(temp),
            "decode_s": round(t_sec, 2),
            "complete_share": round(float(dn_t.sum() / max(1, int(sum(t.draws_per_temp for t in targets)))), 4),
        }
        all_ids.append(ids_t)
        all_scores.append(sc_t)
        all_done.append(dn_t)

        if raw_out_dir is not None:
            raw_out_dir.mkdir(parents=True, exist_ok=True)
            np.savez(
                raw_out_dir / f"{source_tag}_{t_tag}.npz",
                qids=np.asarray([t.qid for t in targets], dtype=np.int64),
                fh_rank=np.asarray([t.fh_rank for t in targets], dtype=np.int32),
                fh_prob=np.asarray([t.fh_prob for t in targets], dtype=np.float32),
                formulas=np.asarray([t.formula for t in targets], dtype=object),
                ids=ids_t,
                score_cond=sc_t,
                done=dn_t,
            )

    decode_s = time.monotonic() - t_dec
    if nan_count > 0:
        raise RuntimeError(f"SpecGen v4 decode produced {nan_count} NaN scores on completed draws (dtype={dtype})")

    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    written_df, ext_stats = _extract_candidates_from_draws(
        model.vocab,
        targets,
        all_ids,
        all_scores,
        all_done,
        max_per_query=int(c.max_written_extract),
        workers=workers,
        source_tag=source_tag,
    )

    n_unique_q = len({t.qid for t in targets})
    total_s = time.monotonic() - t_all
    stats = {
        "source_tag": source_tag,
        "dtype": str(dtype),
        "n_queries": n_unique_q,
        "n_targets": n,
        "donor_stats": donor_stats,
        "encode_s": round(encode_s, 2),
        "decode_s": round(decode_s, 2),
        "ms_per_query_decode": round(1000.0 * decode_s / max(1, n_unique_q), 1),
        "extract_stats": ext_stats,
        "temps": temp_stats,
        "peak_vram_gib": peak_vram_gib,
        "nan_count": nan_count,
        "total_s": round(total_s, 2),
    }
    return written_df, stats


def inject_c3_gated_written(
    base_slate: pl.DataFrame,
    written_df: pl.DataFrame,
    gated_qids: Sequence[int],
    *,
    k_written_with_db: int = 16,
    k_written_empty_db: int = 48,
    drop_legacy_written_ungated: bool = True,
) -> tuple[pl.DataFrame, dict]:
    """Inject `SpecGen v4` `written_df` into `base_slate` ONLY on `gated_qids`, deduplicating `metric_key`.

    - On `gated_qids`: replaces legacy `v7` `written` rows with up to `k_written_with_db` (when the query
      has DB members) or `k_written_empty_db` (when the query has `0` DB members) unique `metric_key`
      candidates from `written_df` that do NOT already exist as `member`/`edit` candidates for that query.
    - On non-gated queries (`~gated`): keeps `member` and `edit` rows 100% untouched; optionally drops
      legacy `v7` `written` rows (`drop_legacy_written_ungated=True`) to eliminate legacy false steals.
    """
    gated_set = {int(q) for q in gated_qids}
    if base_slate.is_empty() and written_df.is_empty():
        return base_slate, {"n_gated": len(gated_set), "written_injected": 0, "legacy_dropped": 0}

    base = base_slate.with_columns(pl.col("qid").cast(pl.Int64))
    is_gated_row = pl.col("qid").is_in(sorted(gated_set)) if gated_set else pl.lit(False)
    is_legacy_w = pl.col("written").fill_null(False) if "written" in base.columns else pl.lit(False)

    if drop_legacy_written_ungated:
        keep_base = base.filter(~is_legacy_w)
    else:
        keep_base = base.filter(~(is_gated_row & is_legacy_w))
    legacy_dropped = base.height - keep_base.height

    if not gated_set or written_df.is_empty():
        return keep_base, {
            "n_gated": len(gated_set),
            "written_injected": 0,
            "legacy_dropped": legacy_dropped,
            "rows_out": keep_base.height,
        }

    # Count DB members per gated query so empty-DB queries get the wider k_written_empty_db budget
    has_hyp = "hyp" in keep_base.columns
    m_counts: dict[int, int] = {}
    if not keep_base.is_empty():
        m_sub = keep_base.filter(~pl.col("hyp")) if has_hyp else keep_base
        if not m_sub.is_empty():
            for q_v, cnt_v in m_sub.group_by("qid").len().iter_rows():
                m_counts[int(q_v)] = int(cnt_v)

    # Anti-join against existing (qid, metric_key) on gated queries; resolve "~<hash>" certified-singleton
    # surrogate keys to true 14-char tautomer-canonical metric_keys so written rows never duplicate DB/edit rows!
    gated_base = keep_base.filter(is_gated_row)
    if (
        not gated_base.is_empty()
        and "smiles" in gated_base.columns
        and gated_base["metric_key"].cast(pl.String).str.starts_with("~").any()
    ):
        from casmi.v8_unify.replay import resolve_metric_keys

        tilde_sub = gated_base.filter(pl.col("metric_key").cast(pl.String).str.starts_with("~"))
        tilde_sm = tilde_sub["smiles"].drop_nulls().unique().to_list()
        if tilde_sm:
            km_tilde = resolve_metric_keys(tilde_sm, {}, workers=1)
            gated_base = (
                gated_base.with_columns(pl.col("smiles").replace_strict(km_tilde, default="").alias("__mk_res"))
                .with_columns(
                    pl.when(
                        pl.col("metric_key").cast(pl.String).str.starts_with("~")
                        & (pl.col("__mk_res").str.len_bytes() > 0)
                    )
                    .then(pl.col("__mk_res"))
                    .otherwise(pl.col("metric_key").cast(pl.String))
                    .alias("metric_key")
                )
                .drop("__mk_res")
            )
    existing_mk = gated_base.select(
        pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String)
    ).unique()

    w_cand = (
        written_df.with_columns(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String))
        .filter(pl.col("qid").is_in(sorted(gated_set)))
        .join(existing_mk, on=["qid", "metric_key"], how="anti")
        .sort(["qid", "w_rank"], descending=[False, False])
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
    )

    # Apply per-query k_written cap (k_written_empty_db when m_cnt == 0, else k_written_with_db)
    cap_df = pl.DataFrame(
        {
            "qid": pl.Series(sorted(gated_set), dtype=pl.Int64),
            "__w_cap": pl.Series(
                [k_written_empty_db if m_counts.get(q, 0) == 0 else k_written_with_db for q in sorted(gated_set)],
                dtype=pl.Int64,
            ),
        }
    )
    w_sel = (
        w_cand.join(cap_df, on="qid", how="inner", maintain_order="left")
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("__w_i"))
        .filter(pl.col("__w_i") <= pl.col("__w_cap"))
        .drop("__w_cap", "__w_i")
    )

    if w_sel.is_empty():
        return keep_base, {
            "n_gated": len(gated_set),
            "written_injected": 0,
            "legacy_dropped": legacy_dropped,
            "rows_out": keep_base.height,
        }

    # Align columns cleanly to keep_base schema (preserving any extra metadata columns like fh_logp)
    if keep_base.is_empty():
        merged = w_sel
    else:
        base_cols = keep_base.columns
        base_schema = keep_base.schema
        w_aligned_exprs: list[pl.Expr] = []
        for col in base_cols:
            dt = base_schema[col]
            if col in w_sel.columns:
                w_aligned_exprs.append(pl.col(col).cast(dt) if dt != pl.Null else pl.col(col))
            elif col in ("written", "hyp", "generated"):
                w_aligned_exprs.append(pl.lit(True, dtype=dt).alias(col) if dt != pl.Null else pl.lit(True).alias(col))
            elif col in ("member", "in_library"):
                w_aligned_exprs.append(pl.lit(False, dtype=dt).alias(col) if dt != pl.Null else pl.lit(False).alias(col))
            else:
                w_aligned_exprs.append(pl.lit(None, dtype=dt).alias(col))
        w_aligned = w_sel.select(w_aligned_exprs)
        merged = pl.concat([keep_base, w_aligned], how="vertical_relaxed")

    return merged, {
        "n_gated": len(gated_set),
        "n_gated_with_written": int(w_sel["qid"].n_unique()),
        "written_injected": int(w_sel.height),
        "legacy_dropped": int(legacy_dropped),
        "rows_out": int(merged.height),
    }


def merge_c3_pass2_scores(
    pass1_scored: pl.DataFrame,
    pass2_scored_gated: pl.DataFrame,
    gated_qids: Sequence[int],
    *,
    drop_legacy_written_ungated: bool = True,
    anchor_pass1_nonwritten: bool = True,
) -> pl.DataFrame:
    """Merge freshly scored Pass-2 `SpecUni` rows for `gated_qids` with Pass-1 rows.

    Two modes:
      - `anchor_pass1_nonwritten=True` (default, recommended):
        Preserves 0.0 ULP bit-identical Pass-1 `member` and `edit` scores on ALL queries (both
        ungated AND gated!), eliminating both Pass-2 subset `global_sd` scale inflation and
        `SetTransformer` context-shift flips on tight `member`-vs-`member` ties. Only Pass-2's
        newly scored `written` rows enter for `gated_qids`: on non-empty-DB queries (`m_cnt > 0`)
        their `specuni_rag` / `specuni_norag` / `specuni_fwd` scores are affine-aligned onto
        Pass-1's per-query DB-member `(mean, std)` anchor (`mu1 + (sd1 / sd2) * (s2 - mu2)`) and
        assigned Pass-1's calibrated `specuni_p_absent`; on empty-DB queries (`m_cnt == 0`) Pass-2
        scores pass through untouched.
      - `anchor_pass1_nonwritten=False`:
        Replaces all rows on `gated_qids` with Pass-2 scores while keeping ungated queries bit-identical.
    """
    gated_set = sorted({int(q) for q in gated_qids})
    p1 = pass1_scored.with_columns(pl.col("qid").cast(pl.Int64))

    if not gated_set or pass2_scored_gated.is_empty():
        if drop_legacy_written_ungated and "written" in p1.columns:
            return p1.filter(~pl.col("written").fill_null(False))
        return p1

    p2 = pass2_scored_gated.with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(gated_set))
    if p2.is_empty():
        if drop_legacy_written_ungated and "written" in p1.columns:
            return p1.filter(~pl.col("written").fill_null(False))
        return p1

    if not anchor_pass1_nonwritten:
        ungated = p1.filter(~pl.col("qid").is_in(gated_set))
        if drop_legacy_written_ungated and "written" in ungated.columns:
            ungated = ungated.filter(~pl.col("written").fill_null(False))
        if ungated.is_empty():
            return p2
        common = [c for c in ungated.columns if c in p2.columns]
        p2_aligned = p2.select(
            [pl.col(c).cast(ungated.schema[c]) if ungated.schema[c] != pl.Null else pl.col(c) for c in common]
        )
        return pl.concat([ungated.select(common), p2_aligned], how="vertical_relaxed")

    # Pass-1-anchored merge: keep ALL Pass-1 non-written rows (plus legacy v7 on ungated if requested)
    is_p1_w = pl.col("written").fill_null(False) if "written" in p1.columns else pl.lit(False)
    if drop_legacy_written_ungated:
        base_keep = p1.filter(~is_p1_w)
    else:
        base_keep = p1.filter(~(pl.col("qid").is_in(gated_set) & is_p1_w))

    p2_w = p2.filter(pl.col("written").fill_null(False)) if "written" in p2.columns else p2.head(0)
    if p2_w.is_empty():
        return base_keep

    # Affine-align each cross-candidate score column on Pass-2 written rows to Pass-1 per-qid member (mu, sd)
    score_cols = [
        c
        for c in ("specuni_rag", "specuni_norag", "specuni_fwd", "phys_e2e_tta", "e2e_score")
        if c in p1.columns and c in p2.columns
    ]
    m1_filter = ~pl.col("hyp").fill_null(False) if "hyp" in p1.columns else pl.lit(True)
    m2_filter = ~pl.col("hyp").fill_null(False) if "hyp" in p2.columns else pl.lit(True)
    p1_m = p1.filter(m1_filter & pl.col("qid").is_in(gated_set))
    p2_m = p2.filter(m2_filter)

    w_adj = p2_w
    if score_cols and not p1_m.is_empty() and not p2_m.is_empty():
        m1_aggs = []
        m2_aggs = []
        for col in score_cols:
            c_fin = pl.col(col).cast(pl.Float64).fill_nan(None)
            m1_aggs.extend(
                [
                    c_fin.mean().alias(f"__mu1_{col}"),
                    c_fin.std().fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0).alias(f"__sd1_{col}"),
                ]
            )
            m2_aggs.extend(
                [
                    c_fin.mean().alias(f"__mu2_{col}"),
                    c_fin.std().fill_null(1.0).fill_nan(1.0).replace(0.0, 1.0).alias(f"__sd2_{col}"),
                ]
            )
        m1_stats = p1_m.group_by("qid").agg(m1_aggs)
        m2_stats = p2_m.group_by("qid").agg(m2_aggs)
        w_adj = w_adj.join(m1_stats, on="qid", how="left").join(m2_stats, on="qid", how="left")
        adj_exprs = []
        drop_cols = []
        for col in score_cols:
            mu1, sd1 = f"__mu1_{col}", f"__sd1_{col}"
            mu2, sd2 = f"__mu2_{col}", f"__sd2_{col}"
            adj_exprs.append(
                pl.when(pl.col(mu1).is_finite() & pl.col(mu2).is_finite())
                .then(pl.col(mu1) + (pl.col(sd1) / pl.col(sd2)) * (pl.col(col).cast(pl.Float64) - pl.col(mu2)))
                .otherwise(pl.col(col).cast(pl.Float64))
                .alias(col)
            )
            drop_cols.extend([mu1, sd1, mu2, sd2])
        w_adj = w_adj.with_columns(adj_exprs).drop(drop_cols)

    # Keep Pass-1 calibrated p_absent on non-empty-DB gated queries; empty-DB queries keep Pass-2 p_absent
    for pa_col in ("specuni_p_absent", "e2e_p_absent"):
        if pa_col in p1.columns and pa_col in w_adj.columns and not p1_m.is_empty():
            pa1 = p1_m.group_by("qid").agg(pl.col(pa_col).cast(pl.Float64).first().alias("__pa1"))
            w_adj = (
                w_adj.join(pa1, on="qid", how="left")
                .with_columns(pl.coalesce([pl.col("__pa1"), pl.col(pa_col).cast(pl.Float64)]).alias(pa_col))
                .drop("__pa1")
            )

    if base_keep.is_empty():
        return w_adj
    common = [c for c in base_keep.columns if c in w_adj.columns]
    w_aligned = w_adj.select(
        [pl.col(c).cast(base_keep.schema[c]) if base_keep.schema[c] != pl.Null else pl.col(c) for c in common]
    )
    return pl.concat([base_keep.select(common), w_aligned], how="vertical_relaxed")


def build_specgen_acquired_from_store(
    spectra_store,
    q_spectra: Sequence[np.ndarray],
    vocab,
    *,
    peaks: int,
) -> tuple[object, list[np.ndarray]]:
    """Build an in-memory `Acquired` pack and remapped per-query scan indices from a `SpectrumStore`.

    Self-contained production helper (zero `scripts.*` imports) for Kaggle / `run_v10_stage.py`
    blind `SpecGen v4` decoding.
    """
    from casmi.aligned.pack import Acquired

    non_empty = [np.asarray(s, dtype=np.int64) for s in q_spectra if len(s)]
    flat = np.unique(np.concatenate(non_empty)) if non_empty else np.zeros(0, dtype=np.int64)
    valid = flat[spectra_store.adduct_id[flat] >= 0] if len(flat) else np.zeros(0, dtype=np.int64)
    remap = np.full(len(spectra_store), -1, dtype=np.int64)
    if len(valid):
        remap[valid] = np.arange(len(valid), dtype=np.int64)
    mapped: list[np.ndarray] = []
    for s in q_spectra:
        arr = np.asarray(s, dtype=np.int64)
        if len(arr) == 0:
            mapped.append(np.zeros(0, dtype=np.int64))
        else:
            r = remap[arr]
            mapped.append(r[r >= 0])
    return Acquired.of(spectra_store, valid, vocab, peaks=int(peaks)), mapped


def project_kaggle_2xt4_minutes(
    ms_per_query_5090: float,
    n_queries: int,
    *,
    gate_frac: float = 1.0,
    t4_scale: float = 2.5,
) -> float:
    """Project Kaggle `2xT4` wall time (minutes) from RTX 5090 `ms/query` (`2.5x–3.0x` sharded scaling)."""
    eff_q = float(n_queries) * float(gate_frac)
    return round((eff_q * (float(ms_per_query_5090) / 1000.0) * float(t4_scale)) / 60.0, 2)


def load_specgen_v4_bundle(
    repo_root: Path,
    device: torch.device,
    *,
    ckpt_path: Path | None = None,
    donor_store_path: Path | None = None,
    specuni_ckpt_path: Path | None = None,
) -> tuple[SpecGenWriterV4, SpecUniTrunkWrapper, SpecEmbedDonorStore, dict]:
    """Load promoted `SpecGen v4` (`runs/specgen/v4_analog_maxrl/best.pt`), frozen `SpecUni` trunk, and donor store."""
    root = Path(repo_root)
    ckpt = check_unsealed(ckpt_path if ckpt_path is not None else (root / DEFAULT_SPECGEN_V4_CKPT))
    model, state = SpecGenWriterV4.from_checkpoint(ckpt, device=device)
    model.eval()

    ds_p = donor_store_path if donor_store_path is not None else (root / DEFAULT_SPECGEN_V4_DONOR_STORE)
    if not ds_p.is_dir():
        saved_ds = state.get("donor_store")
        ds_p = Path(saved_ds) if saved_ds else ds_p
        if not ds_p.is_absolute():
            ds_p = root / ds_p
    donor_store = SpecEmbedDonorStore(check_unsealed(ds_p))

    su_p = specuni_ckpt_path if specuni_ckpt_path is not None else (root / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK)
    if not su_p.is_file():
        saved_su = state.get("specuni_ckpt")
        su_p = Path(saved_su) if saved_su else su_p
        if not su_p.is_absolute():
            su_p = root / su_p
    trunk = SpecUniTrunkWrapper(check_unsealed(su_p)).to(device).eval()

    meta = {
        "ckpt": str(ckpt),
        "donor_store": str(ds_p),
        "specuni_trunk": str(su_p),
        "step": int(state.get("step", 0)),
        "d_specuni": int(state.get("d_specuni", 384)),
        "d_se": int(state.get("d_se", 256)),
        "n_donors": int(donor_store.n_donors),
    }
    gc.collect()
    return model, trunk, donor_store, meta
