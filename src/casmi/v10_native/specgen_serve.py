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
import hashlib
import json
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
    SPECGEN_DONOR_STORE_INFER_FILES as SPECGEN_DONOR_STORE_INFER_FILES,
)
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
DEFAULT_ISOREFINE_V2_CKPT: str = "runs/isorefine/v2_cotrain_ls0/best.pt"
DEFAULT_MODULAR_NP_RETRIEVER_CKPT: str = "runs/modular_np/donor_retriever_v1/best.pt"
MODULAR_NP_DONOR_BANK_FILES: tuple[str, ...] = (
    "embeddings_fp16.npy",
    "keys.npy",
    "masses.npy",
    "role_masks.npy",
)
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


def _file_sha256(path: Path) -> str:
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def inspect_specembed_checkpoint_meta(ckpt_path: Path) -> dict[str, object]:
    """Read lightweight metadata (`arch`, `d_model`, `params`, `ckpt_sha256`) from a SpecEmbed checkpoint."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"SpecEmbed checkpoint not found: {p}")
    sha = _file_sha256(p)
    try:
        ck = torch.load(p, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ValueError(f"Failed to read SpecEmbed checkpoint metadata from {p}: {exc}") from exc
    if not isinstance(ck, Mapping):
        raise ValueError(f"SpecEmbed checkpoint {p} is not a mapping (got {type(ck).__name__})")
    arch = str(ck.get("arch", "specembed_ann_v1"))
    cfg = ck.get("cfg") or {}
    d_model = int(cfg["d_model"]) if isinstance(cfg, Mapping) and "d_model" in cfg else None
    max_peaks = int(cfg["max_peaks"]) if isinstance(cfg, Mapping) and "max_peaks" in cfg else None
    sd = ck.get("state_dict") if "state_dict" in ck else ck.get("model")
    params: int | None = None
    if isinstance(sd, Mapping) and len(sd) > 0:
        params = int(sum(int(v.numel()) for v in sd.values() if isinstance(v, torch.Tensor)))
    elif "n_params" in ck:
        params = int(ck["n_params"])
    return {
        "arch": arch,
        "ckpt": str(p),
        "ckpt_sha256": sha,
        "params": params,
        "d_model": d_model,
        "max_peaks": max_peaks,
    }


def _read_recorded_cache_sha256(cache_meta_path: Path) -> str | None:
    """Extract the recorded encoder checkpoint SHA-256 digest from a SpecEmbed cache `meta.json`."""
    if not cache_meta_path.is_file():
        return None
    try:
        cm = json.loads(cache_meta_path.read_text())
    except Exception:
        return None
    if not isinstance(cm, Mapping):
        return None
    ckpt_dig = cm.get("ckpt_digest")
    if isinstance(ckpt_dig, Mapping) and ckpt_dig.get("sha256"):
        return str(ckpt_dig["sha256"])
    if cm.get("se_ckpt_sha256"):
        return str(cm["se_ckpt_sha256"])
    if cm.get("ckpt_sha256"):
        return str(cm["ckpt_sha256"])
    cm_model = cm.get("model")
    if isinstance(cm_model, Mapping) and cm_model.get("ckpt_sha256"):
        return str(cm_model["ckpt_sha256"])
    return None


def validate_specgen_specembed_compatibility(
    donor_meta: Mapping[str, object],
    *,
    se_ckpt_path: Path | None = None,
    se_model_meta: Mapping[str, object] | None = None,
    expected_sha256: str | None = None,
    required_arch: str | None = None,
) -> dict[str, object]:
    """Fail fast if a SpecEmbed encoder checkpoint does not match a SpecGen v4 `SpecEmbedDonorStore`.

    Prevents silent mixing of 256-d `specembed_ann_v1` query embeddings with `specembed_ann_v2` donors
    or mismatched checkpoint weights (checked via `arch`, `d_model`, `params`, and SHA-256 digest).
    Always fails CLOSED if the donor bank lacks a recorded source embedding cache encoder SHA-256 digest
    (never fails open on relocated legacy banks).
    """
    dm_se = donor_meta.get("se_model") if isinstance(donor_meta.get("se_model"), Mapping) else {}
    exp_arch = (
        str(required_arch)
        if required_arch is not None
        else (
            str(donor_meta["se_arch"])
            if donor_meta.get("se_arch")
            else (str(dm_se["arch"]) if dm_se.get("arch") else "specembed_ann_v2")
        )
    )
    exp_d_emb_raw = donor_meta.get("d_emb", dm_se.get("d_model"))
    exp_d_emb = int(exp_d_emb_raw) if exp_d_emb_raw is not None else None
    exp_params_raw = dm_se.get("params")
    exp_params = int(exp_params_raw) if exp_params_raw is not None and int(exp_params_raw) > 0 else None

    cache_sha: str | None = None
    if donor_meta.get("se_cache_ckpt_sha256"):
        cache_sha = str(donor_meta["se_cache_ckpt_sha256"])
    elif donor_meta.get("se_cache"):
        cache_sha = _read_recorded_cache_sha256(Path(str(donor_meta["se_cache"])) / "meta.json")

    recorded_sha: str | None = None
    if donor_meta.get("se_ckpt_sha256"):
        recorded_sha = str(donor_meta["se_ckpt_sha256"])
    elif dm_se.get("ckpt_sha256"):
        recorded_sha = str(dm_se["ckpt_sha256"])

    if recorded_sha is not None and cache_sha is not None and recorded_sha != cache_sha:
        raise ValueError(
            f"SpecGen v4 donor store internal digest mismatch: se_ckpt_sha256={recorded_sha[:16]}... "
            f"!= source se_cache recorded encoder sha256={cache_sha[:16]}..."
        )

    donor_sha: str | None = recorded_sha if recorded_sha is not None else cache_sha
    if not donor_sha:
        raise ValueError(
            "SpecGen v4 donor store metadata is missing a recorded SpecEmbed encoder SHA-256 digest "
            "(`se_ckpt_sha256` / `se_cache_ckpt_sha256` / reachable `se_cache/meta.json` `ckpt_digest.sha256`); "
            "refusing to fail open on unverified or relocated legacy donor embeddings."
        )
    if expected_sha256 and str(expected_sha256) != donor_sha:
        raise ValueError(
            f"SpecGen v4 donor store recorded sha256={donor_sha[:16]}... "
            f"does not match expected_sha256={str(expected_sha256)[:16]}..."
        )
    exp_sha = donor_sha

    obs: dict[str, object]
    if se_model_meta is not None:
        obs = dict(se_model_meta)
        if not obs.get("ckpt_sha256") and se_ckpt_path is not None and Path(se_ckpt_path).is_file():
            obs["ckpt_sha256"] = _file_sha256(Path(se_ckpt_path))
        elif not obs.get("ckpt_sha256") and obs.get("ckpt") and Path(str(obs["ckpt"])).is_file():
            obs["ckpt_sha256"] = _file_sha256(Path(str(obs["ckpt"])))
    elif se_ckpt_path is not None:
        obs = inspect_specembed_checkpoint_meta(Path(se_ckpt_path))
    else:
        raise ValueError("validate_specgen_specembed_compatibility requires se_ckpt_path or se_model_meta")

    obs_arch = str(obs.get("arch", ""))
    if obs_arch != exp_arch:
        raise ValueError(
            f"SpecGen v4 SpecEmbed architecture mismatch: donor store requires {exp_arch!r}, "
            f"got {obs_arch!r} (ckpt={obs.get('ckpt') or se_ckpt_path}). "
            "Pair --specgen-v4-donor-store with --specembed-v2 or --specgen-v4-specembed-ckpt!"
        )

    obs_d_model = int(obs["d_model"]) if obs.get("d_model") is not None else None
    if exp_d_emb is not None and obs_d_model is not None and obs_d_model != exp_d_emb:
        raise ValueError(
            f"SpecGen v4 SpecEmbed embedding dim mismatch: donor store d_emb={exp_d_emb}, "
            f"got encoder d_model={obs_d_model}"
        )

    obs_params = int(obs["params"]) if obs.get("params") is not None and int(obs["params"]) > 0 else None
    if exp_params is not None and obs_params is not None and obs_params != exp_params:
        raise ValueError(
            f"SpecGen v4 SpecEmbed parameter count mismatch: donor store expects {exp_params}, "
            f"got {obs_params} (ckpt={obs.get('ckpt') or se_ckpt_path})"
        )

    obs_sha = str(obs["ckpt_sha256"]) if obs.get("ckpt_sha256") else None
    if obs_sha is None:
        raise ValueError(
            f"SpecGen v4 donor store requires SpecEmbed checkpoint sha256={exp_sha[:16]}..., "
            "but no checkpoint hash was provided"
        )
    if obs_sha != exp_sha:
        raise ValueError(
            f"SpecGen v4 SpecEmbed checkpoint SHA-256 mismatch: donor store expects {exp_sha[:16]}..., "
            f"got {obs_sha[:16]}... (ckpt={obs.get('ckpt') or se_ckpt_path})"
        )

    return {
        "arch": obs_arch,
        "d_model": obs_d_model if obs_d_model is not None else exp_d_emb,
        "params": obs_params,
        "ckpt_sha256": obs_sha,
        "expected_sha256": exp_sha,
    }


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
    min_db_prob: float = 0.25
    c1_exclude_prob: float = 0.80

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
    pi_col: str | None = None,
    db_prob_col: str | None = None,
    c1_prob_col: str | None = None,
) -> tuple[list[int], pl.DataFrame, dict]:
    """Select the exact subset of queries to decode & inject with `SpecGen v4`.

    Deterministic, zero-oracle, shift-aware:
      - Always selects queries with `0` DB members (`m_cnt == 0`) when `cfg.always_empty_db=True`.
      - Computes composite `c3_score = -m1_su - w_margin * clip(m1_su - m2_su, 0, margin_clip) + w_pabs * (p_absent - 0.5)`
        using `max(pabs_col, pi_col)` when `pi_col` (e.g. `pi_slate`) is present alongside `pabs_col`.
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

    use_rag_free_db = False
    if not scored_slate.is_empty():
        sl = scored_slate.with_columns(pl.col("qid").cast(pl.Int64))
        has_hyp = "hyp" in sl.columns
        members = sl.filter(~pl.col("hyp")) if has_hyp else sl
        has_score_col = score_col in members.columns
        m_stats = (
            members.group_by("qid")
            .agg(
                m_cnt=pl.len().cast(pl.Int64),
                m1_su=(
                    pl.col(score_col).cast(pl.Float64).fill_nan(None).sort(descending=True, nulls_last=True).first()
                    if has_score_col
                    else pl.lit(None, dtype=pl.Float64)
                ),
                m2_su=(
                    pl.col(score_col).cast(pl.Float64).fill_nan(None).sort(descending=True, nulls_last=True).slice(1, 1).first()
                    if has_score_col
                    else pl.lit(None, dtype=pl.Float64)
                ),
            )
            if not members.is_empty()
            else pl.DataFrame(schema={"qid": pl.Int64, "m_cnt": pl.Int64, "m1_su": pl.Float64, "m2_su": pl.Float64})
        )
        has_pabs = pabs_col in sl.columns
        has_pi = bool(pi_col) and (str(pi_col) in sl.columns)
        if has_pabs and has_pi:
            pa_stats = sl.group_by("qid").agg(
                p_absent=pl.max_horizontal(
                    pl.col(pabs_col).cast(pl.Float64).first().clip(0.0, 1.0),
                    pl.col(str(pi_col)).cast(pl.Float64).first().clip(0.0, 1.0),
                )
            )
        elif has_pabs:
            pa_stats = sl.group_by("qid").agg(
                p_absent=pl.col(pabs_col).cast(pl.Float64).first().clip(0.0, 1.0)
            )
        elif has_pi:
            pa_stats = sl.group_by("qid").agg(
                p_absent=pl.col(str(pi_col)).cast(pl.Float64).first().clip(0.0, 1.0)
            )
        else:
            pa_stats = pl.DataFrame(schema={"qid": pl.Int64, "p_absent": pl.Float64})
        joined = q_df.join(m_stats, on="qid", how="left").join(pa_stats, on="qid", how="left")
        if bool(db_prob_col) and str(db_prob_col) in sl.columns:
            use_rag_free_db = True
            dbp_stats = sl.group_by("qid").agg(
                __p_db=pl.col(str(db_prob_col)).cast(pl.Float64).fill_nan(None).first().clip(0.0, 1.0),
            )
            joined = joined.join(dbp_stats, on="qid", how="left")
            if bool(c1_prob_col) and str(c1_prob_col) in sl.columns:
                c1_stats = sl.group_by("qid").agg(
                    __c1_p=pl.col(str(c1_prob_col)).cast(pl.Float64).fill_nan(0.0).fill_null(0.0).max().clip(0.0, 1.0),
                )
                joined = joined.join(c1_stats, on="qid", how="left")
            elif "c1_prob" in members.columns and not members.is_empty():
                c1_stats = members.group_by("qid").agg(
                    __c1_p=pl.col("c1_prob").cast(pl.Float64).fill_nan(0.0).fill_null(0.0).max().clip(0.0, 1.0),
                )
                joined = joined.join(c1_stats, on="qid", how="left")
            else:
                joined = joined.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("__c1_p"))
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

    if use_rag_free_db:
        pdb_raw = joined["__p_db"].to_numpy().astype(np.float64)
        c1_raw = joined["__c1_p"].fill_null(0.0).to_numpy().astype(np.float64)
        pdb_eff = np.where(np.isfinite(pdb_raw), np.clip(pdb_raw, 0.0, 1.0), np.where(empty_mask, 1.0, 0.0))
        c1_eff = np.where(np.isfinite(c1_raw), np.clip(c1_raw, 0.0, 1.0), 0.0)
        c3_score = np.where(empty_mask, 1e6, pdb_eff)
    else:
        pdb_eff = None
        c1_eff = None
        c3_score = (
            -m1_eff
            - float(c.w_margin) * np.clip(margin, 0.0, float(c.margin_clip))
            + float(c.w_pabs) * (pa_eff - 0.5)
        )
        c3_score = np.where(empty_mask, 1e6, c3_score)

    n_total = len(q_universe)
    is_gated = np.zeros(n_total, dtype=bool)
    reasons = ["none"] * n_total
    n_c1_excluded = 0

    if not c.enabled:
        is_gated[:] = True
        reasons = ["ungated_all"] * n_total
    else:
        if c.always_empty_db:
            for i in np.flatnonzero(empty_mask).tolist():
                is_gated[i] = True
                reasons[i] = "empty_db"

        if use_rag_free_db and pdb_eff is not None and c1_eff is not None:
            c1_excl_mask = (~empty_mask) & (c1_eff >= float(c.c1_exclude_prob))
            n_c1_excluded = int(c1_excl_mask.sum())
            for i in np.flatnonzero(c1_excl_mask).tolist():
                reasons[i] = "c1_excluded"
            elig = (~empty_mask) & (~c1_excl_mask) & (pdb_eff >= float(c.min_db_prob))
        else:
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
                if use_rag_free_db:
                    reasons[i] = "rag_free_db"
                else:
                    tags: list[str] = []
                    if c3_score[i] >= float(c.min_c3_score):
                        tags.append("c3_score")
                    if pa_eff[i] >= float(c.high_p_absent):
                        tags.append("p_absent")
                    if m1_eff[i] <= float(c.low_m1_su):
                        tags.append("low_m1")
                    reasons[i] = "+".join(tags) if tags else "c3_score"

    gate_cols: dict[str, pl.Series] = {
        "qid": pl.Series(q_universe, dtype=pl.Int64),
        "m_cnt": pl.Series(m_cnt, dtype=pl.Int64),
        "m1_su": pl.Series(m1_eff, dtype=pl.Float64),
        "m2_su": pl.Series(m2_eff, dtype=pl.Float64),
        "margin_su": pl.Series(margin, dtype=pl.Float64),
        "p_absent": pl.Series(pdb_eff if (use_rag_free_db and pdb_eff is not None) else pa_eff, dtype=pl.Float64),
        "c3_score": pl.Series(c3_score, dtype=pl.Float64),
        "is_gated": pl.Series(is_gated, dtype=pl.Boolean),
        "gate_reason": pl.Series(reasons, dtype=pl.String),
    }
    if use_rag_free_db and pdb_eff is not None and c1_eff is not None:
        gate_cols["p_absent_db"] = pl.Series(pdb_eff, dtype=pl.Float64)
        gate_cols["c1_m1_prob"] = pl.Series(c1_eff, dtype=pl.Float64)
    gate_df = pl.DataFrame(gate_cols)
    gated_qids = [q_universe[i] for i in range(n_total) if bool(is_gated[i])]
    stats = {
        "enabled": bool(c.enabled),
        "gate_mode": "rag_free_db" if use_rag_free_db else "legacy_su",
        "n_total": int(n_total),
        "n_gated": int(len(gated_qids)),
        "n_empty_db": int(empty_mask.sum()),
        "n_nonempty_gated": int(len(gated_qids) - int((is_gated & empty_mask).sum())),
        "n_c1_excluded": int(n_c1_excluded),
        "gate_frac": round(len(gated_qids) / max(1, n_total), 4),
    }
    if use_rag_free_db:
        stats["min_db_prob"] = float(c.min_db_prob)
        stats["c1_exclude_prob"] = float(c.c1_exclude_prob)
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


def _normalize_row_exclude_keys(
    item: str | set[str] | frozenset[str] | Sequence[str] | None,
) -> frozenset[str]:
    if item is None:
        return frozenset()
    if isinstance(item, str):
        s = item.strip()
        return frozenset({s, s[:14]}) if s else frozenset()
    out: set[str] = set()
    for k in item:
        if k:
            ks = str(k).strip()
            if ks:
                out.add(ks)
                out.add(ks[:14])
    return frozenset(out)


@torch.no_grad()
def retrieve_specgen_v4_donors_blind(
    q_embs: np.ndarray,
    target_formulas: np.ndarray,
    donor_store: SpecEmbedDonorStore,
    *,
    k_retrieve: int = 4,
    pool_k: int = 64,
    formula_w: float = 0.35,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_row_exclude_keys: Sequence[str | set[str] | frozenset[str] | Sequence[str] | None] | None = None,
    flash_donor_lists: Sequence[Sequence[int]] | None = None,
    device: torch.device | None = None,
    chunk_size: int = 256,
    se_model_meta: Mapping[str, object] | None = None,
    se_ckpt_path: Path | None = None,
    expected_se_sha256: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strictly blind GPU FP16 `SpecEmbed-ANN v2` donor retrieval + blind-formula `heavy_formula_dice` rerank.

    ZERO oracle formula leakage: `target_formulas` must be strictly blind predicted formulas.
    Enforces hard zero-leakage exclusion for both global `exclude_keys` and `per_row_exclude_keys`.
    """
    t0 = time.monotonic()
    if se_model_meta is not None or se_ckpt_path is not None or expected_se_sha256 is not None:
        donor_meta = getattr(donor_store, "meta", None)
        if not isinstance(donor_meta, Mapping):
            donor_meta = {"d_emb": int(donor_store.d_emb)}
        validate_specgen_specembed_compatibility(
            donor_meta,
            se_ckpt_path=se_ckpt_path,
            se_model_meta=se_model_meta,
            expected_sha256=expected_se_sha256,
        )
    n = int(len(q_embs))
    k = max(1, int(k_retrieve))
    if n == 0:
        return np.zeros((0, k), dtype=np.int32), np.zeros((0, k), dtype=np.float32), {
            "n_targets": 0,
            "donor_leaks": 0,
            "wall_s": 0.0,
        }
    q_embs_arr = np.asarray(q_embs, dtype=np.float32)
    if q_embs_arr.ndim != 2 or int(q_embs_arr.shape[1]) != int(donor_store.d_emb):
        raise ValueError(
            f"SpecGen v4 query embedding shape mismatch: got {tuple(q_embs_arr.shape)}, "
            f"expected (N, {int(donor_store.d_emb)})"
        )

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    donor_keys = donor_store.donor_keys
    key_to_idxs: dict[str, list[int]] | None = None
    excl_g_norm = _normalize_row_exclude_keys(exclude_keys)
    global_excl_idx = np.empty(0, dtype=np.int64)
    if excl_g_norm or per_row_exclude_keys is not None:
        key_to_idxs = {}
        for i, key in enumerate(donor_keys):
            ks = str(key)
            key_to_idxs.setdefault(ks, []).append(i)
            k14 = ks[:14]
            if k14 != ks:
                key_to_idxs.setdefault(k14, []).append(i)
    if excl_g_norm and key_to_idxs is not None:
        g_set: set[int] = set()
        for ek in excl_g_norm:
            g_set.update(key_to_idxs.get(ek, ()))
        global_excl_idx = np.asarray(sorted(g_set), dtype=np.int64)
    row_excl_key_sets: list[frozenset[str]] | None = None
    row_excl_idx_sets: list[frozenset[int]] | None = None
    if per_row_exclude_keys is not None:
        if len(per_row_exclude_keys) != n:
            raise ValueError(f"per_row_exclude_keys length {len(per_row_exclude_keys)} != {n}")
        assert key_to_idxs is not None
        row_excl_key_sets = [_normalize_row_exclude_keys(item) for item in per_row_exclude_keys]
        row_excl_idx_sets = []
        for kset in row_excl_key_sets:
            idxs_i: set[int] = set()
            for ek in kset:
                idxs_i.update(key_to_idxs.get(ek, ()))
            row_excl_idx_sets.append(frozenset(idxs_i))

    use_fp16 = dev.type == "cuda"
    d_dtype = torch.float16 if use_fp16 else torch.float32
    d_emb_t = torch.from_numpy(np.asarray(donor_store.donor_emb)).to(device=dev, dtype=d_dtype).T.contiguous()
    d_heavy = torch.from_numpy(np.asarray(donor_store.donor_formula)[:, _HEAVY_COLS].astype(np.float32)).to(dev)
    q_emb_t = torch.from_numpy(np.asarray(q_embs, dtype=np.float32)).to(device=dev, dtype=d_dtype)
    q_heavy_t = torch.from_numpy(np.asarray(target_formulas, dtype=np.float32)[:, _HEAVY_COLS]).to(dev)
    global_excl_t = torch.from_numpy(global_excl_idx).to(dev, dtype=torch.long) if len(global_excl_idx) > 0 else None

    eff_pool = min(max(k, int(pool_k)), int(donor_store.n_donors))
    eff_k = min(k, eff_pool)
    nb_out = np.full((n, k), -1, dtype=np.int32)
    sim_out = np.zeros((n, k), dtype=np.float32)

    if eff_k > 0:
        for start in range(0, n, max(1, int(chunk_size))):
            stop = min(start + max(1, int(chunk_size)), n)
            sims = torch.matmul(q_emb_t[start:stop], d_emb_t)  # (C, N_d)
            if global_excl_t is not None:
                sims.index_fill_(1, global_excl_t, -1e4)
            if row_excl_idx_sets is not None:
                r_coords: list[int] = []
                c_coords: list[int] = []
                for local_r, global_r in enumerate(range(start, stop)):
                    ex_cols = row_excl_idx_sets[global_r]
                    if ex_cols:
                        for c_idx in ex_cols:
                            r_coords.append(local_r)
                            c_coords.append(c_idx)
                if r_coords:
                    r_t = torch.tensor(r_coords, device=dev, dtype=torch.long)
                    c_t = torch.tensor(c_coords, device=dev, dtype=torch.long)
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
                ord_r = torch.argsort(score, dim=-1, descending=True)[:, :eff_k]
                idx = idx.gather(1, ord_r)
                vals = vals.gather(1, ord_r)
            else:
                idx = idx[:, :eff_k]
                vals = vals[:, :eff_k]

            idx_np = idx.cpu().numpy().astype(np.int32)
            vals_np = vals.float().cpu().numpy()
            bad = vals_np < -1e3
            idx_np[bad] = -1
            vals_np[bad] = 0.0
            nb_out[start:stop, :eff_k] = idx_np
            sim_out[start:stop, :eff_k] = vals_np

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
            self_set_i = row_excl_idx_sets[i] if row_excl_idx_sets is not None else frozenset()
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
                    if 0 <= d_se < donor_store.n_donors and d_se not in self_set_i and d_se not in global_excl_set and d_se not in seen:
                        seen.add(d_se)
                        md.append(d_se)
                        ms.append(float(se_srow[j]))
                if len(md) >= k:
                    break
                if j < len(fl_row):
                    d_fl = int(fl_row[j])
                    if 0 <= d_fl < donor_store.n_donors and d_fl not in self_set_i and d_fl not in global_excl_set and d_fl not in seen:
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
    if excl_g_norm or row_excl_key_sets is not None:
        for i in range(n):
            ek_set_i = row_excl_key_sets[i] if row_excl_key_sets is not None else frozenset()
            for d_id in nb_out[i].tolist():
                if d_id >= 0:
                    dk = str(donor_keys[int(d_id)])
                    dk14 = dk[:14]
                    if dk in excl_g_norm or dk14 in excl_g_norm or dk in ek_set_i or dk14 in ek_set_i:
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
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_key: Mapping[int, str | set[str] | frozenset[str] | Sequence[str]] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str] | Sequence[str] | str] | None = None,
    flash_donors_by_qid: Mapping[int, Sequence[int]] | None = None,
    zero_analog: bool = False,
    workers: int = 4,
    source_tag: str = "specgen_v4",
    raw_out_dir: Path | None = None,
    se_model_meta: Mapping[str, object] | None = None,
    se_ckpt_path: Path | None = None,
    expected_se_sha256: str | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Run strictly blind T4 FP16 / 5090 BF16 `SpecGen v4` decoding over planned `(qid, formula)` targets.

    ZERO oracle formula leakage, ZERO donor leakage, ZERO NaNs.
    Groups targets by `draws_per_temp` so one CUDA graph (`width=256, q_batch=4`) serves both
    full 512-draw (`rounds=2`) and 2-formula split 256-draw (`rounds=1`) targets with zero recompiles.
    """
    if se_model_meta is not None or se_ckpt_path is not None or expected_se_sha256 is not None:
        donor_meta = getattr(donor_store, "meta", None)
        if not isinstance(donor_meta, Mapping):
            donor_meta = {"d_emb": int(donor_store.d_emb)}
        validate_specgen_specembed_compatibility(
            donor_meta,
            se_ckpt_path=se_ckpt_path,
            se_model_meta=se_model_meta,
            expected_sha256=expected_se_sha256,
        )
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
    per_row_excl: list[frozenset[str]] | None = None
    if per_qid_exclude_key is not None or per_qid_exclude_keys is not None:
        per_row_excl = []
        for t in targets:
            s_row: set[str] = set()
            if per_qid_exclude_key is not None and t.qid in per_qid_exclude_key:
                s_row.update(_normalize_row_exclude_keys(per_qid_exclude_key[t.qid]))
            if per_qid_exclude_keys is not None and t.qid in per_qid_exclude_keys:
                s_row.update(_normalize_row_exclude_keys(per_qid_exclude_keys[t.qid]))
            per_row_excl.append(frozenset(s_row))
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
        se_model_meta=se_model_meta,
        se_ckpt_path=se_ckpt_path,
        expected_se_sha256=expected_se_sha256,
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
    full_slots: pl.DataFrame | None = None,
    promote_matched_full_slots: bool = False,
    key_map: dict[str, str] | None = None,
    workers: int = 1,
) -> tuple[pl.DataFrame, dict]:
    """Inject `SpecGen v4` `written_df` into `base_slate` ONLY on `gated_qids`, deduplicating `metric_key`.

    - On `gated_qids`: replaces legacy `v7` `written` rows with up to `k_written_with_db` (when the query
      has DB members) or `k_written_empty_db` (when the query has `0` DB members) unique `metric_key`
      candidates from `written_df` that do NOT already exist as `member`/`edit` candidates for that query
      in `base_slate` OR `full_slots` (resolved by canonical tautomer `metric_key` before Pass-2 scoring).
    - When `promote_matched_full_slots=True` (used on standalone allocation where unselected `full_slots`
      DB rows would otherwise never be scored), any unselected `full_slots` DB row matched by a generated
      tautomer's canonical `metric_key` is promoted into Pass 2 as the sole representative instead of
      dropping both.
    - On non-gated queries (`~gated`): keeps `member` and `edit` rows 100% untouched; optionally drops
      legacy `v7` `written` rows (`drop_legacy_written_ungated=True`) to eliminate legacy false steals.
    """
    gated_set = {int(q) for q in gated_qids}
    if base_slate.is_empty() and written_df.is_empty():
        return base_slate, {"n_gated": len(gated_set), "written_injected": 0, "db_promoted": 0, "legacy_dropped": 0}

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
            "db_promoted": 0,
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

    # Canonicalize metric_key against BOTH `keep_base` AND unselected `full_slots` rows on gated queries
    # BEFORE Pass-2 scoring so generated tautomers with different raw `ik14` never collide across channels!
    gated_list = sorted(gated_set)
    gated_base = keep_base.filter(is_gated_row)
    w_gated = written_df.with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(gated_list))

    gated_full: pl.DataFrame | None = None
    if full_slots is not None and not full_slots.is_empty():
        fs = full_slots.with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(gated_list))
        if not fs.is_empty() and "written" in fs.columns:
            fs = fs.filter(~pl.col("written").fill_null(False))
        if not fs.is_empty():
            gated_full = fs

    # Strip certified-singleton "~<hash>" surrogates before resolving true 14-char canonical metric_keys
    km_clean: dict[str, str] = {
        str(s): str(k)
        for s, k in (key_map or {}).items()
        if isinstance(k, str) and k and not k.startswith("~")
    }
    need_sm: set[str] = set()
    for df_part in (gated_base, gated_full, w_gated):
        if df_part is not None and not df_part.is_empty() and "smiles" in df_part.columns:
            need_sm.update(s for s in df_part["smiles"].drop_nulls().unique().to_list() if s and s not in km_clean)
    if need_sm:
        km_clean = resolve_metric_keys(sorted(need_sm), km_clean, workers=workers)
        if key_map is not None:
            for s, mk in km_clean.items():
                if mk:
                    key_map[s] = mk

    def _with_canon_mk(df_part: pl.DataFrame) -> pl.DataFrame:
        fallback_col = "metric_key" if "metric_key" in df_part.columns else "ik14"
        if "smiles" in df_part.columns and km_clean:
            return (
                df_part.with_columns(pl.col("smiles").replace_strict(km_clean, default="").alias("__mk_res"))
                .with_columns(
                    pl.when(pl.col("__mk_res").str.len_bytes() > 0)
                    .then(pl.col("__mk_res"))
                    .otherwise(pl.col(fallback_col).cast(pl.String))
                    .alias("__canon_mk")
                )
                .drop("__mk_res")
            )
        return df_part.with_columns(pl.col(fallback_col).cast(pl.String).alias("__canon_mk"))

    existing_base_canon_parts: list[pl.DataFrame] = []
    existing_base_raw_parts: list[pl.DataFrame] = []
    existing_canon_parts: list[pl.DataFrame] = []
    existing_raw_parts: list[pl.DataFrame] = []
    if not gated_base.is_empty():
        gb_c = _with_canon_mk(gated_base)
        gb_ck = gb_c.select(pl.col("qid").cast(pl.Int64), pl.col("__canon_mk").cast(pl.String))
        existing_base_canon_parts.append(gb_ck)
        existing_canon_parts.append(gb_ck)
        if "metric_key" in gb_c.columns:
            gb_rk = gb_c.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String))
            existing_base_raw_parts.append(gb_rk)
            existing_raw_parts.append(gb_rk)

    gf_c: pl.DataFrame | None = None
    if gated_full is not None and not gated_full.is_empty():
        gf_c = _with_canon_mk(gated_full)
        existing_canon_parts.append(gf_c.select(pl.col("qid").cast(pl.Int64), pl.col("__canon_mk").cast(pl.String)))
        if "metric_key" in gf_c.columns:
            existing_raw_parts.append(gf_c.select(pl.col("qid").cast(pl.Int64), pl.col("metric_key").cast(pl.String)))

    existing_base_canon = (
        pl.concat(existing_base_canon_parts, how="vertical").unique()
        if existing_base_canon_parts
        else pl.DataFrame(schema={"qid": pl.Int64, "__canon_mk": pl.String})
    )
    existing_base_raw = (
        pl.concat(existing_base_raw_parts, how="vertical").unique()
        if existing_base_raw_parts
        else pl.DataFrame(schema={"qid": pl.Int64, "metric_key": pl.String})
    )
    existing_canon = (
        pl.concat(existing_canon_parts, how="vertical").unique()
        if existing_canon_parts
        else pl.DataFrame(schema={"qid": pl.Int64, "__canon_mk": pl.String})
    )
    existing_raw = (
        pl.concat(existing_raw_parts, how="vertical").unique()
        if existing_raw_parts
        else pl.DataFrame(schema={"qid": pl.Int64, "metric_key": pl.String})
    )

    w_gated = _with_canon_mk(w_gated)
    if "metric_key" not in w_gated.columns:
        w_gated = w_gated.with_columns(pl.col("__canon_mk").alias("metric_key"))
    else:
        w_gated = w_gated.with_columns(pl.col("metric_key").cast(pl.String))

    # Promote unselected DB rows in `full_slots` that match a generated tautomer's canonical `metric_key`
    # into Pass 2 as the sole representative instead of dropping both (P2-B2).
    promoted_db = pl.DataFrame()
    if promote_matched_full_slots and gf_c is not None and not gf_c.is_empty():
        w_not_in_base = (
            w_gated.join(existing_base_canon, on=["qid", "__canon_mk"], how="anti")
            .join(existing_base_raw, on=["qid", "metric_key"], how="anti")
            .select(pl.col("qid").cast(pl.Int64), pl.col("__canon_mk").cast(pl.String))
            .unique()
        )
        if not w_not_in_base.is_empty():
            unselected_full = gf_c.join(existing_base_canon, on=["qid", "__canon_mk"], how="anti")
            if "metric_key" in unselected_full.columns:
                unselected_full = unselected_full.join(existing_base_raw, on=["qid", "metric_key"], how="anti")
            matched_full = unselected_full.join(w_not_in_base, on=["qid", "__canon_mk"], how="semi")
            if not matched_full.is_empty():
                mem_sort = (
                    pl.col("member").fill_null(False).cast(pl.Int8)
                    if "member" in matched_full.columns
                    else pl.lit(1, dtype=pl.Int8)
                )
                rel_sort = (
                    pl.when(pl.col("release").cast(pl.Float64).is_finite())
                    .then(pl.col("release").cast(pl.Float64))
                    .otherwise(None)
                    if "release" in matched_full.columns
                    else pl.lit(None, dtype=pl.Float64)
                )
                ik_sort = (
                    pl.col("ik14").cast(pl.String)
                    if "ik14" in matched_full.columns
                    else pl.lit("", dtype=pl.String)
                )
                smi_sort = (
                    pl.col("smiles").cast(pl.String)
                    if "smiles" in matched_full.columns
                    else pl.lit("", dtype=pl.String)
                )
                promoted_db = (
                    matched_full.with_columns(
                        mem_sort.alias("__p_mem"),
                        rel_sort.alias("__p_rel"),
                        ik_sort.alias("__p_ik"),
                        smi_sort.alias("__p_smi"),
                        pl.col("__canon_mk").alias("metric_key"),
                    )
                    .sort(
                        ["qid", "__canon_mk", "__p_mem", "__p_rel", "__p_ik", "__p_smi"],
                        descending=[False, False, True, True, False, False],
                        nulls_last=True,
                    )
                    .unique(["qid", "__canon_mk"], keep="first", maintain_order=True)
                    .drop("__canon_mk", "__p_mem", "__p_rel", "__p_ik", "__p_smi")
                )

    w_cand = (
        w_gated.join(existing_canon, on=["qid", "__canon_mk"], how="anti")
        .join(existing_raw, on=["qid", "metric_key"], how="anti")
        .sort(["qid", "w_rank"], descending=[False, False])
        .unique(["qid", "__canon_mk"], keep="first", maintain_order=True)
        .unique(["qid", "metric_key"], keep="first", maintain_order=True)
        .drop("__canon_mk")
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

    if w_sel.is_empty() and promoted_db.is_empty():
        return keep_base, {
            "n_gated": len(gated_set),
            "written_injected": 0,
            "db_promoted": 0,
            "legacy_dropped": legacy_dropped,
            "rows_out": keep_base.height,
        }

    def _align_to_base(src_df: pl.DataFrame, *, is_written_rows: bool) -> pl.DataFrame:
        base_cols = keep_base.columns
        base_schema = keep_base.schema
        exprs: list[pl.Expr] = []
        for col in base_cols:
            dt = base_schema[col]
            if col in src_df.columns:
                if col == "written":
                    exprs.append(
                        pl.lit(is_written_rows, dtype=dt).alias(col) if dt != pl.Null else pl.lit(is_written_rows).alias(col)
                    )
                else:
                    exprs.append(pl.col(col).cast(dt) if dt != pl.Null else pl.col(col))
            elif col == "hyp":
                if "member" in src_df.columns:
                    hyp_e = (~pl.col("member").fill_null(False)) | pl.lit(bool(is_written_rows))
                    exprs.append(hyp_e.cast(dt).alias(col) if dt != pl.Null else hyp_e.alias(col))
                else:
                    val = bool(is_written_rows)
                    exprs.append(pl.lit(val, dtype=dt).alias(col) if dt != pl.Null else pl.lit(val).alias(col))
            elif col in ("written", "generated"):
                val = bool(is_written_rows)
                exprs.append(pl.lit(val, dtype=dt).alias(col) if dt != pl.Null else pl.lit(val).alias(col))
            elif col == "member":
                val = not bool(is_written_rows)
                exprs.append(pl.lit(val, dtype=dt).alias(col) if dt != pl.Null else pl.lit(val).alias(col))
            elif col == "in_library":
                exprs.append(pl.lit(False, dtype=dt).alias(col) if dt != pl.Null else pl.lit(False).alias(col))
            else:
                exprs.append(pl.lit(None, dtype=dt).alias(col))
        return src_df.select(exprs)

    # Align columns cleanly to keep_base schema (preserving any extra metadata columns like fh_logp,
    # and never leaking stripped legacy columns like s2/s from promoted full_slots rows even when keep_base is empty!)
    has_prom = not promoted_db.is_empty()
    if keep_base.width == 0:
        parts_out = [p for p in (promoted_db, w_sel) if not p.is_empty()]
        merged = pl.concat(parts_out, how="diagonal_relaxed") if len(parts_out) > 1 else parts_out[0]
    else:
        parts_out = []
        if not keep_base.is_empty():
            kb = keep_base.with_columns(pl.lit(False, dtype=pl.Boolean).alias("specgen_db_promoted")) if has_prom else keep_base
            parts_out.append(kb)
        if has_prom:
            p_al = _align_to_base(promoted_db, is_written_rows=False).with_columns(
                pl.lit(True, dtype=pl.Boolean).alias("specgen_db_promoted")
            )
            parts_out.append(p_al)
        if not w_sel.is_empty():
            w_al = _align_to_base(w_sel, is_written_rows=True)
            if has_prom:
                w_al = w_al.with_columns(pl.lit(False, dtype=pl.Boolean).alias("specgen_db_promoted"))
            parts_out.append(w_al)
        merged = pl.concat(parts_out, how="vertical_relaxed") if len(parts_out) > 1 else parts_out[0]

    return merged, {
        "n_gated": len(gated_set),
        "n_gated_with_written": int(w_sel["qid"].n_unique()) if not w_sel.is_empty() else 0,
        "written_injected": int(w_sel.height),
        "db_promoted": int(promoted_db.height),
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
    is_p1_w = pl.col("written").fill_null(False) if "written" in p1.columns else pl.lit(False)
    if drop_legacy_written_ungated:
        base_keep = p1.filter(~is_p1_w)
    elif gated_set:
        base_keep = p1.filter(~(pl.col("qid").is_in(gated_set) & is_p1_w))
    else:
        base_keep = p1

    if not gated_set or pass2_scored_gated.is_empty():
        return base_keep

    p2 = pass2_scored_gated.with_columns(pl.col("qid").cast(pl.Int64)).filter(pl.col("qid").is_in(gated_set))
    if p2.is_empty():
        return base_keep

    if not anchor_pass1_nonwritten:
        ungated = base_keep.filter(~pl.col("qid").is_in(gated_set))
        if ungated.is_empty():
            return p2
        common = [c for c in ungated.columns if c in p2.columns]
        p2_aligned = p2.select(
            [pl.col(c).cast(ungated.schema[c]) if ungated.schema[c] != pl.Null else pl.col(c) for c in common]
        )
        return pl.concat([ungated.select(common), p2_aligned], how="vertical_relaxed")

    is_p2_w = pl.col("written").fill_null(False) if "written" in p2.columns else pl.lit(False)
    p2_w = p2.filter(is_p2_w)
    # Retain newly promoted unselected DB rows from Pass 2 (both when tagged via `specgen_db_promoted=True`
    # — including queries that had 0 non-written Pass-1 rows — and via anti-join fallback when untagged).
    p2_prom = p2.head(0)
    p2_nonw = p2.filter(~is_p2_w)
    if not p2_nonw.is_empty():
        if "specgen_db_promoted" in p2_nonw.columns:
            p2_prom = p2_nonw.filter(pl.col("specgen_db_promoted").fill_null(False))
            if not base_keep.is_empty() and not p2_prom.is_empty():
                key_c = "metric_key" if ("metric_key" in base_keep.columns and "metric_key" in p2_prom.columns) else "ik14"
                if key_c in base_keep.columns and key_c in p2_prom.columns:
                    b_keys = base_keep.select(pl.col("qid").cast(pl.Int64), pl.col(key_c).cast(pl.String)).unique()
                    p2_prom = p2_prom.with_columns(pl.col(key_c).cast(pl.String)).join(b_keys, on=["qid", key_c], how="anti")
        elif not base_keep.is_empty():
            key_c = "metric_key" if ("metric_key" in base_keep.columns and "metric_key" in p2_nonw.columns) else "ik14"
            if key_c in base_keep.columns and key_c in p2_nonw.columns:
                b_qids = base_keep.select(pl.col("qid").cast(pl.Int64)).unique()
                b_keys = base_keep.select(pl.col("qid").cast(pl.Int64), pl.col(key_c).cast(pl.String)).unique()
                p2_prom = (
                    p2_nonw.with_columns(pl.col(key_c).cast(pl.String))
                    .join(b_qids, on="qid", how="semi")
                    .join(b_keys, on=["qid", key_c], how="anti")
                )

    if p2_w.is_empty() and p2_prom.is_empty():
        return base_keep
    p2_new = pl.concat([p2_prom, p2_w], how="vertical_relaxed") if (not p2_prom.is_empty() and not p2_w.is_empty()) else (p2_w if not p2_w.is_empty() else p2_prom)

    # Affine-align each cross-candidate score column (including retained per-trunk norag arrays!)
    # on Pass-2 new rows (written + promoted DB) to Pass-1 per-qid shared-member (mu, sd).
    trunk_cols = sorted(
        (c for c in p1.columns if c.startswith("specuni_trunk_norag_") and c in p2.columns),
        key=lambda c: int(c[len("specuni_trunk_norag_") :]) if c[len("specuni_trunk_norag_") :].isdigit() else 9999,
    )
    score_cols = [
        c
        for c in ("specuni_rag", "specuni_norag", "specuni_fwd", "phys_e2e_tta", "e2e_score", *trunk_cols)
        if c in p1.columns and c in p2.columns
    ]
    m1_filter = ~pl.col("hyp").fill_null(False) if "hyp" in p1.columns else pl.lit(True)
    m2_filter = ~pl.col("hyp").fill_null(False) if "hyp" in p2.columns else pl.lit(True)
    p1_m = p1.filter(m1_filter & pl.col("qid").is_in(gated_set))
    p2_m = p2.filter(m2_filter)
    # Anchor Pass-2 member statistics strictly on members shared with Pass 1 (exclude promoted DB rows)
    if not p2_prom.is_empty() and not p1_m.is_empty() and not p2_m.is_empty():
        anc_k = "metric_key" if ("metric_key" in p1_m.columns and "metric_key" in p2_m.columns) else "ik14"
        if anc_k in p1_m.columns and anc_k in p2_m.columns:
            p1_m_keys = p1_m.select(pl.col("qid").cast(pl.Int64), pl.col(anc_k).cast(pl.String)).unique()
            p2_m_shared = p2_m.with_columns(pl.col(anc_k).cast(pl.String)).join(p1_m_keys, on=["qid", anc_k], how="semi")
            if not p2_m_shared.is_empty():
                p2_m = p2_m_shared

    w_adj = p2_new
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
        return w_adj.drop("specgen_db_promoted", strict=False)
    common = [c for c in base_keep.columns if c in w_adj.columns and c != "specgen_db_promoted"]
    w_aligned = w_adj.select(
        [pl.col(c).cast(base_keep.schema[c]) if base_keep.schema[c] != pl.Null else pl.col(c) for c in common]
    )
    return pl.concat([base_keep.select(common), w_aligned], how="vertical_relaxed")


def recompute_consensus_for_specgen_affected_queries(
    pass1_scored: pl.DataFrame,
    merged_scored: pl.DataFrame,
    ortho_cfg,
    *,
    v11_pl_config: Path | str | None = None,
) -> tuple[pl.DataFrame, dict | None]:
    """Preserve Pass-1 `phys_consensus` bit-identically on untouched queries; recompute ONLY affected queries.

    Affected queries are those whose row membership changed after SpecGen Pass-2 (rows added or legacy
    writes pruned) OR those missing finite `phys_consensus`. Automatically leverages retained
    `specuni_trunk_norag_*` columns so `v11_b4` / `v11_hybrid50` keep exact multi-trunk consensus.
    """
    from casmi.v10_native.serve import extract_per_trunk_norag_columns, fuse_v10_or_v11_consensus

    if not getattr(ortho_cfg, "enabled", False) or merged_scored.is_empty():
        return merged_scored, None

    m_df = merged_scored.with_columns(pl.col("qid").cast(pl.Int64))
    has_pc = "phys_consensus" in m_df.columns and "phys_consensus" in pass1_scored.columns

    if not has_pc or pass1_scored.is_empty():
        per_trunk = extract_per_trunk_norag_columns(m_df)
        fused, tel = fuse_v10_or_v11_consensus(
            m_df,
            ortho_cfg,
            v11_pl_config=v11_pl_config,
            per_trunk_norag=per_trunk,
        )
        return fused, {**tel, "affected_queries": int(m_df["qid"].n_unique()), "untouched_queries": 0}

    p1_df = pass1_scored.with_columns(pl.col("qid").cast(pl.Int64))
    key_col = "metric_key" if ("metric_key" in p1_df.columns and "metric_key" in m_df.columns) else "ik14"
    has_w = "written" in p1_df.columns and "written" in m_df.columns
    has_sm = "smiles" in p1_df.columns and "smiles" in m_df.columns

    def _qid_sigs(df: pl.DataFrame) -> dict[int, list[tuple[str, str, bool]]]:
        cols = [pl.col("qid").cast(pl.Int64), pl.col(key_col).cast(pl.String).fill_null("")]
        cols.append(pl.col("smiles").cast(pl.String).fill_null("") if has_sm else pl.lit("").alias("__sm"))
        cols.append(pl.col("written").fill_null(False).cast(pl.Boolean) if has_w else pl.lit(False).alias("__w"))
        out: dict[int, list[tuple[str, str, bool]]] = {}
        for q, k_v, sm_v, w_v in df.select(cols).iter_rows():
            out.setdefault(int(q), []).append((str(k_v), str(sm_v), bool(w_v)))
        for lst in out.values():
            lst.sort()
        return out

    sig_p1 = _qid_sigs(p1_df)
    sig_m = _qid_sigs(m_df)
    pc_bad_qids = set(
        m_df.filter(~pl.col("phys_consensus").cast(pl.Float64).is_finite().fill_null(False))["qid"]
        .unique()
        .to_list()
    )

    affected_qids = sorted(
        q for q, s_m in sig_m.items() if (q in pc_bad_qids) or (q not in sig_p1) or (sig_p1[q] != s_m)
    )
    untouched_qids = sorted(q for q in sig_m if q not in set(affected_qids))

    if not affected_qids:
        return m_df, {
            "preserved_pass1_all": True,
            "affected_queries": 0,
            "untouched_queries": len(untouched_qids),
            "used_per_trunk_norag": extract_per_trunk_norag_columns(m_df) is not None,
        }

    indexed = m_df.with_row_index("__row_i")
    aff_part = indexed.filter(pl.col("qid").is_in(affected_qids))
    unt_part = indexed.filter(~pl.col("qid").is_in(affected_qids))

    aff_body = aff_part.drop("__row_i")
    per_trunk_aff = extract_per_trunk_norag_columns(aff_body)
    aff_fused, cons_tel = fuse_v10_or_v11_consensus(
        aff_body,
        ortho_cfg,
        v11_pl_config=v11_pl_config,
        per_trunk_norag=per_trunk_aff,
    )
    aff_reindexed = aff_fused.with_columns(aff_part["__row_i"])

    if unt_part.is_empty():
        out_df = aff_reindexed.sort("__row_i").drop("__row_i")
    else:
        common_cols = [c for c in unt_part.columns if c in aff_reindexed.columns]
        aff_aligned = aff_reindexed.select(
            [
                pl.col(c).cast(unt_part.schema[c]) if unt_part.schema[c] != pl.Null else pl.col(c)
                for c in common_cols
            ]
        )
        out_df = pl.concat([unt_part.select(common_cols), aff_aligned], how="vertical_relaxed").sort("__row_i").drop("__row_i")

    return out_df, {
        **cons_tel,
        "preserved_pass1_all": False,
        "affected_queries": len(affected_qids),
        "untouched_queries": len(untouched_qids),
        "used_per_trunk_norag": per_trunk_aff is not None,
    }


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


def can_reuse_specgen_acquired(model_a, model_b) -> bool:
    """Return True iff two writer models (`IsoRefine v2`, `SpecGen v4`) share identical `Acquired` pack inputs."""
    cfg_a = getattr(model_a, "config", None)
    cfg_b = getattr(model_b, "config", None)
    va = getattr(model_a, "vocab", None)
    vb = getattr(model_b, "vocab", None)
    if cfg_a is None or cfg_b is None or va is None or vb is None:
        return False
    if int(cfg_a.spectra) != int(cfg_b.spectra) or int(cfg_a.peaks) != int(cfg_b.peaks):
        return False
    if va == vb:
        return True
    ta = getattr(va, "tokens", None)
    tb = getattr(vb, "tokens", None)
    return ta is not None and tb is not None and tuple(ta) == tuple(tb)


def load_specgen_v4_bundle(
    repo_root: Path,
    device: torch.device,
    *,
    ckpt_path: Path | None = None,
    donor_store_path: Path | None = None,
    specuni_ckpt_path: Path | None = None,
    preloaded_trunk: SpecUniTrunkWrapper | None = None,
    preloaded_donor_store: SpecEmbedDonorStore | None = None,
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
    donor_store = (
        preloaded_donor_store
        if preloaded_donor_store is not None
        else SpecEmbedDonorStore(check_unsealed(ds_p))
    )

    su_p = specuni_ckpt_path if specuni_ckpt_path is not None else (root / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK)
    if not su_p.is_file():
        saved_su = state.get("specuni_ckpt")
        su_p = Path(saved_su) if saved_su else su_p
        if not su_p.is_absolute():
            su_p = root / su_p
    trunk = (
        preloaded_trunk
        if preloaded_trunk is not None
        else SpecUniTrunkWrapper(check_unsealed(su_p)).to(device).eval()
    )

    meta = {
        "ckpt": str(ckpt),
        "donor_store": str(ds_p),
        "specuni_trunk": str(su_p),
        "step": int(state.get("step", 0)),
        "d_specuni": int(state.get("d_specuni", 384)),
        "d_se": int(state.get("d_se", 256)),
        "n_donors": int(donor_store.n_donors),
        "reused_trunk": bool(preloaded_trunk is not None),
        "reused_donor_store": bool(preloaded_donor_store is not None),
    }
    gc.collect()
    return model, trunk, donor_store, meta


# ---------------------------------------------------------------------------
# v13 Live Pass-2 C3 Writers: IsoRefine v2 + Modular NP v2 + Tautomer Union
# ---------------------------------------------------------------------------


_EMPTY_WRITTEN_SCHEMA: dict[str, pl.DataType] = {
    "qid": pl.Int64,
    "smiles": pl.String,
    "ik14": pl.String,
    "metric_key": pl.String,
    "formula": pl.String,
    "w_score": pl.Float64,
    "w_rank": pl.Int32,
    "fh_rank": pl.Int32,
    "fh_prob": pl.Float64,
    "fh_logp": pl.Float64,
    "source": pl.String,
    "member": pl.Boolean,
    "hyp": pl.Boolean,
    "written": pl.Boolean,
    "generated": pl.Boolean,
    "in_library": pl.Boolean,
}


@dataclass(frozen=True)
class IsoRefineServeConfig:
    """Production serving config for T4-safe pure-FP16 `IsoRefine v2` Pass-2 C3 writing."""

    temperatures: tuple[float, ...] = (1.0, 1.15)
    draws_per_temp: int = 32
    width: int = 64
    q_batch: int = 4
    encode_batch: int = 64
    graph_chunk: int = 23
    k_seeds: int = 4
    max_written_extract: int = 32
    strict_smiles: str = "constrained"
    seed: int = 0
    force_fp16: bool = True
    use_error_maps: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ModularNPServeConfig:
    """Production serving config for `Modular NP v2` (`donor_retriever_v1`) Pass-2 C3 assembly."""

    max_candidates: int = 16
    top_retriever_donors: int = 128
    top_formulas: int = 3
    formula_ppm: float = 20.0
    force_fp16: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _canonical_stereo_free_smiles(smiles: str) -> str | None:
    """Canonicalize SMILES stereo-free so heavy-atom ordering matches `IsoRefine v2` / `Atom-pLDDT`."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def load_isorefine_v2_bundle(
    repo_root: Path,
    device: torch.device,
    *,
    ckpt_path: Path | None = None,
    specuni_ckpt_path: Path | None = None,
    preloaded_trunk: SpecUniTrunkWrapper | None = None,
) -> tuple[object, SpecUniTrunkWrapper, dict]:
    """Load promoted `IsoRefine v2` (`runs/isorefine/v2_cotrain_ls0/best.pt`) and frozen `SpecUni` trunk."""
    from casmi.writer.isorefine import IsoRefineWriter

    root = Path(repo_root)
    ckpt = check_unsealed(ckpt_path if ckpt_path is not None else (root / DEFAULT_ISOREFINE_V2_CKPT))
    model, state = IsoRefineWriter.from_checkpoint(ckpt, device=device)
    model.eval()

    su_p = specuni_ckpt_path if specuni_ckpt_path is not None else (root / DEFAULT_SPECGEN_V4_SPECUNI_TRUNK)
    if not su_p.is_file():
        saved_su = state.get("specuni_ckpt")
        su_p = Path(saved_su) if saved_su else su_p
        if not su_p.is_absolute():
            su_p = root / su_p
    trunk = (
        preloaded_trunk
        if preloaded_trunk is not None
        else SpecUniTrunkWrapper(check_unsealed(su_p)).to(device).eval()
    )
    meta = {
        "ckpt": str(ckpt),
        "ckpt_sha256": _file_sha256(ckpt),
        "specuni_trunk": str(su_p),
        "step": int(state.get("step", 0)),
        "d_specuni": int(state.get("d_specuni", 384)),
        "d_se": int(state.get("d_se", 256)),
        "reused_trunk": bool(preloaded_trunk is not None),
    }
    gc.collect()
    return model, trunk, meta


def extract_isorefine_pass1_seeds(
    pass1_scored: pl.DataFrame,
    targets: Sequence[BlindFormulaTarget],
    *,
    donor_store: SpecEmbedDonorStore | None = None,
    vocab=None,
    q_emb_by_qid: Mapping[int, np.ndarray] | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str] | Sequence[str] | str] | None = None,
    k_seeds: int = 4,
    score_col: str = "specuni_rag",
    key_map: dict[str, str] | None = None,
    workers: int = 4,
) -> tuple[list[list[str]], list[list[float]], dict[int, set[str]]]:
    """Select up to `k_seeds` same-formula Pass-1 DB candidates (+ optional SpecEmbed donors) per target.

    Canonicalizes every seed stereo-free and computes canonical tautomer `metric_key`s so
    `decode_isorefine_v2_blind` guarantees `0` seed repeats and `0` V4 leaks.
    """
    km = key_map if key_map is not None else {}
    excl_global = {str(k)[:14] for k in (exclude_keys or ()) if k}
    per_q_excl_norm: dict[int, frozenset[str]] = (
        {int(q): _normalize_row_exclude_keys(v) for q, v in per_qid_exclude_keys.items()}
        if per_qid_exclude_keys
        else {}
    )
    k_cap = max(1, int(k_seeds))

    # Index Pass-1 non-written DB members grouped by (qid, formula) sorted by best available score
    by_qf: dict[tuple[int, str], list[tuple[float, str, str]]] = {}
    if not pass1_scored.is_empty():
        sl = pass1_scored.with_columns(pl.col("qid").cast(pl.Int64))
        if "written" in sl.columns:
            sl = sl.filter(~pl.col("written").fill_null(False))
        if "member" in sl.columns:
            sl = sl.filter(pl.col("member").fill_null(False))
        elif "hyp" in sl.columns:
            sl = sl.filter(~pl.col("hyp").fill_null(False))
        rank_col = next(
            (c for c in (score_col, "phys_consensus", "specuni_norag", "s2") if c in sl.columns),
            None,
        )
        if not sl.is_empty() and "smiles" in sl.columns and "formula" in sl.columns:
            cols = ["qid", "formula", "smiles"]
            if rank_col is not None:
                cols.append(rank_col)
            if "ik14" in sl.columns:
                cols.append("ik14")
            for r in sl.select(cols).iter_rows(named=True):
                smi = r.get("smiles")
                fm = r.get("formula")
                if not smi or not fm:
                    continue
                qi = int(r["qid"])
                ik_raw = str(r.get("ik14") or "")[:14]
                q_ex = per_q_excl_norm.get(qi, frozenset())
                if ik_raw and (ik_raw in excl_global or ik_raw in q_ex):
                    continue
                sc = (
                    float(r[rank_col])
                    if (rank_col is not None and r.get(rank_col) is not None and np.isfinite(r[rank_col]))
                    else 0.0
                )
                by_qf.setdefault((qi, str(fm)), []).append((sc, str(smi), ik_raw))
            for lst in by_qf.values():
                lst.sort(key=lambda x: (-x[0], x[1]))

    # Resolve canonical SMILES & metric_keys for all candidate seeds in one batch
    raw_seed_smis: list[str] = []
    for t in targets:
        for _, smi, _ in by_qf.get((int(t.qid), str(t.formula)), [])[: k_cap * 3]:
            raw_seed_smis.append(smi)

    # Optional same-formula SpecEmbed donor fallback when Pass-1 lacks k_seeds same-formula DB rows
    donor_fb_by_idx: dict[int, list[tuple[float, str, str]]] = {}
    if donor_store is not None and vocab is not None and q_emb_by_qid is not None and len(targets) > 0:
        need_idxs = [
            idx
            for idx, t in enumerate(targets)
            if len(by_qf.get((int(t.qid), str(t.formula)), ())) < k_cap and int(t.qid) in q_emb_by_qid
        ]
        if need_idxs:
            q_embs_sub = np.stack([np.asarray(q_emb_by_qid[int(targets[i].qid)], dtype=np.float32) for i in need_idxs], axis=0)
            q_f_sub = np.stack([np.asarray(targets[i].counts, dtype=np.int16) for i in need_idxs], axis=0)
            per_row_sub = [per_q_excl_norm.get(int(targets[i].qid), frozenset()) for i in need_idxs] if per_q_excl_norm else None
            nb_sub, sim_sub, _ = retrieve_specgen_v4_donors_blind(
                q_embs_sub,
                q_f_sub,
                donor_store,
                k_retrieve=max(16, k_cap * 4),
                pool_k=64,
                formula_w=0.50,
                exclude_keys=excl_global if excl_global else None,
                per_row_exclude_keys=per_row_sub,
            )
            d_keys = donor_store.donor_keys
            for row_i, orig_idx in enumerate(need_idxs):
                q_fvec = q_f_sub[row_i]
                q_ex = per_q_excl_norm.get(int(targets[orig_idx].qid), frozenset())
                fb_list: list[tuple[float, str, str]] = []
                for di, sv in zip(nb_sub[row_i].tolist(), sim_sub[row_i].tolist(), strict=True):
                    if di < 0 or di >= donor_store.n_donors:
                        continue
                    dk = str(d_keys[di])[:14]
                    if dk in excl_global or dk in q_ex:
                        continue
                    if not np.array_equal(donor_store.donor_formula[di], q_fvec):
                        continue
                    off = int(donor_store.donor_tok_off[di])
                    ln = int(donor_store.donor_len[di])
                    dsmi = vocab.decode(donor_store.donor_tok[off : off + ln])
                    if dsmi:
                        fb_list.append((float(sv), dsmi, dk))
                        raw_seed_smis.append(dsmi)
                if fb_list:
                    donor_fb_by_idx[orig_idx] = fb_list

    canon_map: dict[str, str] = {}
    for smi in set(raw_seed_smis):
        csmi = _canonical_stereo_free_smiles(smi)
        if csmi:
            canon_map[smi] = csmi

    need_mk = [csmi for csmi in set(canon_map.values()) if csmi not in km]
    if need_mk:
        km.update(resolve_metric_keys(need_mk, workers=workers))

    seed_smiles_out: list[list[str]] = []
    seed_compat_out: list[list[float]] = []
    seed_excl_by_qid: dict[int, set[str]] = {}

    for idx, t in enumerate(targets):
        qid = int(t.qid)
        excl_q = seed_excl_by_qid.setdefault(qid, set())
        q_ex = per_q_excl_norm.get(qid, frozenset())
        chosen_smis: list[str] = []
        chosen_comp: list[float] = []
        seen_mk: set[str] = set()

        combined = list(by_qf.get((qid, str(t.formula)), [])) + list(donor_fb_by_idx.get(idx, []))
        for sc, smi, ik_raw in combined:
            if len(chosen_smis) >= k_cap:
                break
            csmi = canon_map.get(smi)
            if not csmi:
                continue
            mk = str(km.get(csmi) or ik_raw or "")[:14]
            if not mk or mk in excl_global or mk in q_ex or (ik_raw and ik_raw in q_ex) or mk in seen_mk:
                continue
            seen_mk.add(mk)
            excl_q.add(mk)
            if ik_raw:
                excl_q.add(ik_raw)
            chosen_smis.append(csmi)
            # Map raw score cleanly into (0.05, 0.99) compatibility prior
            comp = float(1.0 / (1.0 + np.exp(-np.clip(sc, -6.0, 6.0))))
            chosen_comp.append(float(np.clip(comp, 0.05, 0.99)))

        seed_smiles_out.append(chosen_smis)
        seed_compat_out.append(chosen_comp)

    return seed_smiles_out, seed_compat_out, seed_excl_by_qid


def decode_isorefine_v2_blind(
    model,
    trunk: SpecUniTrunkWrapper,
    acq,
    targets: Sequence[BlindFormulaTarget],
    spectra_by_qid: Mapping[int, np.ndarray],
    seed_smiles_per_target: Sequence[Sequence[str]],
    seed_exclude_by_qid: Mapping[int, set[str]] | None = None,
    *,
    seed_p_wrong_per_target: Sequence[Sequence[np.ndarray | None]] | None = None,
    seed_compat_per_target: Sequence[Sequence[float]] | None = None,
    cfg: IsoRefineServeConfig | None = None,
    workers: int = 4,
    source_tag: str = "isorefine_v2",
    exclude_keys: set[str] | frozenset[str] | None = None,
    key_map: dict[str, str] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Run T4-safe pure-FP16 `IsoRefine v2` decoding on Pass-1-seeded C3-gated targets.

    Guarantees:
      - Pure FP16 on CUDA (`cfg.force_fp16=True`) with `0` NaNs emitted,
      - `<= cfg.max_written_extract` (`<= 32`) unique canonical `metric_key`s per query,
      - `0` seed repeats (strictly excludes `seed_exclude_by_qid` + canonical seed keys),
      - `0` V4 leaks (strictly excludes `exclude_keys`).
    """
    from casmi.writer.isorefine import fill_isorefine_context_chunk

    c = cfg if cfg is not None else IsoRefineServeConfig()
    km = key_map if key_map is not None else {}
    t0 = time.monotonic()

    if not targets:
        return pl.DataFrame(schema=_EMPTY_WRITTEN_SCHEMA), {
            "n_targets": 0,
            "n_queries": 0,
            "rows_out": 0,
            "nan_count": 0,
            "seed_repeats_dropped": 0,
            "v4_leaks_dropped": 0,
            "wall_s": 0.0,
        }

    device = next(model.parameters()).device
    vocab = model.vocab
    mcfg = model.config
    amp_dt = (
        torch.float16
        if (device.type == "cuda" and c.force_fp16)
        else (inference_autocast_dtype(device) if device.type == "cuda" else None)
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    n = len(targets)
    formulas = np.stack([np.asarray(t.counts, dtype=np.int16) for t in targets], axis=0)
    spectra_list = [np.asarray(spectra_by_qid.get(int(t.qid), ()), dtype=np.int64) for t in targets]
    ev_fields = evidence_fields(mcfg)
    ctx_keys = ("c_idx", "c_tok", "c_formula", "c_feat", "p_analog", "c_tok_err", "c_err_valid")

    pws_all: list[list[np.ndarray | None]] = (
        [[pw for pw in row] for row in seed_p_wrong_per_target]
        if seed_p_wrong_per_target is not None
        else [[None] * len(smis) for smis in seed_smiles_per_target]
    )
    comps_all: list[list[float]] | None = (
        [[float(v) for v in row] for row in seed_compat_per_target]
        if seed_compat_per_target is not None
        else None
    )
    smis_all = [[str(s) for s in row] for row in seed_smiles_per_target]

    # Sort by heavy atom count for compact CUDA-graph decode batches
    heavy_np = formulas[:, _HEAVY_COLS].sum(axis=1)
    order = np.argsort(heavy_np, kind="mergesort")
    restore = np.argsort(order)
    gather = torch.as_tensor(order, dtype=torch.long, device=device)

    counts_t = torch.as_tensor(formulas, dtype=torch.long, device=device)
    heavy_t = model.heavy(counts_t)
    hydrogens_t = counts_t[:, ELEMENT_INDEX["H"]].to(torch.int16)

    t_enc = time.monotonic()
    mem_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    cm_parts: list[torch.Tensor] = []
    cmk_parts: list[torch.Tensor] = []
    enc_bs = max(1, int(c.encode_batch))

    with torch.inference_mode():
        for a in range(0, n, enc_bs):
            z = min(a + enc_bs, n)
            rows = hypothesis_rows(acq, mcfg, spectra_list[a:z], formulas[a:z])
            ctx_np = fill_isorefine_context_chunk(
                mcfg,
                vocab,
                formulas[a:z],
                smis_all[a:z],
                pws_all[a:z],
                comps_all[a:z] if comps_all is not None else None,
                use_error_maps=bool(c.use_error_maps),
            )
            ev_t = {k: torch.as_tensor(rows[k], device=device) for k in ev_fields}
            ctx_t = {k: torch.as_tensor(ctx_np[k], device=device) for k in ctx_keys}
            if amp_dt is not None:
                with cuda_autocast(device, amp_dt, cache_enabled=False):
                    qp, pv = trunk.encode_writer_evidence(ev_t)
                    mc, mkc, cm, cmk = model.encode_v4(counts_t[a:z], ev_t, ctx_t, qp, pv)
            else:
                qp, pv = trunk.encode_writer_evidence(ev_t)
                mc, mkc, cm, cmk = model.encode_v4(counts_t[a:z], ev_t, ctx_t, qp, pv)
            mem_parts.append(mc.clone())
            mask_parts.append(mkc.clone())
            if cm is not None and cmk is not None:
                cm_parts.append(cm.clone())
                cmk_parts.append(cmk.clone())
    mem_cond = torch.cat(mem_parts, dim=0)
    mask_cond = torch.cat(mask_parts, dim=0)
    ctx_mem = torch.cat(cm_parts, dim=0) if cm_parts else None
    ctx_mask = torch.cat(cmk_parts, dim=0) if cmk_parts else None
    enc_s = time.monotonic() - t_enc

    t_dec = time.monotonic()
    q_batch = max(1, min(int(c.q_batch), n))
    width = max(1, int(c.width))
    draws_per_temp = max(1, int(c.draws_per_temp))
    rounds = max(1, (draws_per_temp + width - 1) // width)
    actual_d = rounds * width
    seq_len = int(mcfg.max_len)

    all_ids: list[np.ndarray] = []
    all_sc: list[np.ndarray] = []
    all_dn: list[np.ndarray] = []
    nan_count = 0

    with torch.inference_mode():
        for ti, temp in enumerate(c.temperatures):
            ids_t = np.empty((n, actual_d, seq_len), dtype=np.uint8)
            sc_t = np.empty((n, actual_d), dtype=np.float32)
            dn_t = np.empty((n, actual_d), dtype=bool)
            gws: GuidedDecodeWorkspace | None = None
            try:
                for a in range(0, n, q_batch):
                    z = min(a + q_batch, n)
                    bs = z - a
                    idx = gather[a:z]
                    if bs < q_batch:
                        idx = torch.cat((idx, idx[-1:].expand(q_batch - bs)), dim=0)
                    mc_b, mkc_b = mem_cond[idx], mask_cond[idx]
                    cm_b = ctx_mem[idx] if ctx_mem is not None else None
                    cmk_b = ctx_mask[idx] if ctx_mask is not None else None
                    if gws is None:
                        gws = GuidedDecodeWorkspace(
                            model,
                            vocab,
                            mc_b,
                            mkc_b,
                            None,
                            None,
                            model.token_atoms,
                            width=width,
                            length=seq_len,
                            guidance=0.0,
                            temperature=float(temp),
                            graph_chunk=int(c.graph_chunk),
                            fp32=(amp_dt is None),
                            autocast_dtype=amp_dt,
                            ctx_mem=cm_b,
                            ctx_mask=cmk_b,
                            use_prior=False,
                            compact_cross=(q_batch > 1),
                            grouped_cross=(q_batch > 1),
                            strict_smiles=str(c.strict_smiles),
                        )
                        gws.rng.manual_seed(int(c.seed) + 100 * ti)
                    else:
                        gws.update_memory(mc_b, mkc_b, None, None, cm_b, cmk_b)
                    b_ids, b_sc, _b_sp, b_dn = gws.sample_rounds(
                        heavy_t[idx], rounds, hydrogens=hydrogens_t[idx]
                    )
                    if torch.isnan(b_sc[b_dn]).any():
                        nan_count += int(torch.isnan(b_sc[b_dn]).sum().item())
                    ids_t[a:z] = b_ids.cpu().numpy().reshape(q_batch, actual_d, seq_len)[:bs]
                    sc_t[a:z] = b_sc.cpu().numpy().reshape(q_batch, actual_d)[:bs]
                    dn_t[a:z] = b_dn.cpu().numpy().reshape(q_batch, actual_d)[:bs]
            finally:
                if gws is not None:
                    gws.close()
            all_ids.append(ids_t[restore])
            all_sc.append(sc_t[restore])
            all_dn.append(dn_t[restore])

    dec_s = time.monotonic() - t_dec
    if nan_count > 0:
        raise RuntimeError(f"IsoRefine v2 decode produced {nan_count} NaN scores (dtype={amp_dt})")
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    cat_ids = np.concatenate(all_ids, axis=1)
    cat_sc = np.concatenate(all_sc, axis=1)
    cat_dn = np.concatenate(all_dn, axis=1)

    # Decode strings -> stereo-free canonical SMILES -> tautomer-canonical metric_keys
    raw_per_target: list[dict[str, float]] = []
    uniq_smis: set[str] = set()
    for i in range(n):
        best_smi: dict[str, float] = {}
        for d in range(cat_ids.shape[1]):
            if not bool(cat_dn[i, d]):
                continue
            sc_val = float(cat_sc[i, d])
            if not np.isfinite(sc_val):
                continue
            smi_raw = vocab.decode(cat_ids[i, d])
            if not smi_raw:
                continue
            prev = best_smi.get(smi_raw)
            if prev is None or sc_val > prev:
                best_smi[smi_raw] = sc_val
        raw_per_target.append(best_smi)
        uniq_smis.update(best_smi.keys())

    # Canonicalize & compute metric_keys (including any seed SMILES not yet mapped)
    for row_smis in smis_all:
        uniq_smis.update(row_smis)
    canon_map: dict[str, str] = {}
    for smi in uniq_smis:
        csmi = _canonical_stereo_free_smiles(smi)
        if csmi:
            canon_map[smi] = csmi

    need_mk = [csmi for csmi in set(canon_map.values()) if csmi not in km]
    if need_mk:
        km.update(resolve_metric_keys(need_mk, workers=workers))

    excl_global = {str(k)[:14] for k in (exclude_keys or ()) if k}
    seed_excl_all: dict[int, set[str]] = {}
    if seed_exclude_by_qid:
        for q, sset in seed_exclude_by_qid.items():
            seed_excl_all[int(q)] = {str(k)[:14] for k in sset if k}
    for i, t in enumerate(targets):
        qset = seed_excl_all.setdefault(int(t.qid), set())
        for smi in smis_all[i]:
            csmi = canon_map.get(smi, smi)
            mk_s = str(km.get(csmi) or "")[:14]
            if mk_s:
                qset.add(mk_s)

    # Deduplicate by (qid, metric_key), strictly rejecting seed repeats and V4-excluded keys
    by_qid: dict[int, dict[str, tuple[float, str, BlindFormulaTarget]]] = {}
    seed_repeats_dropped = 0
    v4_leaks_dropped = 0
    for i, t in enumerate(targets):
        qid = int(t.qid)
        q_seed_excl = seed_excl_all.get(qid, set())
        q_best = by_qid.setdefault(qid, {})
        for smi_raw, sc_val in raw_per_target[i].items():
            csmi = canon_map.get(smi_raw)
            if not csmi:
                continue
            mk = str(km.get(csmi) or "")[:14]
            if not mk:
                continue
            if mk in excl_global:
                v4_leaks_dropped += 1
                continue
            if mk in q_seed_excl:
                seed_repeats_dropped += 1
                continue
            prev = q_best.get(mk)
            if prev is None or sc_val > prev[0]:
                q_best[mk] = (sc_val, csmi, t)

    max_k = min(32, max(1, int(c.max_written_extract)))
    out_rows: list[dict[str, object]] = []
    for qid in sorted(by_qid):
        items = sorted(by_qid[qid].items(), key=lambda kv: (-kv[1][0], kv[0]))[:max_k]
        for rk, (mk, (sc_val, csmi, t)) in enumerate(items, start=1):
            out_rows.append(
                {
                    "qid": int(qid),
                    "smiles": csmi,
                    "ik14": mk,
                    "metric_key": mk,
                    "formula": str(t.formula),
                    "w_score": float(sc_val),
                    "w_rank": int(rk),
                    "fh_rank": int(t.fh_rank),
                    "fh_prob": float(t.fh_prob),
                    "fh_logp": float(t.fh_logp),
                    "source": str(source_tag),
                    "member": False,
                    "hyp": True,
                    "written": True,
                    "generated": True,
                    "in_library": False,
                }
            )

    written_df = pl.DataFrame(out_rows, schema=_EMPTY_WRITTEN_SCHEMA) if out_rows else pl.DataFrame(schema=_EMPTY_WRITTEN_SCHEMA)
    wall_s = time.monotonic() - t0
    stats = {
        "n_targets": int(n),
        "n_queries": int(len({int(t.qid) for t in targets})),
        "queries_with_written": int(written_df["qid"].n_unique()) if not written_df.is_empty() else 0,
        "rows_out": int(written_df.height),
        "max_per_qid": int(max_k),
        "encode_s": round(enc_s, 2),
        "decode_s": round(dec_s, 2),
        "wall_s": round(wall_s, 2),
        "nan_count": int(nan_count),
        "valid_draw_rate": round(float(cat_dn.mean()), 4),
        "seed_repeats_dropped": int(seed_repeats_dropped),
        "v4_leaks_dropped": int(v4_leaks_dropped),
        "peak_vram_gib": float(peak_vram_gib),
        "fp16": bool(amp_dt == torch.float16),
    }
    return written_df, stats


def build_query_scans_from_store(q_store, scan_ids: Sequence[int]) -> list[object]:
    """Convert `SpectrumStore` scan indices into `Modular NP v2` `QueryScan` objects."""
    from casmi.generate.modular_np import QueryScan

    scans: list[object] = []
    has_polarity = hasattr(q_store, "polarity")
    has_adducts = hasattr(q_store, "adduct_id") and hasattr(q_store, "adducts")
    for sid in scan_ids:
        si = int(sid)
        if si < 0 or si >= len(q_store):
            continue
        mz, inten = q_store.peaks(si)
        if len(mz) == 0:
            continue
        pmz = float(q_store.precursor_mz[si])
        adduct_str = ""
        aid = int(q_store.adduct_id[si]) if has_adducts else -1
        if has_adducts and 0 <= aid < len(q_store.adducts.names):
            adduct_str = str(q_store.adducts.names[aid])
        if has_polarity:
            pol = 1 if int(q_store.polarity[si]) >= 0 else -1
        elif has_adducts and 0 <= aid < len(q_store.adducts.charge):
            pol = 1 if int(q_store.adducts.charge[aid]) >= 0 else -1
        else:
            pol = 1
        scans.append(
            QueryScan(
                precursor_mz=pmz,
                polarity=pol,
                mz=np.asarray(mz, dtype=np.float64),
                intensity=np.asarray(inten, dtype=np.float64),
                adduct=adduct_str,
            )
        )
    return scans


def _retrieve_modular_np_donors_batched_torch(
    donor_bank,
    ze_t: torch.Tensor,
    zn_t: torch.Tensor,
    active_qids: Sequence[int],
    max_masses: np.ndarray,
    *,
    g_excl: set[str] | frozenset[str],
    per_qid_exclude_keys: Mapping[int, set[str]] | None,
    top_k: int,
    device: torch.device,
    chunk_rows: int = 262144,
) -> tuple[dict[int, list[tuple[str, float]]], dict[int, list[tuple[str, float]]]]:
    """Batched chunked Top-K donor retrieval on PyTorch/CUDA with exclusion masking BEFORE Top-K selection.

    Masks both global exclusions (`g_excl`) and per-query exclusions (`per_qid_exclude_keys`) out of the
    similarity matrix prior to `torch.topk` so excluded donors can never crowd out eligible donors.
    """
    n_q = len(active_qids)
    n_bank = len(donor_bank.keys)
    ret_e_by_q: dict[int, list[tuple[str, float]]] = {int(q): [] for q in active_qids}
    ret_n_by_q: dict[int, list[tuple[str, float]]] = {int(q): [] for q in active_qids}
    if n_q == 0 or n_bank == 0 or int(top_k) <= 0:
        return ret_e_by_q, ret_n_by_q

    lo = int(np.searchsorted(donor_bank.masses, 32.0, side="left"))
    hi = int(np.searchsorted(donor_bank.masses, float(np.max(max_masses)), side="right"))
    if hi <= lo:
        return ret_e_by_q, ret_n_by_q

    g_excl_set = frozenset(str(k)[:14] for k in g_excl if k)
    global_ok_np = np.ones(n_bank, dtype=np.bool_)
    if g_excl_set:
        if hasattr(donor_bank, "excluded_row_indices"):
            g_rows = donor_bank.excluded_row_indices(g_excl_set)
            if len(g_rows) > 0:
                global_ok_np[g_rows] = False
        else:
            for r_idx, dk in enumerate(donor_bank.keys):
                if str(dk)[:14] in g_excl_set:
                    global_ok_np[r_idx] = False

    per_q_excl_sets: list[set[str]] = []
    q_excl_pairs_q: list[int] = []
    q_excl_pairs_r: list[int] = []
    for i, qid in enumerate(active_qids):
        q_only = {str(k)[:14] for k in (per_qid_exclude_keys or {}).get(qid, ()) if k}
        per_q_excl_sets.append(q_only | set(g_excl_set))
        if q_only:
            if hasattr(donor_bank, "excluded_row_indices"):
                q_rows = donor_bank.excluded_row_indices(q_only)
            else:
                q_rows = np.asarray([r for r, dk in enumerate(donor_bank.keys) if str(dk)[:14] in q_only], dtype=np.int64)
            for r_val in q_rows.tolist():
                if lo <= r_val < hi and global_ok_np[r_val]:
                    q_excl_pairs_q.append(i)
                    q_excl_pairs_r.append(r_val)

    if q_excl_pairs_r:
        pq_q_np = np.asarray(q_excl_pairs_q, dtype=np.int64)
        pq_r_np = np.asarray(q_excl_pairs_r, dtype=np.int64)
        pq_ord = np.argsort(pq_r_np, kind="mergesort")
        pq_q_np = pq_q_np[pq_ord]
        pq_r_np = pq_r_np[pq_ord]
    else:
        pq_q_np = np.empty(0, dtype=np.int64)
        pq_r_np = np.empty(0, dtype=np.int64)

    k_buf = min(hi - lo, int(top_k))
    mat_dt = torch.float16 if device.type == "cuda" else torch.float32
    ze_m = ze_t.to(device=device, dtype=mat_dt)
    zn_m = zn_t.to(device=device, dtype=mat_dt)
    best_e_sc = torch.full((n_q, k_buf), -2.0, dtype=torch.float32, device=device)
    best_e_id = torch.zeros((n_q, k_buf), dtype=torch.int64, device=device)
    best_n_sc = torch.full((n_q, k_buf), -2.0, dtype=torch.float32, device=device)
    best_n_id = torch.zeros((n_q, k_buf), dtype=torch.int64, device=device)
    max_m_t = torch.from_numpy(max_masses.astype(np.float32)).to(device)

    with torch.inference_mode():
        for start in range(lo, hi, chunk_rows):
            end = min(start + chunk_rows, hi)
            b_emb = torch.from_numpy(
                np.asarray(donor_bank.emb[start:end], dtype=np.float16 if mat_dt == torch.float16 else np.float32)
            ).to(device=device, dtype=mat_dt, non_blocking=True)
            b_m = torch.from_numpy(donor_bank.masses[start:end].astype(np.float32)).to(device, non_blocking=True)
            g_ok = torch.from_numpy(global_ok_np[start:end]).to(device, non_blocking=True)
            valid_m = (b_m[None, :] >= 32.0) & (b_m[None, :] <= max_m_t[:, None]) & g_ok[None, :]
            if len(pq_r_np) > 0:
                p_lo = int(np.searchsorted(pq_r_np, start, side="left"))
                p_hi = int(np.searchsorted(pq_r_np, end, side="left"))
                if p_hi > p_lo:
                    qi_t = torch.from_numpy(pq_q_np[p_lo:p_hi]).to(device, non_blocking=True)
                    ci_t = torch.from_numpy(pq_r_np[p_lo:p_hi] - start).to(device, non_blocking=True)
                    valid_m[qi_t, ci_t] = False
            tk = min(k_buf, end - start)
            for z_q, best_sc, best_id in ((ze_m, best_e_sc, best_e_id), (zn_m, best_n_sc, best_n_id)):
                sims = (z_q @ b_emb.T).float().masked_fill(~valid_m, -2.0)
                c_sc, c_rel = torch.topk(sims, k=tk, dim=-1)
                c_id = c_rel + start
                comb_sc = torch.cat([best_sc, c_sc], dim=-1)
                comb_id = torch.cat([best_id, c_id], dim=-1)
                n_sc, n_pos = torch.topk(comb_sc, k=k_buf, dim=-1)
                n_id = torch.gather(comb_id, -1, n_pos)
                best_sc.copy_(n_sc)
                best_id.copy_(n_id)

    e_sc_cpu = best_e_sc.cpu().numpy()
    e_id_cpu = best_e_id.cpu().numpy()
    n_sc_cpu = best_n_sc.cpu().numpy()
    n_id_cpu = best_n_id.cpu().numpy()
    for i, qid in enumerate(active_qids):
        q_ex = per_q_excl_sets[i]
        el_l: list[tuple[str, float]] = []
        for idx_b, sc_b in zip(e_id_cpu[i].tolist(), e_sc_cpu[i].tolist(), strict=True):
            if sc_b <= -1.5:
                continue
            dk = donor_bank.keys[idx_b]
            if str(dk)[:14] in q_ex:
                continue
            el_l.append((dk, float(sc_b)))
            if len(el_l) >= top_k:
                break
        nu_l: list[tuple[str, float]] = []
        for idx_b, sc_b in zip(n_id_cpu[i].tolist(), n_sc_cpu[i].tolist(), strict=True):
            if sc_b <= -1.5:
                continue
            dk = donor_bank.keys[idx_b]
            if str(dk)[:14] in q_ex:
                continue
            nu_l.append((dk, float(sc_b)))
            if len(nu_l) >= top_k:
                break
        ret_e_by_q[int(qid)] = el_l
        ret_n_by_q[int(qid)] = nu_l
    return ret_e_by_q, ret_n_by_q


def assemble_modular_np_v2_blind(
    retriever_model,
    donor_bank,
    mod_index,
    gated_qids: Sequence[int],
    raw_scans_by_qid: Mapping[int, Sequence[int]],
    q_store,
    fh_preds: pl.DataFrame | None,
    device: torch.device,
    *,
    cfg: ModularNPServeConfig | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str]] | None = None,
    filter_outputs_by_exclude: bool = True,
    workers: int = 4,
    source_tag: str = "modular_np_v2",
    key_map: dict[str, str] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Run blind `Modular NP v2` (`donor_retriever_v1`) conjugate-MS2 -> free-donor assembly on C3-gated queries.

    Filters FormulaHead predictions to `±cfg.formula_ppm` (default `±20 ppm`), caps output at
    `<= cfg.max_candidates` (`<= 16`) unique canonical `metric_key`s per query, and strictly
    honors `exclude_keys` (`0` V4 leaks).
    """
    from dataclasses import replace

    from casmi.chem import formula_mass
    from casmi.generate.donor_retriever import pack_query_scans_for_retriever
    from casmi.generate.modular_np import (
        PROTON,
        ModularNPConfig,
        assemble_query,
        finalize_batch_candidates,
    )

    c = cfg if cfg is not None else ModularNPServeConfig()
    km = key_map if key_map is not None else {}
    t0 = time.monotonic()
    qids_sorted = sorted({int(q) for q in gated_qids})
    if not qids_sorted:
        return pl.DataFrame(schema=_EMPTY_WRITTEN_SCHEMA), {
            "n_queries": 0,
            "rows_out": 0,
            "nan_count": 0,
            "v4_leaks_dropped": 0,
            "wall_s": 0.0,
        }

    # Build FormulaHead target lists per gated query
    fh_by_q: dict[int, list[tuple[str, float, int, float]]] = {}
    if fh_preds is not None and not fh_preds.is_empty():
        fh_sub = (
            fh_preds.with_columns(pl.col("qid").cast(pl.Int64))
            .filter(pl.col("qid").is_in(qids_sorted))
            .sort(["qid", "fh_rank"])
        )
        for r in fh_sub.iter_rows(named=True):
            fm = str(r.get("formula") or "").strip()
            if not fm:
                continue
            fh_by_q.setdefault(int(r["qid"]), []).append(
                (
                    fm,
                    float(r.get("fh_prob") or 0.0),
                    int(r.get("fh_rank") or 1),
                    float(r.get("fh_logp") or 0.0),
                )
            )

    # Filter FormulaHead targets to ±formula_ppm of observed precursor neutral mass when available
    scans_by_q: dict[int, list[object]] = {}
    targets_by_q: dict[int, list[tuple[str, float]]] = {}
    fh_meta_by_qf: dict[tuple[int, str], tuple[int, float, float]] = {}
    active_qids: list[int] = []
    est_mass_by_q: dict[int, float] = {}

    for qid in qids_sorted:
        scans = build_query_scans_from_store(q_store, raw_scans_by_qid.get(qid, ()))
        if not scans:
            continue
        obs_masses = [
            float(s.precursor_mz) - PROTON if s.polarity > 0 else float(s.precursor_mz) + PROTON
            for s in scans
            if float(s.precursor_mz) > 0.0
        ]
        obs_m = float(np.median(obs_masses)) if obs_masses else 0.0
        raw_t = fh_by_q.get(qid, [])
        filtered_t: list[tuple[str, float]] = []
        for fm, prob, rnk, lp in raw_t:
            parsed = parse_formula(fm)
            if not parsed:
                continue
            fm_mass = float(formula_mass(parsed))
            if obs_m > 0.0 and c.formula_ppm > 0.0:
                tol_da = max(obs_m * float(c.formula_ppm) * 1e-6, 0.01)
                if abs(fm_mass - obs_m) > tol_da:
                    continue
            filtered_t.append((fm, prob))
            fh_meta_by_qf[(qid, fm)] = (rnk, prob, lp)
            if len(filtered_t) >= int(c.top_formulas):
                break
        if not filtered_t and raw_t:
            # Fallback to top FormulaHead predictions if precursor mass was missing/uncalibrated
            for fm, prob, rnk, lp in raw_t[: int(c.top_formulas)]:
                filtered_t.append((fm, prob))
                fh_meta_by_qf[(qid, fm)] = (rnk, prob, lp)
        if not filtered_t:
            continue
        scans_by_q[qid] = scans
        targets_by_q[qid] = filtered_t
        est_mass_by_q[qid] = (
            max(float(formula_mass(parse_formula(fm) or {})) for fm, _ in filtered_t)
            if filtered_t
            else obs_m
        )
        active_qids.append(qid)

    if not active_qids:
        return pl.DataFrame(schema=_EMPTY_WRITTEN_SCHEMA), {
            "n_queries": 0,
            "rows_out": 0,
            "nan_count": 0,
            "v4_leaks_dropped": 0,
            "wall_s": round(time.monotonic() - t0, 2),
        }

    # Batch-encode query bags with ConjugateDonorRetriever & retrieve top-K (elec, nuc) free donors
    n_q = len(active_qids)
    max_p = int(retriever_model.cfg.max_peaks)
    p_mz = np.zeros((n_q, max_p), dtype=np.float32)
    p_nl = np.zeros((n_q, max_p), dtype=np.float32)
    p_int = np.zeros((n_q, max_p), dtype=np.float32)
    p_pol = np.zeros((n_q, max_p), dtype=np.int64)
    p_mask = np.zeros((n_q, max_p), dtype=np.bool_)
    nm_arr = np.zeros(n_q, dtype=np.float32)
    max_masses = np.zeros(n_q, dtype=np.float64)

    for i, qid in enumerate(active_qids):
        t_mass = est_mass_by_q[qid]
        packed = pack_query_scans_for_retriever(scans_by_q[qid], t_mass, max_peaks=max_p)
        p_mz[i] = packed["p_mz"]
        p_nl[i] = packed["p_nl"]
        p_int[i] = packed["p_int"]
        p_pol[i] = packed["p_pol"]
        p_mask[i] = packed["p_mask"]
        nm_arr[i] = packed["neutral_mass"]
        max_masses[i] = max(40.0, t_mass - 10.0)

    retriever_model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    amp_dt = (
        torch.float16
        if (device.type == "cuda" and c.force_fp16)
        else (inference_autocast_dtype(device) if device.type == "cuda" else None)
    )
    with torch.inference_mode():
        if amp_dt is not None:
            with cuda_autocast(device, amp_dt, cache_enabled=False):
                zw_t, ze_t, zn_t = retriever_model.spec_enc(
                    torch.from_numpy(p_mz).to(device),
                    torch.from_numpy(p_nl).to(device),
                    torch.from_numpy(p_int).to(device),
                    torch.from_numpy(p_pol).to(device),
                    torch.from_numpy(p_mask).to(device),
                    torch.from_numpy(nm_arr).to(device),
                )
        else:
            zw_t, ze_t, zn_t = retriever_model.spec_enc(
                torch.from_numpy(p_mz).to(device),
                torch.from_numpy(p_nl).to(device),
                torch.from_numpy(p_int).to(device),
                torch.from_numpy(p_pol).to(device),
                torch.from_numpy(p_mask).to(device),
                torch.from_numpy(nm_arr).to(device),
            )
    nan_count = int(
        torch.isnan(zw_t).sum().item() + torch.isnan(ze_t).sum().item() + torch.isnan(zn_t).sum().item()
    )
    if nan_count > 0:
        raise RuntimeError(f"Modular NP v2 donor_retriever produced {nan_count} NaN embeddings under dtype={amp_dt}")
    zw_np = zw_t.detach().cpu().float().numpy()
    ze_np = ze_t.detach().cpu().float().numpy()
    zn_np = zn_t.detach().cpu().float().numpy()

    excl_global = {str(k)[:14] for k in (exclude_keys or ()) if k}
    g_excl = excl_global | set(getattr(mod_index, "_global_exclude_keys", frozenset()))
    top_k = int(c.top_retriever_donors)

    ret_e_by_q: dict[int, list[tuple[str, float]]] = {}
    ret_n_by_q: dict[int, list[tuple[str, float]]] = {}
    if device.type == "cuda" and len(donor_bank.keys) > 0:
        ret_e_by_q, ret_n_by_q = _retrieve_modular_np_donors_batched_torch(
            donor_bank,
            ze_t,
            zn_t,
            active_qids,
            max_masses,
            g_excl=g_excl,
            per_qid_exclude_keys=per_qid_exclude_keys,
            top_k=top_k,
            device=device,
        )
    else:
        for i, qid in enumerate(active_qids):
            q_ex = {str(k)[:14] for k in (per_qid_exclude_keys or {}).get(qid, ())}
            ret_e_by_q[qid] = donor_bank.retrieve_top_k(
                ze_np[i],
                max_mass=float(max_masses[i]),
                exclude_keys=q_ex,
                global_exclude_keys=frozenset(g_excl),
                top_k=top_k,
            )
            ret_n_by_q[qid] = donor_bank.retrieve_top_k(
                zn_np[i],
                max_mass=float(max_masses[i]),
                exclude_keys=q_ex,
                global_exclude_keys=frozenset(g_excl),
                top_k=top_k,
            )

    max_k = min(16, max(1, int(c.max_candidates)))
    mod_cfg = ModularNPConfig(max_candidates=max_k, top_retriever_donors=top_k)
    fast_cfg = replace(mod_cfg, resolve_output_metric_key=False)

    raw_batches = []
    for i, qid in enumerate(active_qids):
        q_ex = {str(k)[:14] for k in (per_qid_exclude_keys or {}).get(qid, ())} | excl_global
        cands_q = assemble_query(
            scans_by_q[qid],
            targets_by_q[qid],
            mod_index,
            exclude_ik14s=q_ex if q_ex else None,
            cfg=fast_cfg,
            query_donor_embs=(zw_np[i], ze_np[i], zn_np[i]),
            ret_elec_hits=ret_e_by_q[qid],
            ret_nuc_hits=ret_n_by_q[qid],
        )
        raw_batches.append(cands_q)

    finalized = finalize_batch_candidates(raw_batches, mod_cfg, workers=max(1, min(4, int(workers))))
    v4_leaks_dropped = 0
    seed_repeats_dropped = 0
    out_rows: list[dict[str, object]] = []
    for qid, fin_cands in zip(active_qids, finalized, strict=True):
        q_seed_ex = {str(k)[:14] for k in (per_qid_exclude_keys or {}).get(qid, ())}
        seen_mk: set[str] = set()
        rk = 0
        for cand in fin_cands:
            mk = str(cand.metric_key or "")[:14]
            smi = str(cand.smiles or "")
            if not mk or not smi:
                continue
            if filter_outputs_by_exclude and mk in excl_global:
                v4_leaks_dropped += 1
                continue
            if filter_outputs_by_exclude and mk in q_seed_ex:
                seed_repeats_dropped += 1
                continue
            if mk in seen_mk:
                continue
            seen_mk.add(mk)
            km[smi] = mk
            rk += 1
            fm = str(cand.formula or "")
            fh_r, fh_p, fh_lp = fh_meta_by_qf.get((qid, fm), (1, 0.0, 0.0))
            out_rows.append(
                {
                    "qid": int(qid),
                    "smiles": smi,
                    "ik14": mk,
                    "metric_key": mk,
                    "formula": fm,
                    "w_score": float(cand.score),
                    "w_rank": int(rk),
                    "fh_rank": int(fh_r),
                    "fh_prob": float(fh_p),
                    "fh_logp": float(fh_lp),
                    "source": str(source_tag),
                    "member": False,
                    "hyp": True,
                    "written": True,
                    "generated": True,
                    "in_library": False,
                }
            )
            if rk >= max_k:
                break

    peak_vram_gib = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0**3), 3) if device.type == "cuda" else 0.0
    written_df = pl.DataFrame(out_rows, schema=_EMPTY_WRITTEN_SCHEMA) if out_rows else pl.DataFrame(schema=_EMPTY_WRITTEN_SCHEMA)
    return written_df, {
        "n_queries": int(len(active_qids)),
        "queries_with_written": int(written_df["qid"].n_unique()) if not written_df.is_empty() else 0,
        "rows_out": int(written_df.height),
        "max_per_qid": int(max_k),
        "nan_count": int(nan_count),
        "seed_repeats_dropped": int(seed_repeats_dropped),
        "v4_leaks_dropped": int(v4_leaks_dropped),
        "peak_vram_gib": float(peak_vram_gib),
        "fp16": bool(amp_dt == torch.float16),
        "wall_s": round(time.monotonic() - t0, 2),
    }


def union_pass2_written_candidates(
    written_dfs: Sequence[pl.DataFrame],
    *,
    max_per_qid: int | None = None,
    seed_exclude_by_qid: Mapping[int, set[str]] | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    key_map: dict[str, str] | None = None,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict]:
    """Tautomer-canonical union across Pass-2 C3 writers (`IsoRefine v2` + `Modular NP v2` + `SpecGen v4`).

    Guarantees:
      - `0` duplicate canonical `metric_key`s per query (including keto-enol tautomers),
      - `0` seed repeats (excludes `seed_exclude_by_qid`),
      - `0` V4 leaks (excludes `exclude_keys`),
      - Deterministic `w_rank = 1..K` preserving per-writer order & priority across input DataFrames.
    """
    km = key_map if key_map is not None else {}
    non_empty = [df for df in written_dfs if df is not None and not df.is_empty()]
    if not non_empty:
        return pl.DataFrame(schema=_EMPTY_WRITTEN_SCHEMA), {
            "rows_in": 0,
            "rows_out": 0,
            "dup_metric_keys_dropped": 0,
            "seed_repeats_dropped": 0,
            "v4_leaks_dropped": 0,
        }

    parts: list[pl.DataFrame] = []
    for pri, df in enumerate(non_empty):
        d = df.with_columns(
            pl.col("qid").cast(pl.Int64),
            pl.lit(int(pri), dtype=pl.Int32).alias("__src_pri"),
            (
                pl.col("w_rank").cast(pl.Int32)
                if "w_rank" in df.columns
                else pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32)
            ).alias("__orig_rank"),
        )
        parts.append(d)
    combined = pl.concat(parts, how="diagonal_relaxed")
    rows_in = int(combined.height)

    # Resolve tautomer-canonical metric_key for EVERY SMILES cleanly
    need_mk = [str(s) for s in combined["smiles"].drop_nulls().unique().to_list() if str(s) not in km]
    if need_mk:
        km.update(resolve_metric_keys(need_mk, workers=workers))

    excl_global = {str(k)[:14] for k in (exclude_keys or ()) if k}
    seed_excl = {int(q): {str(k)[:14] for k in sset if k} for q, sset in (seed_exclude_by_qid or {}).items()}

    # Sort deterministically: (qid, __orig_rank, __src_pri, -w_score, smiles) so writers interleave fairly
    # while keeping each writer's highest-ranked candidates first!
    # Coalesce score across w_score / specgen_score / a and source across source / specgen_source so SpecGen v4
    # preserves its true score and source tag when unioned with IsoRefine v2 / Modular NP v2.
    score_cands = [
        pl.when(pl.col(c).cast(pl.Float64).is_finite()).then(pl.col(c).cast(pl.Float64)).otherwise(None)
        for c in ("w_score", "specgen_score", "a")
        if c in combined.columns
    ]
    w_sc_eff = pl.coalesce(score_cands) if score_cands else pl.lit(None, dtype=pl.Float64)
    src_cands = [
        pl.when(pl.col(c).cast(pl.String).str.len_bytes() > 0).then(pl.col(c).cast(pl.String)).otherwise(None)
        for c in ("source", "specgen_source")
        if c in combined.columns
    ]
    src_eff = pl.coalesce(src_cands).fill_null("pass2_writer") if src_cands else pl.lit("pass2_writer", dtype=pl.String)
    ordered = combined.with_columns(
        w_sc_eff.alias("__w_sc_eff"),
        w_sc_eff.fill_null(-1e9).alias("__w_sc_sort"),
        src_eff.alias("__src_eff"),
    ).sort(
        ["qid", "__orig_rank", "__src_pri", "__w_sc_sort", "smiles"],
        descending=[False, False, False, True, False],
    )

    kept_rows: list[dict[str, object]] = []
    seen_per_q: dict[int, set[str]] = {}
    count_per_q: dict[int, int] = {}
    dup_dropped = 0
    seed_dropped = 0
    v4_dropped = 0

    for r in ordered.iter_rows(named=True):
        qid = int(r["qid"])
        smi = str(r.get("smiles") or "").strip()
        if not smi:
            continue
        raw_mk = str(r.get("metric_key") or r.get("ik14") or "")[:14]
        canon_mk = str(km.get(smi) or raw_mk)[:14]
        if not canon_mk:
            continue
        if canon_mk in excl_global or (raw_mk and raw_mk in excl_global):
            v4_dropped += 1
            continue
        q_seed = seed_excl.get(qid)
        if q_seed and (canon_mk in q_seed or (raw_mk and raw_mk in q_seed)):
            seed_dropped += 1
            continue
        q_seen = seen_per_q.setdefault(qid, set())
        if canon_mk in q_seen:
            dup_dropped += 1
            continue
        cur_cnt = count_per_q.get(qid, 0)
        if max_per_qid is not None and cur_cnt >= int(max_per_qid):
            continue
        q_seen.add(canon_mk)
        cur_cnt += 1
        count_per_q[qid] = cur_cnt
        kept_rows.append(
            {
                "qid": qid,
                "smiles": smi,
                "ik14": canon_mk,
                "metric_key": canon_mk,
                "formula": str(r.get("formula") or ""),
                "w_score": float(r["__w_sc_eff"]) if (r.get("__w_sc_eff") is not None and np.isfinite(r["__w_sc_eff"])) else 0.0,
                "w_rank": int(cur_cnt),
                "fh_rank": int(r.get("fh_rank") or 1),
                "fh_prob": float(r.get("fh_prob") or 0.0),
                "fh_logp": float(r.get("fh_logp") or 0.0),
                "source": str(r.get("__src_eff") or "pass2_writer"),
                "member": False,
                "hyp": True,
                "written": True,
                "generated": True,
                "in_library": False,
            }
        )

    out_df = pl.DataFrame(kept_rows, schema=_EMPTY_WRITTEN_SCHEMA) if kept_rows else pl.DataFrame(schema=_EMPTY_WRITTEN_SCHEMA)
    return out_df, {
        "rows_in": rows_in,
        "rows_out": int(out_df.height),
        "queries_with_written": int(out_df["qid"].n_unique()) if not out_df.is_empty() else 0,
        "dup_metric_keys_dropped": int(dup_dropped),
        "seed_repeats_dropped": int(seed_dropped),
        "v4_leaks_dropped": int(v4_dropped),
    }
