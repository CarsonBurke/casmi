"""Clean 5-Engine Equal-Evidence Flagship (`v15-clean-5eng`) live FP16 serving engine.

Serves `UnifiedExactKeyIssuer v3.2` (`v32_5eng_coalesce_sawri`) over Stage-A candidates
(`DB + SA_edit + SA_wri`) with 5 clean live FP16 engines + lightweight aux sensors:
  1. Forward-v6b-v2-AliasClean (`fwd6_lce_bilat`, `fwd6_explained`)
  2. SpecUni v33-AliasClean (`su33_score`, `su33_ll_fwd`, `su33_r_cross`, `su33_s_duel`;
     `cap120k + chunk_k=24` + intact Top-32 heavy duel)
  3. SpecDelta v2 (`sdelta_score`) + SpecEmbed-v3 open-library analogs (`ana_lib_max`,
     `ana_lib_cos_tan`, `ana_uni_max`)
  4. E2E-v10.2 + E2E-v2 Equal-Evidence (`max_scans=16`, `coalesce_sawri` -> `e2e_score`,
     `e2e_v2_score`, `e2e_v10_eq_score`, `e2e_v2_eq_score`)
  5. C1BagGraphMatcher v5 (`c1_prob`, `c1_max_n_matched`, `c1_verified`) against pinned
     `library_open_v2`
  6. Aux: Stage1-Unified v5 (`s1u_v5`) + FormulaHead (`fh_logp`, `fh_prob`, `fh_rank`, `abs_ppm`)

Strict invariants & scope:
  - Stage-A (`w1.py` + `writer_work`) generates the exact Stage-A candidate shortlist (using
    Stage-A's `s` score, matching offline `mlq 33648`). Stage-B's 5 physics engines and
    `UnifiedExactKeyIssuer v3.2` drop and never read `s2`, `pc_sids`, `in_library`, or
    `release` as model features; live Stage-B scores `Forward-v6b-v2` and equal-evidence `E2E`
    directly without legacy `v6b-v1`/`E2E-legacy` passes (validated by 10/10 Top-1 H1 parity).
  - On Kaggle live test inference, `library_open_v2` is the competition-allowed NIST-free open
    reference library (`embargo_mode: "kaggle_live_open_library"`, zero competition test leakage);
    offline H1/H2 evaluations pass explicit `--exclude-keys-global` or `--h2-embargo-mask`
    (`embargo_mode: "offline_embargoed"` / `"h2_alias_closure_verified"`).
  - ZERO NIST, ZERO third-party weights, ZERO sealed `H2` inspection.
  - Sequential per-engine execution with `torch.cuda.empty_cache()` so peak FP16 VRAM stays
    well below `14.5 GiB` per Tesla T4.
  - Explicit checkpoint SHA-256 & Pass-2 provenance recorded in `v15_stage_receipt.json`.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

from casmi import compile_cache
from casmi.analogs_embed import (
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.chem import metric_keys as chem_metric_keys
from casmi.e2s.kpack import GatheredStore, PackedSpectra
from casmi.isoformer.fp_sidecar import build_fp_sidecar
from casmi.isoformer.kaggle_serve import configure_fp16
from casmi.isoformer.serve import score_packed
from casmi.molstore import MolStore, mol_cache
from casmi.spectra import SpectrumStore
from casmi.specuni.eval import score_specuni_panel
from casmi.specuni.model import SpecUni, SpecUniConfig
from casmi.specworld.clean_slim_issuer import _apply_e2e_eq, extract_clean_slim_features
from casmi.specworld.data import check_unsealed
from casmi.specworld.exact_key_issuer import UnifiedExactKeyIssuer
from casmi.specworld.specdelta import (
    N_PAIR_FEATURES_V2,
    build_consensus_from_packed,
    encode_packed_spectra_specembed,
    merge_peaks_sorted,
    prepare_sorted_cand_formulas,
    score_candidate_against_analogs_v2,
    wl_atom_hashes,
    wl_hashes_from_smiles,
)
from casmi.specworld.specdelta_model import SpecDeltaNetV2, SpecDeltaV2Config
from casmi.v8_unify.formula_recall import load_formula_index, score_formula_head_blind
from casmi.v8_unify.serve_c1_matcher import score_c1_matcher_live
from casmi.v8_unify.serve_engines import cap_query_spectra_for_pack, score_forward_v5_tta_live
from casmi.v10_native.formula_v11 import _fill_missing_formulas_by_smiles

FORBIDDEN_V15_COLS: frozenset[str] = frozenset({"s2", "pc_sids", "in_library", "release"})

CLEAN_DB_PRIOR_COLS: tuple[str, ...] = (
    "in_coconut",
    "in_lotus",
    "np_likeness",
    "pc_literature",
    "pc_synonyms",
    "pc_patents",
    "pc_n_cids",
    "coconut_organisms",
    "lotus_organisms",
    "in_hmdb",
    "in_chebi",
    "in_lipidmaps",
    "in_npatlas",
)

_CLEAN_DB_NUMERIC_PRIOR_COLS: frozenset[str] = frozenset(
    {
        "np_likeness",
        "pc_literature",
        "pc_synonyms",
        "pc_patents",
        "pc_n_cids",
        "coconut_organisms",
        "lotus_organisms",
    }
)

PINNED_V15_CHECKPOINT_SHA256: dict[str, str] = {
    "fwd6b_v2": "e3d842649a52747ed55ae1cbc44ea41c45b80884555c0a3cd0d19f7d5a69c3c5",
    "specuni_v33": "c5d79bb7e35a7efe52efb0834e10d50bafe5cb4b8ed1adb6460d3bc0ead04616",
    "specuni_v34": "2b18863cc689d31a236dc898ba9cbd605bb44b884a2c802dadf1180081e951ce",
    "specuni_v35p1": "384269cab1c8538d7d4b1ef6348d8e5acefbc1922691c48520bcd54f4dab35d6",
    "specuni_v36": "b8aba7d0083df6ea3cf681c9f70f2aabebab73e3b7ac59ce96294d43f07628ce",
    "specdelta_v2": "16680fb3eba711022f41bacb41be0b532e3fabd31009df61cec31187528684ff",
    "e2e_v10": "ec1d899a2f73d7b87c76b337c007c48dfac2b7e447c9ab0a5010732db42f6b73",
    "e2e_v2": "2e3d231af810e8a3e41dc7779963981f3e129407c8e59138e4fe409716c00b86",
    "e2e_backbone": "12f3d221af959ad0e904056f213ea2ddd0523d6e5497c43f47c70ae78e310337",
    "c1_v6": "36f590dd74a68220d547ba2544d900be592d6df2d05ee7b0698630b8e5941b4c",
    "c1_v7": "b185bb751aa44747bb54721b1b9842cea183335ebb68ee4b18e01e8639dd9d74",
    "s1u_v5": "111b595656e68c0dbf41972e97b35f02d52d8cf1331cdc809e1a19603e12a6d3",
    "se3": "0fed3e62e52a814366c5ab829a2a3f6a3c694bab9c3ab3821704cd70fc6b7edc",
    "isodiff_v3": "9ac3f1d3c5603d9a884b7b122acf3e85a5f85a84089fff99a981f0f911de9f23",
}

PINNED_H2_EMBARGO_MASK_SHA256 = "43df5992b41e92b8c7da65bfeb4e248aca35ff7d7d9ada613e0325dc0d31ee70"
PINNED_LIB2_STRUCTURES_SHA256 = "d2f5772f5af56ee992b1450f08f6d3145355da446da659790b0fb83dca5b59cc"

FALLBACK_SMILES = "CCO"
# 25 distinct valid canonical fallback SMILES so post-padding rows ALWAYS have 25 unique SMILES.
FALLBACK_SMILES_POOL: tuple[str, ...] = tuple("C" * (i + 2) + "O" for i in range(25))
MAX_RANK = 25


def _decode_ik14(val: Any) -> str:
    """Safely decode bytes/np.bytes_/str InChIKey-14 without producing \"b'...\" corruption."""
    if val is None:
        return ""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("ascii", errors="ignore").strip()[:14]
    s = str(val).strip()
    if s.startswith("b'") and s.endswith("'"):
        s = s[2:-1]
    return s[:14]


@dataclass(frozen=True)
class V15ServingConfig:
    """Paths and hyperparameters for Clean 5-Engine Flagship (`v15-clean-5eng`) live serving."""

    fwd6b_v2_ckpt: Path
    specuni_v33_ckpt: Path
    specdelta_v2_ckpt: Path
    e2e_v10_ckpt: Path
    e2e_v2_ckpt: Path
    e2e_backbone_ckpt: Path
    c1_v6_ckpt: Path
    s1u_v5_ckpt: Path
    se3_ckpt: Path
    se3_cache_dir: Path
    c1_corpus_dir: Path
    fh_writer_ckpt: Path
    fh_index_dir: Path
    issuer_model_dir: Path
    specuni_v35p1_ckpt: Path | None = None
    c1_v7_ckpt: Path | None = None
    secondary_issuer_model_dir: Path | None = None
    secondary_issuer_weight: float = 0.5
    isodiff_v3_ckpt: Path | None = None
    isodiff_top_k: int = 16
    s1u_adducts_path: Path | None = None
    db_structures_path: Path | None = None
    curated_flags_path: Path | None = None
    k_db: int = 64
    k_edit: int = 16
    k_wri: int = 16
    e2e_max_scans: int = 16
    specuni_max_frags_per_unit: int = 120_000
    specuni_chunk_k: int = 24
    specuni_batch_queries: int = 4
    specuni_top_k_duel: int = 32
    specuni_col_prefix: str = "auto"  # "auto" -> "su36_"/"su35p1_"/"su34_"/"su33_" from ckpt path; or explicit prefix
    fwd6b_pair_budget: int = 256_000
    sdelta_top_m: int = 8
    use_fp16: bool = True
    workers: int = 4
    verify_pinned_sha256: bool = True
    pass2_enabled: bool = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_h2_embargo_alias_closure_keys(
    mask_path: Path,
    c1_corpus_dir: Path,
    *,
    workers: int = 4,
    verify_pinned_sha256: bool = True,
) -> tuple[set[str], str]:
    """Fail-closed loader for the pinned opaque H2 embargo mask (`library_open_v2`) 2-pass alias closure.

    Verifies pinned SHA-256 digests of BOTH `mask_path` (`PINNED_H2_EMBARGO_MASK_SHA256`) and
    `c1_corpus_dir/structures.parquet` (`PINNED_LIB2_STRUCTURES_SHA256`), computes the full
    tautomer-canonical `casmi.chem.metric_keys()` + `train_ik14s` alias closure of masked owners,
    and runs a 2nd pass over surviving unmasked rows so any surviving row whose canonical
    `metric_key(smiles)` or `train_ik14s` hits the closure also has its stored `key` blocked.
    """
    mp = Path(mask_path)
    if not mp.is_file():
        raise FileNotFoundError(f"[h2_embargo] Missing H2 embargo mask: {mp}")
    obs_sha = sha256_file(mp)
    if verify_pinned_sha256 and obs_sha != PINNED_H2_EMBARGO_MASK_SHA256:
        raise ValueError(
            f"[h2_embargo] FAIL-CLOSED: H2 embargo mask SHA-256 mismatch: "
            f"observed={obs_sha} expected={PINNED_H2_EMBARGO_MASK_SHA256} ({mp})"
        )
    st_path = check_unsealed(c1_corpus_dir / "structures.parquet")
    if not st_path.is_file():
        raise FileNotFoundError(f"[h2_embargo] Missing library structures.parquet: {st_path}")
    st_sha = sha256_file(st_path)
    if verify_pinned_sha256 and st_sha != PINNED_LIB2_STRUCTURES_SHA256:
        raise ValueError(
            f"[h2_embargo] FAIL-CLOSED: library_open_v2/structures.parquet SHA-256 mismatch: "
            f"observed={st_sha} expected={PINNED_LIB2_STRUCTURES_SHA256} ({st_path})"
        )
    h2_drop = np.asarray(np.load(mp, allow_pickle=False), dtype=np.bool_)
    st = pl.read_parquet(st_path)
    if st.height != len(h2_drop):
        raise RuntimeError(f"[h2_embargo] FAIL-CLOSED: structures.parquet height {st.height} != mask len {len(h2_drop)}")
    if "mol_id" in st.columns and not np.array_equal(st["mol_id"].to_numpy(), np.arange(st.height)):
        raise RuntimeError("[h2_embargo] FAIL-CLOSED: library_open_v2 structures.parquet mol_id is not 0..N-1 aligned")

    st_flagged = st.with_columns(pl.Series("_h2_drop", h2_drop))
    dropped = st_flagged.filter(pl.col("_h2_drop"))
    surviving = st_flagged.filter(~pl.col("_h2_drop"))

    # Pass 1: masked owners -> stored key + train_ik14s + canonical metric_keys(smiles)
    alias_keys: set[str] = {_decode_ik14(k) for k in dropped["key"].drop_nulls().to_list() if k}
    if "train_ik14s" in dropped.columns:
        exploded = (
            dropped.select("train_ik14s")
            .explode("train_ik14s", empty_as_null=True)["train_ik14s"]
            .drop_nulls()
            .to_list()
        )
        alias_keys.update(_decode_ik14(k) for k in exploded if k)
    dropped_smis = [str(s) for s in dropped["smiles"].drop_nulls().to_list() if s]
    if dropped_smis:
        alias_keys.update(_decode_ik14(k) for k in chem_metric_keys(dropped_smis, workers=min(int(workers), 4)) if k)
    alias_keys.discard("")

    # Fixed-point alias closure over surviving unmasked rows: whenever ANY key of a row
    # (stored `key`, canonical `metric_key(smiles)`, or any `train_ik14s` alias) hits `alias_keys`,
    # add ALL of that row's keys to `alias_keys` and repeat until convergence.
    if surviving.height > 0 and alias_keys:
        surv_keys = [_decode_ik14(k) for k in surviving["key"].to_list()]
        surv_smis = [str(s or "") for s in surviving["smiles"].to_list()]
        surv_mkeys = [
            _decode_ik14(k) for k in chem_metric_keys(surv_smis, workers=min(int(workers), 4))
        ]
        surv_train_al = (
            surviving["train_ik14s"].to_list() if "train_ik14s" in surviving.columns else [None] * surviving.height
        )
        row_key_sets: list[set[str]] = []
        for sk, mk, al in zip(surv_keys, surv_mkeys, surv_train_al, strict=True):
            ks: set[str] = set()
            if sk:
                ks.add(sk)
            if mk:
                ks.add(mk)
            for a in al or ():
                ad = _decode_ik14(a)
                if ad:
                    ks.add(ad)
            if ks:
                row_key_sets.append(ks)
        changed = True
        while changed:
            changed = False
            for ks in row_key_sets:
                if ks & alias_keys and not ks.issubset(alias_keys):
                    alias_keys.update(ks)
                    changed = True
        alias_keys.discard("")

    return alias_keys, obs_sha


def assert_no_forbidden_v15_cols(cols: Sequence[str], *, context: str = "v15_clean") -> None:
    """Fail-closed guard: NEVER allow legacy `s2`, `pc_sids`, or `in_library` into Issuer v3.2."""
    bad = sorted(c for c in cols if c.lower() in FORBIDDEN_V15_COLS)
    if bad:
        raise ValueError(f"[{context}] FAIL-CLOSED: forbidden legacy/leak column(s) present: {bad}")


def verify_v15_checkpoint_provenance(cfg: V15ServingConfig) -> dict[str, Any]:
    """Verify existence & pinned SHA-256 digests of all active `v15/v16/v17` checkpoints."""
    su_pref = _resolve_specuni_col_prefix(cfg.specuni_v33_ckpt, cfg.specuni_col_prefix)
    su_key = (
        "specuni_v36"
        if su_pref == "su36_"
        else (
            "specuni_v35p1"
            if su_pref == "su35p1_"
            else ("specuni_v34" if su_pref == "su34_" else "specuni_v33")
        )
    )
    paths: dict[str, Path] = {
        "fwd6b_v2": cfg.fwd6b_v2_ckpt,
        su_key: cfg.specuni_v33_ckpt,
        "specdelta_v2": cfg.specdelta_v2_ckpt,
        "e2e_v10": cfg.e2e_v10_ckpt,
        "e2e_v2": cfg.e2e_v2_ckpt,
        "e2e_backbone": cfg.e2e_backbone_ckpt,
        "c1_v6": cfg.c1_v6_ckpt,
        "s1u_v5": cfg.s1u_v5_ckpt,
        "se3": cfg.se3_ckpt,
    }
    if cfg.specuni_v35p1_ckpt is not None:
        paths["specuni_v35p1"] = cfg.specuni_v35p1_ckpt
    if cfg.c1_v7_ckpt is not None:
        paths["c1_v7"] = cfg.c1_v7_ckpt
    if cfg.isodiff_v3_ckpt is not None:
        paths["isodiff_v3"] = cfg.isodiff_v3_ckpt
    prov: dict[str, dict[str, Any]] = {}
    for name, p in paths.items():
        p_ok = check_unsealed(p)
        if not p_ok.is_file():
            raise FileNotFoundError(f"[v15_provenance] Missing required checkpoint {name}: {p_ok}")
        obs = sha256_file(p_ok)
        exp = PINNED_V15_CHECKPOINT_SHA256.get(name)
        if cfg.verify_pinned_sha256 and exp is not None and obs != exp:
            raise ValueError(
                f"[v15_provenance] FAIL-CLOSED: {name} SHA-256 mismatch: observed={obs} expected={exp} ({p_ok})"
            )
        prov[name] = {
            "path": str(p_ok.resolve()),
            "bytes": int(p_ok.stat().st_size),
            "sha256": obs,
            "pinned_match": bool(exp is not None and obs == exp),
        }

    fh_ok = check_unsealed(cfg.fh_writer_ckpt)
    if not fh_ok.is_file():
        raise FileNotFoundError(f"[v15_provenance] Missing FormulaHead writer checkpoint: {fh_ok}")
    prov["fh_writer"] = {
        "path": str(fh_ok.resolve()),
        "bytes": int(fh_ok.stat().st_size),
        "sha256": sha256_file(fh_ok),
    }

    issuer_meta = check_unsealed(cfg.issuer_model_dir) / "exact_key_meta.json"
    if not issuer_meta.is_file():
        raise FileNotFoundError(f"[v15_provenance] Missing Issuer v3.2 metadata: {issuer_meta}")
    prov["issuer_v32_meta"] = {
        "path": str(issuer_meta.resolve()),
        "bytes": int(issuer_meta.stat().st_size),
        "sha256": sha256_file(issuer_meta),
    }
    if cfg.secondary_issuer_model_dir is not None:
        sec_meta = check_unsealed(cfg.secondary_issuer_model_dir) / "exact_key_meta.json"
        if not sec_meta.is_file():
            raise FileNotFoundError(f"[v15_provenance] Missing secondary Issuer metadata: {sec_meta}")
        prov["secondary_issuer_meta"] = {
            "path": str(sec_meta.resolve()),
            "bytes": int(sec_meta.stat().st_size),
            "sha256": sha256_file(sec_meta),
        }

    return {
        "engines": prov,
        "pass2_enabled": bool(cfg.pass2_enabled),
        "pass2_checkpoints": {},
        "forbidden_cols_blocked": sorted(FORBIDDEN_V15_COLS),
    }


def _select_stagea_top_k(
    slots: pl.DataFrame,
    *,
    k_db: int = 64,
    k_edit: int = 16,
    k_wri: int = 16,
) -> pl.DataFrame:
    """Select clean Stage-A candidate slate (`DB<=k_db`, `SA_edit<=k_edit`, `SA_wri<=k_wri`) without `s2`.

    Deduplicates by canonical `(qid, metric_key)` (keeping the highest upstream rank per key)
    within each route BEFORE applying route caps so upstream duplicates never displace unique keys.
    """
    df = slots.with_columns(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("smiles").cast(pl.String),
    )
    if "metric_key" not in df.columns:
        df = df.with_columns(pl.col("ik14").str.slice(0, 14).alias("metric_key"))
    is_wri_raw = (
        pl.col("written").cast(pl.Boolean).fill_null(False)
        if "written" in df.columns
        else pl.lit(False)
    )
    is_mem_raw = (
        pl.col("member").cast(pl.Boolean).fill_null(False)
        if "member" in df.columns
        else ~is_wri_raw
    )
    is_gen_raw = (
        pl.col("generated").cast(pl.Boolean).fill_null(False)
        if "generated" in df.columns
        else pl.lit(False)
    )
    is_db_expr = (~is_wri_raw) & is_mem_raw
    is_edit_expr = (~is_wri_raw) & (~is_mem_raw)
    is_wri_expr = is_wri_raw | (is_gen_raw & (~is_db_expr) & (~is_edit_expr))

    # Order within each bucket strictly by clean Stage-A inverse/writer/f0 score (`s` -> `q` -> `f0`),
    # NEVER `release` / `s2` / `in_library` (already stripped on ingestion!).
    avail_rank_cols = [pl.col(c).cast(pl.Float64) for c in ("s", "q", "f0") if c in df.columns]
    rank_expr = pl.coalesce(avail_rank_cols).fill_null(-1e9) if avail_rank_cols else pl.lit(0.0)
    df = df.with_columns(
        is_db_expr.alias("is_db"),
        pl.lit(True).alias("is_stagea"),
        is_wri_expr.alias("is_wri_stagea"),
        is_edit_expr.alias("is_edit_stagea"),
        pl.lit(False).alias("is_pass2_c3"),
        pl.lit(False).alias("is_gc_v3"),
        rank_expr.alias("_v15_ord"),
    )

    parts: list[pl.DataFrame] = []
    for mask_col, cap in (("is_db", k_db), ("is_edit_stagea", k_edit), ("is_wri_stagea", k_wri)):
        sub = (
            df.filter(pl.col(mask_col))
            .sort(["qid", "_v15_ord", "ik14"], descending=[False, True, False])
            .unique(["qid", "metric_key"], keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True)
            .head(int(cap))
        )
        if sub.height > 0:
            parts.append(sub)
    if not parts:
        return df.head(0).drop("_v15_ord")
    combined = pl.concat(parts, how="vertical_relaxed")
    # Preserve cross-route multiplicity BEFORE final (qid, ik14) dedup.
    mk_counts = combined.group_by(["qid", "metric_key"]).len().rename({"len": "_mk_cnt"})
    out = (
        combined.join(mk_counts, on=["qid", "metric_key"], how="left")
        .with_columns((pl.col("_mk_cnt") > 1).alias("is_multi_route"))
        .drop("_mk_cnt")
        .sort(["qid", "is_db", "_v15_ord", "ik14"], descending=[False, True, True, False])
        .unique(["qid", "ik14"], keep="first", maintain_order=True)
        .drop("_v15_ord")
    )
    return out


def prepare_v15_stagea_slate(
    slots_df: pl.DataFrame,
    *,
    ranked_path: Path | None = None,
    db_structures_path: Path | None = None,
    curated_flags_path: Path | None = None,
    k_db: int = 64,
    k_edit: int = 16,
    k_wri: int = 16,
    workers: int = 4,
) -> pl.DataFrame:
    """Prepare a clean Stage-A slate with canonical `metric_key` and clean DB priors (ZERO `s2`/`pc_sids`/`in_library`)."""
    # Drop any forbidden columns immediately on ingestion.
    drop_forb = [c for c in slots_df.columns if c.lower() in FORBIDDEN_V15_COLS]
    clean_slots = slots_df.drop(drop_forb) if drop_forb else slots_df

    # Pre-cap each route to 3x the target cap (192/48/48) BEFORE computing canonical RDKit metric_key
    # so massive un-capped Stage-A tables (millions of raw rows) do not burn 20+ min of CPU RDKit parsing,
    # while still giving 3x headroom for upstream tautomer/stereo aliases before the final 64/16/16 cap!
    clean_slots = _select_stagea_top_k(
        clean_slots,
        k_db=max(int(k_db) * 3, 192),
        k_edit=max(int(k_edit) * 3, 48),
        k_wri=max(int(k_wri) * 3, 48),
    )

    # Compute canonical tautomer-free stereo-free metric_key on unique SMILES BEFORE final route capping so
    # upstream raw aliases of one key can NEVER displace distinct keys in any 64/16/16 route cap!
    uniq_smis = clean_slots["smiles"].drop_nulls().unique().to_list()
    if uniq_smis:
        mkeys_arr = chem_metric_keys(uniq_smis, workers=min(int(workers), 4))
        smi_to_mk = dict(zip(uniq_smis, [_decode_ik14(k) for k in mkeys_arr], strict=True))
    else:
        smi_to_mk = {}
    mk_list = [
        smi_to_mk.get(str(s or ""), "") or _decode_ik14(ik)
        for s, ik in zip(clean_slots["smiles"].to_list(), clean_slots["ik14"].to_list(), strict=True)
    ]
    clean_slots = clean_slots.with_columns(pl.Series("metric_key", mk_list, dtype=pl.String))

    slate = _select_stagea_top_k(clean_slots, k_db=k_db, k_edit=k_edit, k_wri=k_wri)

    # Attach missing formulas from ranked.parquet if available (NEVER reading `s2` or `in_library`!).
    if ranked_path is not None and ranked_path.is_file():
        r_schema = set(pl.scan_parquet(ranked_path).collect_schema().names())
        if "formula" in r_schema and "formula" not in slate.columns:
            keys_lazy = slate.select("qid", "ik14").unique(["qid", "ik14"]).lazy()
            rf = (
                pl.scan_parquet(ranked_path)
                .select(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String), pl.col("formula").cast(pl.String))
                .join(keys_lazy, on=["qid", "ik14"], how="semi")
                .unique(["qid", "ik14"], keep="first")
                .collect(engine="streaming")
            )
            slate = slate.join(rf, on=["qid", "ik14"], how="left")

    if "formula" not in slate.columns:
        slate = slate.with_columns(pl.lit("").alias("formula"))
    slate = _fill_missing_formulas_by_smiles(slate)

    # Derive c2 `pmi = q - prior` when `aligned/serve.py` emitted `q` and `prior` without `pmi`.
    if "q" in slate.columns and "prior" in slate.columns:
        pmi_calc = pl.col("q").cast(pl.Float64) - pl.col("prior").cast(pl.Float64)
        if "pmi" in slate.columns:
            pmi_raw = pl.col("pmi").cast(pl.Float64)
            slate = slate.with_columns(
                pl.when(pmi_raw.is_not_null() & pmi_raw.is_finite()).then(pmi_raw).otherwise(pmi_calc).alias("pmi")
            )
        else:
            slate = slate.with_columns(pmi_calc.alias("pmi"))

    # Attach clean DB structure priors ONLY (strictly allowlisted, ZERO `pc_sids` / `in_library`!).
    if db_structures_path is not None and db_structures_path.is_file():
        s_schema = set(pl.scan_parquet(db_structures_path).collect_schema().names())
        key_col = "ik14" if "ik14" in s_schema else ("key" if "key" in s_schema else None)
        avail = [c for c in CLEAN_DB_PRIOR_COLS if c in s_schema]
        if key_col is not None and avail:
            need_keys = slate.filter(pl.col("is_db")).select(pl.col("ik14").alias(key_col)).unique().lazy()
            pri = (
                pl.scan_parquet(db_structures_path)
                .select([pl.col(key_col).cast(pl.String).str.slice(0, 14).alias("ik14"), *[pl.col(c) for c in avail]])
                .join(need_keys.rename({key_col: "ik14"}), on="ik14", how="semi")
                .unique("ik14", keep="first")
                .collect(engine="streaming")
            )
            drop_existing = [c for c in avail if c in slate.columns]
            if drop_existing:
                slate = slate.drop(drop_existing)
            slate = slate.join(pri, on="ik14", how="left")

    # Join curated DB flags (`in_hmdb`, `in_chebi`, `in_lipidmaps`, `in_npatlas`) from `curated_flags.parquet`.
    eff_curated = curated_flags_path
    if eff_curated is None and db_structures_path is not None:
        cand_cf = db_structures_path.parent / "curated_flags.parquet"
        if cand_cf.is_file():
            eff_curated = cand_cf
    if eff_curated is not None and eff_curated.is_file():
        cf_schema = set(pl.scan_parquet(eff_curated).collect_schema().names())
        cf_key = "ik14" if "ik14" in cf_schema else ("key" if "key" in cf_schema else None)
        cf_cols = [c for c in ("in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas") if c in cf_schema]
        if cf_key is not None and cf_cols:
            need_keys_cf = slate.filter(pl.col("is_db")).select(pl.col("ik14")).unique().lazy()
            cf_df = (
                pl.scan_parquet(eff_curated)
                .select([pl.col(cf_key).cast(pl.String).str.slice(0, 14).alias("ik14"), *[pl.col(c) for c in cf_cols]])
                .join(need_keys_cf, on="ik14", how="semi")
                .unique("ik14", keep="first")
                .collect(engine="streaming")
            )
            drop_cf = [c for c in cf_cols if c in slate.columns]
            if drop_cf:
                slate = slate.drop(drop_cf)
            slate = slate.join(cf_df, on="ik14", how="left")

    # Zero-fill clean DB prior columns on non-DB rows.
    prior_exprs: list[pl.Expr] = []
    for c in CLEAN_DB_PRIOR_COLS:
        if c in _CLEAN_DB_NUMERIC_PRIOR_COLS:
            if c in slate.columns:
                prior_exprs.append(
                    pl.when(pl.col("is_db")).then(pl.col(c).cast(pl.Float64).fill_null(0.0)).otherwise(0.0).alias(c)
                )
            else:
                prior_exprs.append(pl.lit(0.0, dtype=pl.Float64).alias(c))
        else:
            if c in slate.columns:
                prior_exprs.append(
                    pl.when(pl.col("is_db")).then(pl.col(c).cast(pl.Boolean).fill_null(False)).otherwise(False).alias(c)
                )
            else:
                prior_exprs.append(pl.lit(False, dtype=pl.Boolean).alias(c))
    slate = slate.with_columns(prior_exprs)

    assert_no_forbidden_v15_cols(slate.columns, context="prepare_v15_stagea_slate")
    return slate.sort(["qid", "ik14"])


def _clear_cuda(device: torch.device) -> float:
    """Synchronize, read peak VRAM (GiB), clear cache, and reset peak stats."""
    if device.type != "cuda":
        return 0.0
    torch.cuda.synchronize(device)
    peak_gib = float(torch.cuda.max_memory_allocated(device)) / (1024**3)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return round(peak_gib, 3)


def _split_heavy_by_frags_store(
    cdf: pl.DataFrame,
    frag_off: np.ndarray,
    *,
    max_frags_per_unit: int = 120_000,
) -> tuple[pl.DataFrame, list[pl.DataFrame]]:
    """Split queries whose candidate fragment sum exceeds `max_frags_per_unit` into bounded chunks."""
    rows_arr = cdf["row"].to_numpy().astype(np.int64)
    n_frags = (frag_off[rows_arr + 1] - frag_off[rows_arr]).astype(np.int64)
    qids = cdf["qid"].to_numpy().astype(np.int64)
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0])
    end = np.r_[beg[1:], len(q_ord)]

    norm_idx: list[np.ndarray] = []
    heavy_chunks: list[pl.DataFrame] = []
    for b, e in zip(beg, end, strict=True):
        idx = order[b:e]
        tot = int(n_frags[idx].sum())
        if tot <= max_frags_per_unit:
            norm_idx.append(idx)
        else:
            cur: list[int] = []
            cur_f = 0
            for i in idx.tolist():
                fi = int(n_frags[i])
                if cur and cur_f + fi > max_frags_per_unit:
                    heavy_chunks.append(cdf[cur])
                    cur = [i]
                    cur_f = fi
                else:
                    cur.append(i)
                    cur_f += fi
            if cur:
                heavy_chunks.append(cdf[cur])
    norm_df = cdf[np.concatenate(norm_idx)] if norm_idx else cdf.head(0)
    return norm_df, heavy_chunks


def _compute_heavy_qid_beta_duel(
    model: SpecUni,
    qdf: pl.DataFrame,
    spec_dir: Path,
    hq_set: set[int],
    *,
    scored_df: pl.DataFrame | None = None,
    dmode: str = "none",
    s_max: int | None = None,
) -> tuple[float, dict[int, float] | None]:
    """Return `(default_beta_duel, optional_per_qid_beta_duel)` supporting both scalar and 4-regime `beta_regime`.

    Prefers the exact `specuni_regime_id` emitted by `score_specuni_panel` (computed from the exact
    post-denoise, capped-`s_max` kept scans packed into `SpecUni.forward`), falling back to
    `denoise_packed_spectra` + `select_diverse_scans` when `specuni_regime_id` is absent.
    """
    beta_duel = float(model.beta_duel.detach().cpu().item()) if hasattr(model, "beta_duel") else 1.0
    beta_regime = getattr(model, "beta_regime", None)
    if beta_regime is None:
        return beta_duel, None
    bd_vec = torch.nn.functional.softplus(beta_regime.beta_duel_raw).detach().cpu().numpy().astype(np.float64)
    if scored_df is not None and "specuni_regime_id" in scored_df.columns and "qid" in scored_df.columns:
        sub = (
            scored_df.filter(pl.col("qid").is_in(list(hq_set)))
            .group_by("qid")
            .agg(pl.col("specuni_regime_id").first().alias("_rid"))
        )
        by_qid: dict[int, float] = {
            int(row["qid"]): float(bd_vec[max(0, min(3, int(row["_rid"])))])
            for row in sub.iter_rows(named=True)
            if row["_rid"] is not None
        }
        return beta_duel, by_qid

    from casmi.specuni.denoise import DenoiseConfig, denoise_packed_spectra
    from casmi.specuni.eval import select_diverse_scans

    sp_raw = PackedSpectra.load(spec_dir)
    sp_den, _, _ = denoise_packed_spectra(sp_raw, DenoiseConfig.from_mode(str(dmode)))
    ce_all = np.asarray(sp_den.ce, dtype=np.float32)
    eff_s_max = int(s_max) if s_max is not None else int(getattr(getattr(model, "cfg", None), "s_max", 12))
    q_sub = qdf.filter(pl.col("qid").is_in(list(hq_set))).select("qid", "spectra")
    by_qid = {}
    for row in q_sub.iter_rows(named=True):
        sids = select_diverse_scans(list(row["spectra"]), sp_den, eff_s_max)
        is_multi = len(sids) > 1
        has_ce = bool(np.any(np.isfinite(ce_all[sids]) & (ce_all[sids] > 0.0))) if sids else False
        rid = (0 if has_ce else 2) + (0 if is_multi else 1)
        by_qid[int(row["qid"])] = float(bd_vec[rid])
    return beta_duel, by_qid


def _apply_intact_top32_duel(
    model: SpecUni,
    scored_df: pl.DataFrame,
    cdf: pl.DataFrame,
    qdf: pl.DataFrame,
    spec_dir: Path,
    gs: GatheredStore,
    device: torch.device,
    *,
    heavy_qids: Sequence[int],
    dmode: str,
    top_k: int = 32,
    max_frags_per_unit: int = 120_000,
    overflow_stats: dict[str, int],
) -> pl.DataFrame:
    """Replace chunk-dependent `s_duel` on `heavy_qids` with a single intact Top-`top_k` finalist duel pass.

    Matches `scripts/specworld/score_equal_stagea_physics.py:894-985` exactly:
    selects Top-`top_k` finalists per heavy query strictly by exact chunk-independent
    `score_no_duel = specuni_score - beta_duel[regime_id] * specuni_s_duel` (deterministic tie-break
    by `ik14` ascending), runs ONE intact forward pass per heavy query, and sets non-finalists outside
    Top-`top_k` to `specuni_score = score_no_duel` and `specuni_s_duel = NaN` so ZERO rows ever carry
    chunk-dependent duel scores.
    """
    if not heavy_qids:
        return scored_df
    hset = set(int(q) for q in heavy_qids)
    unsplit = scored_df.filter(~pl.col("qid").is_in(list(hset)))
    heavy_base = scored_df.filter(pl.col("qid").is_in(list(hset)))

    beta_duel, beta_duel_by_qid = _compute_heavy_qid_beta_duel(
        model, qdf, spec_dir, hset, scored_df=heavy_base, dmode=dmode
    )
    if beta_duel_by_qid is not None and "qid" in heavy_base.columns:
        bd_expr = (
            pl.col("qid")
            .cast(pl.Int64)
            .replace_strict(beta_duel_by_qid, default=float(beta_duel), return_dtype=pl.Float64)
        )
    else:
        bd_expr = pl.lit(float(beta_duel))
    ranked = (
        heavy_base.with_columns(
            (
                pl.col("specuni_score").cast(pl.Float64)
                - bd_expr * pl.col("specuni_s_duel").cast(pl.Float64)
            ).alias("_no_duel")
        )
        .sort(["qid", "_no_duel", "ik14"], descending=[False, True, False])
        .with_columns(pl.int_range(1, pl.len() + 1).over("qid").alias("_rk"))
    )
    fin_keys = ranked.filter(pl.col("_rk") <= int(top_k)).select("qid", "ik14")
    non_fin = (
        ranked.filter(pl.col("_rk") > int(top_k))
        .with_columns(
            pl.col("_no_duel").alias("specuni_score"),
            pl.lit(float("nan")).cast(pl.Float64).alias("specuni_s_duel"),
        )
        .drop("_no_duel", "_rk")
    )

    fin_cdf = cdf.join(fin_keys, on=["qid", "ik14"], how="inner")
    fin_qdf = qdf.filter(pl.col("qid").is_in(list(hset)))
    if fin_cdf.is_empty():
        return pl.concat([unsplit, non_fin], how="vertical_relaxed")
    fin_scored = score_specuni_panel(
        model,
        fin_qdf,
        fin_cdf,
        spec_dir,
        spec_dir,
        device,
        id_col="qid",
        batch_queries=max(1, min(4, len(hset))),
        chunk_k=int(top_k),
        max_frags=int(max_frags_per_unit),
        denoise_mode=dmode,
        store=gs,
        overflow_stats=overflow_stats,
    )
    common_cols = [c for c in scored_df.columns if c in fin_scored.columns]
    return pl.concat(
        [unsplit.select(common_cols), fin_scored.select(common_cols), non_fin.select(common_cols)],
        how="vertical_relaxed",
    )


def _resolve_specuni_col_prefix(ckpt_path: Path, configured_prefix: str = "auto") -> str:
    """Resolve SpecUni output column prefix (`su36_`, `su35p1_`, `su35_`, `su34_`, or `su33_`)."""
    if configured_prefix and configured_prefix != "auto":
        return str(configured_prefix)
    low = str(ckpt_path).lower()
    if "v36" in low:
        return "su36_"
    if "v35p1" in low:
        return "su35p1_"
    if "v35" in low:
        return "su35_"
    if "v34" in low:
        return "su34_"
    return "su33_"


def _score_specuni_v33_live(
    ckpt_path: Path,
    slate: pl.DataFrame,
    qdf: pl.DataFrame,
    spec_dir: Path,
    mc: Any,
    ms: MolStore,
    device: torch.device,
    *,
    max_frags_per_unit: int = 120_000,
    chunk_k: int = 24,
    batch_queries: int = 4,
    top_k_duel: int = 32,
    col_prefix: str = "auto",
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score `SpecUni v33/v34` in FP16 with `cap120k + chunk_k=24` + intact Top-32 duel."""
    pref = _resolve_specuni_col_prefix(ckpt_path, col_prefix)
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    ckpt = torch.load(check_unsealed(ckpt_path), map_location="cpu", weights_only=False)
    su_cfg = SpecUniConfig(**ckpt["config"])
    model = SpecUni(su_cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    dmode = str(getattr(su_cfg, "denoise_mode", "abc"))

    uniq_smis = slate["smiles"].drop_nulls().unique().to_list()
    found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    uniq_mc = np.sort(found["row"].unique().to_numpy().astype(np.int64))
    mc_to_local = {int(r): i for i, r in enumerate(uniq_mc)}
    found_loc = found.with_columns(pl.col("row").cast(pl.Int64).replace_strict(mc_to_local).alias("local_row"))
    cdf = (
        slate.select("qid", "ik14", "smiles")
        .join(found_loc.select("smiles", pl.col("local_row").alias("row")), on="smiles", how="inner")
        .with_columns(pl.lit(False).alias("is_true"))
    )

    gs = GatheredStore(ms, uniq_mc)
    norm_df, heavy_chunks = _split_heavy_by_frags_store(cdf, gs.frag_off, max_frags_per_unit=max_frags_per_unit)

    ov: dict[str, int] = {}
    parts: list[pl.DataFrame] = []
    if not norm_df.is_empty():
        parts.append(
            score_specuni_panel(
                model,
                qdf,
                norm_df,
                spec_dir,
                spec_dir,
                device,
                id_col="qid",
                batch_queries=max(1, int(batch_queries)),
                chunk_k=int(chunk_k),
                max_frags=int(max_frags_per_unit),
                denoise_mode=dmode,
                store=gs,
                overflow_stats=ov,
            )
        )
    if heavy_chunks:
        # Score all heavy chunks in ONE `score_specuni_panel` call via synthetic `_cid` bag IDs
        # so spectra denoising runs once and `split_eval_bags_by_frags` packs chunks efficiently.
        q_spec_lookup = dict(qdf.select("qid", "spectra").iter_rows())
        ch_dfs: list[pl.DataFrame] = []
        ch_q_rows: list[dict[str, Any]] = []
        cid_to_qid: dict[int, int] = {}
        for ci, ch in enumerate(heavy_chunks):
            orig_q = int(ch["qid"][0])
            cid_to_qid[ci] = orig_q
            ch_dfs.append(ch.with_columns(pl.lit(ci, dtype=pl.Int64).alias("_cid")))
            ch_q_rows.append({"_cid": ci, "spectra": q_spec_lookup[orig_q]})
        ch_cdf_all = pl.concat(ch_dfs, how="vertical_relaxed")
        ch_qdf_all = pl.DataFrame(ch_q_rows)
        ch_scored = score_specuni_panel(
            model,
            ch_qdf_all,
            ch_cdf_all,
            spec_dir,
            spec_dir,
            device,
            id_col="_cid",
            batch_queries=max(1, int(batch_queries)),
            chunk_k=int(chunk_k),
            max_frags=int(max_frags_per_unit),
            denoise_mode=dmode,
            store=gs,
            overflow_stats=ov,
        )
        ch_scored = ch_scored.with_columns(
            pl.col("_cid").cast(pl.Int64).replace_strict(cid_to_qid).alias("qid")
        ).drop("_cid")
        parts.append(ch_scored)
    if not parts:
        del model, gs
        peak_gib = _clear_cuda(device)
        empty_su = pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "ik14": pl.String,
                f"{pref}score": pl.Float64,
                f"{pref}ll_fwd": pl.Float64,
                f"{pref}r_cross": pl.Float64,
                f"{pref}s_duel": pl.Float64,
            }
        )
        return empty_su, {
            "wall_s": round(time.monotonic() - t0, 2),
            "peak_vram_gib": peak_gib,
            "n_rows": 0,
            "n_heavy_qids": 0,
            "col_prefix": pref,
            "overflow_stats": ov,
        }
    scored = pl.concat(parts, how="vertical_relaxed") if len(parts) > 1 else parts[0]
    heavy_qids: list[int] = []
    if heavy_chunks:
        heavy_qids = sorted(set(int(q) for ch in heavy_chunks for q in ch["qid"].unique().to_list()))
        scored = _apply_intact_top32_duel(
            model,
            scored,
            cdf,
            qdf,
            spec_dir,
            gs,
            device,
            heavy_qids=heavy_qids,
            dmode=dmode,
            top_k=int(top_k_duel),
            max_frags_per_unit=int(max_frags_per_unit),
            overflow_stats=ov,
        )

    out_df = scored.select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("specuni_score").cast(pl.Float64).alias(f"{pref}score"),
        pl.col("specuni_ll_fwd").cast(pl.Float64).alias(f"{pref}ll_fwd"),
        pl.col("specuni_r_cross").cast(pl.Float64).alias(f"{pref}r_cross"),
        pl.col("specuni_s_duel").cast(pl.Float64).alias(f"{pref}s_duel"),
    )
    del model, gs, scored
    peak_gib = _clear_cuda(device)
    wall_s = round(time.monotonic() - t0, 2)
    return out_df, {
        "wall_s": wall_s,
        "peak_vram_gib": peak_gib,
        "n_rows": int(out_df.height),
        "n_heavy_qids": len(heavy_qids),
        "col_prefix": pref,
        "overflow_stats": ov,
    }


def _topk_cosine_cpu(
    z_q: np.ndarray,
    emb: np.ndarray,
    blocked: np.ndarray | None,
    top_n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact cosine top-`top_n` retrieval on CPU in memory-bounded chunks."""
    nq = z_q.shape[0]
    n_lib = emb.shape[0]
    k = min(int(top_n), n_lib)
    top_v = np.full((nq, k), -1e9, dtype=np.float32)
    top_i = np.zeros((nq, k), dtype=np.int64)
    chunk = 65_536
    z_q32 = np.ascontiguousarray(z_q, dtype=np.float32)
    for lo in range(0, n_lib, chunk):
        hi = min(n_lib, lo + chunk)
        sub = np.asarray(emb[lo:hi], dtype=np.float32)
        sims = z_q32 @ sub.T
        if blocked is not None:
            b_sub = blocked[lo:hi]
            if b_sub.any():
                sims[:, b_sub] = -1e9
        c_k = min(k, hi - lo)
        idx_c = np.argpartition(-sims, c_k - 1, axis=1)[:, :c_k]
        val_c = np.take_along_axis(sims, idx_c, axis=1)
        idx_c = idx_c + lo
        cat_v = np.concatenate([top_v, val_c], axis=1)
        cat_i = np.concatenate([top_i, idx_c], axis=1)
        sel = np.argpartition(-cat_v, k - 1, axis=1)[:, :k]
        top_v = np.take_along_axis(cat_v, sel, axis=1)
        top_i = np.take_along_axis(cat_i, sel, axis=1)
    ord_k = np.argsort(-top_v, axis=1)
    return np.take_along_axis(top_v, ord_k, axis=1), np.take_along_axis(top_i, ord_k, axis=1)


def _pack_morgan_u64_from_smiles(smiles_list: Sequence[str]) -> dict[str, np.ndarray]:
    """Compute big-endian uint64[32] Morgan r=2 2048-bit fingerprints once per distinct SMILES."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: dict[str, np.ndarray] = {}
    zero = np.zeros(32, dtype=np.uint64)
    for s in smiles_list:
        if not s or s in out:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out[s] = zero
        else:
            bits = gen.GetFingerprintAsNumPy(mol).astype(np.uint8)
            out[s] = np.packbits(bits, bitorder="big").view(np.uint64)
    return out


def _batch_tanimoto_u64(
    cand_fps: np.ndarray,
    ref_fps: np.ndarray,
    ref_cos: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Morgan Tanimoto max and cosine-weighted max between candidates and retrieved analogs.

    When `valid_mask` (`(C, M)` bool) is provided, invalid/self-matched pairs are zeroed BEFORE
    taking the per-candidate maximum.
    """
    # cand_fps: (C, 32) uint64, ref_fps: (M, 32) uint64, ref_cos: (M,) float32
    if cand_fps.shape[0] == 0 or ref_fps.shape[0] == 0:
        z = np.zeros(cand_fps.shape[0], dtype=np.float32)
        return z, z
    c_u8 = cand_fps.view(np.uint8)
    r_u8 = ref_fps.view(np.uint8)
    # Lookup table for byte popcount
    lut = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.int32)
    c_pop = lut[c_u8].sum(axis=1).astype(np.float32)  # (C,)
    r_pop = lut[r_u8].sum(axis=1).astype(np.float32)  # (M,)
    inter = lut[c_u8[:, None, :] & r_u8[None, :, :]].sum(axis=2).astype(np.float32)  # (C, M)
    union = np.maximum(c_pop[:, None] + r_pop[None, :] - inter, 1.0)
    tan = inter / union
    if valid_mask is not None:
        tan = np.where(valid_mask, tan, 0.0)
    cos_pos = np.clip(ref_cos.astype(np.float32), 0.0, 1.0)[None, :]
    max_tan = tan.max(axis=1).astype(np.float32)
    cos_tan = (tan * cos_pos).max(axis=1).astype(np.float32)
    return max_tan, cos_tan


def _score_specdelta_v2_and_se3_live(
    sdelta_ckpt: Path,
    se3_ckpt: Path,
    se3_cache_dir: Path,
    c1_corpus_dir: Path,
    slate: pl.DataFrame,
    qdf: pl.DataFrame,
    spec_dir: Path,
    mc: Any,
    ms: MolStore,
    device: torch.device,
    *,
    top_m: int = 8,
    use_fp16: bool = True,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score `SpecDelta v2` + `SpecEmbed-v3` analog-Tanimoto (`ana_lib_max`, `ana_lib_cos_tan`, `ana_uni_max`)."""
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    validate_specembed_index_compatibility(check_unsealed(se3_cache_dir), se_ckpt_path=check_unsealed(se3_ckpt))
    se_model, _ = load_specembed_checkpoint(check_unsealed(se3_ckpt), device)
    se_model.eval()

    se_keys = pl.read_parquet(check_unsealed(se3_cache_dir / "keys.parquet"))
    lib_struct = pl.read_parquet(
        check_unsealed(c1_corpus_dir / "structures.parquet"),
        columns=["mol_id", "smiles", "mass", "key"],
    )
    bank_df = se_keys.join(lib_struct.select("mol_id", "smiles", "mass"), on="mol_id", how="left", maintain_order="left")
    bank_keys = [_decode_ik14(k) for k in bank_df["key"].to_list()]
    bank_smis = [str(s or "") for s in bank_df["smiles"].to_list()]
    bank_masses = bank_df["mass"].fill_null(0.0).to_numpy().astype(np.float64)
    pos_row = bank_df["pos_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
    neg_row = bank_df["neg_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
    rep_row = bank_df["rep_lib_row"].fill_null(-1).to_numpy().astype(np.int64)
    forbid_set = set(exclude_keys or ())
    blocked = np.array(
        [(k in forbid_set) or (not s) or (m <= 0.0) for k, s, m in zip(bank_keys, bank_smis, bank_masses, strict=True)],
        dtype=np.bool_,
    )
    bank_emb = np.load(check_unsealed(se3_cache_dir / "embeddings.npy"), mmap_mode="r")
    lib_store = SpectrumStore(check_unsealed(c1_corpus_dir / "spectra_store"))
    spectra = PackedSpectra.load(spec_dir)

    mc_status = ms.status
    mc_atom_feat = ms.atom_feat
    mc_atom_off = ms.atom_off
    mc_bonds = ms.bonds
    mc_bond_feat = ms.bond_feat
    mc_bond_off = ms.bond_off
    mol_frag_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]] = {}

    uniq_smis = slate["smiles"].drop_nulls().unique().to_list()
    found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    smi_to_mc: dict[str, int] = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))

    q_scans_map: dict[int, list[int]] = {
        int(q): [int(s) for s in (sp or ())]
        for q, sp in qdf.select("qid", "spectra").iter_rows()
        if sp
    }

    cand_groups: dict[int, tuple[list[int], list[str], list[str], list[str], list[str]]] = {}
    for (qv,), grp in slate.group_by("qid", maintain_order=False):
        qid = int(qv)
        if qid not in q_scans_map:
            continue
        mrows = [smi_to_mc.get(str(s or ""), -1) for s in grp["smiles"].to_list()]
        iks = [str(x) for x in grp["ik14"].to_list()]
        mkeys = [_decode_ik14(x) for x in grp["metric_key"].to_list()]
        smis = [str(x or "") for x in grp["smiles"].to_list()]
        forms = [str(x or "") for x in grp["formula"].to_list()]
        cand_groups[qid] = (mrows, iks, mkeys, smis, forms)

    active_qids = sorted(cand_groups.keys())
    if not active_qids:
        del se_model
        peak_gib = _clear_cuda(device)
        empty_sd = pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "ik14": pl.String,
                "sdelta_score": pl.Float64,
                "ana_lib_max": pl.Float64,
                "ana_lib_cos_tan": pl.Float64,
                "ana_uni_max": pl.Float64,
            }
        )
        return empty_sd, {
            "wall_s": round(time.monotonic() - t0, 2),
            "peak_vram_gib": peak_gib,
            "n_rows": 0,
            "n_unique_analogs": 0,
        }
    scan_lists = [q_scans_map[q] for q in active_qids]

    z_q_t, q_is_neg = encode_packed_spectra_specembed(
        se_model, scan_lists, spectra, device, batch_size=2048, use_fp16=use_fp16 and device.type == "cuda"
    )
    del se_model
    top_v, top_i = _topk_cosine_cpu(z_q_t.detach().cpu().numpy(), bank_emb, blocked, top_n=max(24, top_m * 3))

    q_analogs: list[list[tuple[int, float, str]]] = []
    q_uni_analogs: list[list[tuple[int, float, str]]] = []
    uniq_analog_smis: set[str] = set()
    wl_cache: dict[int, tuple[np.ndarray, float] | None] = {}
    peak_cache: dict[tuple[int, bool], tuple[np.ndarray, np.ndarray]] = {}
    pmz_cache: dict[tuple[int, bool], float] = {}

    for qi, qid in enumerate(active_qids):
        is_neg = bool(q_is_neg[qi])
        q_forbid = set(per_qid_exclude_keys.get(qid, ())) if per_qid_exclude_keys else set()
        sel_a: list[tuple[int, float, str]] = []
        sel_u: list[tuple[int, float, str]] = []
        seen_k: set[str] = set()
        seen_u: set[str] = set()
        for j in range(top_i.shape[1]):
            li = int(top_i[qi, j])
            sim = float(top_v[qi, j])
            if sim < -1e5:
                continue
            ak = bank_keys[li]
            if ak in q_forbid:
                continue
            if len(sel_u) < top_m and ak not in seen_u:
                seen_u.add(ak)
                sel_u.append((li, sim, ak))
                uniq_analog_smis.add(bank_smis[li])
            if ak in seen_k:
                continue
            r_pol = int(neg_row[li] if is_neg else pos_row[li])
            if r_pol < 0:
                continue
            if len(sel_a) < top_m:
                seen_k.add(ak)
                sel_a.append((li, sim, ak))
                uniq_analog_smis.add(bank_smis[li])
                if li not in wl_cache:
                    wl_cache[li] = wl_hashes_from_smiles(bank_smis[li])
                ck = (li, is_neg)
                if ck not in peak_cache:
                    r = r_pol if r_pol >= 0 else int(rep_row[li])
                    if r < 0 or r >= len(lib_store):
                        peak_cache[ck] = (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float32))
                        pmz_cache[ck] = 0.0
                    else:
                        lo = int(lib_store.peak_off[r])
                        hi = int(lib_store.peak_off[r + 1])
                        mz = np.asarray(lib_store.mz[lo:hi], dtype=np.float64)
                        inten = np.asarray(lib_store.intensity[lo:hi], dtype=np.float32)
                        w = np.sqrt(np.maximum(inten, 0.0))
                        peak_cache[ck] = merge_peaks_sorted(mz, w, max_peaks=64)
                        pmz_cache[ck] = float(lib_store.precursor_mz[r]) if hasattr(lib_store, "precursor_mz") else 0.0
            if len(sel_a) >= top_m and len(sel_u) >= top_m:
                break
        q_analogs.append(sel_a)
        q_uni_analogs.append(sel_u)

    # Morgan fingerprints for analog-Tanimoto (`ana_lib_max`, `ana_lib_cos_tan`, `ana_uni_max`).
    all_fp_smis = list(set(uniq_smis) | uniq_analog_smis)
    fp_map = _pack_morgan_u64_from_smiles(all_fp_smis)
    zero_fp = np.zeros(32, dtype=np.uint64)

    total_rows = sum(len(cand_groups[q][0]) for q in active_qids)
    x_all = np.zeros((total_rows, top_m, N_PAIR_FEATURES_V2), dtype=np.float16)
    v_all = np.zeros((total_rows, top_m), dtype=np.bool_)
    out_qid = np.empty(total_rows, dtype=np.int64)
    out_ik: list[str] = [""] * total_rows
    out_form: list[str] = [""] * total_rows
    out_ana_lib_max = np.zeros(total_rows, dtype=np.float32)
    out_ana_lib_cw = np.zeros(total_rows, dtype=np.float32)
    out_ana_uni_max = np.zeros(total_rows, dtype=np.float32)

    offset = 0
    for qi, qid in enumerate(active_qids):
        mrows, iks, mkeys, smis, forms = cand_groups[qid]
        n_c = len(mrows)
        mz_q, w_q, pmz_q, c_mass, _ = build_consensus_from_packed(spectra, scan_lists[qi], max_peaks=64)
        is_neg = bool(q_is_neg[qi])
        analogs = q_analogs[qi]
        m_cnt = len(analogs)

        ana_sim = np.zeros(m_cnt, dtype=np.float32)
        ana_mass = np.zeros(m_cnt, dtype=np.float64)
        ana_pmz = np.zeros(m_cnt, dtype=np.float64)
        ana_keys: list[str] = []
        p_mzs, p_ws, a_hs = [], [], []
        p_off = np.zeros(m_cnt + 1, dtype=np.int32)
        a_off = np.zeros(m_cnt + 1, dtype=np.int32)
        ref_fps_list: list[np.ndarray] = []

        for m, (li, sim, ak) in enumerate(analogs):
            ana_sim[m] = np.float32(sim)
            ana_keys.append(ak)
            ref_fps_list.append(fp_map.get(bank_smis[li], zero_fp))
            wl = wl_cache.get(li)
            pmz_a_arr, pw_a = peak_cache[(li, is_neg)]
            ana_pmz[m] = pmz_cache[(li, is_neg)]
            if wl is not None:
                h_a, mass_a = wl
                ana_mass[m] = mass_a
                a_hs.append(h_a)
                a_off[m + 1] = a_off[m] + h_a.shape[0]
            else:
                ana_mass[m] = bank_masses[li]
                a_off[m + 1] = a_off[m]
            p_mzs.append(pmz_a_arr)
            p_ws.append(pw_a)
            p_off[m + 1] = p_off[m] + pmz_a_arr.shape[0]

        ana_mz_cat = np.concatenate(p_mzs) if (p_mzs and p_off[-1] > 0) else np.empty(0, dtype=np.float64)
        ana_w_cat = np.concatenate(p_ws) if (p_ws and p_off[-1] > 0) else np.empty(0, dtype=np.float32)
        ana_h_cat = np.concatenate(a_hs, axis=0) if (a_hs and a_off[-1] > 0) else np.empty((0, 4), dtype=np.uint64)

        cfps = np.stack([fp_map.get(s, zero_fp) for s in smis], axis=0) if n_c > 0 else np.zeros((0, 32), dtype=np.uint64)
        # Mask self-matches (analog key == candidate metric_key) BEFORE computing Tanimoto!
        if m_cnt > 0 and n_c > 0:
            rfps = np.stack(ref_fps_list, axis=0)
            lib_valid = np.array([[ana_keys[m] != mkeys[ci] for m in range(m_cnt)] for ci in range(n_c)], dtype=np.bool_)
            lm, lcw = _batch_tanimoto_u64(cfps, rfps, ana_sim, valid_mask=lib_valid)
            out_ana_lib_max[offset : offset + n_c] = lm
            out_ana_lib_cw[offset : offset + n_c] = lcw

        uni_analogs = q_uni_analogs[qi]
        if uni_analogs and n_c > 0:
            u_fps = np.stack([fp_map.get(bank_smis[li], zero_fp) for li, _, _ in uni_analogs], axis=0)
            u_sim = np.array([sim for _, sim, _ in uni_analogs], dtype=np.float32)
            u_keys = [ak for _, _, ak in uni_analogs]
            u_valid = np.array([[u_keys[m] != mkeys[ci] for m in range(len(u_keys))] for ci in range(n_c)], dtype=np.bool_)
            um, _ = _batch_tanimoto_u64(cfps, u_fps, u_sim, valid_mask=u_valid)
            out_ana_uni_max[offset : offset + n_c] = um

        for ci in range(n_c):
            idx = offset + ci
            out_qid[idx] = qid
            out_ik[idx] = iks[ci]
            out_form[idx] = forms[ci]
            mr = mrows[ci]
            ckey = mkeys[ci]
            if mr < 0 or mr >= len(mc_status) or mc_status[mr] == 2 or m_cnt == 0:
                continue
            ana_valid = np.array([0 if ana_keys[m] == ckey else 1 for m in range(m_cnt)], dtype=np.uint8)
            cached = mol_frag_cache.get(mr)
            if cached is None:
                a0, a1 = int(mc_atom_off[mr]), int(mc_atom_off[mr + 1])
                b0, b1 = int(mc_bond_off[mr]), int(mc_bond_off[mr + 1])
                f_lo, f_hi, f_cuts, _, f_formula = ms.fragments(mr)
                _, u_mass = ms.formula_table(mr)
                f_form, f_mass, cand_mass = prepare_sorted_cand_formulas(f_formula, u_mass)
                hashes_c = wl_atom_hashes(mc_atom_feat[a0:a1], mc_bonds[b0:b1], mc_bond_feat[b0:b1])
                cached = (f_lo, f_hi, f_cuts, f_form, f_mass, float(cand_mass), hashes_c)
                mol_frag_cache[mr] = cached
            f_lo, f_hi, f_cuts, f_form, f_mass, cand_mass, hashes_c = cached
            if f_mass.shape[0] == 0:
                continue
            feats = score_candidate_against_analogs_v2(
                mz_q,
                w_q,
                float(pmz_q),
                float(c_mass),
                float(cand_mass),
                hashes_c,
                f_lo,
                f_hi,
                f_cuts,
                f_form,
                f_mass,
                ana_valid,
                ana_sim,
                ana_mass,
                ana_pmz,
                ana_mz_cat,
                ana_w_cat,
                p_off,
                ana_h_cat,
                a_off,
                False,
                0,
            )
            x_all[idx, :m_cnt, :] = feats.astype(np.float16)
            v_all[idx, :m_cnt] = ana_valid.astype(np.bool_)
        offset += n_c

    # Score SpecDeltaNetV2 in FP16 per `(qid, formula)` isomer slate.
    sd_ckpt = torch.load(check_unsealed(sdelta_ckpt), map_location="cpu", weights_only=False)
    sd_cfg = SpecDeltaV2Config(**sd_ckpt["config"])
    sd_model = SpecDeltaNetV2(sd_cfg).to(device).eval()
    sd_model.load_state_dict(sd_ckpt["model"], strict=True)
    sd_scores = np.zeros(total_rows, dtype=np.float64)
    qf_groups: dict[tuple[int, str], list[int]] = {}
    for idx in range(total_rows):
        qf_groups.setdefault((int(out_qid[idx]), out_form[idx]), []).append(idx)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if (use_fp16 and device.type == "cuda") else torch.no_grad()
    with torch.inference_mode():
        for idxs in qf_groups.values():
            idx_arr = np.asarray(idxs, dtype=np.int64)
            xb = torch.from_numpy(x_all[idx_arr]).to(device=device, dtype=torch.float32)
            vb = torch.from_numpy(v_all[idx_arr]).to(device=device)
            with amp_ctx:
                pred_s, _ = sd_model(xb, vb)
            sd_scores[idx_arr] = pred_s.float().cpu().numpy().astype(np.float64)

    del sd_model
    n_uniq_analogs = len(uniq_analog_smis)
    mol_frag_cache.clear()
    wl_cache.clear()
    peak_cache.clear()
    fp_map.clear()
    del (
        bank_df,
        bank_keys,
        bank_smis,
        bank_masses,
        bank_emb,
        pos_row,
        neg_row,
        rep_row,
        blocked,
        lib_struct,
        se_keys,
        x_all,
        v_all,
    )
    peak_gib = _clear_cuda(device)
    out_df = pl.DataFrame(
        {
            "qid": out_qid,
            "ik14": out_ik,
            "sdelta_score": sd_scores,
            "ana_lib_max": out_ana_lib_max,
            "ana_lib_cos_tan": out_ana_lib_cw,
            "ana_uni_max": out_ana_uni_max,
        }
    )
    return out_df, {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_gib,
        "n_rows": int(out_df.height),
        "n_unique_analogs": n_uniq_analogs,
    }


def _score_e2e_equal_live(
    e2e_v10_ckpt: Path,
    e2e_v2_ckpt: Path,
    backbone_ckpt: Path,
    slate: pl.DataFrame,
    queries_df: pl.DataFrame,
    spectra_store: SpectrumStore,
    work_dir: Path,
    device: torch.device,
    *,
    max_scans: int = 16,
    workers: int = 4,
    use_fp16: bool = True,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score `E2E-v10.2` and `E2E-v2` in FP16 (`max_scans=16`) across all Stage-A rows."""
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        if use_fp16:
            configure_fp16()

    e2e_dir = work_dir / "e2e_pack"
    if e2e_dir.exists():
        shutil.rmtree(e2e_dir)
    e2e_dir.mkdir(parents=True, exist_ok=True)
    capped_q = cap_query_spectra_for_pack(
        queries_df.select(pl.col("qid").cast(pl.Int64), "spectra").sort("qid"),
        spectra_store,
        max_scans=int(max_scans),
    )

    from casmi import receipt
    from casmi.forward.train import TrainConfig
    from casmi.omni import evaluate as omni

    # Pack spectra + candidates + edges + CountFP sidecar.
    pack_dir = e2e_dir / "packed"
    nominees = slate.select("qid", "ik14", "smiles", "formula").with_columns(pl.lit(False).alias("is_true"))
    nominees_p = e2e_dir / "nominees.parquet"
    nominees.write_parquet(nominees_p)
    q_p = e2e_dir / "queries.parquet"
    capped_q.write_parquet(q_p)

    fwd_cfg = TrainConfig()
    omni.pack(
        pack_dir,
        nominees,
        capped_q,
        spectra_store,
        fwd_cfg,
        {"nominees": nominees_p, "queries": q_p},
        workers=compile_cache.pool_size(workers),
    )
    row_id = hashlib.sha256((pack_dir / "table.parquet").read_bytes()).hexdigest()
    for entry in ("build.json", "packed/packed.json"):
        ep = pack_dir / entry
        if ep.is_file():
            receipt.write(ep, json.loads(ep.read_text()) | {"rows_id": row_id})
    from casmi.e2s.ktrain import keys_of

    bb_ckpt = check_unsealed(backbone_ckpt)
    bb_cfg = omni.network_config(bb_ckpt, None)
    adducts = tuple(torch.load(bb_ckpt, map_location="cpu", mmap=True, weights_only=False)["omni"]["adducts"])
    has_existing_e2e = "e2e_score" in slate.columns and "e2e_v2_score" in slate.columns
    tbl_raw = pl.read_parquet(pack_dir / "table.parquet")
    qid_dtype = tbl_raw.schema["qid"]
    ik14_dtype = tbl_raw.schema["ik14"]
    q_pq = pl.read_parquet(pack_dir / "queries.parquet", columns=["qid", "spectra"])
    valid_qids_capped = (
        capped_q.filter(pl.col("spectra").is_not_null() & (pl.col("spectra").list.len() > 0))
        .select(pl.col("qid").cast(qid_dtype))
        .unique()
    )
    valid_qids_pack = (
        q_pq.filter(pl.col("spectra").is_not_null() & (pl.col("spectra").list.len() > 0))
        .select(pl.col("qid").cast(qid_dtype))
        .unique()
    )
    valid_qids = valid_qids_capped.join(valid_qids_pack, on="qid", how="inner")
    if "smiles" not in tbl_raw.columns:
        tbl = tbl_raw.join(
            slate.select(
                pl.col("qid").cast(qid_dtype),
                pl.col("ik14").cast(ik14_dtype),
                pl.col("smiles").cast(pl.String),
            ),
            on=["qid", "ik14"],
            how="left",
        )
    else:
        tbl = tbl_raw
    tbl_ok_valid = tbl.filter(
        pl.col("ok").fill_null(False)
        & (pl.col("row") >= 0)
        & pl.col("smiles").is_not_null()
        & (pl.col("smiles") != "")
    ).join(valid_qids, on="qid", how="semi")
    if tbl_ok_valid.is_empty():
        empty_cols = [
            pl.lit(None, dtype=pl.Float64).alias("e2e_v10_eq_score"),
            pl.lit(None, dtype=pl.Float64).alias("e2e_v2_eq_score"),
        ]
        if not has_existing_e2e:
            empty_cols.extend(
                [
                    pl.lit(None, dtype=pl.Float64).alias("e2e_score"),
                    pl.lit(None, dtype=pl.Float64).alias("e2e_v2_score"),
                ]
            )
        empty_e2e = slate.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
        ).with_columns(empty_cols)
        return empty_e2e, {
            "wall_s": round(time.monotonic() - t0, 2),
            "peak_vram_gib": 0.0,
            "n_rows": int(empty_e2e.height),
            "max_scans": int(max_scans),
            "n_tbl_ok": 0,
        }
    rs_pairs = (
        tbl_ok_valid.select("qid", "row")
        .join(q_pq.with_columns(pl.col("qid").cast(qid_dtype)), on="qid", validate="m:1")
        .explode("spectra", empty_as_null=False)
    )
    omni.count(
        pack_dir,
        bb_cfg,
        adducts,
        np.unique(keys_of(rs_pairs["row"], rs_pairs["spectra"])),
        lambda _msg: None,
    )
    peak_cnt = _clear_cuda(device)

    fp_dir = e2e_dir / "fp_sidecar"
    n_packed = int(json.loads((pack_dir / "packed/packed.json").read_text())["molecules"])
    uniq_mol = tbl_ok_valid.select("row", "smiles").unique("row").sort("row")
    build_fp_sidecar(
        fp_dir,
        n_packed,
        uniq_mol["row"].to_numpy(),
        uniq_mol["smiles"].to_list(),
        compute_missing=True,
        workers=compile_cache.pool_size(workers),
        packed_header=pack_dir / "packed/packed.json",
    )
    fp_sha = receipt.file_digest(fp_dir / "manifest.json")["sha256"]

    slate_ok_p = e2e_dir / "slate_ok.parquet"
    tbl_ok_valid.select("qid", "ik14").write_parquet(slate_ok_p)

    bb_sha = sha256_file(bb_ckpt)

    # Score E2E-v10.2
    out_v10 = e2e_dir / "e2e_v10.parquet"
    score_packed(
        check_unsealed(e2e_v10_ckpt),
        pack_dir,
        out_v10,
        slate=slate_ok_p,
        backbone=bb_ckpt,
        backbone_sha=bb_sha,
        allow_tuned_backbone=True,
        workers=min(2, compile_cache.pool_size(workers)),
        max_units=2,
        compile_iso=False,
        fp_sidecar=fp_dir,
        fp_sidecar_sha=fp_sha,
        max_candidates=128,
        tta_mode=None,
    )
    peak_v10 = _clear_cuda(device)

    # Score E2E-v2
    out_v2 = e2e_dir / "e2e_v2.parquet"
    score_packed(
        check_unsealed(e2e_v2_ckpt),
        pack_dir,
        out_v2,
        slate=slate_ok_p,
        backbone=bb_ckpt,
        backbone_sha=bb_sha,
        allow_tuned_backbone=True,
        workers=min(2, compile_cache.pool_size(workers)),
        max_units=2,
        compile_iso=False,
        fp_sidecar=fp_dir,
        fp_sidecar_sha=fp_sha,
        max_candidates=128,
        tta_mode=None,
    )
    peak_v2 = _clear_cuda(device)

    d10 = pl.read_parquet(out_v10).select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("score").cast(pl.Float64).alias("e2e_v10_eq_score"),
    )
    d2 = pl.read_parquet(out_v2).select(
        pl.col("qid").cast(pl.Int64),
        pl.col("ik14").cast(pl.String),
        pl.col("score").cast(pl.Float64).alias("e2e_v2_eq_score"),
    )
    if has_existing_e2e:
        # Offline replay parity: preserve existing DB/SA_edit `e2e_score` / `e2e_v2_score` 0.0 ULP
        # untouched and emit ONLY `e2e_v10_eq_score` / `e2e_v2_eq_score` for `coalesce_sawri`!
        merged = (
            slate.select("qid", "ik14")
            .join(d10, on=["qid", "ik14"], how="left")
            .join(d2, on=["qid", "ik14"], how="left")
        )
    else:
        merged = (
            slate.select("qid", "ik14", "is_db", "is_edit_stagea")
            .join(d10, on=["qid", "ik14"], how="left")
            .join(d2, on=["qid", "ik14"], how="left")
            .with_columns(
                pl.when(pl.col("is_db") | pl.col("is_edit_stagea"))
                .then(pl.col("e2e_v10_eq_score"))
                .otherwise(None)
                .alias("e2e_score"),
                pl.when(pl.col("is_db") | pl.col("is_edit_stagea"))
                .then(pl.col("e2e_v2_eq_score"))
                .otherwise(None)
                .alias("e2e_v2_score"),
            )
            .drop("is_db", "is_edit_stagea")
        )
    return merged, {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": max(peak_cnt, peak_v10, peak_v2),
        "n_rows": int(merged.height),
        "max_scans": int(max_scans),
    }


def _score_s1u_v5_live(
    s1u_ckpt: Path,
    slate: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store_dir: Path,
    work_dir: Path,
    device: torch.device,
    *,
    adducts_path: Path | None = None,
    c1_corpus_dir: Path | None = None,
    use_fp16: bool = True,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score `Stage1-Unified v5` (`s1u_v5`) in T4-safe FP16 across all Stage-A candidates."""
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    from casmi.inverse.data import FingerprintStore, fp_cache
    from casmi.molgraph import GraphStore, graph_cache
    from casmi.stage1_unified.eval import (
        _score_df_per_scan,
        encode_molecules_cached,
        encode_scans_spectrum_store,
        load_stage1_unified,
    )

    model = load_stage1_unified(check_unsealed(s1u_ckpt), device)
    model.eval()

    eff_adducts: Path | None = None
    for cand_add in (
        adducts_path,
        s1u_ckpt.parent / "adducts.txt",
        (c1_corpus_dir / "spectra_store/adducts.txt") if c1_corpus_dir is not None else None,
        (c1_corpus_dir / "adducts.txt") if c1_corpus_dir is not None else None,
    ):
        if cand_add is not None and cand_add.is_file():
            eff_adducts = cand_add
            break

    s1u_amp = torch.float16 if (use_fp16 and device.type == "cuda") else None
    qids = sorted(int(q) for q in slate["qid"].unique().to_list())
    q_to_sids = {int(q): list(q_to_spectra[int(q)]) for q in qids if int(q) in q_to_spectra}
    z_q_map = encode_scans_spectrum_store(
        model,
        qids,
        q_to_sids,
        check_unsealed(spectra_store_dir),
        device,
        max_scans_per_query=32,
        batch_size=256,
        adducts_path=eff_adducts,
        amp_dtype=s1u_amp,
    )

    fpc = fp_cache()
    gc_c = graph_cache()

    uniq_smis = slate["smiles"].drop_nulls().unique().to_list()
    fpc.rows(uniq_smis, workers=min(int(workers), 4))
    gc_c.rows(uniq_smis, workers=min(int(workers), 4))

    fp_found = fpc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    g_found = gc_c.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    joined_m = (
        fp_found.select("smiles", pl.col("row").cast(pl.Int64).alias("fp_row"))
        .join(g_found.select("smiles", pl.col("row").cast(pl.Int64).alias("g_row")), on="smiles", how="inner")
        .sort("smiles")
    )
    smi_to_idx = {s: i for i, s in enumerate(joined_m["smiles"].to_list())}
    fp_rows = joined_m["fp_row"].to_numpy().astype(np.int64)
    g_rows = joined_m["g_row"].to_numpy().astype(np.int64)

    fps = FingerprintStore.cached(fpc)
    graphs = GraphStore.cached(gc_c)
    z_m, z_mf, _ = encode_molecules_cached(
        model, model.encode_mol_graph, fps, graphs, fp_rows, g_rows, device, amp_dtype=s1u_amp
    )

    r_idx = [smi_to_idx.get(str(s or ""), -1) for s in slate["smiles"].to_list()]
    tmp_df = slate.select("qid", "ik14").with_columns(pl.Series("_m_idx", r_idx, dtype=pl.Int64))
    valid_df = tmp_df.filter(pl.col("_m_idx") >= 0)
    r2m = {i: i for i in range(len(smi_to_idx))}
    tau = float(model.tau().item()) if callable(getattr(model, "tau", None)) else float(getattr(model, "tau", 0.07))
    alpha_f = float(model.cfg.alpha_form) if getattr(model.cfg, "d_form", 0) > 0 else 0.0
    scores_valid = _score_df_per_scan(
        valid_df, "qid", "_m_idx", z_q_map, z_m, z_mf, r2m, tau, agg="colbert", alpha_form=alpha_f
    )
    valid_out = valid_df.select("qid", "ik14").with_columns(pl.Series("s1u_v5", scores_valid, dtype=pl.Float64))
    out_df = slate.select("qid", "ik14").join(valid_out, on=["qid", "ik14"], how="left")

    del model, z_m, z_mf, z_q_map
    peak_gib = _clear_cuda(device)
    return out_df, {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_gib,
        "n_rows": int(out_df.height),
    }


def _score_formula_head_live(
    fh_writer_ckpt: Path,
    fh_index_dir: Path,
    slate: pl.DataFrame,
    q_to_spectra: Mapping[int, list[int]],
    spectra_store: SpectrumStore,
    device: torch.device,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score pure spectrum-conditioned FormulaHead (`fh_logp`, `fh_prob`, `fh_rank`, `abs_ppm`)."""
    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    from casmi.aligned.pack import PEAKS, PEAKS_LOSSLESS, Acquired
    from casmi.aligned.writer import Writer, config_of
    from casmi.denovo.tokens import Vocab

    state = torch.load(check_unsealed(fh_writer_ckpt), map_location="cpu", weights_only=False)
    w_cfg = config_of(state["config"])
    vocab = Vocab(tuple(state["vocab"]))
    model = Writer(w_cfg, vocab).to(device).eval()
    model.load_state_dict(state["model"], strict=True)
    del state

    fidx = load_formula_index(check_unsealed(fh_index_dir))
    cap = PEAKS_LOSSLESS if w_cfg.lossless else PEAKS
    max_sp = int(getattr(w_cfg, "spectra", 16))

    active_q = sorted(int(q) for q in slate["qid"].unique().to_list())
    raw_q_spectra = [np.asarray(list(q_to_spectra.get(q, ()))[:max_sp], dtype=np.int64) for q in active_q]
    nonempty = [s for s in raw_q_spectra if len(s) > 0]
    flat = np.unique(np.concatenate(nonempty)) if nonempty else np.zeros(0, dtype=np.int64)
    valid = flat[spectra_store.adduct_id[flat] >= 0] if len(flat) > 0 else np.zeros(0, dtype=np.int64)
    if len(valid) > 0:
        remap = np.full(len(spectra_store), -1, dtype=np.int64)
        remap[valid] = np.arange(len(valid), dtype=np.int64)
        q_list: list[int] = []
        local_sp_list: list[np.ndarray] = []
        for q, s in zip(active_q, raw_q_spectra, strict=True):
            if len(s) == 0:
                continue
            r = remap[s]
            r = r[r >= 0]
            if len(r) > 0:
                q_list.append(q)
                local_sp_list.append(r)
        if q_list:
            acq = Acquired.of(spectra_store, valid, vocab, peaks=cap)
            fh_df = score_formula_head_blind(
                model,
                acq,
                fidx,
                q_list,
                local_sp_list,
                top_k=10,
                batch_size=32,
                device=device,
            )
            del acq
        else:
            fh_df = pl.DataFrame()
    else:
        fh_df = pl.DataFrame()
    del model
    peak_gib = _clear_cuda(device)

    if fh_df.is_empty():
        out = slate.select("qid", "ik14").with_columns(
            pl.lit(None, dtype=pl.Float64).alias("fh_logp"),
            pl.lit(0.0, dtype=pl.Float64).alias("fh_prob"),
            pl.lit(99.0, dtype=pl.Float64).alias("fh_rank"),
            pl.lit(20.0, dtype=pl.Float64).alias("abs_ppm"),
        )
    else:
        fh_join = fh_df.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("formula").cast(pl.String),
            pl.col("fh_logp").cast(pl.Float64),
            pl.col("fh_prob").cast(pl.Float64),
            pl.col("fh_rank").cast(pl.Float64),
            pl.col("abs_ppm").cast(pl.Float64),
        ).unique(["qid", "formula"], keep="first")
        out = (
            slate.select("qid", "ik14", "formula")
            .join(fh_join, on=["qid", "formula"], how="left")
            .drop("formula")
        )
    return out, {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_gib,
        "n_rows": int(out.height),
    }


def _score_isodiff_v3_live(
    isodiff_ckpt: Path,
    fwd6b_v2_ckpt: Path,
    scored_slate: pl.DataFrame,
    queries_df: pl.DataFrame,
    store: SpectrumStore,
    mc: Any,
    ms: MolStore,
    device: torch.device,
    *,
    top_k: int = 16,
    max_scans: int = 16,
    use_fp16: bool = True,
    _scorer_override: Any = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Score live Forward-v6b-v2 Top-`top_k` finalists with `IsoDiff-v3-Fwd6v2` in FP16.

    Matches `scripts/isodiff_v3/eval_isodiff_v3_fwd6v2.py` exactly:
      - Uses `GatheredStore(ms, uniq_mc)` + `build_full_spectra(store, unique_scans)`
      - Emits uncentered `isodiff_v3_score = fwd6v2_lce_bilat + isodiff_v3_delta`
    """
    from casmi.specduel.infer import build_full_spectra

    t0 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    score_col = "fwd6v2_lce_bilat" if "fwd6v2_lce_bilat" in scored_slate.columns else "fwd6_lce_bilat"
    top_df = (
        scored_slate.select(
            pl.col("qid").cast(pl.Int64),
            pl.col("ik14").cast(pl.String),
            pl.col("smiles").cast(pl.String),
            pl.col(score_col).cast(pl.Float64).fill_null(-1e9).alias("_rank_sc"),
        )
        .unique(["qid", "ik14"], keep="first")
        .sort(["qid", "_rank_sc", "ik14"], descending=[False, True, False], nulls_last=True)
        .group_by("qid", maintain_order=True)
        .head(int(top_k))
    )
    if top_df.is_empty():
        empty = pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "ik14": pl.String,
                "isodiff_v3_delta": pl.Float64,
                "isodiff_v3_score": pl.Float64,
                "isodiff_v3_gate": pl.Float64,
            }
        )
        return empty, {"wall_s": 0.0, "peak_vram_gib": 0.0, "n_scored_rows": 0, "n_bags": 0}

    uniq_smis = top_df["smiles"].drop_nulls().unique().to_list()
    found = mc.found(pl.Series("smiles", uniq_smis, dtype=pl.String))
    uniq_mc = np.sort(found["row"].unique().to_numpy().astype(np.int64))
    ms_to_local = {int(r): loc_i for loc_i, r in enumerate(uniq_mc)}
    smi_to_ms_idx = dict(zip(found["smiles"].to_list(), found["row"].to_list(), strict=True))
    gathered = GatheredStore(ms, uniq_mc)

    from casmi.isodiff_v3.infer_fwd6v2 import select_isodiff_scans

    npk_arr = np.diff(store.peak_off)
    modes_arr = np.array(
        [1 if str(m).lower().startswith("pos") else -1 for m in store.meta["mode"].to_list()],
        dtype=np.int8,
    )
    q_to_spectra: dict[int, list[int]] = {}
    for q, sps in queries_df.select("qid", "spectra").iter_rows():
        if sps:
            sel = select_isodiff_scans(
                [int(s) for s in sps],
                store,
                max_scans=int(max_scans),
                _npk=npk_arr,
                _modes=modes_arr,
            )
            if sel:
                q_to_spectra[int(q)] = sel
    qids_present = top_df["qid"].unique(maintain_order=True).to_list()
    unique_scans = np.array(
        sorted({s for q in qids_present for s in q_to_spectra.get(int(q), ())}),
        dtype=np.int64,
    )
    if len(unique_scans) == 0:
        empty = pl.DataFrame(
            schema={
                "qid": pl.Int64,
                "ik14": pl.String,
                "isodiff_v3_delta": pl.Float64,
                "isodiff_v3_score": pl.Float64,
                "isodiff_v3_gate": pl.Float64,
            }
        )
        return empty, {"wall_s": 0.0, "peak_vram_gib": 0.0, "n_scored_rows": 0, "n_bags": 0}
    packed_spectra = build_full_spectra(store, unique_scans)
    scan_to_slot = {int(s): i for i, s in enumerate(unique_scans.tolist())}

    if _scorer_override is not None:
        model = None
        prov: dict[str, Any] = {"mock": True}
        scorer = _scorer_override
    else:
        from casmi.isodiff_v3.infer_fwd6v2 import IsoDiffV3Fwd6v2Scorer, load_isodiff_v3_fwd6v2

        model, prov = load_isodiff_v3_fwd6v2(check_unsealed(isodiff_ckpt), check_unsealed(fwd6b_v2_ckpt), device)
        amp_dtype = torch.float16 if (use_fp16 and device.type == "cuda") else None
        scorer = IsoDiffV3Fwd6v2Scorer(model, device, amp_dtype=amp_dtype)

    bags: list[tuple[np.ndarray, np.ndarray]] = []
    bag_meta: list[tuple[int, list[str], list[float]]] = []
    for (qv,), grp in top_df.group_by("qid", maintain_order=True):
        qi = int(qv)
        sps = [scan_to_slot[s] for s in q_to_spectra.get(qi, ()) if s in scan_to_slot]
        iks = grp["ik14"].to_list()
        smis = grp["smiles"].to_list()
        base_scs = grp["_rank_sc"].to_list()
        loc_rows: list[int] = []
        iks_ok: list[str] = []
        base_ok: list[float] = []
        for ik, s, bsc in zip(iks, smis, base_scs, strict=True):
            ms_idx = smi_to_ms_idx.get(s)
            if ms_idx is not None and int(ms_idx) in ms_to_local:
                loc_rows.append(ms_to_local[int(ms_idx)])
                iks_ok.append(str(ik))
                base_ok.append(float(bsc))
        if len(loc_rows) >= 2 and sps:
            bags.append((np.asarray(loc_rows, dtype=np.int64), np.asarray(sps, dtype=np.int64)))
            bag_meta.append((qi, iks_ok, base_ok))

    results = scorer.score_bags(gathered, packed_spectra, bags, max_k=int(top_k)) if bags else []
    out_q: list[int] = []
    out_ik: list[str] = []
    out_d: list[float] = []
    out_s: list[float] = []
    out_g: list[float] = []
    for (qi, iks_ok, base_ok), res in zip(bag_meta, results, strict=True):
        dl = np.asarray(res["delta_score"], dtype=np.float64)
        gt = float(res["gate"])
        for j, (ik, bsc) in enumerate(zip(iks_ok, base_ok, strict=True)):
            out_q.append(qi)
            out_ik.append(ik)
            out_d.append(float(dl[j]))
            # Match `eval_isodiff_v3_fwd6v2.py:196` exact uncentered scale: `fwd6v2_lce_bilat + delta_score`!
            out_s.append(float(bsc) + float(dl[j]))
            out_g.append(gt)

    del scorer, model, gathered, packed_spectra
    peak_gib = _clear_cuda(device)
    iso_df = pl.DataFrame(
        {
            "qid": pl.Series(out_q, dtype=pl.Int64),
            "ik14": pl.Series(out_ik, dtype=pl.String),
            "isodiff_v3_delta": pl.Series(out_d, dtype=pl.Float64),
            "isodiff_v3_score": pl.Series(out_s, dtype=pl.Float64),
            "isodiff_v3_gate": pl.Series(out_g, dtype=pl.Float64),
        }
    )
    return iso_df, {
        "wall_s": round(time.monotonic() - t0, 2),
        "peak_vram_gib": peak_gib,
        "n_scored_rows": int(iso_df.height),
        "n_bags": len(bags),
        "top_k": int(top_k),
        "provenance": prov,
    }


RICH_C1_SUFFIXES: tuple[str, ...] = (
    "prob",
    "max_n_matched",
    "verified",
    "marg_logit",
    "max_pair_logit",
    "match_frac",
    "compat_pol_match_frac",
    "compat_add_match_frac",
    "compat_ce_match_frac",
)

_C1_LOGIT_SUFFIXES: tuple[str, ...] = ("marg_logit", "max_pair_logit")
_C1_FRAC_SUFFIXES: tuple[str, ...] = (
    "match_frac",
    "compat_pol_match_frac",
    "compat_add_match_frac",
    "compat_ce_match_frac",
)


def blend_c1_calibrated_logits(
    p_primary: np.ndarray,
    p_secondary: np.ndarray,
    *,
    weight_secondary: float = 0.5,
    eps: float = 1e-7,
) -> np.ndarray:
    """Exact calibrated logit-space blend of two C1 matchers (`v6 + v7` -> Arm 4 parity).

    Rows where both matchers report `<= 0.0` (unscored) stay strictly `0.0`; scored rows
    blend calibrated logits `logit(clip(p, eps, 1 - eps))` with `(1 - w) * l1 + w * l2`.
    """
    pa = np.asarray(p_primary, dtype=np.float64)
    pb = np.asarray(p_secondary, dtype=np.float64)
    w = float(weight_secondary)
    active = (pa > 0.0) | (pb > 0.0)
    out = np.zeros_like(pa, dtype=np.float64)
    if np.any(active):
        ca = np.clip(pa[active], eps, 1.0 - eps)
        cb = np.clip(pb[active], eps, 1.0 - eps)
        la = np.log(ca / (1.0 - ca))
        lb = np.log(cb / (1.0 - cb))
        blended_l = (1.0 - w) * la + w * lb
        out[active] = 1.0 / (1.0 + np.exp(-blended_l))
    return out


def _blend_optional_c1_float(a: np.ndarray, b: np.ndarray, *, weight_secondary: float = 0.5) -> np.ndarray:
    """Blend optional C1 float arrays (e.g. marg_logit/max_pair_logit), preserving NaN where both unscored."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    w = float(weight_secondary)
    fa = np.isfinite(aa)
    fb = np.isfinite(bb)
    out = np.full_like(aa, np.nan, dtype=np.float64)
    both = fa & fb
    if np.any(both):
        out[both] = (1.0 - w) * aa[both] + w * bb[both]
    only_a = fa & ~fb
    if np.any(only_a):
        out[only_a] = aa[only_a]
    only_b = ~fa & fb
    if np.any(only_b):
        out[only_b] = bb[only_b]
    return out


def blend_late_issuer_log_posteriors(
    log_p_primary: np.ndarray,
    log_p_secondary: np.ndarray,
    *,
    qids: np.ndarray | Sequence[int] | None = None,
    metric_keys: Sequence[str] | None = None,
    weight_secondary: float = 0.5,
) -> np.ndarray:
    """Exact per-query canonical-`metric_key`-deduplicated, `log_softmax`-normalized 50/50 posterior mixture.

    For each query `q` and each member `m`, deduplicates rows by canonical `metric_key`
    (`max(log_p)` among valid rows `> -1e8`), normalizes via exact `log_softmax`
    (`lp - logsumexp(lp)`) so `sum_k P_m(k | q) == 1.0` strictly per query (100% invariant
    to arbitrary per-query additive offsets), then computes `log((1 - w) * P_1 + w * P_2)`.
    """
    return blend_multi_issuer_log_posteriors(
        [np.asarray(log_p_primary, dtype=np.float64), np.asarray(log_p_secondary, dtype=np.float64)],
        [1.0 - float(weight_secondary), float(weight_secondary)],
        qids=qids,
        metric_keys=metric_keys,
    )


def blend_multi_issuer_log_posteriors(
    log_ps: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    qids: np.ndarray | Sequence[int] | None = None,
    metric_keys: Sequence[str] | None = None,
    mode: str = "linear_prob",
) -> np.ndarray:
    """Per-query canonical-`metric_key`-deduplicated `log_softmax` late posterior ensemble."""
    n = len(log_ps[0])
    ws = np.asarray(weights, dtype=np.float64)
    ws = ws / ws.sum()
    if qids is None or metric_keys is None:
        # Single-group fallback when caller passes a single query without qid/key arrays
        q_arr = np.zeros(n, dtype=np.int64)
        k_list = [str(i) for i in range(n)]
    else:
        q_arr = np.asarray(qids, dtype=np.int64)
        k_list = [str(k) for k in metric_keys]

    out = np.full(n, -1e6, dtype=np.float64)
    # Group row indices by qid
    q_to_rows: dict[int, list[int]] = {}
    for idx, q in enumerate(q_arr.tolist()):
        q_to_rows.setdefault(int(q), []).append(idx)

    for rows in q_to_rows.values():
        # Per-member deduplicated max log_p per canonical metric_key -> exact log_softmax simplex
        # Exclude issuer-rejected candidates (score <= -5e5, matching exact_key_issuer.py:2541)
        union_keys: list[str] = []
        seen_k: set[str] = set()
        per_member_prob: list[dict[str, float]] = []
        per_member_logp: list[dict[str, float]] = []
        for lp in log_ps:
            best_k: dict[str, float] = {}
            for r in rows:
                v = float(lp[r])
                if v <= -5e5 or not np.isfinite(v):
                    continue
                mk = k_list[r]
                prev = best_k.get(mk)
                if prev is None or v > prev:
                    best_k[mk] = v
            if not best_k:
                per_member_prob.append({})
                per_member_logp.append({})
                continue
            ks = list(best_k.keys())
            vals = np.array([best_k[mk] for mk in ks], dtype=np.float64)
            mx = float(np.max(vals))
            lse = mx + float(np.log(np.sum(np.exp(np.clip(vals - mx, -700.0, 0.0)))))
            norm_lp = vals - lse
            probs = np.exp(np.clip(norm_lp, -700.0, 0.0))
            per_member_prob.append({mk: float(p) for mk, p in zip(ks, probs, strict=True)})
            per_member_logp.append({mk: float(lv) for mk, lv in zip(ks, norm_lp, strict=True)})
            for mk in ks:
                if mk not in seen_k:
                    seen_k.add(mk)
                    union_keys.append(mk)

        if not union_keys:
            continue
        # Renormalize member weights strictly over members with non-empty eligible support
        active_w = [float(w) if p_map else 0.0 for w, p_map in zip(ws, per_member_prob, strict=True)]
        w_sum = sum(active_w)
        if w_sum <= 0.0:
            continue
        norm_ws = [aw / w_sum for aw in active_w]
        ens_lp: dict[str, float] = {}
        if mode == "log_pool":
            for mk in union_keys:
                s = 0.0
                for w, lp_map in zip(norm_ws, per_member_logp, strict=True):
                    if w > 0.0:
                        s += w * float(lp_map.get(mk, -40.0))
                ens_lp[mk] = s
        else:
            for mk in union_keys:
                p_mix = 0.0
                for w, p_map in zip(norm_ws, per_member_prob, strict=True):
                    if w > 0.0:
                        p_mix += w * float(p_map.get(mk, 0.0))
                ens_lp[mk] = float(np.log(max(p_mix, 1e-300))) if p_mix > 0.0 else -1e6
        for r in rows:
            mk = k_list[r]
            if mk in ens_lp:
                out[r] = ens_lp[mk]
    return out


def _attach_c1_scores_to_slate(
    scored: pl.DataFrame,
    c1_df: pl.DataFrame,
    *,
    col_prefix: str = "c1_",
) -> pl.DataFrame:
    """Join ALL `C1JointModel` columns from `score_c1_matcher_live` via canonical `metric_key` then `ik14`."""
    target_cols = [f"{col_prefix}{s}" for s in RICH_C1_SUFFIXES]
    if c1_df.height > 0:
        c1_key_col = "key" if "key" in c1_df.columns else ("__c1_key" if "__c1_key" in c1_df.columns else "ik14")
        c1_ver_expr = (
            pl.col("c1_verified").cast(pl.Boolean)
            if "c1_verified" in c1_df.columns
            else (pl.col("c1_max_n_matched").cast(pl.Int32).fill_null(0) >= 2)
        )
        sel_exprs: list[pl.Expr] = [
            pl.col("qid").cast(pl.Int64),
            pl.col(c1_key_col).cast(pl.String).alias("__c1_k"),
            pl.col("c1_prob").cast(pl.Float64).alias("prob"),
            pl.col("c1_max_n_matched").cast(pl.Int32).alias("max_n_matched"),
            c1_ver_expr.alias("verified"),
        ]
        for s in _C1_LOGIT_SUFFIXES:
            src_c = f"c1_{s}"
            if src_c in c1_df.columns:
                sel_exprs.append(pl.col(src_c).cast(pl.Float64).alias(s))
            else:
                sel_exprs.append(pl.lit(float("nan"), dtype=pl.Float64).alias(s))
        for s in _C1_FRAC_SUFFIXES:
            src_c = f"c1_{s}"
            if src_c in c1_df.columns:
                sel_exprs.append(pl.col(src_c).cast(pl.Float64).alias(s))
            else:
                sel_exprs.append(pl.lit(0.0, dtype=pl.Float64).alias(s))
        c1_join = c1_df.select(sel_exprs).unique(["qid", "__c1_k"], keep="first")
        mk_ren = {"__c1_k": "metric_key", **{s: f"_c1mk_{s}" for s in RICH_C1_SUFFIXES}}
        ik_ren = {"__c1_k": "ik14", **{s: f"_c1ik_{s}" for s in RICH_C1_SUFFIXES}}
        c1_mk = c1_join.rename(mk_ren)
        c1_ik = c1_join.rename(ik_ren)
        drop_tmp = [f"_c1mk_{s}" for s in RICH_C1_SUFFIXES] + [f"_c1ik_{s}" for s in RICH_C1_SUFFIXES]
        out = (
            scored.drop([c for c in target_cols if c in scored.columns])
            .join(c1_mk, on=["qid", "metric_key"], how="left")
            .join(c1_ik, on=["qid", "ik14"], how="left")
            .with_columns([pl.coalesce([f"_c1mk_{s}", f"_c1ik_{s}"]).alias(f"{col_prefix}{s}") for s in RICH_C1_SUFFIXES])
            .drop(drop_tmp)
        )
    else:
        lit_exprs: list[pl.Expr] = [
            pl.lit(0.0, dtype=pl.Float64).alias(f"{col_prefix}prob"),
            pl.lit(0, dtype=pl.Int32).alias(f"{col_prefix}max_n_matched"),
            pl.lit(False, dtype=pl.Boolean).alias(f"{col_prefix}verified"),
            *[pl.lit(float("nan"), dtype=pl.Float64).alias(f"{col_prefix}{s}") for s in _C1_LOGIT_SUFFIXES],
            *[pl.lit(0.0, dtype=pl.Float64).alias(f"{col_prefix}{s}") for s in _C1_FRAC_SUFFIXES],
        ]
        out = scored.drop([c for c in target_cols if c in scored.columns]).with_columns(lit_exprs)

    fill_exprs: list[pl.Expr] = [
        pl.col(f"{col_prefix}prob").fill_null(0.0),
        pl.col(f"{col_prefix}max_n_matched").fill_null(0),
        pl.col(f"{col_prefix}verified").fill_null(False),
        *[pl.col(f"{col_prefix}{s}").fill_null(float("nan")) for s in _C1_LOGIT_SUFFIXES],
        *[pl.col(f"{col_prefix}{s}").fill_null(0.0) for s in _C1_FRAC_SUFFIXES],
    ]
    return out.with_columns(fill_exprs)


def score_v15_shard_live(
    cfg: V15ServingConfig,
    slate: pl.DataFrame,
    queries_df: pl.DataFrame,
    spectra_store_dir: Path,
    work_dir: Path,
    device: torch.device,
    *,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Run all 5 Clean Flagship engines + aux sensors in FP16 on one GPU shard."""
    t_total = time.monotonic()
    assert_no_forbidden_v15_cols(slate.columns, context="score_v15_shard_live:in")
    work_dir.mkdir(parents=True, exist_ok=True)
    if slate.is_empty():
        return slate, {"wall_s": 0.0, "n_rows": 0, "engines": {}}

    store = SpectrumStore(check_unsealed(spectra_store_dir))
    q_to_spectra: dict[int, list[int]] = {
        int(q): [int(s) for s in (sp or ())]
        for q, sp in queries_df.select("qid", "spectra").iter_rows()
        if sp
    }
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if cfg.use_fp16:
            configure_fp16()
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    amp_dtype = torch.float16 if (cfg.use_fp16 and device.type == "cuda") else None
    telemetry: dict[str, Any] = {}

    # Shared per-run MolStore + PackedSpectra (RDKit runs at most once per distinct SMILES!).
    t_prep = time.monotonic()
    mc_dir = work_dir / "mol_cache"
    mc = mol_cache(mc_dir)
    uniq_smis = slate["smiles"].drop_nulls().unique().to_list()
    mc.rows(uniq_smis, workers=min(int(cfg.workers), 4))
    ms = MolStore(mc)

    spec_dir = work_dir / "spec_pack" / "spectra"
    spec_dir.parent.mkdir(parents=True, exist_ok=True)
    qids_present = sorted(set(int(q) for q in slate["qid"].to_list()))
    q_scans_clean: dict[int, list[int]] = {}
    all_spec_ids: set[int] = set()
    for q in qids_present:
        scans = list(dict.fromkeys(int(s) for s in q_to_spectra.get(q, ())))
        if scans:
            q_scans_clean[q] = scans
            all_spec_ids.update(scans)
    spec_ids_arr = np.array(sorted(all_spec_ids), dtype=np.int64)
    PackedSpectra.write(store, spec_dir, ids=spec_ids_arr, max_peaks=160, features=False)
    packed_qdf = pl.DataFrame(
        {"qid": list(q_scans_clean.keys()), "spectra": list(q_scans_clean.values())},
        schema={"qid": pl.Int64, "spectra": pl.List(pl.Int64)},
    )
    telemetry["prep_mol_and_spec"] = {"wall_s": round(time.monotonic() - t_prep, 2), "n_unique_smiles": len(uniq_smis)}

    # 1. Engine 1: Forward-v6b-v2-AliasClean
    t1 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    lce6, _, unm6, rep6 = score_forward_v5_tta_live(
        check_unsealed(cfg.fwd6b_v2_ckpt),
        slate.select("qid", "ik14", "smiles"),
        q_to_spectra,
        store,
        device,
        amp_dtype,
        workers=min(int(cfg.workers), 4),
        with_ppm_tta=False,
        with_latent_ce=True,
        pair_budget=int(cfg.fwd6b_pair_budget),
    )
    peak_f6 = _clear_cuda(device)
    fwd6_expl = np.clip(1.0 - np.asarray(unm6, dtype=np.float64), 0.0, 1.0)
    # Write Forward-v6b-v2 into dedicated `fwd6v2_*` columns; preserve existing base `fwd6_*`
    # columns untouched (`substitute_fwd6v2: false` parity), coalescing ONLY when absent on live test.
    scored = slate.with_columns(
        pl.Series("fwd6v2_lce_bilat", np.asarray(lce6, dtype=np.float64), dtype=pl.Float64),
        pl.Series("fwd6v2_explained", fwd6_expl, dtype=pl.Float64),
    )
    if "fwd6_lce_bilat" in scored.columns:
        scored = scored.with_columns(
            pl.coalesce([pl.col("fwd6_lce_bilat").cast(pl.Float64), pl.col("fwd6v2_lce_bilat")]).alias("fwd6_lce_bilat")
        )
    else:
        scored = scored.with_columns(pl.col("fwd6v2_lce_bilat").alias("fwd6_lce_bilat"))
    if "fwd6_explained" in scored.columns:
        scored = scored.with_columns(
            pl.coalesce([pl.col("fwd6_explained").cast(pl.Float64), pl.col("fwd6v2_explained")]).alias("fwd6_explained")
        )
    else:
        scored = scored.with_columns(pl.col("fwd6v2_explained").alias("fwd6_explained"))
    telemetry["fwd6b_v2"] = {
        "wall_s": round(time.monotonic() - t1, 2),
        "peak_vram_gib": peak_f6,
        "n_rows": int(scored.height),
        "detail": rep6,
    }

    # 2. Engine 2: SpecUni v33/v34 (`cap120k + chunk_k=24` + intact Top-32 duel)
    su_pref = _resolve_specuni_col_prefix(cfg.specuni_v33_ckpt, cfg.specuni_col_prefix)
    su33_df, su33_tel = _score_specuni_v33_live(
        cfg.specuni_v33_ckpt,
        slate,
        packed_qdf,
        spec_dir,
        mc,
        ms,
        device,
        max_frags_per_unit=int(cfg.specuni_max_frags_per_unit),
        chunk_k=int(cfg.specuni_chunk_k),
        batch_queries=int(cfg.specuni_batch_queries),
        top_k_duel=int(cfg.specuni_top_k_duel),
        col_prefix=su_pref,
    )
    scored = scored.join(su33_df, on=["qid", "ik14"], how="left")
    su_tel_key = (
        "specuni_v36"
        if su_pref == "su36_"
        else (
            "specuni_v35p1"
            if su_pref == "su35p1_"
            else ("specuni_v34" if su_pref == "su34_" else "specuni_v33")
        )
    )
    telemetry[su_tel_key] = su33_tel

    # 2b. Optional v17 Engine 2b: SpecUni v35.1-Full (`su35p1_*`, PeakAtomCrossAttnV2)
    if cfg.specuni_v35p1_ckpt is not None:
        su35_df, su35_tel = _score_specuni_v33_live(
            cfg.specuni_v35p1_ckpt,
            slate,
            packed_qdf,
            spec_dir,
            mc,
            ms,
            device,
            max_frags_per_unit=int(cfg.specuni_max_frags_per_unit),
            chunk_k=int(cfg.specuni_chunk_k),
            batch_queries=int(cfg.specuni_batch_queries),
            top_k_duel=int(cfg.specuni_top_k_duel),
            col_prefix="su35p1_",
        )
        scored = scored.join(su35_df, on=["qid", "ik14"], how="left")
        telemetry["specuni_v35p1"] = su35_tel

    # 3. Engine 3: SpecDelta v2 + SpecEmbed-v3 open-library analogs
    sd_df, sd_tel = _score_specdelta_v2_and_se3_live(
        cfg.specdelta_v2_ckpt,
        cfg.se3_ckpt,
        cfg.se3_cache_dir,
        cfg.c1_corpus_dir,
        slate,
        packed_qdf,
        spec_dir,
        mc,
        ms,
        device,
        top_m=int(cfg.sdelta_top_m),
        use_fp16=cfg.use_fp16,
        exclude_keys=exclude_keys,
        per_qid_exclude_keys=per_qid_exclude_keys,
    )
    scored = scored.join(sd_df, on=["qid", "ik14"], how="left")
    telemetry["specdelta_v2_and_se3"] = sd_tel

    # 4. Engine 4: E2E-v10.2 + E2E-v2 Equal-Evidence (`max_scans=16`, `coalesce_sawri`)
    e2e_df, e2e_tel = _score_e2e_equal_live(
        cfg.e2e_v10_ckpt,
        cfg.e2e_v2_ckpt,
        cfg.e2e_backbone_ckpt,
        slate,
        queries_df,
        store,
        work_dir,
        device,
        max_scans=int(cfg.e2e_max_scans),
        workers=int(cfg.workers),
        use_fp16=cfg.use_fp16,
    )
    scored = scored.join(e2e_df, on=["qid", "ik14"], how="left")
    telemetry["e2e_v10_v2"] = e2e_tel

    # 5. Engine 5: C1BagGraphMatcher v6 against pinned `library_open_v2` (with packed_dir graph store + canonical metric_key join!)
    t5 = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    c1_packed_dir: Path | None = None
    c1_mat_slate: pl.DataFrame | None = None
    e2e_pack_dir = work_dir / "e2e_pack/packed"
    if (e2e_pack_dir / "packed/packed.json").is_file() and (e2e_pack_dir / "table.parquet").is_file():
        c1_packed_dir = e2e_pack_dir
        c1_mat_slate = (
            pl.read_parquet(e2e_pack_dir / "table.parquet", columns=["qid", "ik14", "row"])
            .with_columns(pl.col("qid").cast(pl.Int64), pl.col("ik14").cast(pl.String))
            .join(slate.select("qid", "ik14", "metric_key"), on=["qid", "ik14"], how="left")
        )
    _, c1_df, c1_tel = score_c1_matcher_live(
        check_unsealed(cfg.c1_v6_ckpt),
        slate.select("qid", "ik14", "metric_key", "smiles"),
        queries_df,
        store,
        check_unsealed(cfg.c1_corpus_dir),
        device,
        prob_thresh=0.65,
        weight=0.0,
        min_peaks=2,
        use_fp16=cfg.use_fp16,
        exclude_keys=exclude_keys,
        per_qid_exclude_keys=per_qid_exclude_keys,
        packed_dir=c1_packed_dir,
        mat_slate=c1_mat_slate,
        allow_zero_weight=True,
    )
    peak_c1 = _clear_cuda(device)
    scored = _attach_c1_scores_to_slate(scored, c1_df, col_prefix="c1_")
    telemetry["c1_v6"] = {
        "wall_s": round(time.monotonic() - t5, 2),
        "peak_vram_gib": peak_c1,
        "detail": c1_tel,
    }

    # 5b. Optional v17 Engine 5b: C1BagGraphMatcher v7 (GeMS-20M SSL) -> exact 50/50 calibrated logit blend
    if cfg.c1_v7_ckpt is not None:
        t5b = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _, c1_v7_df, c1_v7_tel = score_c1_matcher_live(
            check_unsealed(cfg.c1_v7_ckpt),
            slate.select("qid", "ik14", "metric_key", "smiles"),
            queries_df,
            store,
            check_unsealed(cfg.c1_corpus_dir),
            device,
            prob_thresh=0.65,
            weight=0.0,
            min_peaks=2,
            use_fp16=cfg.use_fp16,
            exclude_keys=exclude_keys,
            per_qid_exclude_keys=per_qid_exclude_keys,
            packed_dir=c1_packed_dir,
            mat_slate=c1_mat_slate,
            allow_zero_weight=True,
        )
        peak_c1_v7 = _clear_cuda(device)
        scored = _attach_c1_scores_to_slate(scored, c1_v7_df, col_prefix="_c1_v7_")
        p_blend = blend_c1_calibrated_logits(
            scored["c1_prob"].to_numpy(),
            scored["_c1_v7_prob"].to_numpy(),
            weight_secondary=0.5,
        )
        pk_blend = np.maximum(
            scored["c1_max_n_matched"].to_numpy().astype(np.int32),
            scored["_c1_v7_max_n_matched"].to_numpy().astype(np.int32),
        )
        ver_blend = pk_blend >= 2
        blend_exprs: list[pl.Expr] = [
            pl.Series("c1_blend_prob", p_blend, dtype=pl.Float64),
            pl.Series("c1_blend_max_n_matched", pk_blend, dtype=pl.Int32),
            pl.Series("c1_blend_verified", ver_blend, dtype=pl.Boolean),
        ]
        for s in _C1_LOGIT_SUFFIXES:
            b_arr = _blend_optional_c1_float(
                scored[f"c1_{s}"].to_numpy(),
                scored[f"_c1_v7_{s}"].to_numpy(),
                weight_secondary=0.5,
            )
            blend_exprs.append(pl.Series(f"c1_blend_{s}", b_arr, dtype=pl.Float64))
        for s in _C1_FRAC_SUFFIXES:
            b_arr = 0.5 * (
                scored[f"c1_{s}"].to_numpy().astype(np.float64)
                + scored[f"_c1_v7_{s}"].to_numpy().astype(np.float64)
            )
            blend_exprs.append(pl.Series(f"c1_blend_{s}", b_arr, dtype=pl.Float64))
        scored = scored.with_columns(blend_exprs).drop([f"_c1_v7_{s}" for s in RICH_C1_SUFFIXES])
        telemetry["c1_v7"] = {
            "wall_s": round(time.monotonic() - t5b, 2),
            "peak_vram_gib": peak_c1_v7,
            "detail": c1_v7_tel,
        }

    # Reclaim /tmp disk space from e2e_pack immediately after C1 finishes (before s1u_v5 / formula_head).
    del c1_packed_dir, c1_mat_slate
    shutil.rmtree(work_dir / "e2e_pack", ignore_errors=True)

    # 6a. Aux: Stage1-Unified v5 (`s1u_v5`)
    s1u_df, s1u_tel = _score_s1u_v5_live(
        cfg.s1u_v5_ckpt,
        slate,
        q_to_spectra,
        spectra_store_dir,
        work_dir,
        device,
        adducts_path=cfg.s1u_adducts_path,
        c1_corpus_dir=cfg.c1_corpus_dir,
        use_fp16=cfg.use_fp16,
        workers=int(cfg.workers),
    )
    scored = scored.join(s1u_df, on=["qid", "ik14"], how="left")
    telemetry["s1u_v5"] = s1u_tel

    # 6b. Aux: FormulaHead (`fh_logp`, `fh_prob`, `fh_rank`, `abs_ppm`)
    fh_df, fh_tel = _score_formula_head_live(
        cfg.fh_writer_ckpt,
        cfg.fh_index_dir,
        slate,
        q_to_spectra,
        store,
        device,
    )
    scored = scored.join(fh_df, on=["qid", "ik14"], how="left")
    telemetry["formula_head"] = fh_tel

    # 7. Optional Engine 6: Live IsoDiff-v3-Fwd6v2 Top-16 finalist arbitrator (v16 full-stack)
    if cfg.isodiff_v3_ckpt is not None:
        iso_df, iso_tel = _score_isodiff_v3_live(
            cfg.isodiff_v3_ckpt,
            cfg.fwd6b_v2_ckpt,
            scored,
            queries_df,
            store,
            mc,
            ms,
            device,
            top_k=int(cfg.isodiff_top_k),
            max_scans=int(cfg.e2e_max_scans),
            use_fp16=cfg.use_fp16,
        )
        scored = scored.drop([c for c in ("isodiff_v3_delta", "isodiff_v3_score", "isodiff_v3_gate") if c in scored.columns]).join(
            iso_df, on=["qid", "ik14"], how="left"
        ).with_columns(
            pl.col("isodiff_v3_delta").fill_null(0.0),
            pl.col("isodiff_v3_gate").fill_null(0.0),
            pl.coalesce([pl.col("isodiff_v3_score"), pl.col("fwd6v2_lce_bilat")]).alias("isodiff_v3_score"),
        )
        telemetry["isodiff_v3"] = iso_tel

    assert_no_forbidden_v15_cols(scored.columns, context="score_v15_shard_live:out")
    peak_overall = max(
        (float(v.get("peak_vram_gib", 0.0)) for v in telemetry.values() if isinstance(v, dict)),
        default=0.0,
    )
    return scored, {
        "wall_s": round(time.monotonic() - t_total, 2),
        "peak_vram_gib": round(peak_overall, 3),
        "n_rows": int(scored.height),
        "n_qids": int(scored["qid"].n_unique()),
        "engines": telemetry,
    }


def issue_v15_top25_and_submission(
    scored_df: pl.DataFrame,
    *,
    issuer_model_dir: Path,
    sample_submission_path: Path,
    out_csv: Path,
    qid_to_molecule_id: Mapping[int, str],
    provenance: Mapping[str, Any],
    shard_telemetry: Mapping[str, Any],
    out_receipt: Path | None = None,
    secondary_issuer_model_dir: Path | None = None,
    secondary_issuer_weight: float = 0.5,
    require_c1_blend: bool = False,
) -> dict[str, Any]:
    """Run CPU `UnifiedExactKeyIssuer` (or `v17 Arm 9A` 2-way late posterior ensemble) and emit `submission.csv` + receipt."""
    t0 = time.monotonic()
    assert_no_forbidden_v15_cols(scored_df.columns, context="issue_v15_top25:in")

    def _run_one_issuer(model_dir: Path, df_in: pl.DataFrame, *, tag: str) -> tuple[pl.DataFrame, np.ndarray, dict[str, Any], int]:
        issuer = UnifiedExactKeyIssuer.load(check_unsealed(model_dir))
        if getattr(issuer.cfg, "require_isodiff_provenance", False):
            req_iso = {"isodiff_v3_delta", "isodiff_v3_gate", "isodiff_v3_score"}
            missing_iso = sorted(req_iso - set(df_in.columns))
            if missing_iso:
                raise ValueError(
                    f"[issue_v15_top25:{tag}] FAIL-CLOSED: issuer bundle requires IsoDiff-v3 evidence "
                    f"(require_isodiff_provenance=True), missing columns: {missing_iso}!"
                )
            n_active_iso = int(
                df_in.filter(
                    pl.col("isodiff_v3_gate").cast(pl.Float64).is_finite()
                    & (pl.col("isodiff_v3_gate").cast(pl.Float64) > 0.0)
                    & pl.col("isodiff_v3_delta").cast(pl.Float64).is_finite()
                ).height
            )
            if df_in.height > 0 and n_active_iso == 0:
                raise ValueError(
                    f"[issue_v15_top25:{tag}] FAIL-CLOSED: issuer bundle requires active IsoDiff-v3 evidence "
                    "(require_isodiff_provenance=True), but scored_df has 0 active isodiff_v3_gate > 0 rows!"
                )
        n_null_e2e = 0
        if issuer.cfg.base_cfg.e2e_eq_mode != "none":
            is_sa_col = (
                pl.col("is_stagea").cast(pl.Boolean).fill_null(True)
                if "is_stagea" in df_in.columns
                else pl.lit(True)
            )
            sa_sub = df_in.filter(is_sa_col)
            for _sc in ("e2e_v10_eq_score", "e2e_v2_eq_score"):
                if _sc in sa_sub.columns:
                    n_null_e2e = max(
                        n_null_e2e,
                        int(
                            sa_sub.select(
                                (pl.col(_sc).is_null() | (~pl.col(_sc).cast(pl.Float64).is_finite())).sum()
                            ).item()
                        ),
                    )
        df_eq = _apply_e2e_eq(
            df_in,
            mode=issuer.cfg.base_cfg.e2e_eq_mode,
            context=f"v15_live_issue:{tag}",
            allow_partial_stagea=True,
        )
        feats = extract_clean_slim_features(
            df_eq,
            slim_engines=issuer.cfg.base_cfg.slim_engines,
            extra_physics_cols=issuer.cfg.base_cfg.extra_physics_cols,
            c1_gate_thr=issuer.cfg.base_cfg.c1_t2_thr,
            c1_hi_thr=issuer.cfg.base_cfg.c1_hi_thr,
            c1_min_peaks=issuer.cfg.base_cfg.c1_min_peaks,
            c1_in_u_full=issuer.cfg.base_cfg.c1_in_u_full,
        )
        comp = issuer.predict_components(feats)
        t25, _, r_scores, diag = issuer.issue_top25_from_components(feats, comp, k=MAX_RANK)
        return t25, r_scores, diag, n_null_e2e

    top25_df, row_scores, issuer_diag, n_null_e2e_eq_stagea = _run_one_issuer(
        issuer_model_dir, scored_df, tag="primary"
    )
    secondary_diag: dict[str, Any] | None = None
    ensemble_mode = "single_issuer"
    if secondary_issuer_model_dir is not None:
        req_blend_cols = [f"c1_blend_{s}" for s in RICH_C1_SUFFIXES]
        present_blend = [c for c in req_blend_cols if c in scored_df.columns]
        if require_c1_blend or present_blend:
            missing_blend = [c for c in req_blend_cols if c not in scored_df.columns]
            if missing_blend:
                raise ValueError(
                    f"[issue_v15_top25] FAIL-CLOSED: secondary issuer requires complete C1 v6+v7 blend "
                    f"columns, missing: {missing_blend} (never silently fall back to c1_v6!)"
                )
            df_sec = scored_df.with_columns([pl.col(f"c1_blend_{s}").alias(f"c1_{s}") for s in RICH_C1_SUFFIXES])
        else:
            df_sec = scored_df
        _, sec_scores, secondary_diag, n_null_sec = _run_one_issuer(
            secondary_issuer_model_dir, df_sec, tag="secondary"
        )
        n_null_e2e_eq_stagea = max(n_null_e2e_eq_stagea, n_null_sec)
        row_scores = blend_late_issuer_log_posteriors(
            row_scores,
            sec_scores,
            qids=scored_df["qid"].to_numpy(),
            metric_keys=scored_df["metric_key"].to_list(),
            weight_secondary=float(secondary_issuer_weight),
        )
        ensemble_mode = "late_linear_posterior"
        if scored_df.height > 0:
            top25_df = (
                scored_df.select("qid", "metric_key", "smiles", "is_db")
                .with_columns(pl.Series("score", row_scores, dtype=pl.Float64))
                .filter(pl.col("score") > -5e5)
                .sort(["qid", "score", "metric_key", "smiles"], descending=[False, True, False, False])
                .unique(subset=["qid", "metric_key"], keep="first", maintain_order=True)
                .with_columns(pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Int32).alias("rank"))
                .filter(pl.col("rank") <= MAX_RANK)
            )

    n_nan = int(np.sum(~np.isfinite(row_scores)))
    if n_nan > 0:
        raise RuntimeError(f"[issue_v15_top25] FAIL-CLOSED: {n_nan} non-finite issuer scores!")

    # Verify zero duplicate metric_keys per query in Top-25.
    n_dup = int(top25_df.select("qid", "metric_key").is_duplicated().sum()) if top25_df.height > 0 else 0
    if n_dup > 0:
        raise RuntimeError(f"[issue_v15_top25] FAIL-CLOSED: {n_dup} duplicate (qid, metric_key) rows in Top-25!")

    # Map qid -> ordered list of Top-25 SMILES.
    mol_to_smiles: dict[str, list[str]] = {}
    if top25_df.height > 0:
        for (qv,), grp in top25_df.sort(["qid", "rank"]).group_by("qid", maintain_order=True):
            mid = qid_to_molecule_id.get(int(qv))
            if mid is None:
                continue
            smis = [str(s) for s in grp["smiles"].to_list() if s]
            mol_to_smiles[mid] = smis[:MAX_RANK]

    # Read sample_submission.csv to preserve exact molecule_id order & competition 2-column header.
    with check_unsealed(sample_submission_path).open("r", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        sample_ids = [row[0] for row in reader if row]

    expected_header = ["molecule_id", "smiles"]
    if header != expected_header:
        raise ValueError(f"[issue_v15_top25] Unexpected sample_submission header: {header} != {expected_header}")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n_fallback_rows = 0
    n_dup_post_pad = 0
    with out_csv.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(expected_header)
        for mid in sample_ids:
            raw_preds = list(mol_to_smiles.get(mid, ()))
            if not raw_preds:
                n_fallback_rows += 1
            # Deduplicate predictions and pad to 25 using distinct canonical fallback SMILES (ZERO post-padding dupes!).
            preds: list[str] = []
            seen: set[str] = set()
            for s in raw_preds:
                if s and s not in seen:
                    seen.add(s)
                    preds.append(s)
                    if len(preds) >= MAX_RANK:
                        break
            for fb in FALLBACK_SMILES_POOL:
                if len(preds) >= MAX_RANK:
                    break
                if fb not in seen:
                    seen.add(fb)
                    preds.append(fb)
            if len(preds) != MAX_RANK or len(set(preds)) != MAX_RANK:
                n_dup_post_pad += 1
            writer.writerow([mid, ";".join(preds[:MAX_RANK])])

    if n_dup_post_pad > 0:
        raise RuntimeError(f"[issue_v15_top25] FAIL-CLOSED: {n_dup_post_pad} rows had duplicate/incomplete post-padding SMILES!")

    csv_sha = sha256_file(out_csv)
    csv_bytes = int(out_csv.stat().st_size)
    issuer_wall_s = round(time.monotonic() - t0, 2)

    rec: dict[str, Any] = {
        "schema_version": "v15_clean_5eng_v1",
        "submission_csv": str(out_csv.resolve()),
        "submission_sha256": csv_sha,
        "submission_bytes": csv_bytes,
        "submission_format": "molecule_id,smiles(25;semicolon)",
        "n_sample_rows": len(sample_ids),
        "n_scored_qids": int(scored_df["qid"].n_unique()),
        "n_fallback_rows": n_fallback_rows,
        "n_null_e2e_eq_stagea": n_null_e2e_eq_stagea,
        "nan_scores": n_nan,
        "duplicate_metric_keys": n_dup,
        "duplicate_smiles_post_padding": n_dup_post_pad,
        "issuer_wall_s": issuer_wall_s,
        "ensemble_mode": ensemble_mode,
        "secondary_issuer_weight": float(secondary_issuer_weight) if secondary_issuer_model_dir is not None else 0.0,
        "issuer_diag": issuer_diag,
        "secondary_issuer_diag": secondary_diag,
        "provenance": dict(provenance),
        "shard_telemetry": dict(shard_telemetry),
    }
    if out_receipt is not None:
        out_receipt.parent.mkdir(parents=True, exist_ok=True)
        out_receipt.write_text(json.dumps(rec, indent=2) + "\n")
    return rec
