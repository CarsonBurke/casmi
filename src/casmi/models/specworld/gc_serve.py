"""Production T4-FP16-safe live serving adapter for `SpecWorld GraphCompletionDecoder v2/v3`
with `library_open_v2 + 404.6k V4+H2-clean DistillStore COCONUT+LOTUS` polarity-matched donors.

Cleanly wires `runs/specworld/gc_real_distill_v3/best.pt` (or `v2`) into `v14-specworld-clean-issuer` Pass-2 C3:
  - Strictly blind `FormulaHead ±20ppm` Top-2 formula planning (zero oracle formula peeking),
  - Same-formula DB seed partial-core extraction (single-ring deletion, acyclic linker/amide/ester/
    glycosidic cuts, peripheral leaf drops, Murcko scaffold) + cosine-gated (`>= 0.70`) proportional
    breadth-first round-robin cross-formula `SpecEmbed-ANN v3` homologous-analog pruning (`library_open_v2`
    + optional `404.6k DistillStore` polarity-matched with `-0.04` domain calibration),
  - Decoupled `sample_graph_completion_gpu_only` (ZERO RDKit on GPU lease; exact binary graph dedupe)
    + `finalize_graph_completion_cpu` (parallel `forkserver` RDKit render + Morgan2-2048 soft-Tanimoto
    + canonical `metric_key` dedupe BEFORE per-query capping, strictly excluding existing DB members).

ZERO sealed H2, ZERO NIST, ZERO `pc_sids`.
"""

from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import time
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from casmi import compile_cache
from casmi.analogs_embed import (
    encode_query_bags_specembed,
    load_specembed_checkpoint,
    validate_specembed_index_compatibility,
)
from casmi.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS, metric_key, parse_formula
from casmi.spectra import SpectrumStore
from casmi.specworld.bond_frontier import _ATOMIC_TO_ELEM_IDX, BondFrontierState, kekulize_drawn_bonds
from casmi.specworld.data import check_unsealed
from casmi.specworld.discrete_generator import GraphCompletionConfig, GraphCompletionDecoder
from casmi.specworld.graph_completion_data import (
    _build_store_adduct_lut,
    _build_store_pol_lut,
    pack_scans_for_completion,
)
from casmi.v8_unify.replay import resolve_metric_keys

RDLogger.DisableLog("rdApp.*")
_MASS_BY_EIDX = np.asarray(ELEMENT_MASSES, dtype=np.float64)


@dataclass(frozen=True)
class GraphCompletionServeConfig:
    """Runtime hyperparameters for live `GraphCompletionDecoder v2/v3/v4` Pass-2 C3 generation."""

    k_per_query: int = 24
    k_empty_db: int = 32
    max_donors: int = 12
    draws_per_donor: int = 8
    draws_empty: int = 16
    rounds: int = 12
    temperatures: tuple[float, ...] = (0.25, 0.45, 0.70, 1.00)
    specembed_top_k: int = 8
    specembed_min_cos: float = 0.0
    cos_gate: float = 0.70
    fallback_cos_gate: float = 0.62
    distill_cos_penalty: float = 0.04
    max_scans: int = 6
    max_peaks: int = 128
    max_total_draws: int = 64
    min_total_draws: int = 4
    draw_atom_sq_budget: int = 62_208
    seed: int = 20261205
    serve_mode: str = "auto"  # "auto" (bind from checkpoint metadata), "v3", or "v4"
    allow_core_rewrite: bool | None = None
    rewrite_thresholds: tuple[float, ...] = (1e9, 1.8, 1.1, 0.55)
    max_round0_breaks: int = 5
    max_mid_breaks: int = 2
    cfg_scales: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ResolvedGCServePolicy:
    """Checkpoint-bound serving policy ensuring GC v4 checkpoints never silently serve v3 behavior."""

    ckpt_version: str
    donor_policy: str
    allow_core_rewrite: bool
    rewrite_thresholds: tuple[float, ...]
    max_round0_breaks: int
    max_mid_breaks: int
    cfg_scales: tuple[float, ...]
    fallback_cos_gate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ckpt_version": self.ckpt_version,
            "donor_policy": self.donor_policy,
            "allow_core_rewrite": self.allow_core_rewrite,
            "rewrite_thresholds": list(self.rewrite_thresholds),
            "max_round0_breaks": int(self.max_round0_breaks),
            "max_mid_breaks": int(self.max_mid_breaks),
            "cfg_scales": list(self.cfg_scales),
            "fallback_cos_gate": float(self.fallback_cos_gate),
        }


_ALLOWED_CKPT_VERSIONS: dict[str, str] = {
    "v1": "v2",
    "v2": "v2",
    "v3": "v3",
    "v4": "v4",
    "v6": "v6",
    "v6b": "v6",
}


def detect_gc_checkpoint_version(ck: Mapping[str, Any]) -> str:
    """Detect GraphCompletion checkpoint generation (`'v4'`, `'v3'`, or `'v2'`) strictly from explicit
    `version` / `curriculum` / serving-flag metadata (NEVER from validation metrics!).

    Fails closed (`ValueError`) on unsupported version strings or conflicting metadata fields.
    """
    cfg_d = ck.get("config") or ck.get("cfg") or {}
    if not isinstance(cfg_d, Mapping):
        cfg_d = {}

    declared: list[tuple[str, str]] = []
    for src_name, raw_val in (
        ("ckpt.version", ck.get("version")),
        ("config.version", cfg_d.get("version")),
        ("ckpt.curriculum", ck.get("curriculum")),
        ("config.curriculum", cfg_d.get("curriculum")),
    ):
        if raw_val is None:
            continue
        tok = str(raw_val).strip().lower()
        if not tok:
            continue
        if tok not in _ALLOWED_CKPT_VERSIONS:
            raise ValueError(f"Unsupported GraphCompletion checkpoint metadata {src_name}={raw_val!r}")
        declared.append((src_name, _ALLOWED_CKPT_VERSIONS[tok]))

    unique_vers = {v for _, v in declared}
    if len(unique_vers) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in declared)
        raise ValueError(f"Conflicting GraphCompletion checkpoint version/curriculum metadata: {detail}")

    enable_rw_raw = ck.get("enable_core_rewrite", cfg_d.get("enable_core_rewrite"))
    cfg_drop_raw = ck.get("cfg_drop_prob", cfg_d.get("cfg_drop_prob"))
    cfg_drop_pos = cfg_drop_raw is not None and float(cfg_drop_raw) > 0.0

    if unique_vers:
        ver = next(iter(unique_vers))
        if ver in ("v4", "v6") and enable_rw_raw is False:
            raise ValueError(
                f"Conflicting GraphCompletion checkpoint metadata: explicit {ver} version/curriculum with enable_core_rewrite=False"
            )
        if ver not in ("v4", "v6") and (enable_rw_raw is True or cfg_drop_pos):
            raise ValueError(
                f"Conflicting GraphCompletion checkpoint metadata: explicit {ver} version/curriculum with "
                f"enable_core_rewrite={enable_rw_raw!r}, cfg_drop_prob={cfg_drop_raw!r}"
            )
        return ver

    # Legacy checkpoints without explicit version/curriculum fields
    if enable_rw_raw is True or cfg_drop_pos:
        return "v4"
    return "v2"


def resolve_gc_serve_policy(
    ck: Mapping[str, Any],
    cfg: GraphCompletionServeConfig,
) -> ResolvedGCServePolicy:
    """Bind donor builder, core-rewrite flags, and CFG schedule to checkpoint metadata (fail-closed on mismatch)."""
    mode = str(cfg.serve_mode).strip().lower()
    if mode not in ("auto", "v3", "v4", "v6"):
        raise ValueError(f"Unsupported GraphCompletionServeConfig.serve_mode: {cfg.serve_mode!r}")

    ckpt_ver = detect_gc_checkpoint_version(ck)
    if ckpt_ver in ("v4", "v6"):
        if mode == "v3":
            raise ValueError(
                f"Refusing to serve a GC {ckpt_ver} checkpoint with serve_mode='v3' "
                "(would silently disable v4 donors, core-rewrite, and CFG)"
            )
        if cfg.allow_core_rewrite is False:
            raise ValueError(
                f"Refusing to serve a GC {ckpt_ver} checkpoint with allow_core_rewrite=False "
                "(pass serve_mode='v4' with core-rewrite enabled)"
            )
        cfg_scales = tuple(float(x) for x in cfg.cfg_scales) if cfg.cfg_scales is not None else (0.5, 0.0)
        if not cfg_scales or any(not np.isfinite(s) or s < 0.0 for s in cfg_scales):
            raise ValueError(f"Invalid GC v4 cfg_scales: {cfg_scales!r}")
        return ResolvedGCServePolicy(
            ckpt_version=ckpt_ver,
            donor_policy="v4",
            allow_core_rewrite=True,
            rewrite_thresholds=tuple(float(x) for x in cfg.rewrite_thresholds),
            max_round0_breaks=int(cfg.max_round0_breaks),
            max_mid_breaks=int(cfg.max_mid_breaks),
            cfg_scales=cfg_scales,
            fallback_cos_gate=float(cfg.fallback_cos_gate),
        )

    if mode in ("v4", "v6"):
        raise ValueError(
            f"Refusing to serve GC {ckpt_ver} checkpoint with serve_mode={mode!r} "
            "(checkpoint lacks v4/v6 core-rewrite / CFG training metadata)"
        )
    if cfg.allow_core_rewrite is True:
        raise ValueError(
            f"Refusing to enable allow_core_rewrite=True on GC {ckpt_ver} checkpoint"
        )
    if cfg.cfg_scales is not None and any(float(s) > 0.0 for s in cfg.cfg_scales):
        raise ValueError(
            f"Refusing to enable non-zero cfg_scales={cfg.cfg_scales!r} on GC {ckpt_ver} checkpoint"
        )
    return ResolvedGCServePolicy(
        ckpt_version=ckpt_ver,
        donor_policy="v3",
        allow_core_rewrite=False,
        rewrite_thresholds=tuple(float(x) for x in cfg.rewrite_thresholds),
        max_round0_breaks=int(cfg.max_round0_breaks),
        max_mid_breaks=int(cfg.max_mid_breaks),
        cfg_scales=(0.0,),
        fallback_cos_gate=float(cfg.cos_gate),
    )


def _split_jobs_across_cfg_scales(
    jobs: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]],
    cfg_scales: tuple[float, ...],
) -> list[tuple[float, list[tuple[np.ndarray, np.ndarray, np.ndarray] | None], list[int]]]:
    """Split each job's fixed draw budget evenly across `cfg_scales` (sum of draws across scales == original budget)."""
    k = len(cfg_scales)
    if k == 1:
        return [(float(cfg_scales[0]), [j[0] for j in jobs], [int(j[1]) for j in jobs])]
    out: list[tuple[float, list[tuple[np.ndarray, np.ndarray, np.ndarray] | None], list[int]]] = []
    for si, scale in enumerate(cfg_scales):
        sub_donors: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
        sub_draws: list[int] = []
        for d_sub, n_dr in jobs:
            base, rem = divmod(int(n_dr), k)
            take = base + (1 if si < rem else 0)
            if take > 0:
                sub_donors.append(d_sub)
                sub_draws.append(take)
        if sub_draws:
            out.append((float(scale), sub_donors, sub_draws))
    return out


def resolve_gc_query_cap(*, has_db_incumbents: bool, cfg: GraphCompletionServeConfig) -> int:
    """Shared production per-query output cap (`k_per_query=24` with DB incumbents, `k_empty_db=32` when empty DB)."""
    return int(cfg.k_per_query) if has_db_incumbents else int(cfg.k_empty_db)


def resolve_gc_amp_dtype(*, force_fp16: bool = True) -> torch.dtype:
    """Shared production autocast dtype (`torch.float16` by default, matching live `gc_serve`)."""
    return torch.float16 if force_fp16 else torch.bfloat16


def compute_gc_max_total_draws(n_heavy: int, *, cfg: GraphCompletionServeConfig) -> int:
    """Compute an explicit atom-aware `max_total_draws` budget at the sampler boundary.

    Pair-tensor memory scales as `O(draws * N^2)`, so scaling inversely with `N^2` guarantees
    VRAM safety on 15 GiB T4 for large 64..96-atom natural products while batching small molecules efficiently.
    """
    n = max(8, int(n_heavy))
    raw = int(cfg.draw_atom_sq_budget // (n * n))
    return max(int(cfg.min_total_draws), min(int(cfg.max_total_draws), raw))


def graph_payload_dedup_signature(form: str, payload: tuple[Any, ...]) -> bytes:
    """Collision-free dedup signature over ALL render-relevant graph state.

    Includes formula, payload formula, atomic numbers, bond matrix, formal charges, atom valences,
    residual explicit hydrogens (`rem_h`), `h_target`, `q_target`, and any extra render state
    (e.g. atom isotopes) so distinct valid isomers (such as hypervalent `CH6OS2` graphs) NEVER collide.
    """
    az, bm, chg, vals, rem_h, ht, qt, pf, _sc, *extra = payload
    az_a = np.ascontiguousarray(az, dtype=np.int16)
    bm_a = np.ascontiguousarray(bm, dtype=np.int8)
    chg_a = np.ascontiguousarray(chg, dtype=np.int8)
    vals_a = np.ascontiguousarray(vals, dtype=np.int16)
    rem_a = np.ascontiguousarray(rem_h, dtype=np.int16)
    parts: list[bytes] = [
        str(form).encode("utf-8"),
        str(pf).encode("utf-8"),
        f"{len(az_a)}:{int(ht)}:{int(qt)}".encode("ascii"),
        az_a.tobytes(),
        bm_a.tobytes(),
        chg_a.tobytes(),
        vals_a.tobytes(),
        rem_a.tobytes(),
    ]
    for ex in extra:
        if isinstance(ex, np.ndarray):
            parts.append(np.ascontiguousarray(ex).tobytes())
        else:
            parts.append(repr(ex).encode("utf-8"))
    return b"".join(len(p).to_bytes(4, "little") + p for p in parts)


def _smiles_exclusion_keys(
    smi: str,
    *,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    _local_cache: dict[str, tuple[str, str, str]] | None = None,
) -> tuple[str, str, str]:
    """Return `(canonical_metric_key[:14], rdkit_raw_ik14[:14], hint_raw_ik14[:14])` for strict exclusion.

    Raw key hints (`raw_key_map`) are NEVER treated as canonical `metric_key`s and NEVER skip
    canonical tautomerization (`metric_key(smi)`). Only an explicitly verified `canonical_key_map`
    (e.g., from `MetricKeys`) can supply precomputed canonical keys.
    """
    if _local_cache is not None and smi in _local_cache:
        return _local_cache[smi]
    mk14 = str((canonical_key_map or {}).get(smi) or "")[:14]
    raw_hint14 = str((raw_key_map or {}).get(smi) or "")[:14]
    ik14 = ""
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        try:
            ik14 = str(Chem.MolToInchiKey(mol) or "")[:14]
        except Exception:
            ik14 = ""
        if not mk14:
            try:
                mk14 = str(metric_key(smi) or "")[:14]
            except Exception:
                mk14 = ""
    triple = (mk14, ik14, raw_hint14)
    if _local_cache is not None:
        _local_cache[smi] = triple
    return triple


def filter_gc_excluded_smiles(
    smiles_list: list[str],
    exclude_keys: set[str] | frozenset[str] | None,
    *,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    key_map: Mapping[str, str] | None = None,
    _local_cache: dict[str, tuple[str, str, str]] | None = None,
) -> list[str]:
    """Strip any SMILES matching `exclude_keys` (by canonical `metric_key`, RDKit raw `ik14`, or `raw_key_map`).

    Legacy `key_map` is conservatively treated as `raw_key_map` so raw InChIKey hints can NEVER bypass
    canonical `metric_key(smi)` matching; pass verified canonical keys only via `canonical_key_map`.
    """
    if not exclude_keys or not smiles_list:
        return list(smiles_list)
    forbid = {str(k)[:14] for k in exclude_keys if k}
    if not forbid:
        return list(smiles_list)
    eff_raw = raw_key_map if raw_key_map is not None else key_map
    out: list[str] = []
    for smi in smiles_list:
        if not smi:
            continue
        mk14, ik14, hint14 = _smiles_exclusion_keys(
            smi,
            canonical_key_map=canonical_key_map,
            raw_key_map=eff_raw,
            _local_cache=_local_cache,
        )
        if (mk14 and mk14 in forbid) or (ik14 and ik14 in forbid) or (hint14 and hint14 in forbid):
            continue
        out.append(smi)
    return out


def filter_gc_excluded_cross_donors(
    cross_donors: list[Any],
    exclude_keys: set[str] | frozenset[str] | None,
    *,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    key_map: Mapping[str, str] | None = None,
    _local_cache: dict[str, tuple[str, str, str]] | None = None,
) -> list[Any]:
    """Strip any cross-formula donor matching `exclude_keys` BEFORE graph construction."""
    if not exclude_keys or not cross_donors:
        return list(cross_donors)
    forbid = {str(k)[:14] for k in exclude_keys if k}
    if not forbid:
        return list(cross_donors)
    eff_raw = raw_key_map if raw_key_map is not None else key_map
    out: list[Any] = []
    for item in cross_donors:
        smi = item if isinstance(item, str) else (str(item[0]) if isinstance(item, (tuple, list)) and item else "")
        if not smi:
            continue
        mk14, ik14, hint14 = _smiles_exclusion_keys(
            smi,
            canonical_key_map=canonical_key_map,
            raw_key_map=eff_raw,
            _local_cache=_local_cache,
        )
        if (mk14 and mk14 in forbid) or (ik14 and ik14 in forbid) or (hint14 and hint14 in forbid):
            continue
        out.append(item)
    return out


def _sha256_file_info(path: Path) -> dict[str, object]:
    with path.open("rb") as fh:
        return {"sha256": hashlib.file_digest(fh, "sha256").hexdigest(), "bytes": path.stat().st_size}


def _ordered_keys_sha256(keys: list[str]) -> str:
    h = hashlib.sha256()
    h.update(f"{len(keys)}\n".encode())
    for k in keys:
        h.update(f"{str(k)[:14]}\n".encode())
    return h.hexdigest()


def _distill_polarity_manifest_sha256(
    *,
    ordered_keys_sha256: str,
    n_keys: int,
    dim: int,
    keys_sha256: str,
    embeddings_all6_sha256: str,
    embeddings_pos_sha256: str,
    embeddings_neg_sha256: str,
) -> str:
    payload = {
        "format": "casmi-specembed-ann-distill-polarity-manifest-v1",
        "n_keys": int(n_keys),
        "dim": int(dim),
        "ordered_keys_sha256": str(ordered_keys_sha256),
        "keys_sha256": str(keys_sha256),
        "embeddings_all6_sha256": str(embeddings_all6_sha256),
        "embeddings_pos_sha256": str(embeddings_pos_sha256),
        "embeddings_neg_sha256": str(embeddings_neg_sha256),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def verify_specembed_library_cache_manifest(
    cache_dir: Path,
    *,
    se_ckpt_path: Path,
    se_model_meta: Mapping[str, object] | None = None,
    library_structures_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed manifest verification for the `library_open_v2` SpecEmbed donor cache."""
    d = check_unsealed(cache_dir)
    validate_specembed_index_compatibility(d, se_ckpt_path=se_ckpt_path, se_model_meta=se_model_meta)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    kp = d / "keys.parquet"
    ap = d / "embeddings.npy"
    for req_p in (kp, ap):
        if not req_p.is_file():
            raise FileNotFoundError(f"SpecEmbed library cache missing required file: {req_p}")

    obs_keys = _sha256_file_info(kp)
    obs_emb = _sha256_file_info(ap)
    rec_keys_sha = str((meta.get("keys") or {}).get("sha256") or "") if isinstance(meta.get("keys"), Mapping) else ""
    rec_emb_sha = str((meta.get("embeddings") or {}).get("sha256") or "") if isinstance(meta.get("embeddings"), Mapping) else ""
    if not rec_keys_sha or rec_keys_sha != str(obs_keys["sha256"]):
        raise ValueError(f"SpecEmbed library cache keys.parquet SHA-256 mismatch or missing in {d}/meta.json")
    if not rec_emb_sha or rec_emb_sha != str(obs_emb["sha256"]):
        raise ValueError(f"SpecEmbed library cache embeddings.npy SHA-256 mismatch or missing in {d}/meta.json")

    obs_struct_sha: str | None = None
    if library_structures_path is not None:
        st_p = check_unsealed(library_structures_path)
        if not st_p.is_file():
            raise FileNotFoundError(f"Missing library structures.parquet: {st_p}")
        obs_struct_sha = str(_sha256_file_info(st_p)["sha256"])
        st_dig = meta.get("structures_digest")
        rec_struct_sha = (
            str(st_dig.get("sha256") or "")
            if isinstance(st_dig, Mapping)
            else str(meta.get("library_structures_sha256") or "")
        )
        if not rec_struct_sha or rec_struct_sha != obs_struct_sha:
            raise ValueError(
                f"SpecEmbed library cache structures_digest SHA-256 mismatch in {d}/meta.json: "
                f"observed={obs_struct_sha[:16]}... != recorded={rec_struct_sha[:16]}..."
            )

    return {
        "cache_dir": str(d),
        "keys_sha256": str(obs_keys["sha256"]),
        "embeddings_sha256": str(obs_emb["sha256"]),
        "library_structures_sha256": obs_struct_sha,
    }


def verify_distill_donor_cache_manifest(
    distill_cache_dir: Path,
    *,
    se_ckpt_path: Path,
    se_model_meta: Mapping[str, object] | None = None,
    library_structures_path: Path | None = None,
    require_polarity: bool = True,
) -> dict[str, Any]:
    """Fail-closed manifest, `polarity_manifest.json`, and H2/V4 embargo alignment verification for DistillStore cache."""
    d = check_unsealed(distill_cache_dir)
    validate_specembed_index_compatibility(d, se_ckpt_path=se_ckpt_path, se_model_meta=se_model_meta)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))

    # Check recorded V4 + H2 overlap counters if present (must be strictly 0!)
    for ov_k in ("v4_overlap", "h2_lib_overlap"):
        if ov_k in meta and int(meta[ov_k]) != 0:
            raise ValueError(f"Distill cache {d} failed embargo check: {ov_k}={meta[ov_k]} != 0")

    pol_man_p = d / "polarity_manifest.json"
    pol_man: dict[str, Any] | None = None
    if pol_man_p.is_file():
        raw_pm = json.loads(pol_man_p.read_text(encoding="utf-8"))
        if not isinstance(raw_pm, dict):
            raise ValueError(f"Distill polarity_manifest.json is not a JSON object: {pol_man_p}")
        pol_man = raw_pm
    elif meta.get("polarity_manifest_sha256"):
        pol_man = dict(meta)
    elif require_polarity:
        raise ValueError(
            f"Distill cache {d} missing required polarity_manifest.json / polarity_manifest_sha256"
        )

    kp = d / "keys.parquet"
    ap = d / "embeddings.npy"
    pp = d / "embeddings_pos.npy"
    np_p = d / "embeddings_neg.npy"
    for req_p in (kp, ap):
        if not req_p.is_file():
            raise FileNotFoundError(f"Distill cache missing required file: {req_p}")

    obs_keys = _sha256_file_info(kp)
    obs_all6 = _sha256_file_info(ap)
    rec_k_sha = str((meta.get("keys") or {}).get("sha256") or "") if isinstance(meta.get("keys"), Mapping) else ""
    rec_e_sha = str((meta.get("embeddings") or {}).get("sha256") or "") if isinstance(meta.get("embeddings"), Mapping) else ""
    if not rec_k_sha or rec_k_sha != str(obs_keys["sha256"]):
        raise ValueError(f"Distill cache keys.parquet SHA-256 mismatch in {d}/meta.json")
    if not rec_e_sha or rec_e_sha != str(obs_all6["sha256"]):
        raise ValueError(f"Distill cache embeddings.npy SHA-256 mismatch in {d}/meta.json")

    kdf = pl.read_parquet(kp, columns=["key"])
    ordered_keys = [str(k)[:14] for k in kdf["key"].to_list()]
    n_keys = len(ordered_keys)
    e_all = np.load(ap, mmap_mode="r")
    if e_all.ndim != 2 or e_all.shape[0] != n_keys:
        raise ValueError(f"Distill embeddings.npy shape {e_all.shape} != ({n_keys}, D)")
    dim = int(e_all.shape[1])
    obs_ord_sha = _ordered_keys_sha256(ordered_keys)

    # Verify H2 embargo mask alignment & library_structures_sha256 alignment across meta.json and polarity_manifest.json
    meta_h2_sha = str(meta.get("h2_mask_sha256") or "").strip().lower()
    pol_h2_sha = str((pol_man or {}).get("h2_mask_sha256") or "").strip().lower()
    if not meta_h2_sha and not pol_h2_sha:
        raise ValueError(f"Distill cache {d} missing required h2_mask_sha256 embargo alignment pin")
    if meta_h2_sha and pol_h2_sha and meta_h2_sha != pol_h2_sha:
        raise ValueError(
            f"Distill cache {d} h2_mask_sha256 mismatch between meta.json ({meta_h2_sha[:16]}) "
            f"and polarity_manifest.json ({pol_h2_sha[:16]})"
        )
    eff_h2_sha = meta_h2_sha or pol_h2_sha

    if library_structures_path is not None:
        st_p = check_unsealed(library_structures_path)
        obs_struct_sha = str(_sha256_file_info(st_p)["sha256"])
        rec_lib_sha = str(
            (pol_man or {}).get("library_structures_sha256") or meta.get("library_structures_sha256") or ""
        ).strip().lower()
        if not rec_lib_sha or rec_lib_sha != obs_struct_sha:
            raise ValueError(
                f"Distill cache {d} library_structures_sha256 mismatch: "
                f"observed={obs_struct_sha[:16]}... != recorded={rec_lib_sha[:16]}..."
            )

    obs_man_sha: str | None = None
    if pol_man is not None:
        if not pp.is_file() or not np_p.is_file():
            raise FileNotFoundError(f"Distill polarity arrays missing in {d}: pos={pp}, neg={np_p}")
        e_pos = np.load(pp, mmap_mode="r")
        e_neg = np.load(np_p, mmap_mode="r")
        if e_pos.shape != e_all.shape or e_neg.shape != e_all.shape:
            raise ValueError(
                f"Distill polarity shape mismatch in {d}: all6={e_all.shape}, pos={e_pos.shape}, neg={e_neg.shape}"
            )
        obs_pos = _sha256_file_info(pp)
        obs_neg = _sha256_file_info(np_p)
        exp_ord_sha = str(pol_man.get("ordered_keys_sha256") or "")
        if not exp_ord_sha or exp_ord_sha != obs_ord_sha:
            raise ValueError(f"Distill ordered_keys_sha256 mismatch in {d}")
        if str((pol_man.get("keys") or {}).get("sha256") or "") != str(obs_keys["sha256"]):
            raise ValueError(f"Distill polarity manifest keys SHA-256 mismatch in {d}")
        if str((pol_man.get("embeddings") or {}).get("sha256") or "") != str(obs_all6["sha256"]):
            raise ValueError(f"Distill polarity manifest embeddings_all6 SHA-256 mismatch in {d}")
        if str((pol_man.get("embeddings_pos") or {}).get("sha256") or "") != str(obs_pos["sha256"]):
            raise ValueError(f"Distill polarity manifest embeddings_pos SHA-256 mismatch in {d}")
        if str((pol_man.get("embeddings_neg") or {}).get("sha256") or "") != str(obs_neg["sha256"]):
            raise ValueError(f"Distill polarity manifest embeddings_neg SHA-256 mismatch in {d}")

        obs_man_sha = _distill_polarity_manifest_sha256(
            ordered_keys_sha256=obs_ord_sha,
            n_keys=n_keys,
            dim=dim,
            keys_sha256=str(obs_keys["sha256"]),
            embeddings_all6_sha256=str(obs_all6["sha256"]),
            embeddings_pos_sha256=str(obs_pos["sha256"]),
            embeddings_neg_sha256=str(obs_neg["sha256"]),
        )
        exp_man_sha = str(pol_man.get("polarity_manifest_sha256") or "")
        if not exp_man_sha or obs_man_sha != exp_man_sha:
            raise ValueError(
                f"Distill polarity_manifest_sha256 mismatch in {d}: "
                f"computed={obs_man_sha[:16]}... != recorded={exp_man_sha[:16]}..."
            )

    return {
        "cache_dir": str(d),
        "n_keys": n_keys,
        "dim": dim,
        "ordered_keys_sha256": obs_ord_sha,
        "polarity_manifest_sha256": obs_man_sha,
        "h2_mask_sha256": eff_h2_sha,
    }


def _formula_vec_and_mass(formula: str) -> tuple[np.ndarray, float]:
    vec = np.zeros(len(ELEMENTS), dtype=np.float32)
    try:
        for e, c in parse_formula(formula).items():
            if e in ELEMENT_INDEX:
                vec[ELEMENT_INDEX[e]] = float(c)
    except Exception:
        pass
    mass = float(vec.astype(np.float64) @ _MASS_BY_EIDX)
    return vec, mass


def _load_query_scans(
    sp_store: SpectrumStore,
    adduct_lut: np.ndarray,
    pol_lut: np.ndarray,
    spec_rows: list[int],
    *,
    max_scans: int = 6,
    max_peaks: int = 128,
) -> dict[str, np.ndarray]:
    scans: list[tuple[np.ndarray, np.ndarray, float, int, float, float, int]] = []
    for lr in spec_rows[:max_scans]:
        if lr < 0 or lr >= len(sp_store):
            continue
        mz, inten = sp_store.peaks(int(lr))
        pmz = float(sp_store.precursor_mz[int(lr)])
        aid_raw = int(sp_store.adduct_id[int(lr)])
        aid = int(adduct_lut[aid_raw]) if 0 <= aid_raw < len(adduct_lut) else 10
        pol = int(pol_lut[aid_raw]) if 0 <= aid_raw < len(pol_lut) else 1
        ce_row = sp_store.ce[int(lr)]
        ce_pos = ce_row[np.isfinite(ce_row) & (ce_row > 0)]
        if len(ce_pos) > 0:
            ce_n = float(np.mean(ce_pos)) / 100.0
            hce = 1.0
        else:
            ce_n = 0.0
            hce = 0.0
        scans.append((mz, inten, pmz, aid, ce_n, hce, pol))
    return pack_scans_for_completion(scans, max_peaks=max_peaks)


def _mol_kekule_arrays(smi: str) -> tuple[Chem.Mol, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    Chem.RemoveStereochemistry(mol)
    n = mol.GetNumAtoms()
    elems = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16)
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=np.int8)
    hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=np.int16)
    bmat = np.zeros((n, n), dtype=np.int8)
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        code = 4 if b.GetIsAromatic() else int(round(b.GetBondTypeAsDouble()))
        bmat[u, v] = bmat[v, u] = code
    try:
        kek, _ = kekulize_drawn_bonds(elems, charges, hs, bmat)
    except Exception:
        return None
    return mol, elems, kek, charges, np.array([int(a.IsInRing()) for a in mol.GetAtoms()], dtype=np.int8)


def _extract_connected_subgraph(
    elems: np.ndarray,
    bonds: np.ndarray,
    charges: np.ndarray,
    keep_idx: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if len(keep_idx) < 2:
        return None
    kset = set(keep_idx)
    visited_all: set[int] = set()
    best_comp: list[int] = []
    for s in keep_idx:
        if s in visited_all:
            continue
        comp = [s]
        visited_all.add(s)
        head = 0
        while head < len(comp):
            u = comp[head]
            head += 1
            for v in np.flatnonzero(bonds[u]).tolist():
                if v in kset and v not in visited_all:
                    visited_all.add(v)
                    comp.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp
    if len(best_comp) < 2:
        return None
    best_comp.sort()
    idx = np.asarray(best_comp, dtype=np.int64)
    return (
        elems[idx].astype(np.int16, copy=True),
        bonds[np.ix_(idx, idx)].astype(np.int8, copy=True),
        charges[idx].astype(np.int8, copy=True),
    )


def _prune_cross_formula_donor(
    mol: Chem.Mol,
    elems: np.ndarray,
    kek: np.ndarray,
    charges: np.ndarray,
    in_ring: np.ndarray,
    target_formula: str,
    *,
    max_subs: int = 3,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Multi-scale formula-constrained pruning of a cross-formula `SpecEmbed-v3` analog into
    strictly proper feasible cores (`len(sub) < n_target_heavy`)."""
    counts = parse_formula(target_formula)
    if not counts or set(counts).difference(ELEMENTS):
        return []
    t_vec = [int(counts.get(e, 0)) for e in ELEMENTS]
    n_target_heavy = sum(c for e, c in counts.items() if e != "H")
    n = len(elems)
    deg = (kek > 0).sum(axis=1)

    keep_prio = np.zeros(n, dtype=np.float64)
    for i in range(n):
        keep_prio[i] = 1.0 + 0.35 * float(in_ring[i]) + 0.10 * float(deg[i])

    by_e: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        eidx = _ATOMIC_TO_ELEM_IDX.get(int(elems[i]), -1)
        by_e[eidx].append(i)
    keep_set = set(range(n))
    for eidx, idxs in by_e.items():
        cap = t_vec[eidx] if 0 <= eidx < len(t_vec) else 0
        if len(idxs) > cap:
            idxs_sorted = sorted(idxs, key=lambda i: keep_prio[i])
            for drop_i in idxs_sorted[: len(idxs) - cap]:
                keep_set.discard(drop_i)

    keep_ordered = sorted(keep_set, key=lambda i: -keep_prio[i])
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seen_s: set[bytes] = set()

    def _try_push(sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None) -> bool:
        if sub is None or len(out) >= max_subs:
            return False
        if not (3 <= len(sub[0]) < n_target_heavy):
            return False
        sig = sub[0].tobytes() + sub[1].tobytes() + sub[2].tobytes()
        if sig in seen_s:
            return False
        if BondFrontierState.can_seed(target_formula, sub[0], sub[1], sub[2]):
            seen_s.add(sig)
            out.append(sub)
            return True
        return False

    for frac in (1.0, 0.86, 0.72, 0.56):
        k = max(3, min(n_target_heavy - 1, int(round(len(keep_ordered) * frac))))
        if k < 3:
            continue
        _try_push(_extract_connected_subgraph(elems, kek, charges, keep_ordered[:k]))
        if len(out) >= max_subs:
            return out

    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if 3 <= len(r) <= 8]
    for rset in rings[:3]:
        rem = [i for i in keep_ordered if i not in rset]
        if _try_push(_extract_connected_subgraph(elems, kek, charges, rem)) and len(out) >= max_subs:
            return out

    if len(out) < max_subs:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and 3 <= scaf.GetNumAtoms() < n_target_heavy:
            m_idx = [i for i in mol.GetSubstructMatch(scaf) if i in keep_set]
            _try_push(_extract_connected_subgraph(elems, kek, charges, m_idx))

    return out


@dataclass(frozen=True)
class GCPlannedJob:
    """Single canonical donor/empty decode job emitted by the shared production planner."""

    fi: int
    quota: int
    formula: str
    donor_subgraph: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    n_draws: int
    provenance: str
    source_smiles: str
    source_channel: str


def plan_gc_formula_quotas(
    f_menu: list[tuple[str, float]],
    *,
    k_cap: int = 32,
) -> tuple[list[tuple[str, float]], list[int]]:
    """Shared top-2 formula quota planner used identically by live `gc_serve` and `eval_graph_completion_v4`."""
    if not f_menu or int(k_cap) <= 0:
        return [], []
    cap = int(k_cap)
    if len(f_menu) >= 2:
        p2 = float(f_menu[1][1])
        q1 = int(round(cap * (0.65 if p2 >= 0.05 else 0.78)))
        q1 = max(1, min(cap - 1, q1)) if cap >= 2 else 1
        return list(f_menu[:2]), [q1, max(1, cap - q1)]
    return list(f_menu[:1]), [cap]


def build_partial_donors_v3_live(
    seed_smiles: list[str],
    target_formula: str,
    *,
    cross_formula_donors: list[tuple[str, float, str]] | list[str] | None = None,
    cos_gate: float = 0.70,
    max_donors: int = 12,
    base_draws: int = 8,
    exclude_keys: set[str] | frozenset[str] | None = None,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    key_map: Mapping[str, str] | None = None,
    return_provenance: bool = False,
) -> list[Any]:
    """Cosine-gated (`sim >= cos_gate`) proportional multi-donor builder with breadth-first round-robin allocation.

    Returns list of `(donor_subgraph, n_draws)` tuples (or `(sub, n_draws, provenance, source_smiles, source_channel)`
    when `return_provenance=True`):
      - Weak cross-formula analogs (`sim < cos_gate`) NEVER displace same-formula seed cores.
      - Strong homologous cross-formula analogs (`sim >= cos_gate`) get proportional `cross_frac` (`0.40–0.60`,
        floor `2` when `max_donors >= 3`), breadth-first round-robin across top-6 donors, and dynamic `n_draws`!
      - When `exclude_keys` is provided, strips ALL matching seeds AND cross-formula donors BEFORE graph construction!
    """
    if exclude_keys:
        ex_cache: dict[str, tuple[str, str, str]] = {}
        seed_smiles = filter_gc_excluded_smiles(
            seed_smiles,
            exclude_keys,
            canonical_key_map=canonical_key_map,
            raw_key_map=raw_key_map,
            key_map=key_map,
            _local_cache=ex_cache,
        )
        if cross_formula_donors is not None:
            cross_formula_donors = filter_gc_excluded_cross_donors(
                list(cross_formula_donors),
                exclude_keys,
                canonical_key_map=canonical_key_map,
                raw_key_map=raw_key_map,
                key_map=key_map,
                _local_cache=ex_cache,
            )
    donors: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int, str, str, str]] = []
    seen_sig: set[bytes] = set()

    def _try_add(
        sub: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
        n_dr: int,
        cap: int,
        prov: str,
        src_smi: str,
        src_chan: str,
    ) -> bool:
        if sub is None or len(donors) >= cap:
            return False
        de, db, dq = sub
        sig = de.tobytes() + db.tobytes() + dq.tobytes()
        if sig in seen_sig:
            return False
        if BondFrontierState.can_seed(target_formula, de, db, dq):
            seen_sig.add(sig)
            donors.append((sub, int(n_dr), prov, src_smi, src_chan))
            return True
        return False

    # Normalize cross_formula_donors to `(smi, sim_cal, src)` tuples
    norm_cross: list[tuple[str, float, str]] = []
    if cross_formula_donors:
        for item in cross_formula_donors:
            if isinstance(item, str):
                norm_cross.append((item, max(float(cos_gate), 0.75), "lib"))
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                norm_cross.append((str(item[0]), float(item[1]), str(item[2]) if len(item) > 2 else "lib"))

    eff_gate = float(cos_gate) if seed_smiles else min(float(cos_gate), 0.65)
    gated_cross = [x for x in norm_cross if float(x[1]) >= eff_gate]

    if not gated_cross:
        n_cross_reserve = 0
    elif not seed_smiles:
        n_cross_reserve = max_donors
    else:
        top_sim = float(gated_cross[0][1])
        n_strong = sum(1 for _, s, _ in gated_cross if s >= 0.75)
        if top_sim >= 0.80 or n_strong >= 3:
            cross_frac = 0.60
        elif top_sim >= 0.74:
            cross_frac = 0.50
        else:
            cross_frac = 0.40
        n_cross_reserve = max(2 if max_donors >= 3 else 1, min(max_donors - 1, int(round(max_donors * cross_frac))))
    same_cap = max(0, max_donors - n_cross_reserve) if seed_smiles else 0

    for smi in seed_smiles[:4]:
        if len(donors) >= same_cap:
            break
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        mol, elems, kek, charges, in_ring = arr
        n = len(elems)
        if n < 4:
            continue

        rings = [list(r) for r in mol.GetRingInfo().AtomRings() if 3 <= len(r) <= 8]
        if rings:
            ring_membership = np.zeros(n, dtype=np.int32)
            for r_at in rings:
                for a in r_at:
                    ring_membership[a] += 1
            rings.sort(key=lambda r_at: float(sum(1 for a in r_at if ring_membership[a] > 1)))
            for r_at in rings[:2]:
                non_shared = {a for a in r_at if ring_membership[a] == 1}
                for drop_set in (non_shared, set(r_at)):
                    if not drop_set or len(drop_set) >= n - 2:
                        continue
                    keep = [i for i in range(n) if i not in drop_set]
                    if _try_add(
                        _extract_connected_subgraph(elems, kek, charges, keep),
                        base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                    ):
                        break

        cut_cands: list[tuple[float, list[int]]] = []
        for b in mol.GetBonds():
            if b.IsInRing() or int(round(b.GetBondTypeAsDouble())) != 1:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if not (in_ring[u] or in_ring[v] or elems[u] != 6 or elems[v] != 6):
                continue
            comp_u = {u}
            q_bfs = [u]
            h_bfs = 0
            while h_bfs < len(q_bfs):
                cur = q_bfs[h_bfs]
                h_bfs += 1
                for nb in np.flatnonzero(kek[cur]).tolist():
                    if (cur == u and nb == v) or (cur == v and nb == u):
                        continue
                    if nb not in comp_u:
                        comp_u.add(nb)
                        q_bfs.append(nb)
            if len(comp_u) == n:
                continue
            comp_v = [i for i in range(n) if i not in comp_u]
            for part in (list(comp_u), comp_v):
                if 4 <= len(part) <= n - 3:
                    cut_cands.append((float(len(part)) / n, part))
        cut_cands.sort(key=lambda x: -x[0])
        for _, part in cut_cands[:2]:
            _try_add(
                _extract_connected_subgraph(elems, kek, charges, part),
                base_draws, same_cap, "donor_partial_same", smi, "same_seed",
            )

        deg = (kek > 0).sum(axis=1)
        leaves = [i for i in range(n) if deg[i] == 1 and in_ring[i] == 0]
        if leaves:
            leaves.sort(key=lambda i, _el=elems: (-(int(_el[i]) != 6), -i))
            for drop_k in (1, 2):
                if len(leaves) >= drop_k:
                    drop_set = set(leaves[:drop_k])
                    keep = [i for i in range(n) if i not in drop_set]
                    _try_add(
                        _extract_connected_subgraph(elems, kek, charges, keep),
                        base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                    )

        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and 3 <= scaf.GetNumAtoms() < n:
            m_idx = mol.GetSubstructMatch(scaf)
            if m_idx:
                _try_add(
                    _extract_connected_subgraph(elems, kek, charges, list(m_idx)),
                    base_draws, same_cap, "donor_partial_same", smi, "same_seed",
                )

    # Breadth-first round-robin multi-donor allocation over cosine-gated cross-formula analogs!
    cross_pools: list[tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], int, str, str]] = []
    for rank_i, (smi, sim_v, src_tag) in enumerate(gated_cross[:6]):
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        mol, elems, kek, charges, in_ring = arr
        if len(elems) < 4:
            continue
        n_dr = base_draws + 4 if (sim_v >= 0.78 and rank_i < 2) else (base_draws + 2 if sim_v >= 0.74 else base_draws)
        subs = _prune_cross_formula_donor(mol, elems, kek, charges, in_ring, target_formula, max_subs=3)
        if subs:
            cross_pools.append((subs, n_dr, smi, f"cross_{src_tag}"))

    for sub_level in range(3):
        if len(donors) >= max_donors:
            break
        for subs, n_dr, src_smi, src_chan in cross_pools:
            if len(donors) >= max_donors:
                break
            if sub_level < len(subs):
                _try_add(subs[sub_level], n_dr, max_donors, "donor_partial_cross", src_smi, src_chan)

    if return_provenance:
        return donors
    return [(sub, n_dr) for sub, n_dr, _prov, _smi, _chan in donors]


def build_partial_donors_v4_live(
    seed_smiles: list[str],
    target_formula: str,
    *,
    cross_formula_donors: list[tuple[str, float, str]] | list[str] | None = None,
    cos_gate: float = 0.70,
    fallback_cos_gate: float = 0.62,
    max_donors: int = 12,
    base_draws: int = 8,
    exclude_keys: set[str] | frozenset[str] | None = None,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    key_map: Mapping[str, str] | None = None,
    return_provenance: bool = False,
) -> list[Any]:
    """`GC v4` live donor builder: preserves `v3`'s homologous multi-donor cores PLUS:
      1. Adds up to 2 full same-formula regioisomer seeds (`m == n`, `e_rem == 0`) for Round-0 core rewrite.
      2. Relaxes `cos_gate` to `fallback_cos_gate` when `< 2` cross-formula donors pass `cos_gate`.
      3. Applies strict `exclude_keys` filtering BEFORE any graph construction.
    """
    if exclude_keys:
        ex_cache: dict[str, tuple[str, str, str]] = {}
        seed_smiles = filter_gc_excluded_smiles(
            seed_smiles,
            exclude_keys,
            canonical_key_map=canonical_key_map,
            raw_key_map=raw_key_map,
            key_map=key_map,
            _local_cache=ex_cache,
        )
        if cross_formula_donors is not None:
            cross_formula_donors = filter_gc_excluded_cross_donors(
                list(cross_formula_donors),
                exclude_keys,
                canonical_key_map=canonical_key_map,
                raw_key_map=raw_key_map,
                key_map=key_map,
                _local_cache=ex_cache,
            )

    eff_gate = float(cos_gate)
    if cross_formula_donors:
        n_hi = 0
        for item in cross_formula_donors:
            sim_v = max(float(cos_gate), 0.75) if isinstance(item, str) else float(item[1])
            if sim_v >= float(cos_gate):
                n_hi += 1
        if n_hi < 2:
            eff_gate = min(float(cos_gate), float(fallback_cos_gate))

    full_seeds: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray], int, str, str, str]] = []
    seen_full_sig: set[bytes] = set()
    full_cap = 2 if max_donors >= 6 else (1 if max_donors >= 4 else 0)
    for smi in seed_smiles[:3]:
        if len(full_seeds) >= full_cap:
            break
        arr = _mol_kekule_arrays(smi)
        if arr is None:
            continue
        _mol, elems, kek, charges, _in_ring = arr
        if len(elems) < 4:
            continue
        sig = elems.tobytes() + kek.tobytes() + charges.tobytes()
        if sig in seen_full_sig:
            continue
        if BondFrontierState.can_seed(target_formula, elems, kek, charges):
            seen_full_sig.add(sig)
            full_seeds.append(((elems, kek, charges), int(base_draws), "donor_full_regio", smi, "same_seed_full"))

    v3_donors = build_partial_donors_v3_live(
        seed_smiles,
        target_formula,
        cross_formula_donors=cross_formula_donors,
        cos_gate=eff_gate,
        max_donors=max(1, max_donors - len(full_seeds)),
        base_draws=base_draws,
        return_provenance=True,
    )
    out = list(v3_donors)
    existing_sigs = {s[0].tobytes() + s[1].tobytes() + s[2].tobytes() for s, _, _, _, _ in out}
    for sub, ndr, prov, src_smi, src_chan in full_seeds:
        sig = sub[0].tobytes() + sub[1].tobytes() + sub[2].tobytes()
        if sig not in existing_sigs and len(out) < max_donors:
            existing_sigs.add(sig)
            out.append((sub, ndr, prov, src_smi, src_chan))
    if return_provenance:
        return out
    return [(sub, ndr) for sub, ndr, _prov, _smi, _chan in out]


def plan_gc_query_jobs(
    *,
    f_menu: list[tuple[str, float]],
    seed_smiles: list[str],
    cross_donors: list[Any] | None = None,
    donor_policy: str = "v4",
    k_cap: int | None = None,
    has_db_incumbents: bool | None = None,
    cfg: GraphCompletionServeConfig | None = None,
    exclude_keys: set[str] | frozenset[str] | None = None,
    canonical_key_map: Mapping[str, str] | None = None,
    raw_key_map: Mapping[str, str] | None = None,
    key_map: Mapping[str, str] | None = None,
    _local_cache: dict[str, tuple[str, str, str]] | None = None,
) -> tuple[list[tuple[str, float]], list[int], list[GCPlannedJob]]:
    """Single shared production donor builder & draw-budget planner used identically by live
    `gc_serve.py`, `eval_graph_completion_v4.py`, and the FP16 timing probe."""
    use_cfg = cfg if cfg is not None else GraphCompletionServeConfig()
    if k_cap is None:
        has_inc = bool(seed_smiles) if has_db_incumbents is None else bool(has_db_incumbents)
        eff_k_cap = resolve_gc_query_cap(has_db_incumbents=has_inc, cfg=use_cfg)
    else:
        eff_k_cap = int(k_cap)
    f_menu_use, quotas = plan_gc_formula_quotas(f_menu, k_cap=eff_k_cap)
    if not f_menu_use:
        return [], [], []

    ex_cache = _local_cache if _local_cache is not None else {}
    seeds_q = filter_gc_excluded_smiles(
        seed_smiles,
        exclude_keys,
        canonical_key_map=canonical_key_map,
        raw_key_map=raw_key_map,
        key_map=key_map,
        _local_cache=ex_cache,
    )
    cross_q = filter_gc_excluded_cross_donors(
        list(cross_donors) if cross_donors else [],
        exclude_keys,
        canonical_key_map=canonical_key_map,
        raw_key_map=raw_key_map,
        key_map=key_map,
        _local_cache=ex_cache,
    )

    planned: list[GCPlannedJob] = []
    for fi, ((form, _fp), quota) in enumerate(zip(f_menu_use, quotas, strict=True)):
        scale = quota / max(1.0, float(eff_k_cap))
        n_d_max = max(3, int(round(use_cfg.max_donors * scale))) if len(f_menu_use) > 1 else use_cfg.max_donors
        n_emp_q = max(8, int(round(use_cfg.draws_empty * scale)))

        if donor_policy == "v4":
            donors_meta = build_partial_donors_v4_live(
                seeds_q,
                form,
                cross_formula_donors=cross_q,
                cos_gate=use_cfg.cos_gate,
                fallback_cos_gate=use_cfg.fallback_cos_gate,
                max_donors=n_d_max,
                base_draws=use_cfg.draws_per_donor,
                return_provenance=True,
            )
        elif donor_policy == "v3":
            donors_meta = build_partial_donors_v3_live(
                seeds_q,
                form,
                cross_formula_donors=cross_q,
                cos_gate=use_cfg.cos_gate,
                max_donors=n_d_max,
                base_draws=use_cfg.draws_per_donor,
                return_provenance=True,
            )
        else:
            raise ValueError(f"Unsupported donor_policy: {donor_policy!r}")

        for d_sub, n_dr, prov, src_smi, src_chan in donors_meta:
            planned.append(
                GCPlannedJob(
                    fi=fi,
                    quota=int(quota),
                    formula=str(form),
                    donor_subgraph=d_sub,
                    n_draws=int(n_dr),
                    provenance=str(prov),
                    source_smiles=str(src_smi),
                    source_channel=str(src_chan),
                )
            )
        planned.append(
            GCPlannedJob(
                fi=fi,
                quota=int(quota),
                formula=str(form),
                donor_subgraph=None,
                n_draws=int(n_emp_q),
                provenance="empty_start",
                source_smiles="",
                source_channel="empty",
            )
        )
    return f_menu_use, quotas, planned


def build_partial_donors_live(
    seed_smiles: list[str],
    target_formula: str,
    *,
    cross_formula_smiles: list[str] | list[tuple[str, float, str]] | None = None,
    max_donors: int = 10,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Backward-compatible wrapper returning donor subgraphs only."""
    return [
        sub
        for sub, _ in build_partial_donors_v3_live(
            seed_smiles, target_formula, cross_formula_donors=cross_formula_smiles, max_donors=max_donors
        )
    ]


def _fp_chunk(smis: list[str]) -> list[tuple[str, bytes]]:
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out: list[tuple[str, bytes]] = []
    for s in smis:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            out.append((s, bytes(256)))
            continue
        fp = np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).tobytes()
        out.append((s, fp))
    return out


def _render_payload_chunk(
    items: list[tuple[bytes, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, str, float]]],
) -> list[tuple[bytes, str, str]]:
    RDLogger.DisableLog("rdApp.*")
    out: list[tuple[bytes, str, str]] = []
    for sig, payload in items:
        smi, ik14, _mk, _sc = GraphCompletionDecoder.render_graph_payload(payload, compute_metric_key=False)
        out.append((sig, smi, ik14))
    return out


def _soft_fp_tanimoto(pred_probs: np.ndarray, fp_packed: np.ndarray | None) -> float:
    if fp_packed is None or not fp_packed.any():
        return 0.0
    bits = np.unpackbits(fp_packed).astype(np.float32)
    inter = float(np.dot(pred_probs, bits))
    denom = float(pred_probs.sum() + bits.sum() - inter)
    return inter / max(denom, 1e-6)


@torch.inference_mode()
def retrieve_specembed_cross_donors_live(
    q_df: pl.DataFrame,
    sp_store: SpectrumStore,
    specembed_ckpt: Path,
    specembed_cache_dir: Path,
    library_structures_path: Path,
    device: torch.device,
    *,
    distill_cache_dir: Path | None = None,
    distill_cos_penalty: float = 0.04,
    exclude_keys_global: set[str] | None = None,
    exclude_keys_by_qid: dict[int, set[str]] | None = None,
    top_k: int = 8,
    min_cos: float = 0.0,
    use_fp16: bool = True,
    return_scores: bool = False,
) -> dict[int, list[Any]]:
    """Retrieve Top-K cross-formula homologous analogs from `library_open_v2` + optional
    `404.6k V4+H2-clean DistillStore COCONUT+LOTUS` (polarity-matched with `-0.04` domain calibration).

    When `return_scores=True`, returns `{qid: [(smiles, calibrated_cos, src), ...]}`.
    When `return_scores=False` (default), returns `{qid: [smiles, ...]}` for backward compatibility.
    """
    if q_df.is_empty():
        return {}
    se_ckpt_p = check_unsealed(specembed_ckpt)
    se_model, se_meta = load_specembed_checkpoint(se_ckpt_p, device)

    # Fail-closed manifest & embargo alignment checks on BOTH donor caches BEFORE encoding or loading arrays!
    cache_p = check_unsealed(specembed_cache_dir)
    st_path = check_unsealed(library_structures_path)
    verify_specembed_library_cache_manifest(
        cache_p,
        se_ckpt_path=se_ckpt_p,
        se_model_meta=se_meta,
        library_structures_path=st_path,
    )
    if distill_cache_dir is not None:
        verify_distill_donor_cache_manifest(
            check_unsealed(distill_cache_dir),
            se_ckpt_path=se_ckpt_p,
            se_model_meta=se_meta,
            library_structures_path=st_path,
            require_polarity=True,
        )

    z_q, _, _ = encode_query_bags_specembed(
        se_model, q_df.select("qid", "spectra"), sp_store, device, batch_size=256, use_fp16=use_fp16
    )
    del se_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    qids_list = [int(q) for q in q_df["qid"].to_list()]
    q_specs = q_df["spectra"].to_list()
    n_q = len(qids_list)

    # Determine query polarity for polarity-matched DistillStore retrieval
    q_modes = sp_store.meta["mode"].to_list() if "mode" in sp_store.meta.columns else []
    pos_only = np.zeros(n_q, dtype=np.bool_)
    neg_only = np.zeros(n_q, dtype=np.bool_)
    if q_modes:
        for i, sps in enumerate(q_specs):
            ms = {str(q_modes[int(s)] or "") for s in (sps or []) if 0 <= int(s) < len(q_modes)}
            if "positive" in ms and "negative" not in ms:
                pos_only[i] = True
            elif "negative" in ms and "positive" not in ms:
                neg_only[i] = True

    zq_f_outer = z_q.float()
    top_n = 48

    def _chunked_topk(
        emb_np: np.ndarray, blk: np.ndarray | None, *, _zq_f: torch.Tensor = zq_f_outer
    ) -> tuple[np.ndarray, np.ndarray]:
        bv = torch.full((n_q, top_n), -1e9, device=device, dtype=torch.float32)
        bi = torch.zeros((n_q, top_n), device=device, dtype=torch.long)
        for c0 in range(0, len(emb_np), 65536):
            c1 = min(c0 + 65536, len(emb_np))
            eb = torch.from_numpy(np.array(emb_np[c0:c1], dtype=np.float16, copy=True)).to(device=device, dtype=torch.float32)
            sims = _zq_f @ eb.T
            if blk is not None:
                sims.masked_fill_(torch.from_numpy(blk[c0:c1]).to(device)[None, :], -1e9)
            kc = min(top_n, c1 - c0)
            vc, ic = torch.topk(sims, k=kc, dim=-1)
            ic = ic + c0
            cv = torch.cat((bv, vc), dim=-1)
            ci = torch.cat((bi, ic), dim=-1)
            tv, tp = torch.topk(cv, k=top_n, dim=-1)
            bv, bi = tv, torch.gather(ci, 1, tp)
            del eb, sims
        return bv.cpu().numpy(), bi.cpu().numpy()

    # 1. Real `library_open_v2` bank (already manifest-verified above)
    emb_lib = np.load(cache_p / "embeddings.npy", mmap_mode="r")
    keys_df = pl.read_parquet(cache_p / "keys.parquet", columns=["key", "mol_id"])
    lib_keys = [str(k)[:14] for k in keys_df["key"].to_list()]
    lib_mids = keys_df["mol_id"].to_numpy()
    st_cols = set(pl.read_parquet_schema(st_path).names())
    read_c = ["mol_id", "smiles"]
    if "n_heavy" in st_cols:
        read_c.append("n_heavy")
    if "train_ik14s" in st_cols:
        read_c.append("train_ik14s")
    st_df = pl.read_parquet(st_path, columns=read_c)
    mid_to_smi = dict(zip(st_df["mol_id"].to_list(), st_df["smiles"].to_list(), strict=True))
    mid_to_nh = dict(zip(st_df["mol_id"].to_list(), st_df["n_heavy"].to_list(), strict=True)) if "n_heavy" in st_df.columns else {}
    mid_to_tiks = dict(zip(st_df["mol_id"].to_list(), st_df["train_ik14s"].to_list(), strict=True)) if "train_ik14s" in st_df.columns else {}
    del keys_df, st_df

    excl_g_norm = {str(k)[:14] for k in (exclude_keys_global or ()) if k}
    lib_blk: np.ndarray | None = None
    if excl_g_norm:
        lib_blk = np.zeros(len(lib_keys), dtype=np.bool_)
        for i, lk in enumerate(lib_keys):
            if lk in excl_g_norm:
                lib_blk[i] = True
                continue
            tiks = mid_to_tiks.get(int(lib_mids[i])) or []
            if any(str(t)[:14] in excl_g_norm for t in tiks if t):
                lib_blk[i] = True

    lv, li = _chunked_topk(emb_lib, lib_blk)

    # 2. Optional `404.6k V4+H2-clean DistillStore COCONUT+LOTUS` bank (polarity-matched!)
    dv_a = di_a = dv_p = di_p = dv_n = di_n = None
    dist_keys: list[str] = []
    dist_smis: list[str] = []
    dist_nh = np.empty(0, dtype=np.int16)
    dist_blk: np.ndarray | None = None
    if distill_cache_dir is not None:
        d_cache = check_unsealed(distill_cache_dir)
        emb_d_all = np.load(d_cache / "embeddings.npy", mmap_mode="r")
        d_df = pl.read_parquet(d_cache / "keys.parquet", columns=["key", "smiles", "n_heavy"])
        dist_keys = [str(k)[:14] for k in d_df["key"].to_list()]
        dist_smis = d_df["smiles"].to_list()
        dist_nh = d_df["n_heavy"].to_numpy().astype(np.int16)
        del d_df
        if excl_g_norm:
            dist_blk = np.array([k in excl_g_norm for k in dist_keys], dtype=np.bool_)
        dv_a, di_a = _chunked_topk(emb_d_all, dist_blk)
        pos_p = d_cache / "embeddings_pos.npy"
        neg_p = d_cache / "embeddings_neg.npy"
        dv_p, di_p = _chunked_topk(np.load(pos_p, mmap_mode="r"), dist_blk)
        dv_n, di_n = _chunked_topk(np.load(neg_p, mmap_mode="r"), dist_blk)

    del z_q, zq_f_outer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    out: dict[int, list[Any]] = {}
    for qi, qid in enumerate(qids_list):
        raw_forbid = exclude_keys_by_qid.get(qid, set()) if exclude_keys_by_qid else set()
        forbid = {str(k)[:14] for k in raw_forbid if k}
        merged_cands: list[tuple[float, str, str, str]] = []  # (cal_sim, ik14, smi, src)

        for row_i, sc_i in zip(li[qi].tolist(), lv[qi].tolist(), strict=True):
            if (lib_blk is not None and lib_blk[row_i]) or float(sc_i) < float(min_cos):
                continue
            lk = lib_keys[row_i]
            mid = int(lib_mids[row_i])
            if lk in forbid:
                continue
            if forbid and mid_to_tiks:
                tiks = mid_to_tiks.get(mid) or []
                if any(str(t)[:14] in forbid for t in tiks if t):
                    continue
            if mid_to_nh and not (4 <= int(mid_to_nh.get(mid, 0)) <= 96):
                continue
            smi = mid_to_smi.get(mid, "")
            if smi:
                merged_cands.append((float(sc_i), lk, smi, "lib"))

        if dv_a is not None and di_a is not None:
            if pos_only[qi] and dv_p is not None and di_p is not None:
                d_vals, d_idxs = dv_p[qi].tolist(), di_p[qi].tolist()
            elif neg_only[qi] and dv_n is not None and di_n is not None:
                d_vals, d_idxs = dv_n[qi].tolist(), di_n[qi].tolist()
            else:
                d_vals, d_idxs = dv_a[qi].tolist(), di_a[qi].tolist()
            for row_i, sc_i in zip(d_idxs, d_vals, strict=True):
                cal_sc = float(sc_i) - float(distill_cos_penalty)
                if (dist_blk is not None and dist_blk[row_i]) or cal_sc < float(min_cos):
                    continue
                dk = dist_keys[row_i]
                if dk in forbid:
                    continue
                if not (4 <= int(dist_nh[row_i]) <= 96):
                    continue
                smi = dist_smis[row_i]
                if smi:
                    merged_cands.append((cal_sc, dk, smi, "distill"))

        merged_cands.sort(key=lambda t: -t[0])
        chosen: list[Any] = []
        seen_k: set[str] = set()
        seen_s: set[str] = set()
        for sc_i, k14, smi, src in merged_cands:
            if k14 in seen_k or smi in seen_s:
                continue
            seen_k.add(k14)
            seen_s.add(smi)
            chosen.append((smi, float(sc_i), src) if return_scores else smi)
            if len(chosen) >= top_k:
                break
        out[qid] = chosen
    return out


@torch.inference_mode()
def sample_graph_completion_gpu_only(
    *,
    gc_ckpt: Path,
    gated_qids: list[int],
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    fh_top2_by_qid: dict[int, list[tuple[str, float]]],
    seed_smiles_by_qid: dict[int, list[str]],
    device: torch.device,
    empty_db_qids: set[int] | None = None,
    cross_donors_by_qid: dict[int, list[Any]] | None = None,
    donor_exclude_keys_global: set[str] | frozenset[str] | None = None,
    donor_exclude_keys_by_qid: Mapping[int, set[str] | frozenset[str]] | None = None,
    key_map: Mapping[str, str] | None = None,
    cfg: GraphCompletionServeConfig | None = None,
    force_fp16: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """PURE-GPU GraphCompletion sampling phase (`sample_complete_graphs`, ZERO RDKit rendering on GPU!).

    Encodes each `(qid, formula)` query spectrum ONCE (reused across `fp_head` and ALL donor/empty jobs)
    and enforces an explicit atom-aware `max_total_draws` cap at the sampler boundary.
    """
    if cfg is None:
        cfg = GraphCompletionServeConfig()
    t0 = time.monotonic()
    if not gated_qids:
        return {
            "unique_payloads": {},
            "q_refs": {},
            "pred_fp_by_q_fi": {},
            "total_draws": 0,
            "n_nan": 0,
        }, {"n_gated": 0, "total_draws": 0, "unique_graphs": 0, "n_nan": 0, "peak_vram_gib": 0.0, "wall_s": 0.0}

    ckpt_p = check_unsealed(gc_ckpt)
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    policy = resolve_gc_serve_policy(ck, cfg)
    mcfg = GraphCompletionConfig(**(ck.get("config") or ck["cfg"]))
    model = GraphCompletionDecoder(mcfg).to(device)
    weights = ck["ema_model"] if "ema_model" in ck else ck["model"]
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
    model.load_state_dict(cleaned, strict=True)
    model.eval()
    del ck

    amp_dtype = resolve_gc_amp_dtype(force_fp16=force_fp16)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    adduct_lut = _build_store_adduct_lut(query_store)
    pol_lut = _build_store_pol_lut(query_store)
    q_sp_map = {
        int(q): [int(s) for s in (sp or [])]
        for q, sp in queries_df.select(pl.col("qid").cast(pl.Int64), "spectra").iter_rows()
    }
    empty_set = empty_db_qids or set()
    global_donor_excl = {str(k)[:14] for k in (donor_exclude_keys_global or ()) if k}
    excl_smi_cache: dict[str, tuple[str, str, str]] = {}

    unique_payloads: dict[bytes, tuple[Any, ...]] = {}
    q_refs: dict[int, list[tuple[int, int, str, bytes, float]]] = {}
    pred_fp_by_q_fi: dict[tuple[int, int], np.ndarray] = {}
    total_draws = 0
    n_nan = 0

    for qid in sorted(set(int(q) for q in gated_qids)):
        sp_rows = q_sp_map.get(qid, [])
        f_menu = fh_top2_by_qid.get(qid, [])
        if not sp_rows or not f_menu:
            continue
        sp = _load_query_scans(
            query_store, adduct_lut, pol_lut, sp_rows, max_scans=cfg.max_scans, max_peaks=cfg.max_peaks
        )
        pmz_1 = torch.from_numpy(sp["peak_mz"][None]).to(device)
        pnl_1 = torch.from_numpy(sp["peak_nl"][None]).to(device)
        pint_1 = torch.from_numpy(sp["peak_int"][None]).to(device)
        padd_1 = torch.from_numpy(sp["peak_adduct"][None]).to(device)
        pce_1 = torch.from_numpy(sp["peak_ce"][None]).to(device)
        phce_1 = torch.from_numpy(sp["peak_has_ce"][None]).to(device)
        ppol_1 = torch.from_numpy(sp["peak_pol"][None]).to(device)
        pmask_1 = torch.from_numpy(sp["peak_mask"][None]).to(device)

        k_cap = resolve_gc_query_cap(has_db_incumbents=(qid not in empty_set), cfg=cfg)
        q_excl_set = set(global_donor_excl)
        if donor_exclude_keys_by_qid and qid in donor_exclude_keys_by_qid:
            q_excl_set.update(str(k)[:14] for k in donor_exclude_keys_by_qid[qid] if k)

        f_menu_use, quotas, planned_jobs = plan_gc_query_jobs(
            f_menu=f_menu,
            seed_smiles=seed_smiles_by_qid.get(qid, []),
            cross_donors=cross_donors_by_qid.get(qid, []) if cross_donors_by_qid else [],
            donor_policy=policy.donor_policy,
            k_cap=k_cap,
            cfg=cfg,
            exclude_keys=q_excl_set,
            raw_key_map=key_map,
            _local_cache=excl_smi_cache,
        )
        jobs_by_fi: dict[int, list[GCPlannedJob]] = defaultdict(list)
        for pj in planned_jobs:
            jobs_by_fi[pj.fi].append(pj)

        refs_q: list[tuple[int, int, str, bytes, float]] = []
        for fi, ((form, _fp), quota) in enumerate(zip(f_menu_use, quotas, strict=True)):
            fi_jobs = jobs_by_fi.get(fi, [])
            if not fi_jobs:
                continue
            fvec, pmass = _formula_vec_and_mass(form)
            if pmass <= 0.0:
                continue
            pmass_1 = torch.tensor([pmass], dtype=torch.float32, device=device)
            fvec_1 = torch.from_numpy(fvec[None]).to(device)
            # Encode query spectrum ONCE per (qid, formula) and reuse across fp_head + ALL donor/empty jobs!
            need_null_spec = any(s > 0.0 for s in policy.cfg_scales)
            null_spec: tuple[torch.Tensor, torch.Tensor] | None = None
            with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
                h_query, h_peak = model.encode_spectrum(
                    pmz_1, pnl_1, pint_1, padd_1, pce_1, phce_1, ppol_1, pmask_1, pmass_1, fvec_1
                )
                fp_pf = torch.sigmoid(model.fp_head(h_query).float())
                if need_null_spec:
                    null_mask_1 = torch.zeros_like(pmask_1)
                    h_q_null, h_p_null = model.encode_spectrum(
                        pmz_1, pnl_1, pint_1, padd_1, pce_1, phce_1, ppol_1, null_mask_1, pmass_1, fvec_1
                    )
                    null_spec = (h_q_null, h_p_null)
            fp_np = fp_pf[0].float().cpu().numpy()
            if not np.isfinite(fp_np).all():
                n_nan += int((~np.isfinite(fp_np)).sum())
                fp_np = np.nan_to_num(fp_np, nan=0.0, posinf=1.0, neginf=0.0)
            pred_fp_by_q_fi[(qid, fi)] = fp_np

            jobs: list[tuple[tuple[np.ndarray, np.ndarray, np.ndarray] | None, int]] = [
                (pj.donor_subgraph, pj.n_draws) for pj in fi_jobs
            ]

            n_heavy = max(1, int(round(float(fvec.sum() - fvec[ELEMENT_INDEX["H"]]))))
            max_draws_cap = compute_gc_max_total_draws(n_heavy, cfg=cfg)
            cfg_passes = _split_jobs_across_cfg_scales(jobs, policy.cfg_scales)
            for pass_i, (cfg_s, sub_donors, sub_draws) in enumerate(cfg_passes):
                with torch.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda", cache_enabled=False):
                    g_rows = model.sample_complete_graphs(
                        [form] * len(sub_draws),
                        pmz_1, pnl_1, pint_1, padd_1, pce_1, phce_1, ppol_1, pmask_1, pmass_1, fvec_1,
                        donor_subgraphs=sub_donors,
                        query_indices=[0] * len(sub_draws),
                        query_ids=[int(qid)] * len(sub_draws),
                        draws=max(sub_draws),
                        draws_per_job=sub_draws,
                        rounds=cfg.rounds,
                        temperatures=cfg.temperatures,
                        allow_core_rewrite=policy.allow_core_rewrite,
                        rewrite_thresholds=policy.rewrite_thresholds,
                        max_round0_breaks=policy.max_round0_breaks,
                        max_mid_breaks=policy.max_mid_breaks,
                        cfg_scale=cfg_s,
                        seed=int(cfg.seed) + pass_i * 1000003,
                        precomputed_spec=(h_query, h_peak),
                        precomputed_null_spec=(null_spec if cfg_s > 0.0 else None),
                        max_total_draws=max_draws_cap,
                    )
                for row in g_rows:
                    for payload in row:
                        total_draws += 1
                        if payload is None:
                            continue
                        sc_f = float(payload[8])
                        if not np.isfinite(sc_f):
                            n_nan += 1
                            sc_f = -100.0
                        sig = graph_payload_dedup_signature(str(form), payload)
                        if sig not in unique_payloads:
                            unique_payloads[sig] = payload
                        refs_q.append((fi, quota, str(form), sig, sc_f))
        if refs_q:
            q_refs[qid] = refs_q

    peak_vram = round(float(torch.cuda.max_memory_reserved(device)) / (1024**3), 3) if device.type == "cuda" else 0.0
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raw_bundle = {
        "unique_payloads": unique_payloads,
        "q_refs": q_refs,
        "pred_fp_by_q_fi": pred_fp_by_q_fi,
        "total_draws": total_draws,
        "n_nan": n_nan,
        "serve_policy": policy.to_dict(),
    }
    tel = {
        "n_gated": len(gated_qids),
        "total_draws": total_draws,
        "unique_graphs": len(unique_payloads),
        "n_nan": n_nan,
        "peak_vram_gib": peak_vram,
        "wall_s": round(time.monotonic() - t0, 2),
        "serve_policy": policy.to_dict(),
    }
    return raw_bundle, tel


def finalize_graph_completion_cpu(
    raw_bundle: dict[str, Any],
    *,
    exclude_mks_by_qid: dict[int, set[str]],
    key_map: dict[str, str] | None = None,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[str, str], dict[str, Any]]:
    """PURE-CPU parallel RDKit rendering, Morgan2-2048 soft-Tanimoto scoring, and canonical `metric_key` dedupe."""
    t0 = time.monotonic()
    km = {} if key_map is None else dict(key_map)
    empty_df = pl.DataFrame(
        schema={
            "qid": pl.Int64,
            "ik14": pl.String,
            "metric_key": pl.String,
            "smiles": pl.String,
            "formula": pl.String,
            "gc_score": pl.Float64,
            "source": pl.String,
        }
    )
    unique_payloads: dict[bytes, tuple[Any, ...]] = raw_bundle.get("unique_payloads", {})
    q_refs: dict[int, list[tuple[int, int, str, bytes, float]]] = raw_bundle.get("q_refs", {})
    pred_fp_by_q_fi: dict[tuple[int, int], np.ndarray] = raw_bundle.get("pred_fp_by_q_fi", {})
    total_draws = int(raw_bundle.get("total_draws", 0))
    n_nan = int(raw_bundle.get("n_nan", 0))

    if not unique_payloads or not q_refs:
        return empty_df, km, {
            "n_emitted": 0,
            "total_draws": total_draws,
            "total_valid": 0,
            "n_nan": n_nan,
            "cpu_wall_s": round(time.monotonic() - t0, 2),
        }

    # 1. Parallel RDKit rendering on UNIQUE integer graphs only (20-45% dedupe!)
    eff_w = max(1, min(int(workers), compile_cache.pool_size(int(workers))))
    items = list(unique_payloads.items())
    sig_to_mol: dict[bytes, tuple[str, str]] = {}
    if eff_w > 1 and len(items) >= 128:
        chunks = [items[i : i + 64] for i in range(0, len(items), 64)]
        with ProcessPoolExecutor(max_workers=eff_w, mp_context=mp.get_context("forkserver")) as ex:
            for res in ex.map(_render_payload_chunk, chunks):
                for sig, smi, ik14 in res:
                    if smi and ik14:
                        sig_to_mol[sig] = (smi, ik14)
    else:
        for sig, smi, ik14 in _render_payload_chunk(items):
            if smi and ik14:
                sig_to_mol[sig] = (smi, ik14)

    uniq_smis = sorted({smi for smi, _ik in sig_to_mol.values()})
    if not uniq_smis:
        return empty_df, km, {
            "n_emitted": 0,
            "total_draws": total_draws,
            "total_valid": 0,
            "n_nan": n_nan,
            "cpu_wall_s": round(time.monotonic() - t0, 2),
        }

    # 2. Resolve canonical metric_keys + Morgan2-2048 packed bits ONCE per unique SMILES
    km = resolve_metric_keys(uniq_smis, km, workers=eff_w)
    fp_cache: dict[str, np.ndarray] = {}
    if eff_w > 1 and len(uniq_smis) >= 256:
        chunks_s = [uniq_smis[i : i + 64] for i in range(0, len(uniq_smis), 64)]
        with ProcessPoolExecutor(max_workers=eff_w, mp_context=mp.get_context("forkserver")) as ex:
            for res in ex.map(_fp_chunk, chunks_s):
                for s, fp_b in res:
                    fp_cache[s] = np.frombuffer(fp_b, dtype=np.uint8).copy()
    else:
        for s, fp_b in _fp_chunk(uniq_smis):
            fp_cache[s] = np.frombuffer(fp_b, dtype=np.uint8).copy()

    # 3. Deduplicate per query BEFORE capping
    out_q: list[int] = []
    out_ik: list[str] = []
    out_mk: list[str] = []
    out_sm: list[str] = []
    out_fm: list[str] = []
    out_sc: list[float] = []
    total_valid = 0

    for qid in sorted(q_refs.keys()):
        excl = exclude_mks_by_qid.get(qid, set())
        by_fi: dict[int, tuple[int, dict[str, tuple[str, str, str, float, int]]]] = {}
        for fi, quota, form, sig, sc in q_refs[qid]:
            pair = sig_to_mol.get(sig)
            if pair is None:
                continue
            total_valid += 1
            smi, ik14 = pair
            mk = km.get(smi, "")
            if not mk or mk in excl:
                continue
            if fi not in by_fi:
                by_fi[fi] = (quota, {})
            d_mk = by_fi[fi][1]
            fp_q = pred_fp_by_q_fi.get((qid, fi))
            sc_nat = float(sc) + (1.5 * _soft_fp_tanimoto(fp_q, fp_cache.get(smi)) if fp_q is not None else 0.0)
            prev = d_mk.get(mk)
            if prev is None:
                d_mk[mk] = (smi, ik14, form, sc_nat, 1)
            else:
                if sc_nat > prev[3]:
                    d_mk[mk] = (smi, ik14, form, sc_nat, prev[4] + 1)
                else:
                    d_mk[mk] = (prev[0], prev[1], prev[2], prev[3], prev[4] + 1)

        seen_mk: set[str] = set(excl)
        for fi in sorted(by_fi.keys()):
            quota, d_mk = by_fi[fi]
            ranked = sorted(d_mk.items(), key=lambda kv: -(kv[1][3] + 0.15 * np.log1p(kv[1][4])))
            added = 0
            for mk, (smi, ik14, form, sc_nat, cnt) in ranked:
                if mk in seen_mk:
                    continue
                seen_mk.add(mk)
                out_q.append(qid)
                out_ik.append(ik14)
                out_mk.append(mk)
                out_sm.append(smi)
                out_fm.append(form)
                out_sc.append(float(sc_nat + 0.15 * np.log1p(cnt)))
                added += 1
                if added >= quota:
                    break

    gc_df = pl.DataFrame(
        {
            "qid": pl.Series(out_q, dtype=pl.Int64),
            "ik14": pl.Series(out_ik, dtype=pl.String),
            "metric_key": pl.Series(out_mk, dtype=pl.String),
            "smiles": pl.Series(out_sm, dtype=pl.String),
            "formula": pl.Series(out_fm, dtype=pl.String),
            "gc_score": pl.Series(out_sc, dtype=pl.Float64),
            "source": pl.Series(["gc_v2"] * len(out_q), dtype=pl.String),
        }
    )
    tel = {
        "n_queries_emitted": int(gc_df["qid"].n_unique()) if not gc_df.is_empty() else 0,
        "n_emitted": gc_df.height,
        "total_draws": total_draws,
        "total_valid": total_valid,
        "valid_rate": round(total_valid / max(1, total_draws), 4),
        "n_nan": n_nan,
        "cpu_wall_s": round(time.monotonic() - t0, 2),
    }
    return gc_df, km, tel


@torch.inference_mode()
def generate_graph_completion_v2_live(
    *,
    gc_ckpt: Path,
    gated_qids: list[int],
    queries_df: pl.DataFrame,
    query_store: SpectrumStore,
    fh_top2_by_qid: dict[int, list[tuple[str, float]]],
    seed_smiles_by_qid: dict[int, list[str]],
    exclude_mks_by_qid: dict[int, set[str]],
    device: torch.device,
    empty_db_qids: set[int] | None = None,
    cross_donors_by_qid: dict[int, list[Any]] | None = None,
    donor_exclude_keys_global: set[str] | frozenset[str] | None = None,
    donor_exclude_keys_by_qid: Mapping[int, set[str] | frozenset[str]] | None = None,
    key_map: dict[str, str] | None = None,
    cfg: GraphCompletionServeConfig | None = None,
    force_fp16: bool = True,
    workers: int = 4,
) -> tuple[pl.DataFrame, dict[str, str], dict[str, Any]]:
    """Run `GraphCompletionDecoder v2/v3` strictly blind on `gated_qids` and return canonical deduped candidates."""
    t0 = time.monotonic()
    raw_bundle, gpu_tel = sample_graph_completion_gpu_only(
        gc_ckpt=gc_ckpt,
        gated_qids=gated_qids,
        queries_df=queries_df,
        query_store=query_store,
        fh_top2_by_qid=fh_top2_by_qid,
        seed_smiles_by_qid=seed_smiles_by_qid,
        device=device,
        empty_db_qids=empty_db_qids,
        cross_donors_by_qid=cross_donors_by_qid,
        donor_exclude_keys_global=donor_exclude_keys_global,
        donor_exclude_keys_by_qid=donor_exclude_keys_by_qid,
        key_map=key_map,
        cfg=cfg,
        force_fp16=force_fp16,
    )
    gc_df, km, cpu_tel = finalize_graph_completion_cpu(
        raw_bundle,
        exclude_mks_by_qid=exclude_mks_by_qid,
        key_map=key_map,
        workers=workers,
    )
    tel = {
        **gpu_tel,
        **cpu_tel,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    return gc_df, km, tel
