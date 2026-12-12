"""100% Native Zero-LightGBM SpecWorld Arm (`ProposalTape` -> `PurePhysicsJudge` -> `OpenSupportKeyPosterior`).

Cuts upstream of legacy `w1.py` / LightGBM `s2` / `ranked.parquet` / `Arm1` / `Arm2` channel heuristics:
  - ZERO `lightgbm` imports or boosters anywhere in the pipeline,
  - ZERO legacy `s2`, `rank_score`, `release`, `slot_fill`, `f0_missing`, or `pc_sids` inputs,
  - Stage 1 (`ProposalTape` + `IsomerBucketStore` + `NativeDBRetriever`): native `FormulaHead` (±20 ppm)
    + full formula-bucket DB retrieval directly over memory-mapped `data/e2s/isomers` + `structures.parquet`
    + `SpecEmbed-ANN v3` clean spectral analog-Tanimoto (Numba popcount) + optional pure-neural `Stage1-Unified v5`
    + independent `C1BagGraphMatcher v4` exact-match offers + open-support gated native C3 written offers
    (`GraphCompletionDecoder v3` + 4-way writers), deduplicated onto canonical `metric_key`s before judging.
  - Stage 2 (`PurePhysicsJudge` / `JudgeRegistry`): pluggable common-scale pure-physics neural judge
    (`SpecUni v29 NoRAG` + `Forward-v5-LCE` + `Forward-v6b-LCE` + `Forward-v4.5` + `E2E-v2 stepped-CE`
    + `TreeCross-v3 NoRAG` + `Stage1-Unified v5`, with drop-in plugin slots for `SpecUni v30` and `URA v2.1`),
    using strictly DB-anchored per-query standardization (`0.0 ULP` DB invariance under written appends,
    `0.0` cohort-SD drift, ZERO `f0_missing` crush).
  - Stage 3 (`OpenSupportKeyPosterior`): ONE calibrated exact-key Bayesian posterior
    `P(k = truth | S, slate)` combining common-scale pure-physics log-likelihood, calibrated chemical
    log-prior (zero `pc_sids`), `SpecEmbed-ANN v3` clean analog-Tanimoto, `FormulaHead` log-prob,
    independent `C1BagGraphMatcher v4` log-odds, and explicit open-support outside-slate states
    (`P_omitted`, `P_absent_covered`, `P_absent_unwritten`) fit strictly via 5-fold family-grouped CV
    on V4+H2-clean W1, issuing Top-25 canonical `metric_key`s directly.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numba
import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.chem import ELEMENTS
from casmi.specworld.data import check_unsealed

# Columns strictly forbidden from entering the Native Zero-LightGBM Arm (legacy LightGBM/stage-2/Arm1/Arm2 + pc_sids)
FORBIDDEN_LEGACY_COLS: frozenset[str] = frozenset(
    {
        "pc_sids",
        "s2",
        "rank_score",
        "rank_score_non_np",
        "release",
        "slot_fill",
        "s",
        "f0",
        "a",
        "z_s2",
        "s2_gap_z",
        "s2_m1_margin_z",
        "inc_rank_adv",
        "inc_slot1_hyp",
        "f0_hm_gap",
        "h1_m_level",
    }
)

# Public clean chemical-prior attributes from `data/db/structures.parquet` + `curated_flags.parquet` (ZERO pc_sids)
CLEAN_DB_PRIOR_COLS: tuple[str, ...] = (
    "in_coconut",
    "in_lotus",
    "np_likeness",
    "pc_literature",
    "pc_synonyms",
    "pc_patents",
    "in_hmdb",
    "in_chebi",
    "in_lipidmaps",
    "in_npatlas",
)

# Lean, non-collinear DB posterior feature vocabulary (v2 champion core + c2_rel gating -> ZERO H1 COCONUT crush!)
DB_POSTERIOR_FEATURES: tuple[str, ...] = (
    "phys_consensus",
    "phys_wf_z",
    "phys_wf_su_nr",
    "phys_wf_fwd",
    "phys_wf_e2e",
    "phys_gap_to_fmax",
    "phys_top_hinge",
    "phys_min3",
    "phys_neg_std",
    "has_core_phys",
    "z_su_nr",
    "z_su_fwd",
    "z_fwd5",
    "z_fwd6b",
    "z_fwd45",
    "z_fwd40_bilat",
    "z_e2e_v2",
    "z_e2e_v10",
    "z_tc3_nr",
    "z_tc_v7b",
    "z_s1u_v5",
    "fwd_expl_mean",
    "c2_q_gated",
    "c2_pmi_gated",
    "c2_q_wf_gated",
    "z_c2_q",
    "z_c2_prior",
    "fh_logp_rel",
    "fh_prob",
    "abs_ppm_pen",
    "ana_lib_max",
    "ana_lib_cos_tan",
    "ana_lib_wf_z",
    "ana_uni_max",
    "ana_phys_synergy",
    "in_np_db_gated",
    "in_np_db",
    "np_likeness_fill",
    "log_pc_lit",
    "log_pc_syn",
    "log_pc_pat",
    "n_curated_dbs",
    "prior_wf_z",
    "low_prior_x_phys",
    "c1_log_odds_gated",
    "c1_prob_gated",
    "c1_high_conf",
    "in_lib_not_c1",
    "is_multi_route",
)

# Clean within-nonDB feature vocabulary (restores c2_q_wf_z & full np_likeness_fill, partial-coverage neutral!)
NONDB_POSTERIOR_FEATURES: tuple[str, ...] = (
    "phys_consensus",
    "phys_wf_z",
    "phys_wf_su_nr",
    "phys_wf_fwd",
    "phys_wf_e2e",
    "phys_gap_to_fmax",
    "phys_top_hinge",
    "phys_min3",
    "phys_neg_std",
    "has_core_phys",
    "z_su_nr",
    "z_su_fwd",
    "z_fwd5",
    "z_fwd6b",
    "z_fwd45",
    "z_fwd40_bilat",
    "z_e2e_v2",
    "z_e2e_v10",
    "z_tc3_nr",
    "z_tc_v7b",
    "z_s1u_v5",
    "fwd_expl_mean",
    "c2_q_gated",
    "z_c2_q",
    "z_c2_pmi",
    "z_c2_prior",
    "c2_q_wf_z",
    "fh_logp_rel",
    "fh_prob",
    "abs_ppm_pen",
    "ana_lib_max",
    "ana_lib_cos_tan",
    "ana_uni_max",
    "ana_phys_synergy",
    "np_likeness_fill",
    "writer_score_z",
)

# Evidence-based route-agnostic coverage features for P_cov(S, K_nonDB) = P(truth in K_nonDB | absent, S, K_nonDB)
# (ZERO hardcoded 0.72, ZERO static 0.15 written-only crush -> lets Blind Pass-2 GC v3 win cleanly!)
COVERAGE_QUERY_FEATURES: tuple[str, ...] = (
    "nd_best_phys",
    "h1_vs_db_phys",
    "nd_best_su_nr_raw",
    "nd_best_fwd_expl",
    "nondb_u1_margin",
    "nondb_neg_entropy",
    "log_n_scored_nondb",
)
BRIDGE_NONDB_FEATURES: tuple[str, ...] = COVERAGE_QUERY_FEATURES

# Backwards-compatible alias
JOINT_KEY_FEATURES: tuple[str, ...] = DB_POSTERIOR_FEATURES

# DB-anchored query features for P_omitted(S, slate_DB) (0.0 ULP invariant under non-DB appends)
OMITTED_QUERY_FEATURES: tuple[str, ...] = (
    "db_best_phys",
    "db_best_su_nr",
    "db_best_fwd_expl",
    "db_best_ana_lib",
    "db_u1_margin",
    "db_phys_margin",
    "db_entropy",
    "c1_max_prob",
    "db_best_fh_prob",
    "log_n_db_keys",
)

# Full Bayesian catalogue-absence features for P_absent(S, slate) comparing Top-1 scored non-DB `h1` vs Top-1 DB `d1`!
# All `h1_* / nondb_*` terms use ONLY scored non-DB rows (`has_core_phys > 0.5`) -> `0.0 ULP` shift from unsupported writers!
# All `c2` terms are gated by `c2_rel(S)` -> full power on in-domain W1/NP500 while protecting OOD H1!
ABSENT_QUERY_FEATURES: tuple[str, ...] = (
    "raw_db_best_su_nr",
    "raw_db_best_fwd5",
    "raw_db_best_fwd6",
    "raw_db_best_c2_q_gated",
    "db_best_phys",
    "db_best_fwd_expl",
    "db_best_ana_lib",
    "db_u1_margin",
    "db_entropy",
    "c1_max_prob",
    "e2e_p_absent_fin",
    "h1_vs_db_phys",
    "max_nd_vs_db_phys",
    "h1_vs_db_su_nr",
    "h1_vs_db_fwd",
    "h1_vs_db_e2e_v2",
    "h1_vs_db_tc3",
    "h1_vs_db_fwd_expl",
    "h1_vs_db_c2_q_gated",
    "h1_vs_db_c2_pmi_gated",
    "raw_h1_c2_q_gated",
    "h1_vs_db_ana_lib",
    "h1_vs_db_fh",
    "nondb_u1_margin",
    "nondb_entropy",
    "db_best_in_np_gated",
    "db_best_log_lit",
    "n_db_same_formula_log",
)


def resolve_metric_keys_zero_lgbm(
    smiles: Sequence[str],
    cache: dict[str, str] | None = None,
    *,
    workers: int = 1,
) -> dict[str, str]:
    """Resolve unique SMILES -> tautomer-canonical `metric_key` without importing legacy `replay`/`fusion`/`lightgbm`."""
    out = {} if cache is None else cache
    missing = sorted({s for s in smiles if s and s not in out})
    if not missing:
        return out
    try:
        from casmi.eval.candidates import metric_keys as cached_metric_keys

        table = cached_metric_keys(missing, workers)
        for sm, key in table.select("smiles", "key").iter_rows():
            out[sm] = key or ""
    except Exception:
        from casmi.chem import metric_key as _metric_key_single

        for sm in missing:
            out[sm] = _metric_key_single(sm) or ""
    return out


def assert_no_lightgbm_loaded(context: str = "specworld-native-arm") -> None:
    """Fail closed if `lightgbm` was imported into the native arm process."""
    mod = sys.modules.get("lightgbm")
    if mod is not None:
        raise RuntimeError(f"[{context}] lightgbm is loaded in sys.modules; Native SpecWorld Arm requires ZERO lightgbm")


def assert_zero_lgbm_columns(cols: Sequence[str], *, context: str = "specworld-native-arm") -> None:
    """Reject forbidden legacy LightGBM/stage-2/Arm1/Arm2 or `pc_sids` columns."""
    bad = sorted(set(cols) & FORBIDDEN_LEGACY_COLS)
    if bad:
        raise ValueError(f"[{context}] forbidden legacy/LightGBM columns detected: {bad}")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Fast Numba Popcount Tanimoto over packed uint64[32] Morgan2-2048 fingerprints
# ---------------------------------------------------------------------------


@numba.njit(cache=False, inline="always")
def _popcnt64(x: np.uint64) -> np.int32:
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int32((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@numba.njit(cache=False)
def batch_analog_tanimoto_u64(
    cand_fps: np.ndarray,
    analog_fps: np.ndarray,
    analog_cos: np.ndarray,
    n_analogs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(max_tan, cos_weighted_tan, softmax_tan_t10)` for `(N, 32)` uint64 candidate FPs vs `(K, 32)` analogs.

    Zero RDKit; runs at ~1.3 ms/q over 5,000 isomers x 16 analogs on 1 CPU thread.
    """
    n = cand_fps.shape[0]
    k = min(int(n_analogs), analog_fps.shape[0])
    out_max = np.zeros(n, dtype=np.float32)
    out_cw = np.zeros(n, dtype=np.float32)
    out_sm = np.zeros(n, dtype=np.float32)
    if n == 0 or k <= 0:
        return out_max, out_cw, out_sm

    # Precompute analog popcounts and positive cosine weights
    a_pop = np.empty(k, dtype=np.int32)
    a_w = np.empty(k, dtype=np.float64)
    w_sum = 0.0
    for j in range(k):
        p = np.int32(0)
        for u in range(32):
            p += _popcnt64(analog_fps[j, u])
        a_pop[j] = p
        cw = float(analog_cos[j])
        if cw < 0.0:
            cw = 0.0
        a_w[j] = cw
        w_sum += cw
    if w_sum <= 1e-12:
        for j in range(k):
            a_w[j] = 1.0 / k
    else:
        for j in range(k):
            a_w[j] /= w_sum

    for i in range(n):
        c_pop = np.int32(0)
        for u in range(32):
            c_pop += _popcnt64(cand_fps[i, u])
        if c_pop <= 0:
            continue
        m_tan = 0.0
        cw_acc = 0.0
        sm_max = -1e9
        tans = np.empty(k, dtype=np.float64)
        for j in range(k):
            ap = a_pop[j]
            if ap <= 0:
                tans[j] = 0.0
                continue
            inter = np.int32(0)
            for u in range(32):
                inter += _popcnt64(cand_fps[i, u] & analog_fps[j, u])
            denom = c_pop + ap - inter
            t = float(inter) / float(denom) if denom > 0 else 0.0
            tans[j] = t
            if t > m_tan:
                m_tan = t
            cw_acc += a_w[j] * t
            s_val = 10.0 * t + 2.0 * a_w[j]
            if s_val > sm_max:
                sm_max = s_val
        # Softmax-weighted Tanimoto (temperature 0.10)
        num = 0.0
        den = 0.0
        for j in range(k):
            e = math.exp((10.0 * tans[j] + 2.0 * a_w[j]) - sm_max)
            num += e * tans[j]
            den += e
        out_max[i] = np.float32(m_tan)
        out_cw[i] = np.float32(cw_acc)
        out_sm[i] = np.float32(num / den if den > 0.0 else m_tan)
    return out_max, out_cw, out_sm


@numba.njit(cache=False)
def _score_bucket_fast_prior(
    flags: np.ndarray,
    np_like: np.ndarray,
    lit_arr: np.ndarray,
    syn_arr: np.ndarray,
    pat_arr: np.ndarray,
    cur_arr: np.ndarray,
    db_rows: np.ndarray,
) -> np.ndarray:
    """Compute fast algebraic chemical log-prior across all isomers in a formula bucket (ZERO LightGBM, ZERO pc_sids)."""
    n = len(flags)
    out = np.empty(n, dtype=np.float32)
    n_db = len(lit_arr)
    for i in range(n):
        fl = int(flags[i])
        in_coc = 1.0 if (fl & 2) != 0 else 0.0
        in_lot = 1.0 if (fl & 4) != 0 else 0.0
        is_rad = 1.0 if (fl & 32) != 0 else 0.0
        npl = float(np_like[i])
        if not np.isfinite(npl):
            npl = 0.0
        r = int(db_rows[i])
        if 0 <= r < n_db:
            l_lit = float(lit_arr[r])
            l_syn = float(syn_arr[r])
            l_pat = float(pat_arr[r])
            n_cur = float(cur_arr[r])
        else:
            l_lit = 0.0
            l_syn = 0.0
            l_pat = 0.0
            n_cur = 0.0
        # Calibrated algebraic chemical log-prior: smooth, monotone, ZERO pc_sids, ZERO LightGBM
        score = (
            1.40 * in_coc
            + 1.30 * in_lot
            + 0.35 * npl
            + 0.70 * l_lit
            + 0.45 * l_syn
            + 0.20 * l_pat
            + 0.65 * n_cur
            - 4.00 * is_rad
        )
        out[i] = np.float32(score)
    return out


# ---------------------------------------------------------------------------
# Stage 1: Zero-RDKit IsomerBucketStore + NativeDBRetriever + ProposalTape
# ---------------------------------------------------------------------------


class IsomerBucketStore:
    """Memory-mapped zero-RDKit access to `data/e2s/isomers` + clean `structures.parquet` chemical priors."""

    def __init__(self, data_dir: Path) -> None:
        iso_dir = check_unsealed(data_dir / "e2s/isomers")
        self.iso_dir = iso_dir
        self.group_formula = np.load(iso_dir / "group_formula.npy", mmap_mode="r")
        self.group_mass = np.load(iso_dir / "group_mass.npy", mmap_mode="r")
        self.group_off = np.load(iso_dir / "group_off.npy", mmap_mode="r")
        self.flags = np.load(iso_dir / "flags.npy", mmap_mode="r")
        self.np_likeness = np.load(iso_dir / "np_likeness.npy", mmap_mode="r")
        self.db_row = np.load(iso_dir / "db_row.npy", mmap_mode="r")
        self.ik14 = np.load(iso_dir / "ik14.npy", mmap_mode="r")
        self.fp = np.load(iso_dir / "fp.npy", mmap_mode="r")
        self.smiles_off = np.load(iso_dir / "smiles_off.npy", mmap_mode="r")
        self.smiles_heap = np.load(iso_dir / "smiles_heap.npy", mmap_mode="r")
        self._formula_to_gid: dict[str, int] | None = None
        self._log_lit: np.ndarray | None = None
        self._log_syn: np.ndarray | None = None
        self._log_pat: np.ndarray | None = None
        self._n_curated: np.ndarray | None = None
        self._data_dir = data_dir

    def _ensure_formula_map(self, needed_formulas: Sequence[str] | None = None) -> dict[str, int]:
        if self._formula_to_gid is None:
            self._formula_to_gid = {}
            # Build formula string -> group_id via exact formula vector lookup (mass-indexed when needed)
            self._formula_vec_to_gid: dict[tuple[int, ...], int] = {}
            gf = np.asarray(self.group_formula)
            # Vectorized fast key construction for only requested formulas via mass search
            self._gf_loaded = gf
        if needed_formulas is not None:
            from casmi.chem import parse_formula

            el_idx = {e: i for i, e in enumerate(ELEMENTS)}
            gm = np.asarray(self.group_mass)
            for fstr in needed_formulas:
                if not fstr or fstr in self._formula_to_gid:
                    continue
                counts = parse_formula(fstr)
                if not counts:
                    continue
                vec = np.zeros(len(ELEMENTS), dtype=np.int16)
                ok = True
                for el, cnt in counts.items():
                    idx = el_idx.get(el)
                    if idx is None:
                        ok = False
                        break
                    vec[idx] = int(cnt)
                if not ok:
                    continue
                from casmi.chem import ELEMENT_MASSES

                mass = float(np.dot(vec.astype(np.float64), np.asarray(ELEMENT_MASSES, dtype=np.float64)))
                lo = int(np.searchsorted(gm, mass - 1e-4, side="left"))
                hi = int(np.searchsorted(gm, mass + 1e-4, side="right"))
                for g in range(lo, hi):
                    if np.array_equal(self._gf_loaded[g], vec):
                        self._formula_to_gid[fstr] = g
                        break
        return self._formula_to_gid

    def load_clean_db_priors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load clean DB prior arrays (ZERO `pc_sids`!) aligned 1:1 with `data/db/structures.parquet` rows."""
        if self._log_lit is not None:
            return self._log_lit, self._log_syn, self._log_pat, self._n_curated  # type: ignore[return-value]
        st = pl.read_parquet(
            check_unsealed(self._data_dir / "db/structures.parquet"),
            columns=["ik14", "pc_literature", "pc_synonyms", "pc_patents"],
        )
        cur = pl.read_parquet(
            check_unsealed(self._data_dir / "db/curated_flags.parquet"),
            columns=["ik14", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas"],
        ).with_columns(
            (
                pl.col("in_hmdb").fill_null(False).cast(pl.Int8)
                + pl.col("in_chebi").fill_null(False).cast(pl.Int8)
                + pl.col("in_lipidmaps").fill_null(False).cast(pl.Int8)
                + pl.col("in_npatlas").fill_null(False).cast(pl.Int8)
            ).alias("__n_cur")
        ).select("ik14", "__n_cur").unique("ik14", keep="first")
        joined = st.select("ik14").join(cur, on="ik14", how="left", maintain_order="left")
        self._log_lit = np.log1p(np.maximum(st["pc_literature"].fill_null(0).to_numpy().astype(np.float32), 0.0))
        self._log_syn = np.log1p(np.maximum(st["pc_synonyms"].fill_null(0).to_numpy().astype(np.float32), 0.0))
        self._log_pat = np.log1p(np.maximum(st["pc_patents"].fill_null(0).to_numpy().astype(np.float32), 0.0))
        self._n_curated = joined["__n_cur"].fill_null(0).to_numpy().astype(np.float32)
        return self._log_lit, self._log_syn, self._log_pat, self._n_curated

    def bucket_range(self, formula: str) -> tuple[int, int]:
        fmap = self._ensure_formula_map([formula])
        gid = fmap.get(formula)
        if gid is None:
            return 0, 0
        return int(self.group_off[gid]), int(self.group_off[gid + 1])

    def decode_smiles(self, row_indices: Sequence[int] | np.ndarray) -> list[str]:
        out: list[str] = []
        offs = self.smiles_off
        heap = self.smiles_heap
        for idx in row_indices:
            ii = int(idx)
            s0 = int(offs[ii])
            s1 = int(offs[ii + 1])
            out.append(bytes(heap[s0:s1]).decode("ascii", errors="ignore"))
        return out

    def retrieve_formula_bucket_topk(
        self,
        formulas: Sequence[str],
        fh_logps: Sequence[float],
        analog_fps: np.ndarray,
        analog_cos: np.ndarray,
        n_analogs: int,
        *,
        k_total: int = 64,
        k_ana_quota: int = 16,
        k_prior_quota: int = 16,
        w_prior: float = 0.55,
        w_ana: float = 5.0,
        w_fh: float = 0.85,
        max_bucket_scan: int = 100_000,
    ) -> pl.DataFrame:
        """100% Zero-LightGBM DB candidate retrieval directly from `IsomerBucketStore` formula buckets."""
        log_lit, log_syn, log_pat, n_cur = self.load_clean_db_priors()
        self._ensure_formula_map(formulas)

        all_rows: list[int] = []
        all_forms: list[str] = []
        all_joint: list[float] = []
        all_ana: list[float] = []
        all_prior: list[float] = []
        all_fh: list[float] = []

        max_fh = max((float(x) for x in fh_logps if np.isfinite(x)), default=0.0)
        for fstr, flp in zip(formulas, fh_logps, strict=True):
            lo, hi = self.bucket_range(fstr)
            if hi <= lo:
                continue
            n_b = hi - lo
            if n_b > max_bucket_scan:
                # Prefer non-radical NP/annotated prefix if bucket is huge
                hi = lo + max_bucket_scan
                n_b = hi - lo
            fl_sl = np.asarray(self.flags[lo:hi], dtype=np.uint8)
            np_sl = np.asarray(self.np_likeness[lo:hi], dtype=np.float32)
            db_sl = np.asarray(self.db_row[lo:hi], dtype=np.uint32)
            fp_sl = np.asarray(self.fp[lo:hi], dtype=np.uint64)

            p_sc = _score_bucket_fast_prior(fl_sl, np_sl, log_lit, log_syn, log_pat, n_cur, db_sl)
            if n_analogs > 0:
                a_max, a_cw, a_sm = batch_analog_tanimoto_u64(fp_sl, analog_fps, analog_cos, n_analogs)
                a_sc = (0.55 * a_max + 0.45 * a_sm).astype(np.float32)
            else:
                a_sc = np.zeros(n_b, dtype=np.float32)

            rel_fh = float(flp - max_fh) if np.isfinite(flp) else -8.0
            rel_fh = max(-12.0, min(0.0, rel_fh))
            j_sc = (float(w_prior) * p_sc + float(w_ana) * a_sc + float(w_fh) * rel_fh).astype(np.float32)

            # Take stratified local top candidates per formula bucket so multi-formula recall stays sharp
            take_loc = min(n_b, max(k_total, 48))
            idx_j = np.argpartition(-j_sc, take_loc - 1)[:take_loc]
            idx_a = np.argpartition(-a_sc, min(n_b, max(k_ana_quota, 16)) - 1)[: min(n_b, max(k_ana_quota, 16))]
            idx_p = np.argpartition(-p_sc, min(n_b, max(k_prior_quota, 16)) - 1)[: min(n_b, max(k_prior_quota, 16))]
            loc_u = np.unique(np.concatenate((idx_j, idx_a, idx_p)))
            for li in loc_u.tolist():
                all_rows.append(lo + li)
                all_forms.append(fstr)
                all_joint.append(float(j_sc[li]))
                all_ana.append(float(a_sc[li]))
                all_prior.append(float(p_sc[li]))
                all_fh.append(rel_fh)

        if not all_rows:
            return pl.DataFrame(
                schema={
                    "ik14": pl.String,
                    "smiles": pl.String,
                    "formula": pl.String,
                    "ret_joint": pl.Float32,
                    "ret_ana": pl.Float32,
                    "ret_prior": pl.Float32,
                    "ret_fh_rel": pl.Float32,
                }
            )

        rows_arr = np.asarray(all_rows, dtype=np.int64)
        j_arr = np.asarray(all_joint, dtype=np.float64)
        a_arr = np.asarray(all_ana, dtype=np.float64)
        p_arr = np.asarray(all_prior, dtype=np.float64)
        ik_bytes = self.ik14[rows_arr]
        ik_strs = [b.decode("ascii", errors="ignore") for b in ik_bytes]

        # Stratified selection up to k_total unique ik14: joint head + pure analog quota + pure prior quota
        picked_idx: list[int] = []
        seen_ik: set[str] = set()

        def _add_ordered(order: np.ndarray, quota: int) -> None:
            added = 0
            for idx in order.tolist():
                if len(picked_idx) >= k_total or added >= quota:
                    break
                ik = ik_strs[idx]
                if not ik or ik in seen_ik:
                    continue
                seen_ik.add(ik)
                picked_idx.append(idx)
                added += 1

        k_joint = max(0, k_total - k_ana_quota - k_prior_quota)
        _add_ordered(np.argsort(-j_arr, kind="stable"), k_joint)
        _add_ordered(np.argsort(-a_arr, kind="stable"), k_ana_quota)
        _add_ordered(np.argsort(-p_arr, kind="stable"), k_prior_quota)
        if len(picked_idx) < k_total:
            _add_ordered(np.argsort(-j_arr, kind="stable"), k_total - len(picked_idx))

        sel_rows = [all_rows[i] for i in picked_idx]
        sel_smis = self.decode_smiles(sel_rows)
        return pl.DataFrame(
            {
                "ik14": [ik_strs[i] for i in picked_idx],
                "smiles": sel_smis,
                "formula": [all_forms[i] for i in picked_idx],
                "ret_joint": np.asarray([all_joint[i] for i in picked_idx], dtype=np.float32),
                "ret_ana": np.asarray([all_ana[i] for i in picked_idx], dtype=np.float32),
                "ret_prior": np.asarray([all_prior[i] for i in picked_idx], dtype=np.float32),
                "ret_fh_rel": np.asarray([all_fh[i] for i in picked_idx], dtype=np.float32),
            }
        )


@dataclass
class ProposalTape:
    """Canonical-key unified candidate slate owning DB, C1, Edit, and Written offers (ZERO LightGBM)."""

    rows: pl.DataFrame  # Guaranteed 1 row per unique (qid, metric_key)
    key_map: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def from_raw_offers(
        raw_df: pl.DataFrame,
        key_map: dict[str, str] | None = None,
        *,
        workers: int = 1,
    ) -> ProposalTape:
        """Deduplicate mixed DB/C1/Edit/Written offer rows onto unique canonical `(qid, metric_key)` rows.

        Preserves exact multi-route provenance (`is_db`, `is_c1`, `is_edit`, `is_written`, `n_routes`)
        and aggregates route-blind physics/analog/prior columns deterministically.
        """
        km = {} if key_map is None else key_map
        if "ik14" not in raw_df.columns:
            if "metric_key" in raw_df.columns:
                raw_df = raw_df.with_columns(pl.col("metric_key").cast(pl.String).str.slice(0, 14).fill_null("").alias("ik14"))
            else:
                raw_df = raw_df.with_columns(pl.lit("", dtype=pl.String).alias("ik14"))

        if "metric_key" not in raw_df.columns:
            smis = raw_df["smiles"].to_list() if "smiles" in raw_df.columns else []
            km = resolve_metric_keys_zero_lgbm(smis, km, workers=workers)
            mkeys = [km.get(s or "", "") or str(ik or "")[:14] for s, ik in zip(smis, raw_df["ik14"].to_list(), strict=True)]
            df = raw_df.with_columns(pl.Series("metric_key", mkeys, dtype=pl.String))
        else:
            df = raw_df.with_columns(
                pl.when(pl.col("metric_key").is_not_null() & (pl.col("metric_key") != ""))
                .then(pl.col("metric_key").cast(pl.String))
                .otherwise(pl.col("ik14").cast(pl.String).str.slice(0, 14))
                .alias("metric_key")
            )

        # Ensure provenance flags exist (including `is_hyp` for non-DB neural beam hypotheses)
        for col, default in (("is_db", False), ("is_c1", False), ("is_edit", False), ("is_written", False), ("is_hyp", False)):
            if col not in df.columns:
                df = df.with_columns(pl.lit(default).alias(col))
            else:
                df = df.with_columns(pl.col(col).fill_null(default).cast(pl.Boolean))
        # Preserve multi-route provenance ONLY when a non-DB source has real scoring evidence
        # (prevents an all-NaN unsupported writer duplicate from perturbing DB `is_multi_route`!)
        ev_cols = [c for c in ("specuni_norag", "fwd5_lce_bilat", "fwd6_lce_bilat", "e2e_v2_score", "tc_v3_norag", "q") if c in df.columns]
        if ev_cols:
            has_ev = pl.any_horizontal([pl.col(c).cast(pl.Float64).is_finite() for c in ev_cols])
        else:
            has_ev = pl.lit(True)
        df = df.with_columns(
            ((pl.col("is_edit") | pl.col("is_written") | pl.col("is_hyp") | ~pl.col("is_db")) & has_ev).alias("is_nondb_source")
        )

        # Prefer DB/C1 drawing as representative SMILES, then highest pure-physics or alphabetical ik14
        df = df.with_columns(
            (
                pl.col("is_db").cast(pl.Int8) * 4
                + pl.col("is_c1").cast(pl.Int8) * 2
                + pl.col("is_edit").cast(pl.Int8)
            ).alias("__rep_pri")
        ).sort(["qid", "metric_key", "__rep_pri", "ik14"], descending=[False, False, True, False], nulls_last=True)

        # Aggregate columns cleanly: min for lower-is-better cols, max for higher-is-better scores, first for strings
        str_first = {"ik14", "smiles", "formula", "source_tag"}
        min_num = {"abs_ppm", "fh_rank", "w_rank"}
        bool_any = {
            "is_db", "is_c1", "is_edit", "is_written", "is_hyp", "is_nondb_source",
            "in_library", "in_coconut", "in_lotus", "in_hmdb", "in_chebi", "in_lipidmaps", "in_npatlas",
        }
        skip = {"qid", "metric_key", "__rep_pri", "n_routes_merged"}
        aggs: list[pl.Expr] = [
            pl.col("n_routes_merged").sum().cast(pl.Int32).alias("n_routes_merged")
            if "n_routes_merged" in df.columns
            else pl.len().cast(pl.Int32).alias("n_routes_merged")
        ]
        for c, dt in df.schema.items():
            if c in skip:
                continue
            if c in bool_any or dt == pl.Boolean:
                aggs.append(pl.col(c).any().alias(c))
            elif c in str_first or dt == pl.String:
                aggs.append(pl.col(c).drop_nulls().first().alias(c))
            elif c in min_num and dt.is_numeric():
                aggs.append(pl.col(c).min().alias(c))
            elif dt.is_numeric():
                aggs.append(pl.col(c).max().alias(c))
            else:
                aggs.append(pl.col(c).first().alias(c))

        dedup = df.group_by(["qid", "metric_key"], maintain_order=True).agg(aggs)
        # Drop any forbidden legacy columns automatically if accidentally present on raw input tables
        keep_cols = [c for c in dedup.columns if c not in FORBIDDEN_LEGACY_COLS]
        return ProposalTape(rows=dedup.select(keep_cols), key_map=km)


# ---------------------------------------------------------------------------
# Stage 2: Pluggable Common-Scale Pure-Physics Judge (`JudgeRegistry`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicsEngineSpec:
    """Declarative specification for one pure-physics neural scoring engine."""

    name: str
    col: str
    weight: float
    higher_is_better: bool = True
    rag_free: bool = True
    swapguard_verified: bool = True


DEFAULT_PHYSICS_ENGINES: tuple[PhysicsEngineSpec, ...] = (
    PhysicsEngineSpec("specuni_v29_norag", "specuni_norag", 0.23, True, True, True),
    PhysicsEngineSpec("specuni_fwd", "specuni_fwd", 0.05, True, True, True),
    PhysicsEngineSpec("fwd5_lce", "fwd5_lce_bilat", 0.16, True, True, True),
    PhysicsEngineSpec("fwd6b_lce", "fwd6_lce_bilat", 0.16, True, True, True),
    PhysicsEngineSpec("fwd45", "fwd45_ll", 0.07, True, True, True),
    PhysicsEngineSpec("fwd40_bilat", "fwd40_bilat", 0.05, True, True, True),
    PhysicsEngineSpec("e2e_v2", "e2e_v2_score", 0.09, True, True, True),
    PhysicsEngineSpec("e2e_v10", "e2e_score", 0.07, True, False, True),
    PhysicsEngineSpec("tc_v3_norag", "tc_v3_norag", 0.05, True, True, True),
    PhysicsEngineSpec("tc_v7b", "tc_rag", 0.04, True, False, True),
    PhysicsEngineSpec("s1u_v5", "s1u_v5", 0.03, True, True, True),
)

# Reserved plug-in specs for incoming checkpoints (SpecUni v30, URA v2.1) — zero code change required!
PLUGIN_SLOT_SPECUNI_V30 = PhysicsEngineSpec("specuni_v30", "specuni_v30_norag", 0.20, True, True, True)
PLUGIN_SLOT_URA_V21 = PhysicsEngineSpec("ura_v21", "ura_v21_lik", 0.18, True, True, True)


class JudgeRegistry:
    """Pluggable registry of SwapGuard-clean pure-physics neural judges with common-scale DB-anchored scoring."""

    def __init__(self, engines: Sequence[PhysicsEngineSpec] = DEFAULT_PHYSICS_ENGINES) -> None:
        self._engines: list[PhysicsEngineSpec] = list(engines)

    @property
    def engines(self) -> tuple[PhysicsEngineSpec, ...]:
        return tuple(self._engines)

    def register(self, spec: PhysicsEngineSpec, *, replace_existing: bool = True) -> None:
        if replace_existing:
            self._engines = [e for e in self._engines if e.name != spec.name]
        self._engines.append(spec)

    def attach_plugin_parquet(
        self,
        df: pl.DataFrame,
        parquet_path: Path,
        spec: PhysicsEngineSpec,
        *,
        src_col: str | None = None,
        join_key: str = "ik14",
    ) -> pl.DataFrame:
        """Attach an external judge parquet (e.g. `SpecUni v30` or `URA v2.1`) onto a `ProposalTape` table."""
        src = src_col or spec.col
        p = check_unsealed(parquet_path)
        ext = pl.read_parquet(p, columns=["qid", join_key, src]).with_columns(
            pl.col("qid").cast(df.schema["qid"]),
            pl.col(join_key).cast(pl.String),
            pl.col(src).cast(pl.Float64).alias(spec.col),
        ).select("qid", join_key, spec.col).unique(["qid", join_key], keep="first")
        if spec.col in df.columns:
            df = df.drop(spec.col)
        out = df.join(ext, on=["qid", join_key], how="left", maintain_order="left")
        self.register(spec, replace_existing=True)
        return out


def db_anchored_zscore_per_query(
    values: np.ndarray,
    qids: np.ndarray,
    is_db: np.ndarray,
    *,
    sd_floor: float = 0.25,
    missing_fill: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize `values` per query strictly against `(mu_db, max(sd_db, sd_floor))` of `is_db` rows.

    Guarantees:
      1. Exact `0.0 ULP` invariance of DB scores when written/C3 candidates are added or removed.
      2. Exact common scale for written/edit candidates vs DB candidates (ZERO `f0_missing` distortion).
      3. Exact `0.0` batch/cohort-SD drift (100% per-query invariant).
    Returns `(z_values, is_finite_mask)`.
    """
    n = len(values)
    z_out = np.full(n, float(missing_fill), dtype=np.float64)
    fin = np.isfinite(values)
    if n == 0:
        return z_out, fin
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    v_ord = np.asarray(values, dtype=np.float64)[order]
    db_ord = np.asarray(is_db, dtype=np.bool_)[order]
    f_ord = fin[order]
    beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0])
    end = np.r_[beg[1:], n]
    for b, e in zip(beg, end, strict=True):
        seg_v = v_ord[b:e]
        seg_f = f_ord[b:e]
        if not seg_f.any():
            continue
        anc = seg_f & db_ord[b:e]
        n_anc = int(anc.sum())
        if n_anc >= 2:
            ref = seg_v[anc]
            mu = float(np.mean(ref))
            sd = float(np.std(ref))
        elif n_anc == 1:
            # Strict 0.0 ULP DB invariance even with a single finite DB anchor: never blend non-DB rows!
            mu = float(seg_v[anc][0])
            sd = float(sd_floor)
        else:
            ref = seg_v[seg_f]
            mu = float(np.mean(ref))
            sd = float(np.std(ref))
        if not np.isfinite(sd) or sd < sd_floor:
            sd = sd_floor
        z_seg = np.where(seg_f, np.clip((seg_v - mu) / sd, -8.0, 8.0), float(missing_fill))
        z_out[order[b:e]] = z_seg
    return z_out, fin


def _gap_to_group_max(values: np.ndarray, groups: np.ndarray, *, anchor_mask: np.ndarray | None = None, clamp_lo: float = -8.0) -> np.ndarray:
    """Compute `value - max(anchor_values in group)` cleanly (0 at group max, <=0 below)."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    order = np.argsort(groups, kind="mergesort")
    g_ord = groups[order]
    v_ord = np.asarray(values, dtype=np.float64)[order]
    a_ord = np.ones(n, dtype=np.bool_) if anchor_mask is None else np.asarray(anchor_mask, dtype=np.bool_)[order]
    fin = np.isfinite(v_ord)
    beg = np.flatnonzero(np.r_[True, np.diff(g_ord) != 0])
    end = np.r_[beg[1:], n]
    for b, e in zip(beg, end, strict=True):
        seg_f = fin[b:e]
        if not seg_f.any():
            continue
        anc = seg_f & a_ord[b:e]
        mx = float(np.max(v_ord[b:e][anc])) if anc.any() else float(np.max(v_ord[b:e][seg_f]))
        out[order[b:e]] = np.where(seg_f, np.clip(v_ord[b:e] - mx, clamp_lo, 6.0), clamp_lo)
    return out


def _zscore_within_group(
    values: np.ndarray,
    groups: np.ndarray,
    *,
    anchor_mask: np.ndarray | None = None,
    sd_floor: float = 0.25,
) -> np.ndarray:
    """Within-(qid, formula) standardization (robust to singletons; DB-anchored when `anchor_mask` provided)."""
    n = len(values)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out
    order = np.argsort(groups, kind="mergesort")
    g_ord = groups[order]
    v_ord = np.asarray(values, dtype=np.float64)[order]
    a_ord = np.ones(n, dtype=np.bool_) if anchor_mask is None else np.asarray(anchor_mask, dtype=np.bool_)[order]
    fin = np.isfinite(v_ord)
    beg = np.flatnonzero(np.r_[True, np.diff(g_ord) != 0])
    end = np.r_[beg[1:], n]
    for b, e in zip(beg, end, strict=True):
        seg_f = fin[b:e]
        if not seg_f.any():
            continue
        anc = seg_f & a_ord[b:e]
        n_anc = int(anc.sum())
        if n_anc >= 2:
            ref = v_ord[b:e][anc]
            mu = float(np.mean(ref))
            sd = float(np.std(ref))
        elif n_anc == 1:
            mu = float(v_ord[b:e][anc][0])
            sd = float(sd_floor)
        elif int(seg_f.sum()) >= 2:
            ref = v_ord[b:e][seg_f]
            mu = float(np.mean(ref))
            sd = float(np.std(ref))
        else:
            continue
        if not np.isfinite(sd) or sd < sd_floor:
            sd = sd_floor
        out[order[b:e]] = np.where(seg_f, np.clip((v_ord[b:e] - mu) / sd, -6.0, 6.0), 0.0)
    return out


def _db_anchored_centered_tta(
    df: pl.DataFrame,
    qids: np.ndarray,
    is_db: np.ndarray,
    base_col: str,
    tta_col: str,
    stock_col: str,
) -> np.ndarray | None:
    """Zero-bias DB-anchored centered TTA upgrade (`base + (tta - stock) - mean_db(tta - stock)`)."""
    has_b = base_col in df.columns
    has_t = tta_col in df.columns
    if not has_b and not has_t:
        return None
    n = df.height
    b_arr = df[base_col].cast(pl.Float64).to_numpy() if has_b else np.full(n, np.nan)
    if not has_t:
        return b_arr
    t_arr = df[tta_col].cast(pl.Float64).to_numpy()
    if stock_col not in df.columns:
        return np.where(np.isfinite(t_arr), t_arr, b_arr)
    s_arr = df[stock_col].cast(pl.Float64).to_numpy()
    delta = np.where(np.isfinite(t_arr) & np.isfinite(s_arr), t_arr - s_arr, np.nan)
    out = b_arr.copy()
    order = np.argsort(qids, kind="mergesort")
    qo = qids[order]
    beg = np.flatnonzero(np.r_[True, np.diff(qo) != 0])
    end = np.r_[beg[1:], n]
    for b, e in zip(beg, end, strict=True):
        idx = order[b:e]
        d_seg = delta[idx]
        b_seg = b_arr[idx]
        t_seg = t_arr[idx]
        both = np.isfinite(d_seg) & np.isfinite(b_seg)
        if both.any():
            anc = both & is_db[idx]
            mu_d = float(np.mean(d_seg[anc])) if anc.any() else float(np.mean(d_seg[both]))
            up = np.where(both, b_seg + (d_seg - mu_d), np.where(np.isfinite(b_seg), b_seg, t_seg))
        else:
            up = np.where(np.isfinite(b_seg), b_seg, t_seg)
        out[idx] = up
    return out


def compute_common_scale_physics(
    df: pl.DataFrame,
    registry: JudgeRegistry,
    *,
    sd_floor: float = 0.25,
) -> dict[str, np.ndarray]:
    """Evaluate all active pure-physics engines in `registry` on ONE DB-anchored common scale.

    Applies zero-bias DB-anchored centered TTA upgrades (`e2e_tta_score`, `tc_tta_rag`, `fwd45_tta_ll`,
    `fwd40_bilat`) when present, and computes both query-wide and within-formula DB-anchored physics contrasts.
    """
    n = df.height
    qids = df["qid"].to_numpy().astype(np.int64)
    is_db = df["is_db"].fill_null(False).to_numpy().astype(np.bool_) if "is_db" in df.columns else np.ones(n, dtype=np.bool_)
    # Build (qid, formula) group ids for within-formula physics contrast
    if "formula" in df.columns:
        qf_keys = [f"{int(q)}|{str(f or '')}" for q, f in zip(qids.tolist(), df["formula"].to_list(), strict=True)]
        _, qf_id = np.unique(np.asarray(qf_keys, dtype=object), return_inverse=True)
    else:
        qf_id = qids

    # Precompute DB-anchored zero-bias centered TTA upgrades + fwd40_bilat (100% pure PyTorch neural physics!)
    tta_overrides: dict[str, np.ndarray] = {}
    for base_c, tta_c, st_c in (
        ("e2e_score", "e2e_tta_score", "e2e_tta_stock"),
        ("tc_rag", "tc_tta_rag", "tc_tta_stock"),
        ("fwd45_ll", "fwd45_tta_ll", "fwd45_stock_ll"),
    ):
        up = _db_anchored_centered_tta(df, qids, is_db, base_c, tta_c, st_c)
        if up is not None:
            tta_overrides[base_c] = up

    f40_eff = _db_anchored_centered_tta(df, qids, is_db, "fwd40_ll", "fwd40_tta_ll", "fwd40_stock_ll")
    if f40_eff is not None:
        if "fwd40_unm_sum" in df.columns:
            unm = df["fwd40_unm_sum"].cast(pl.Float64).to_numpy()
            log_seen = np.where(np.isfinite(unm), np.log(np.clip(1.0 - unm, 1e-3, 1.0)), np.nan)
            order = np.argsort(qids, kind="mergesort")
            qo = qids[order]
            beg = np.flatnonzero(np.r_[True, np.diff(qo) != 0])
            end = np.r_[beg[1:], n]
            f40_b = f40_eff.copy()
            for b, e in zip(beg, end, strict=True):
                idx = order[b:e]
                ls = log_seen[idx]
                both = np.isfinite(ls) & np.isfinite(f40_eff[idx])
                if both.any():
                    anc = both & is_db[idx]
                    mu_ls = float(np.mean(ls[anc])) if anc.any() else float(np.mean(ls[both]))
                    f40_b[idx] = np.where(both, f40_eff[idx] + (ls - mu_ls), f40_eff[idx])
            tta_overrides["fwd40_bilat"] = f40_b
        else:
            tta_overrides["fwd40_bilat"] = f40_eff

    z_by_name: dict[str, np.ndarray] = {}
    fin_by_name: dict[str, np.ndarray] = {}
    w_num = np.zeros(n, dtype=np.float64)
    w_den = np.zeros(n, dtype=np.float64)
    core_w_den = np.zeros(n, dtype=np.float64)

    for spec in registry.engines:
        if spec.col in tta_overrides:
            raw = tta_overrides[spec.col]
        elif spec.col in df.columns:
            raw = df[spec.col].cast(pl.Float64).to_numpy()
        else:
            z_by_name[spec.name] = np.zeros(n, dtype=np.float64)
            fin_by_name[spec.name] = np.zeros(n, dtype=np.bool_)
            continue
        if not spec.higher_is_better:
            raw = -raw
        z_arr, fin = db_anchored_zscore_per_query(raw, qids, is_db, sd_floor=sd_floor, missing_fill=0.0)
        z_by_name[spec.name] = z_arr
        fin_by_name[spec.name] = fin
        if spec.weight > 0.0:
            w_num += np.where(fin, spec.weight * z_arr, 0.0)
            w_den += np.where(fin, spec.weight, 0.0)
            if spec.name != "s1u_v5":
                core_w_den += np.where(fin, spec.weight, 0.0)

    # Strictly per-query core Stage-B coverage (ZERO cross-query batch dependence, NEVER promotes unscored tail rows!)
    has_core_mask = core_w_den >= 0.12
    if n > 0:
        ord_q = np.argsort(qids, kind="mergesort")
        qo_c = qids[ord_q]
        beg_c = np.flatnonzero(np.r_[True, np.diff(qo_c) != 0])
        end_c = np.r_[beg_c[1:], n]
        for b, e in zip(beg_c, end_c, strict=True):
            idx = ord_q[b:e]
            if not has_core_mask[idx].any() and (w_den[idx] > 1e-8).any():
                has_core_mask[idx] = w_den[idx] > 1e-8
    has_core_phys = has_core_mask.astype(np.float64)
    phys_consensus = np.where(has_core_mask & (w_den > 1e-8), w_num / np.maximum(w_den, 1e-8), -2.5)
    phys_wf_z = np.where(
        has_core_mask,
        _zscore_within_group(np.where(has_core_mask, phys_consensus, np.nan), qf_id, anchor_mask=is_db, sd_floor=sd_floor),
        0.0,
    )

    # Partial-coverage neutrality: for rows WITH core Stage-B coverage (e.g. written C3 / GC v3 with SpecUni +
    # Fwd5 + Fwd6b + E2E-v2 + TC-v3 finite!), impute missing legacy-era partial engines (`e2e_v10`, `tc_v7b`,
    # `fwd45`, `fwd40_bilat`, `specuni_fwd`) to `phys_consensus` so written structures suffer ZERO missing-engine penalty!
    for nm in (
        "specuni_v29_norag",
        "specuni_fwd",
        "fwd5_lce",
        "fwd6b_lce",
        "fwd45",
        "fwd40_bilat",
        "e2e_v2",
        "e2e_v10",
        "tc_v3_norag",
        "tc_v7b",
    ):
        if nm in z_by_name:
            fin_m = fin_by_name[nm]
            z_by_name[nm] = np.where(fin_m, z_by_name[nm], np.where(has_core_mask, phys_consensus, -2.5))

    # Within-formula DB-anchored isomer contrasts for top 3 orthogonal pure-physics families
    z_su_nr = z_by_name.get("specuni_v29_norag", np.zeros(n, dtype=np.float64))
    z_fwd_avg = 0.5 * (
        z_by_name.get("fwd5_lce", np.zeros(n, dtype=np.float64))
        + z_by_name.get("fwd6b_lce", np.zeros(n, dtype=np.float64))
    )
    z_e2e_avg = 0.5 * (
        z_by_name.get("e2e_v2", np.zeros(n, dtype=np.float64))
        + z_by_name.get("e2e_v10", np.zeros(n, dtype=np.float64))
    )
    phys_wf_su_nr = np.where(
        has_core_mask,
        _zscore_within_group(np.where(has_core_mask, z_su_nr, np.nan), qf_id, anchor_mask=is_db, sd_floor=sd_floor),
        0.0,
    )
    phys_wf_fwd = np.where(
        has_core_mask,
        _zscore_within_group(np.where(has_core_mask, z_fwd_avg, np.nan), qf_id, anchor_mask=is_db, sd_floor=sd_floor),
        0.0,
    )
    phys_wf_e2e = np.where(
        has_core_mask,
        _zscore_within_group(np.where(has_core_mask, z_e2e_avg, np.nan), qf_id, anchor_mask=is_db, sd_floor=sd_floor),
        0.0,
    )

    # Multi-engine agreement / worst-of-core physics (strictly per-row, ZERO cross-query batch dependence!)
    core_names = ("specuni_v29_norag", "fwd5_lce", "fwd6b_lce", "e2e_v2", "tc_v3_norag")
    core_zs = [z_by_name[nm] for nm in core_names if nm in z_by_name]
    core_fs = [fin_by_name[nm] for nm in core_names if nm in z_by_name]
    if len(core_zs) >= 2 and n > 0:
        mat = np.stack(core_zs, axis=1)  # (N, M)
        fmat = np.stack(core_fs, axis=1)
        cnt_raw = fmat.sum(axis=1)
        cnt = np.maximum(cnt_raw, 1)
        mean_c = np.where(fmat, mat, 0.0).sum(axis=1) / cnt
        var_c = np.where(fmat, (mat - mean_c[:, None]) ** 2, 0.0).sum(axis=1) / cnt
        phys_neg_std = np.where(has_core_mask & (cnt_raw >= 2), -np.sqrt(np.maximum(var_c, 0.0)), np.where(has_core_mask, 0.0, -1.5))
        mat_hi = np.where(fmat, mat, 1e9)
        phys_min3 = np.where(cnt_raw >= 1, mat_hi.min(axis=1), np.where(has_core_mask, phys_consensus, -2.5))
    else:
        phys_neg_std = np.zeros(n, dtype=np.float64)
        phys_min3 = phys_consensus.copy()

    # Bounded [0, 1] physical explained-intensity residual (scale-invariant, RAG-free, CE-invariant)
    expl_parts: list[np.ndarray] = []
    for ec in ("fwd5_explained", "fwd6_explained", "fwd45_expl", "fwd40_expl"):
        if ec in df.columns:
            ev = df[ec].cast(pl.Float64).to_numpy()
            expl_parts.append(np.where(np.isfinite(ev), np.clip(ev, 0.0, 1.0), np.nan))
    if expl_parts:
        em = np.stack(expl_parts, axis=1)
        has_e = np.isfinite(em).any(axis=1)
        fwd_expl_mean = np.where(has_e, np.nanmean(np.where(has_e[:, None], em, 0.0), axis=1), 0.0)
    else:
        fwd_expl_mean = np.zeros(n, dtype=np.float64)

    out = {
        "phys_consensus": phys_consensus,
        "phys_wf_z": phys_wf_z,
        "phys_wf_su_nr": phys_wf_su_nr,
        "phys_wf_fwd": phys_wf_fwd,
        "phys_wf_e2e": phys_wf_e2e,
        "phys_min3": phys_min3,
        "phys_neg_std": phys_neg_std,
        "has_core_phys": has_core_phys,
        "z_su_nr": z_su_nr,
        "z_su_fwd": z_by_name.get("specuni_fwd", np.zeros(n, dtype=np.float64)),
        "z_fwd5": z_by_name.get("fwd5_lce", np.zeros(n, dtype=np.float64)),
        "z_fwd6b": z_by_name.get("fwd6b_lce", np.zeros(n, dtype=np.float64)),
        "z_fwd45": z_by_name.get("fwd45", np.zeros(n, dtype=np.float64)),
        "z_fwd40_bilat": z_by_name.get("fwd40_bilat", np.zeros(n, dtype=np.float64)),
        "z_e2e_v2": z_by_name.get("e2e_v2", np.zeros(n, dtype=np.float64)),
        "z_e2e_v10": z_by_name.get("e2e_v10", np.zeros(n, dtype=np.float64)),
        "z_tc3_nr": z_by_name.get("tc_v3_norag", np.zeros(n, dtype=np.float64)),
        "z_tc_v7b": z_by_name.get("tc_v7b", np.zeros(n, dtype=np.float64)),
        "z_s1u_v5": z_by_name.get("s1u_v5", np.zeros(n, dtype=np.float64)),
        "fwd_expl_mean": fwd_expl_mean,
    }
    for spec in registry.engines:
        key = f"z_plugin_{spec.name}"
        if spec.name not in {e.name for e in DEFAULT_PHYSICS_ENGINES}:
            out[key] = z_by_name[spec.name]
    return out


# ---------------------------------------------------------------------------
# Stage 3: Calibrated Open-Support Exact-Key Posterior (`OpenSupportKeyPosterior`)
# ---------------------------------------------------------------------------


def build_native_feature_matrices(
    df: pl.DataFrame,
    registry: JudgeRegistry,
    *,
    c1_gate_thr: float = 0.35,
) -> dict[str, np.ndarray]:
    """Extract all 100% Zero-LightGBM features for DB, Non-DB, and Open-Support outside-slate models."""
    assert_zero_lgbm_columns(df.columns, context="build_native_feature_matrices")
    n = df.height
    qids = df["qid"].to_numpy().astype(np.int64)
    is_db = df["is_db"].fill_null(False).to_numpy().astype(np.bool_)
    is_edit = df["is_edit"].fill_null(False).to_numpy().astype(np.bool_) if "is_edit" in df.columns else np.zeros(n, dtype=np.bool_)
    is_written = df["is_written"].fill_null(False).to_numpy().astype(np.bool_) if "is_written" in df.columns else np.zeros(n, dtype=np.bool_)
    is_hyp = df["is_hyp"].fill_null(False).to_numpy().astype(np.bool_) if "is_hyp" in df.columns else np.zeros(n, dtype=np.bool_)
    if "is_nondb_source" in df.columns:
        is_nondb_source = df["is_nondb_source"].fill_null(False).to_numpy().astype(np.bool_) | is_edit | is_written | is_hyp | ~is_db
    else:
        is_nondb_source = is_edit | is_written | is_hyp | ~is_db
    # Strictly disjoint support partition: K_DB = is_db, K_nonDB_only = ~is_db.
    # A catalogue key rediscovered by a writer/edit stays in K_DB (boosted via is_multi_route, NEVER absent mass!).
    is_nondb = ~is_db

    phys = compute_common_scale_physics(df, registry)

    # (qid, formula) group id for within-formula relative analog & chemical prior
    if "formula" in df.columns:
        qf_keys = [f"{int(q)}|{str(f or '')}" for q, f in zip(qids.tolist(), df["formula"].to_list(), strict=True)]
        _, qf_id = np.unique(np.asarray(qf_keys, dtype=object), return_inverse=True)
    else:
        qf_id = qids

    def _f64(col: str, default: float = 0.0) -> np.ndarray:
        if col not in df.columns:
            return np.full(n, default, dtype=np.float64)
        arr = df[col].cast(pl.Float64).to_numpy()
        return np.where(np.isfinite(arr), arr, default)

    # FormulaHead features (ZERO f0_missing: relative to query best formula, cleanly bounded)
    fh_lp_raw = df["fh_logp"].cast(pl.Float64).to_numpy() if "fh_logp" in df.columns else np.full(n, np.nan)
    fh_prob = np.clip(_f64("fh_prob", 0.0), 0.0, 1.0)
    abs_ppm = np.clip(_f64("abs_ppm", 5.0), 0.0, 25.0)
    abs_ppm_pen = -abs_ppm / 10.0
    fh_rank = _f64("fh_rank", 99.0)
    is_fh_top1 = (fh_rank <= 1.5).astype(np.float64)

    fh_logp_rel = np.full(n, -4.0, dtype=np.float64)
    if n > 0:
        order = np.argsort(qids, kind="mergesort")
        q_ord = qids[order]
        beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0])
        end = np.r_[beg[1:], n]
        for b, e in zip(beg, end, strict=True):
            idx = order[b:e]
            seg = fh_lp_raw[idx]
            fin = np.isfinite(seg)
            fin_db = fin & is_db[idx]
            if fin_db.any():
                mx = float(np.max(seg[fin_db]))
                fh_logp_rel[idx] = np.where(fin, np.clip(seg - mx, -12.0, 0.0), -6.0)
            elif fin.any():
                mx = float(np.max(seg[fin]))
                fh_logp_rel[idx] = np.where(fin, np.clip(seg - mx, -12.0, 0.0), -6.0)

    # SpecEmbed-ANN v3 strictly V4+H2-clean analog-Tanimoto features (DB-anchored within-formula!)
    ana_lib_max = np.clip(_f64("ana_lib_max", 0.0), 0.0, 1.0)
    ana_lib_cos_tan = np.clip(_f64("ana_lib_cos_tan", 0.0), 0.0, 1.0)
    ana_uni_max = np.clip(_f64("ana_uni_max", 0.0), 0.0, 1.0)
    ana_lib_wf_z = _zscore_within_group(ana_lib_max, qf_id, anchor_mask=is_db, sd_floor=0.05)
    ana_uni_wf_z = _zscore_within_group(ana_uni_max, qf_id, anchor_mask=is_db, sd_floor=0.05)
    ana_phys_synergy = np.clip(ana_lib_max - 0.45, 0.0, 0.55) * np.clip(phys["phys_consensus"], -2.0, 4.0)

    # Calibrated chemical prior features (ZERO pc_sids; clean PubChem popularity separated from gated NP DB flags!)
    in_coc = _f64("in_coconut", 0.0)
    in_lot = _f64("in_lotus", 0.0)
    in_hmdb = _f64("in_hmdb", 0.0)
    in_chebi = _f64("in_chebi", 0.0)
    in_lipidmaps = _f64("in_lipidmaps", 0.0)
    in_npatlas = _f64("in_npatlas", 0.0)
    in_np_db = np.maximum(in_coc, in_lot)
    np_raw = df["np_likeness"].cast(pl.Float64).to_numpy() if "np_likeness" in df.columns else np.full(n, np.nan)
    has_np_like = np.isfinite(np_raw).astype(np.float64)
    np_like_fill = np.where(np.isfinite(np_raw), np.clip(np_raw, -5.0, 5.0), 0.0)
    log_pc_lit = np.log1p(np.maximum(_f64("pc_literature", 0.0), 0.0))
    log_pc_syn = np.log1p(np.maximum(_f64("pc_synonyms", 0.0), 0.0))
    log_pc_pat = np.log1p(np.maximum(_f64("pc_patents", 0.0), 0.0))
    n_curated = in_hmdb + in_chebi + in_lipidmaps + in_npatlas
    # Pure PyTorch Neural IsoDiff-v2 (ZERO LightGBM, DB-anchored per query)
    iso_col = next((c for c in ("isodiff_v2", "isodiff_score", "isodiff") if c in df.columns), None)
    iso_raw = df[iso_col].cast(pl.Float64).to_numpy() if iso_col is not None else np.full(n, np.nan)
    z_isodiff, _ = db_anchored_zscore_per_query(iso_raw, qids, is_db, sd_floor=0.25, missing_fill=0.0)
    # Strictly PubChem/curated popularity (DB-anchored within-formula -> 0.0 ULP invariant under writer appends!)
    raw_prior_proxy = 0.70 * log_pc_lit + 0.45 * log_pc_syn + 0.20 * log_pc_pat + 0.65 * n_curated
    prior_wf_z = _zscore_within_group(raw_prior_proxy, qf_id, anchor_mask=is_db, sd_floor=0.50)
    # Low-prior regime trust release: when a molecule is obscure (low PubChem prior), trust pure-physics more
    low_prior_ind = np.clip(1.0 - 0.25 * raw_prior_proxy, 0.0, 1.0)
    low_prior_x_phys = low_prior_ind * phys["phys_consensus"]

    # Top-of-slate smooth margins & interactions (100% DB-anchored, ZERO cohort drift, ZERO LightGBM)
    phys_gap_to_qmax = _gap_to_group_max(phys["phys_consensus"], qids, anchor_mask=is_db, clamp_lo=-8.0)
    phys_gap_to_fmax = _gap_to_group_max(phys["phys_consensus"], qf_id, anchor_mask=is_db, clamp_lo=-6.0)
    phys_top_hinge = np.minimum(0.0, phys_gap_to_qmax + 0.5)
    ana_lib_gap_to_qmax = _gap_to_group_max(ana_lib_max, qids, anchor_mask=is_db, clamp_lo=-1.0)
    prior_gap_to_qmax = _gap_to_group_max(raw_prior_proxy, qids, anchor_mask=is_db, clamp_lo=-8.0)
    phys_x_np = phys["phys_consensus"] * in_np_db
    phys_x_lit = phys["phys_consensus"] * np.clip(log_pc_lit, 0.0, 5.0)
    phys_x_fh = phys["phys_consensus"] * fh_prob

    # Independent C1BagGraphMatcher v4 exact-match confirmation + direct library spectral refutation
    c1_prob_raw = np.clip(_f64("c1_prob", 0.0), 0.0, 1.0)
    c1_active = c1_prob_raw >= float(c1_gate_thr)
    c1_prob_gated = np.where(c1_active, c1_prob_raw, 0.0)
    p_clip = np.clip(c1_prob_raw, 1e-4, 1.0 - 1e-4)
    thr_logit = math.log(max(c1_gate_thr, 1e-4) / max(1.0 - c1_gate_thr, 1e-4))
    c1_log_odds_gated = np.where(c1_active, np.log(p_clip / (1.0 - p_clip)) - thr_logit, 0.0)
    c1_high_conf = np.where(c1_prob_raw >= 0.70, c1_log_odds_gated, 0.0)
    in_lib = _f64("in_library", 0.0) > 0.5
    # Direct physical refutation: molecule HAS a reference spectrum in clean library_open_v2 yet query does NOT match it
    in_lib_not_c1 = (is_db & in_lib & (c1_prob_raw < 0.20)).astype(np.float64)

    # Pure PyTorch Neural Generative Writer likelihood (casmi.aligned c2: q, pmi, prior; ZERO LightGBM, DB-anchored)
    q_raw = df["q"].cast(pl.Float64).to_numpy() if "q" in df.columns else np.full(n, np.nan)
    pmi_raw = df["pmi"].cast(pl.Float64).to_numpy() if "pmi" in df.columns else np.full(n, np.nan)
    pri_raw = df["prior"].cast(pl.Float64).to_numpy() if "prior" in df.columns else np.full(n, np.nan)
    z_c2_q_raw, fin_c2_q = db_anchored_zscore_per_query(q_raw, qids, is_db, sd_floor=0.50, missing_fill=0.0)
    z_c2_pmi_raw, fin_c2_pmi = db_anchored_zscore_per_query(pmi_raw, qids, is_db, sd_floor=0.50, missing_fill=0.0)
    z_c2_prior, _ = db_anchored_zscore_per_query(pri_raw, qids, is_db, sd_floor=0.50, missing_fill=0.0)
    # Partial-coverage neutrality for blind Pass-2 / GC v3 written offers: if a candidate HAS core Stage-B
    # physics yet lacks c2 `q`/`pmi`, map missing `z_c2_q` smoothly to `0.65 * phys_consensus` (ZERO missing-c2 crush!).
    h_core_mask = phys["has_core_phys"] > 0.5
    p_cons = phys["phys_consensus"]
    z_c2_q = np.where(fin_c2_q, z_c2_q_raw, np.where(h_core_mask, 0.65 * p_cons, -1.5))
    z_c2_pmi = np.where(fin_c2_pmi, z_c2_pmi_raw, np.where(h_core_mask, 0.50 * p_cons, -1.5))
    c2_q_wf_z = _zscore_within_group(z_c2_q, qf_id, anchor_mask=is_db, sd_floor=0.25)
    c2_q_gap_to_qmax = _gap_to_group_max(np.where(fin_c2_q, z_c2_q, np.nan), qids, anchor_mask=is_db, clamp_lo=-6.0)
    c2_q_gap_to_qmax = np.where(fin_c2_q, c2_q_gap_to_qmax, 0.0)

    # Strictly DB-anchored, instrument-free query-level c2 reliability gate `c2_rel(S)` + query-level DB context
    # (0.0 ULP DB invariance under written appends!)
    c2_rel = np.full(n, 0.5, dtype=np.float64)
    q_db_in_lib_not_c1 = np.zeros(n, dtype=np.float64)
    q_c1_max = np.zeros(n, dtype=np.float64)
    q_db_best_su_nr = np.zeros(n, dtype=np.float64)
    q_db_best_fwd_expl = np.zeros(n, dtype=np.float64)
    q_db_phys_margin = np.zeros(n, dtype=np.float64)
    q_db_phys_entropy = np.zeros(n, dtype=np.float64)
    q_e2e_p_absent = np.full(n, 0.35, dtype=np.float64)

    e2e_p_abs_raw = df["e2e_p_absent"].cast(pl.Float64).to_numpy() if "e2e_p_absent" in df.columns else np.full(n, np.nan)
    raw_su_nr = df["specuni_norag"].cast(pl.Float64).to_numpy() if "specuni_norag" in df.columns else np.full(n, np.nan)
    raw_fwd5 = df["fwd5_lce_bilat"].cast(pl.Float64).to_numpy() if "fwd5_lce_bilat" in df.columns else np.full(n, np.nan)
    raw_fwd6 = df["fwd6_lce_bilat"].cast(pl.Float64).to_numpy() if "fwd6_lce_bilat" in df.columns else np.full(n, np.nan)

    if n > 0:
        ord_r = np.argsort(qids, kind="mergesort")
        qo_r = qids[ord_r]
        beg_r = np.flatnonzero(np.r_[True, np.diff(qo_r) != 0])
        end_r = np.r_[beg_r[1:], n]
        fwd_expl_arr = phys["fwd_expl_mean"]
        for b, e in zip(beg_r, end_r, strict=True):
            idx = ord_r[b:e]
            db_i = idx[is_db[idx]]
            if len(db_i) == 0:
                continue
            ok = fin_c2_q[db_i] & h_core_mask[db_i]
            if int(ok.sum()) >= 4 and float(np.std(p_cons[db_i][ok])) > 1e-6 and float(np.std(z_c2_q_raw[db_i][ok])) > 1e-6:
                corr = float(np.corrcoef(p_cons[db_i][ok], z_c2_q_raw[db_i][ok])[0, 1])
            else:
                corr = 0.0
            pf = pmi_raw[db_i]
            pf = pf[np.isfinite(pf)]
            qf = q_raw[db_i]
            qf = qf[np.isfinite(qf)]
            if len(pf) > 0:
                pmx = float(np.clip(np.max(pf), -10.0, 20.0))
                z_rel = 0.85 * (pmx - 4.3) + 3.0 * (corr - 0.18)
                c2_rel[idx] = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, z_rel))))
            else:
                c2_rel[idx] = 0.35

            # Query-level DB spectral fit context for non-DB novelty potential (strictly DB-anchored)
            pd = p_cons[db_i]
            p_ord = np.argsort(-pd, kind="stable")
            d1_p = int(db_i[p_ord[0]])
            p1 = float(pd[p_ord[0]])
            p2 = float(pd[p_ord[1]]) if len(p_ord) > 1 else p1 - 2.0
            ex_p = np.exp(np.clip(1.5 * (pd - p1), -30.0, 0.0))
            pr_p = ex_p / max(float(np.sum(ex_p)), 1e-12)
            ent_p = -float(np.sum(pr_p * np.log(np.maximum(pr_p, 1e-12))))
            su_fin = raw_su_nr[db_i]
            su_fin = su_fin[np.isfinite(su_fin)]
            pa_fin = e2e_p_abs_raw[db_i]
            pa_fin = pa_fin[np.isfinite(pa_fin)]

            q_db_in_lib_not_c1[idx] = float(in_lib_not_c1[d1_p])
            q_c1_max[idx] = float(np.max(c1_prob_raw[db_i]))
            q_db_best_su_nr[idx] = float(np.clip(np.max(su_fin), -10.0, 12.0)) / 5.0 if len(su_fin) > 0 else 0.0
            q_db_best_fwd_expl[idx] = float(np.max(fwd_expl_arr[db_i]))
            q_db_phys_margin[idx] = float(np.clip(p1 - p2, 0.0, 6.0))
            q_db_phys_entropy[idx] = float(np.clip(ent_p, 0.0, 5.0))
            q_e2e_p_absent[idx] = float(np.clip(np.mean(pa_fin), 0.0, 1.0)) if len(pa_fin) > 0 else 0.35

    c2_q_gated = c2_rel * z_c2_q
    c2_pmi_gated = c2_rel * z_c2_pmi
    c2_q_wf_gated = c2_rel * c2_q_wf_z
    c2_q_gap_gated = c2_rel * c2_q_gap_to_qmax
    phys_x_c2 = np.clip(p_cons, -2.0, 4.0) * np.clip(c2_q_gated, -2.0, 4.0) / 4.0
    in_np_db_gated = c2_rel * in_np_db
    in_coconut_gated = c2_rel * in_coc
    in_lotus_gated = c2_rel * in_lot
    in_npatlas_gated = c2_rel * in_npatlas

    # Multi-route canonical overlap (catalogue key rediscovered by a writer/edit) & pure neural writer score
    is_multi_route = (is_db & is_nondb_source).astype(np.float64)
    if "writer_score" in df.columns:
        w_raw = df["writer_score"].cast(pl.Float64).to_numpy()
    elif "sampled" in df.columns:
        w_raw = df["sampled"].cast(pl.Float64).to_numpy()
    else:
        w_raw = np.full(n, np.nan, dtype=np.float64)
    if "w_rank" in df.columns:
        wr = df["w_rank"].cast(pl.Float64).to_numpy()
        w_from_rk = np.where(np.isfinite(wr), -np.log1p(np.maximum(wr, 0.0)), np.nan)
        w_raw = np.where(np.isfinite(w_raw), w_raw, w_from_rk)
    writer_score_z, _ = db_anchored_zscore_per_query(w_raw, qids, is_nondb, sd_floor=0.25, missing_fill=0.0)

    db_f = is_db.astype(np.float64)
    nd_f = is_nondb.astype(np.float64)

    feat_map: dict[str, np.ndarray] = {
        **phys,
        "phys_gap_to_qmax": phys_gap_to_qmax,
        "phys_gap_to_fmax": phys_gap_to_fmax,
        "phys_top_hinge": phys_top_hinge,
        "c2_rel": c2_rel,
        "c2_q_gated": c2_q_gated,
        "c2_pmi_gated": c2_pmi_gated,
        "c2_q_wf_gated": c2_q_wf_gated,
        "c2_q_gap_gated": c2_q_gap_gated,
        "phys_x_c2": phys_x_c2,
        "z_isodiff": z_isodiff,
        "in_np_db_gated": in_np_db_gated,
        "in_coconut_gated": in_coconut_gated,
        "in_lotus_gated": in_lotus_gated,
        "in_npatlas_gated": in_npatlas_gated,
        "in_hmdb": in_hmdb,
        "in_chebi": in_chebi,
        "in_lipidmaps": in_lipidmaps,
        "in_npatlas": in_npatlas,
        "z_c2_q": z_c2_q,
        "z_c2_pmi": z_c2_pmi,
        "z_c2_prior": z_c2_prior,
        "c2_q_wf_z": c2_q_wf_z,
        "c2_q_gap_to_qmax": c2_q_gap_to_qmax,
        "fin_c2_q": fin_c2_q,
        "q_raw": q_raw,
        "raw_su_nr": raw_su_nr,
        "raw_fwd5": raw_fwd5,
        "raw_fwd6": raw_fwd6,
        "e2e_p_abs_raw": e2e_p_abs_raw,
        "fh_logp_rel": fh_logp_rel,
        "fh_prob": fh_prob,
        "abs_ppm_pen": abs_ppm_pen,
        "is_fh_top1": is_fh_top1,
        "ana_lib_max": ana_lib_max,
        "ana_lib_cos_tan": ana_lib_cos_tan,
        "ana_lib_gap_to_qmax": ana_lib_gap_to_qmax,
        "ana_lib_wf_z": ana_lib_wf_z,
        "ana_uni_max": ana_uni_max,
        "ana_uni_wf_z": ana_uni_wf_z,
        "ana_phys_synergy": ana_phys_synergy,
        "in_coconut": in_coc,
        "in_lotus": in_lot,
        "in_np_db": in_np_db,
        "np_likeness_fill": np_like_fill,
        "has_np_likeness": has_np_like,
        "log_pc_lit": log_pc_lit,
        "log_pc_syn": log_pc_syn,
        "log_pc_pat": log_pc_pat,
        "n_curated_dbs": n_curated,
        "prior_wf_z": prior_wf_z,
        "prior_gap_to_qmax": prior_gap_to_qmax,
        "low_prior_x_phys": low_prior_x_phys,
        "phys_x_np": phys_x_np,
        "phys_x_lit": phys_x_lit,
        "phys_x_fh": phys_x_fh,
        "c1_log_odds_gated": c1_log_odds_gated,
        "c1_prob_gated": c1_prob_gated,
        "c1_high_conf": c1_high_conf,
        "in_lib_not_c1": in_lib_not_c1,
        "is_multi_route": is_multi_route,
        # Strictly DB-masked features for the Unified Open-Support Softmax (0.0 on K_nonDB_only)
        "db_in_np_gated": db_f * in_np_db_gated,
        "db_in_np": db_f * in_np_db,
        "db_np_like": db_f * np_like_fill,
        "db_log_pc_lit": db_f * log_pc_lit,
        "db_log_pc_syn": db_f * log_pc_syn,
        "db_log_pc_pat": db_f * log_pc_pat,
        "db_n_curated": db_f * n_curated,
        "db_prior_wf_z": db_f * prior_wf_z,
        "db_low_prior_x_phys": db_f * low_prior_x_phys,
        "db_c1_log_odds": db_f * c1_log_odds_gated,
        "db_c1_prob": db_f * c1_prob_gated,
        "db_c1_high_conf": db_f * c1_high_conf,
        "db_in_lib_not_c1": db_f * in_lib_not_c1,
        "db_is_multi_route": db_f * is_multi_route,
        # Strictly Non-DB-masked features for the Unified Open-Support Softmax (0.0 on K_DB)
        "nd_bias": nd_f,
        "nd_phys_delta": nd_f * p_cons,
        "nd_e2e_p_absent": nd_f * q_e2e_p_absent,
        "nd_db_in_lib_not_c1": nd_f * q_db_in_lib_not_c1,
        "nd_c1_max": nd_f * q_c1_max,
        "nd_db_best_su_nr": nd_f * q_db_best_su_nr,
        "nd_db_best_fwd_expl": nd_f * q_db_best_fwd_expl,
        "nd_db_phys_margin": nd_f * q_db_phys_margin,
        "nd_db_phys_entropy": nd_f * q_db_phys_entropy,
        "nd_c2_prior": nd_f * z_c2_prior,
        "nd_np_like": nd_f * np_like_fill,
        "nd_ana_lib": nd_f * ana_lib_max,
        "nd_ana_uni": nd_f * ana_uni_max,
        "nd_writer_score": nd_f * writer_score_z,
        "is_edit_route": (is_edit | is_hyp).astype(np.float64),
        "is_written_route": is_written.astype(np.float64),
        "writer_score_z": writer_score_z,
        "c1_prob_raw": c1_prob_raw,
        "is_db": is_db,
        "is_nondb": is_nondb,
    }
    return feat_map


def _listwise_softmax_nll_grad(
    w: np.ndarray,
    X: np.ndarray,
    group_beg: np.ndarray,
    group_end: np.ndarray,
    pos_mask: np.ndarray,
    group_weights: np.ndarray,
    l2: float,
) -> tuple[float, np.ndarray]:
    """Board-weighted multi-positive listwise cross-entropy NLL and exact analytic gradient."""
    u = X @ w
    loss = 0.0
    grad = np.zeros_like(w)
    for gi in range(len(group_beg)):
        b = int(group_beg[gi])
        e = int(group_end[gi])
        gw = float(group_weights[gi])
        if gw <= 0.0 or e <= b:
            continue
        pm = pos_mask[b:e]
        if not pm.any():
            continue
        ug = u[b:e]
        mx = float(np.max(ug))
        ex = np.exp(ug - mx)
        z = float(np.sum(ex))
        p_all = ex / z
        # Positive mass (usually 1 canonical metric_key, safe for >=1)
        pos_ex = np.where(pm, ex, 0.0)
        z_pos = float(np.sum(pos_ex))
        loss -= gw * (math.log(max(z_pos, 1e-30)) - math.log(max(z, 1e-30)))
        p_pos = pos_ex / max(z_pos, 1e-30)
        diff = gw * (p_all - p_pos)
        grad += X[b:e].T @ diff
    loss += 0.5 * l2 * float(np.dot(w, w))
    grad += l2 * w
    return float(loss), grad


def _logistic_nll_grad(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    sample_w: np.ndarray,
    l2: float,
) -> tuple[float, np.ndarray]:
    w = theta[:-1]
    b = theta[-1]
    z = X @ w + b
    p = _sigmoid(z)
    # Numerically stable BCE
    pos_term = np.where(z >= 0.0, np.log1p(np.exp(-z)), -z + np.log1p(np.exp(z)))
    neg_term = np.where(z >= 0.0, z + np.log1p(np.exp(-z)), np.log1p(np.exp(z)))
    loss = float(np.sum(sample_w * (y * pos_term + (1.0 - y) * neg_term))) + 0.5 * l2 * float(np.dot(w, w))
    err = sample_w * (p - y)
    gw = X.T @ err + l2 * w
    gb = float(np.sum(err))
    return loss, np.append(gw, gb)


def _fit_temperature_1d(
    u: np.ndarray,
    group_beg: np.ndarray,
    group_end: np.ndarray,
    pos_mask: np.ndarray,
    group_weights: np.ndarray,
    *,
    tau_lo: float = 0.50,
    tau_hi: float = 2.50,
    prior_l2: float = 0.50,
) -> float:
    """Fit calibrated softmax temperature `tau` via 1D convex NLL with mild log-tau regularization."""
    if len(group_beg) == 0:
        return 1.0

    def _obj(log_tau_arr: np.ndarray) -> tuple[float, np.ndarray]:
        lt = float(log_tau_arr[0])
        inv_t = math.exp(-lt)
        loss = 0.0
        g_lt = 0.0
        for gi in range(len(group_beg)):
            b = int(group_beg[gi])
            e = int(group_end[gi])
            gw = float(group_weights[gi])
            if gw <= 0.0 or e <= b:
                continue
            pm = pos_mask[b:e]
            if not pm.any():
                continue
            ug = u[b:e]
            sg = ug * inv_t
            mx = float(np.max(sg))
            ex = np.exp(np.clip(sg - mx, -50.0, 0.0))
            z = float(np.sum(ex))
            p_all = ex / max(z, 1e-30)
            pos_ex = np.where(pm, ex, 0.0)
            z_pos = float(np.sum(pos_ex))
            p_pos = pos_ex / max(z_pos, 1e-30)
            loss -= gw * (math.log(max(z_pos, 1e-30)) - math.log(max(z, 1e-30)))
            # d(sg)/d(lt) = -sg
            g_lt += gw * float(np.dot(p_pos - p_all, sg))
        loss += 0.5 * prior_l2 * lt * lt
        g_lt += prior_l2 * lt
        return float(loss), np.array([g_lt], dtype=np.float64)

    res = minimize(
        _obj,
        np.array([0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(math.log(tau_lo), math.log(tau_hi))],
        options={"maxiter": 80},
    )
    return float(np.clip(math.exp(float(res.x[0])), tau_lo, tau_hi))


def _compute_query_state_matrices(
    qids: np.ndarray,
    u_db: np.ndarray,
    u_nd: np.ndarray,
    feat_map: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute per-query feature matrices `(uq, X_omi, X_abs, X_cov, aux)`.

    Invariance guarantees:
      - `X_omi` uses ONLY `K_DB` rows (`0.0 ULP` invariant under any non-DB appends).
      - `X_abs` compares Top-1 scored non-DB `h1` vs Top-1 DB `d1` using ONLY scored non-DB rows
        (`has_core_phys > 0.5`), so adding an unsupported/unscored writer changes `X_abs` by `0.0 ULP`.
      - All `c2` terms in `X_abs` are gated by `c2_rel(S)` so OOD H1 is never falsely alarmed as C3.
      - `X_cov` models `P(truth in K_nonDB | absent, S, K_nonDB)` purely from route-agnostic physics
        of scored non-DB candidates (`n_scored_nondb == 0 -> P_cov = 0.0`).
    """
    n = len(qids)
    order = np.argsort(qids, kind="mergesort")
    q_ord = qids[order]
    beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0]) if n > 0 else np.zeros(0, dtype=np.int64)
    end = np.r_[beg[1:], n] if n > 0 else np.zeros(0, dtype=np.int64)
    uq = q_ord[beg] if n > 0 else np.zeros(0, dtype=np.int64)
    nq = len(uq)

    is_db = feat_map["is_db"]
    is_nondb = feat_map["is_nondb"]
    is_edit = feat_map["is_edit_route"] > 0.5
    is_written = feat_map["is_written_route"] > 0.5
    h_core = feat_map["has_core_phys"] > 0.5
    phys = feat_map["phys_consensus"]
    z_su = feat_map["z_su_nr"]
    z_fwd = 0.5 * (feat_map["z_fwd5"] + feat_map["z_fwd6b"])
    z_e2e = feat_map["z_e2e_v2"]
    z_tc3 = feat_map["z_tc3_nr"]
    c2_rel = feat_map["c2_rel"]
    c2_qg = feat_map["c2_q_gated"]
    c2_pmig = feat_map["c2_pmi_gated"]
    q_raw = feat_map["q_raw"]
    raw_su = feat_map["raw_su_nr"]
    raw_f5 = feat_map["raw_fwd5"]
    raw_f6 = feat_map["raw_fwd6"]
    fwd_expl = feat_map["fwd_expl_mean"]
    ana_lib = feat_map["ana_lib_max"]
    fh_prob = feat_map["fh_prob"]
    fh_lp = feat_map["fh_logp_rel"]
    c1_raw = feat_map["c1_prob_raw"]
    e2e_pa = feat_map["e2e_p_abs_raw"]
    in_np_g = feat_map["in_np_db_gated"]
    log_lit = feat_map["log_pc_lit"]

    q_all: dict[str, np.ndarray] = {
        k: np.zeros(nq, dtype=np.float64)
        for k in set(OMITTED_QUERY_FEATURES) | set(ABSENT_QUERY_FEATURES) | set(COVERAGE_QUERY_FEATURES)
    }
    has_db = np.zeros(nq, dtype=np.bool_)
    has_nondb = np.zeros(nq, dtype=np.bool_)
    has_scored_nondb = np.zeros(nq, dtype=np.bool_)
    has_edits = np.zeros(nq, dtype=np.bool_)
    has_written = np.zeros(nq, dtype=np.bool_)

    for qi in range(nq):
        idx = order[int(beg[qi]) : int(end[qi])]
        m_db = is_db[idx]
        m_nd = is_nondb[idx]
        db_idx = idx[m_db]
        nd_idx = idx[m_nd]
        nd_sc_idx = idx[m_nd & h_core[idx]]
        has_db[qi] = len(db_idx) > 0
        has_nondb[qi] = len(nd_idx) > 0
        has_scored_nondb[qi] = len(nd_sc_idx) > 0
        has_edits[qi] = bool((is_edit[idx] & m_nd).any())
        has_written[qi] = bool((is_written[idx] & m_nd).any())

        q_all["log_n_db_keys"][qi] = math.log1p(len(db_idx))
        q_all["log_n_scored_nondb"][qi] = math.log1p(len(nd_sc_idx))

        d1 = -1
        db_p1 = 0.0
        rel_q = float(c2_rel[idx[0]]) if len(idx) > 0 else 0.5
        if len(db_idx) > 0:
            ud = u_db[db_idx]
            pd = phys[db_idx]
            d_ord = np.argsort(-ud, kind="stable")
            d1 = int(db_idx[d_ord[0]])
            u_m1 = float(ud[d_ord[0]])
            u_m2 = float(ud[d_ord[1]]) if len(d_ord) > 1 else u_m1 - 3.0
            p_ord = np.argsort(-pd, kind="stable")
            p_m1 = float(pd[p_ord[0]])
            p_m2 = float(pd[p_ord[1]]) if len(p_ord) > 1 else p_m1 - 2.0

            mx = float(np.max(ud))
            ex = np.exp(np.clip(ud - mx, -30.0, 0.0))
            pr = ex / max(float(np.sum(ex)), 1e-12)
            ent = -float(np.sum(pr * np.log(np.maximum(pr, 1e-12))))
            db_p1 = p_m1

            su_f = raw_su[db_idx]
            su_f = su_f[np.isfinite(su_f)]
            f5_f = raw_f5[db_idx]
            f5_f = f5_f[np.isfinite(f5_f)]
            f6_f = raw_f6[db_idx]
            f6_f = f6_f[np.isfinite(f6_f)]
            q_f = q_raw[db_idx]
            q_f = q_f[np.isfinite(q_f)]
            pa_f = e2e_pa[db_idx]
            pa_f = pa_f[np.isfinite(pa_f)]

            q_all["raw_db_best_su_nr"][qi] = float(np.clip(np.max(su_f), -10.0, 12.0)) / 5.0 if len(su_f) > 0 else 0.0
            q_all["raw_db_best_fwd5"][qi] = float(np.clip(np.max(f5_f), -10.0, 10.0)) / 5.0 if len(f5_f) > 0 else 0.0
            q_all["raw_db_best_fwd6"][qi] = float(np.clip(np.max(f6_f), -10.0, 10.0)) / 5.0 if len(f6_f) > 0 else 0.0
            q_all["raw_db_best_c2_q_gated"][qi] = (
                rel_q * float(np.clip(np.max(q_f), -60.0, 0.0)) / 20.0 if len(q_f) > 0 else 0.0
            )
            q_all["db_best_phys"][qi] = p_m1
            q_all["db_best_su_nr"][qi] = float(np.max(z_su[db_idx]))
            q_all["db_best_fwd_expl"][qi] = float(np.max(fwd_expl[db_idx]))
            q_all["db_best_ana_lib"][qi] = float(np.max(ana_lib[db_idx]))
            q_all["db_u1_margin"][qi] = float(np.clip(u_m1 - u_m2, 0.0, 10.0))
            q_all["db_phys_margin"][qi] = float(np.clip(p_m1 - p_m2, 0.0, 8.0))
            q_all["db_entropy"][qi] = float(np.clip(ent, 0.0, 6.0))
            q_all["c1_max_prob"][qi] = float(np.max(c1_raw[db_idx]))
            q_all["e2e_p_absent_fin"][qi] = float(np.clip(np.mean(pa_f), 0.0, 1.0)) if len(pa_f) > 0 else 0.35
            q_all["db_best_fh_prob"][qi] = float(fh_prob[d1])
            q_all["db_best_in_np_gated"][qi] = float(in_np_g[d1])
            q_all["db_best_log_lit"][qi] = float(np.clip(log_lit[d1], 0.0, 6.0))
            same_f = np.sum(np.abs(fh_lp[db_idx] - fh_lp[d1]) < 1e-4)
            q_all["n_db_same_formula_log"][qi] = math.log1p(float(same_f))

        if len(nd_sc_idx) > 0:
            un = u_nd[nd_sc_idx]
            n_ord = np.argsort(-un, kind="stable")
            h1 = int(nd_sc_idx[n_ord[0]])
            un1 = float(un[n_ord[0]])
            un2 = float(un[n_ord[1]]) if len(n_ord) > 1 else un1 - 3.0
            mx_n = float(np.max(un))
            ex_n = np.exp(np.clip(un - mx_n, -30.0, 0.0))
            pr_n = ex_n / max(float(np.sum(ex_n)), 1e-12)
            ent_n = float(np.clip(-np.sum(pr_n * np.log(np.maximum(pr_n, 1e-12))), 0.0, 6.0))

            nd_p_arr = phys[nd_sc_idx]
            nd_p1 = float(np.max(nd_p_arr))

            nd_su_raw_f = raw_su[nd_sc_idx]
            nd_su_raw_f = nd_su_raw_f[np.isfinite(nd_su_raw_f)]

            q_all["nd_best_phys"][qi] = float(np.clip(nd_p1, -4.0, 6.0))
            q_all["nd_best_su_nr_raw"][qi] = (
                float(np.clip(np.max(nd_su_raw_f), -10.0, 12.0)) / 5.0 if len(nd_su_raw_f) > 0 else 0.0
            )
            q_all["nd_best_fwd_expl"][qi] = float(np.max(fwd_expl[nd_sc_idx]))
            q_all["nondb_u1_margin"][qi] = float(np.clip(un1 - un2, 0.0, 10.0))
            q_all["nondb_entropy"][qi] = ent_n
            q_all["nondb_neg_entropy"][qi] = -ent_n
            q_all["raw_h1_c2_q_gated"][qi] = (
                rel_q * float(np.clip(q_raw[h1], -60.0, 0.0)) / 20.0 if np.isfinite(q_raw[h1]) else 0.0
            )

            if d1 >= 0:
                q_all["h1_vs_db_phys"][qi] = float(np.clip(phys[h1] - phys[d1], -6.0, 6.0))
                q_all["max_nd_vs_db_phys"][qi] = float(np.clip(nd_p1 - db_p1, -6.0, 6.0))
                q_all["h1_vs_db_su_nr"][qi] = float(np.clip(z_su[h1] - z_su[d1], -6.0, 6.0))
                q_all["h1_vs_db_fwd"][qi] = float(np.clip(z_fwd[h1] - z_fwd[d1], -6.0, 6.0))
                q_all["h1_vs_db_e2e_v2"][qi] = float(np.clip(z_e2e[h1] - z_e2e[d1], -6.0, 6.0))
                q_all["h1_vs_db_tc3"][qi] = float(np.clip(z_tc3[h1] - z_tc3[d1], -6.0, 6.0))
                q_all["h1_vs_db_fwd_expl"][qi] = float(np.clip(fwd_expl[h1] - fwd_expl[d1], -2.0, 2.0))
                q_all["h1_vs_db_c2_q_gated"][qi] = float(np.clip(c2_qg[h1] - c2_qg[d1], -6.0, 6.0))
                q_all["h1_vs_db_c2_pmi_gated"][qi] = float(np.clip(c2_pmig[h1] - c2_pmig[d1], -6.0, 6.0))
                q_all["h1_vs_db_ana_lib"][qi] = float(np.clip(ana_lib[h1] - ana_lib[d1], -1.0, 1.0))
                q_all["h1_vs_db_fh"][qi] = float(np.clip(fh_lp[h1] - fh_lp[d1], -8.0, 8.0))

    X_omi = np.column_stack([q_all[c] for c in OMITTED_QUERY_FEATURES]) if nq > 0 else np.zeros((0, len(OMITTED_QUERY_FEATURES)))
    X_abs = np.column_stack([q_all[c] for c in ABSENT_QUERY_FEATURES]) if nq > 0 else np.zeros((0, len(ABSENT_QUERY_FEATURES)))
    X_cov = np.column_stack([q_all[c] for c in COVERAGE_QUERY_FEATURES]) if nq > 0 else np.zeros((0, len(COVERAGE_QUERY_FEATURES)))
    aux = {
        "has_db": has_db,
        "has_nondb": has_nondb,
        "has_scored_nondb": has_scored_nondb,
        "has_edits": has_edits,
        "has_written": has_written,
        **q_all,
    }
    return uq, X_omi, X_abs, X_cov, aux


@dataclass(frozen=True)
class OpenSupportKeyPosterior:
    """Calibrated 4-State Bayesian Open-Support Exact-Key Posterior & Direct Top-25 Issuer (100% ZERO LightGBM).

    Exact generative decomposition summing strictly to `1.0`:
      - `P_in_db(S)           = (1 - P_absent(S)) * (1 - P_omitted(S))`  (0.0 when `K_DB` is empty)
      - `P_omitted_mass(S)    = (1 - P_absent(S)) * P_omitted(S)`        (1 - P_absent when `K_DB` is empty)
      - `P_absent_cov(S)      = P_absent(S) * P_cov(S, K_nonDB)`         (learned route-agnostic physics coverage!)
      - `P_absent_unwritten(S)= P_absent(S) * (1 - P_cov(S, K_nonDB))`
      - `P(k | S) = P_in_db(S) * softmax(u_db(k) / tau_db)` for `k in K_DB`
      - `P(k | S) = P_absent_cov(S) * softmax(u_nondb(k) / tau_nondb)` for `k in K_nonDB_only`
    """

    version: str = "specworld-native-zero-lgbm-v4-bayesian"
    db_feature_names: tuple[str, ...] = DB_POSTERIOR_FEATURES
    nondb_feature_names: tuple[str, ...] = NONDB_POSTERIOR_FEATURES
    bridge_feature_names: tuple[str, ...] = COVERAGE_QUERY_FEATURES
    absent_feature_names: tuple[str, ...] = ABSENT_QUERY_FEATURES
    omitted_feature_names: tuple[str, ...] = OMITTED_QUERY_FEATURES
    w_db: tuple[float, ...] = ()
    w_nondb: tuple[float, ...] = ()
    w_bridge: tuple[float, ...] = ()  # Learned logistic weights for evidence-calibrated P_cov(S, K_nonDB)
    b_cov: float = 0.0
    cov_mu: tuple[float, ...] = ()
    cov_sd: tuple[float, ...] = ()
    w_absent: tuple[float, ...] = ()
    b_absent: float = -0.5
    b_absent_empty: float = -0.5
    w_omitted: tuple[float, ...] = ()
    b_omitted: float = -3.0
    tau_db: float = 1.0
    tau_nondb: float = 1.0
    rho_cov_edit: float = 0.85
    rho_cov_written_only: float = 0.50
    c1_gate_thr: float = 0.35
    engines: tuple[PhysicsEngineSpec, ...] = DEFAULT_PHYSICS_ENGINES
    absent_mu: tuple[float, ...] = ()
    absent_sd: tuple[float, ...] = ()
    omitted_mu: tuple[float, ...] = ()
    omitted_sd: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["engines"] = [asdict(e) for e in self.engines]
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> OpenSupportKeyPosterior:
        engines = tuple(PhysicsEngineSpec(**e) for e in d["engines"])
        db_fn = tuple(d["db_feature_names"])
        nd_fn = tuple(d["nondb_feature_names"])
        br_fn = tuple(d.get("bridge_feature_names", COVERAGE_QUERY_FEATURES))
        ab_fn = tuple(d["absent_feature_names"])
        om_fn = tuple(d["omitted_feature_names"])
        w_db = tuple(float(x) for x in d["w_db"])
        w_nd = tuple(float(x) for x in d["w_nondb"])
        w_br = tuple(float(x) for x in d.get("w_bridge", [0.0] * len(br_fn)))
        cov_mu = tuple(float(x) for x in d.get("cov_mu", [0.0] * len(br_fn)))
        cov_sd = tuple(float(x) for x in d.get("cov_sd", [1.0] * len(br_fn)))
        w_ab = tuple(float(x) for x in d["w_absent"])
        ab_mu = tuple(float(x) for x in d["absent_mu"])
        ab_sd = tuple(float(x) for x in d["absent_sd"])
        w_om = tuple(float(x) for x in d["w_omitted"])
        om_mu = tuple(float(x) for x in d["omitted_mu"])
        om_sd = tuple(float(x) for x in d["omitted_sd"])
        tau_db = float(d["tau_db"])
        tau_nd = float(d["tau_nondb"])
        if len(w_db) != len(db_fn) or len(w_nd) != len(nd_fn):
            raise ValueError("Feature/weight length mismatch for w_db or w_nondb")
        if not (len(w_br) == len(br_fn) == len(cov_mu) == len(cov_sd)):
            raise ValueError("Feature/weight/scaler length mismatch for coverage head")
        if not (len(w_ab) == len(ab_fn) == len(ab_mu) == len(ab_sd)):
            raise ValueError("Feature/weight/scaler length mismatch for absent head")
        if not (len(w_om) == len(om_fn) == len(om_mu) == len(om_sd)):
            raise ValueError("Feature/weight/scaler length mismatch for omitted head")
        if any(s <= 0.0 or not math.isfinite(s) for s in (*cov_sd, *ab_sd, *om_sd)):
            raise ValueError("Non-positive or non-finite scaler std in serialized posterior")
        if tau_db <= 0.0 or tau_nd <= 0.0:
            raise ValueError("Temperatures tau_db and tau_nondb must be positive")
        return cls(
            version=str(d.get("version", "specworld-native-zero-lgbm-v4-bayesian")),
            db_feature_names=db_fn,
            nondb_feature_names=nd_fn,
            bridge_feature_names=br_fn,
            absent_feature_names=ab_fn,
            omitted_feature_names=om_fn,
            w_db=w_db,
            w_nondb=w_nd,
            w_bridge=w_br,
            b_cov=float(d.get("b_cov", 0.0)),
            cov_mu=cov_mu,
            cov_sd=cov_sd,
            w_absent=w_ab,
            b_absent=float(d["b_absent"]),
            b_absent_empty=float(d.get("b_absent_empty", d["b_absent"])),
            w_omitted=w_om,
            b_omitted=float(d["b_omitted"]),
            tau_db=tau_db,
            tau_nondb=tau_nd,
            rho_cov_edit=float(d["rho_cov_edit"]),
            rho_cov_written_only=float(d["rho_cov_written_only"]),
            c1_gate_thr=float(d["c1_gate_thr"]),
            engines=engines,
            absent_mu=ab_mu,
            absent_sd=ab_sd,
            omitted_mu=om_mu,
            omitted_sd=om_sd,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> OpenSupportKeyPosterior:
        return cls.from_dict(json.loads(check_unsealed(path).read_text()))

    @classmethod
    def fit(
        cls,
        tape_df: pl.DataFrame,
        truth_mask: np.ndarray,
        owner_qids: np.ndarray,
        owner_is_c3: np.ndarray,
        owner_weights: np.ndarray,
        *,
        registry: JudgeRegistry | None = None,
        l2_db: float = 2.5,
        l2_nondb: float = 2.0,
        l2_absent: float = 8.0,
        l2_omitted: float = 5.0,
        c1_gate_thr: float = 0.35,
        omit_aug_frac: float = 0.20,
        seed: int = 20261205,
        enforce_no_lightgbm: bool = True,
    ) -> OpenSupportKeyPosterior:
        """Fit calibrated 4-state Bayesian Open-Support Posterior strictly on training-fold queries."""
        if enforce_no_lightgbm:
            assert_no_lightgbm_loaded("OpenSupportKeyPosterior.fit")
        assert_zero_lgbm_columns(tape_df.columns, context="OpenSupportKeyPosterior.fit")
        reg = JudgeRegistry() if registry is None else registry
        feat_map = build_native_feature_matrices(tape_df, reg, c1_gate_thr=c1_gate_thr)

        qids = tape_df["qid"].to_numpy().astype(np.int64)
        is_db = feat_map["is_db"]
        is_nondb = feat_map["is_nondb"]
        t_mask = np.asarray(truth_mask, dtype=np.bool_)

        q_weight_map = {int(q): float(w) for q, w in zip(owner_qids.tolist(), owner_weights.tolist(), strict=True)}
        q_c3_map = {int(q): bool(c) for q, c in zip(owner_qids.tolist(), owner_is_c3.tolist(), strict=True)}

        # 1) Fit `w_db` and calibrated `tau_db` STRICTLY within K_DB on DB-present training queries
        X_db_full = np.column_stack([feat_map[c] for c in DB_POSTERIOR_FEATURES])
        db_idx = np.flatnonzero(is_db)
        q_db = qids[db_idx]
        ord_db = np.argsort(q_db, kind="mergesort")
        db_idx = db_idx[ord_db]
        q_db = q_db[ord_db]
        X_db = X_db_full[db_idx]
        pos_db = t_mask[db_idx]
        beg_db = np.flatnonzero(np.r_[True, np.diff(q_db) != 0]) if len(q_db) > 0 else np.zeros(0, dtype=np.int64)
        end_db = np.r_[beg_db[1:], len(q_db)] if len(q_db) > 0 else np.zeros(0, dtype=np.int64)
        gw_db = np.array(
            [0.0 if q_c3_map.get(int(q_db[b]), False) else q_weight_map.get(int(q_db[b]), 0.0) for b in beg_db],
            dtype=np.float64,
        )
        act_db = np.array(
            [bool(pos_db[b:e].any()) and gw_db[i] > 0.0 for i, (b, e) in enumerate(zip(beg_db, end_db, strict=True))]
        )

        db_bounds: list[tuple[float | None, float | None]] = []
        for nm in DB_POSTERIOR_FEATURES:
            if nm == "in_lib_not_c1":
                db_bounds.append((-3.0, 0.0))
            elif nm == "z_c2_prior":
                db_bounds.append((-0.50, 0.50))
            elif nm == "c2_q_gated":
                db_bounds.append((0.0, 2.50))
            elif nm in {"c2_pmi_gated", "c2_q_wf_gated"}:
                db_bounds.append((0.0, 1.25))
            elif nm == "z_c2_q":
                db_bounds.append((0.0, 0.45))
            elif nm == "in_np_db_gated":
                db_bounds.append((0.0, 1.00))
            elif nm == "in_np_db":
                db_bounds.append((0.0, 0.25))
            elif nm == "np_likeness_fill":
                db_bounds.append((0.0, 0.30))
            elif nm in {"log_pc_lit", "n_curated_dbs"}:
                db_bounds.append((0.0, 0.65))
            elif nm in {"log_pc_syn", "prior_wf_z"}:
                db_bounds.append((0.0, 0.90))
            elif nm == "low_prior_x_phys":
                db_bounds.append((0.0, 1.00))
            elif nm == "log_pc_pat":
                db_bounds.append((0.0, 0.30))
            elif nm == "has_core_phys":
                db_bounds.append((0.0, 3.0))
            elif nm == "is_multi_route":
                db_bounds.append((0.0, 1.5))
            else:
                db_bounds.append((0.0, None))

        if act_db.any():
            gw_db_n = np.where(act_db, gw_db / max(float(np.mean(gw_db[act_db])), 1e-12), 0.0)
            res_db = minimize(
                _listwise_softmax_nll_grad,
                np.zeros(X_db.shape[1], dtype=np.float64),
                args=(X_db, beg_db, end_db, pos_db, gw_db_n, float(l2_db)),
                jac=True,
                method="L-BFGS-B",
                bounds=db_bounds,
                options={"maxiter": 400},
            )
            w_db = res_db.x.astype(np.float64)
            tau_db = _fit_temperature_1d(X_db @ w_db, beg_db, end_db, pos_db, gw_db_n, tau_lo=0.55, tau_hi=2.0)
        else:
            w_db = np.zeros(X_db_full.shape[1], dtype=np.float64)
            tau_db = 1.0

        # 2) Fit `w_nondb` and calibrated `tau_nondb` STRICTLY within K_nonDB_only on C3 queries
        X_nd_full = np.column_stack([feat_map[c] for c in NONDB_POSTERIOR_FEATURES])
        nd_idx = np.flatnonzero(is_nondb)
        q_nd = qids[nd_idx]
        ord_nd = np.argsort(q_nd, kind="mergesort")
        nd_idx = nd_idx[ord_nd]
        q_nd = q_nd[ord_nd]
        X_nd = X_nd_full[nd_idx]
        pos_nd = t_mask[nd_idx]
        beg_nd = np.flatnonzero(np.r_[True, np.diff(q_nd) != 0]) if len(q_nd) > 0 else np.zeros(0, dtype=np.int64)
        end_nd = np.r_[beg_nd[1:], len(q_nd)] if len(q_nd) > 0 else np.zeros(0, dtype=np.int64)
        gw_nd = np.array(
            [q_weight_map.get(int(q_nd[b]), 0.0) if q_c3_map.get(int(q_nd[b]), False) else 0.0 for b in beg_nd],
            dtype=np.float64,
        )
        act_nd = np.array(
            [bool(pos_nd[b:e].any()) and gw_nd[i] > 0.0 for i, (b, e) in enumerate(zip(beg_nd, end_nd, strict=True))]
        )

        nd_bounds: list[tuple[float | None, float | None]] = []
        for nm in NONDB_POSTERIOR_FEATURES:
            if nm == "z_c2_prior":
                nd_bounds.append((-0.50, 1.20))
            elif nm == "np_likeness_fill":
                nd_bounds.append((0.0, 1.50))
            elif nm == "has_core_phys":
                nd_bounds.append((0.0, 3.0))
            else:
                nd_bounds.append((0.0, None))

        if act_nd.any():
            gw_nd_n = np.where(act_nd, gw_nd / max(float(np.mean(gw_nd[act_nd])), 1e-12), 0.0)
            res_nd = minimize(
                _listwise_softmax_nll_grad,
                np.zeros(X_nd.shape[1], dtype=np.float64),
                args=(X_nd, beg_nd, end_nd, pos_nd, gw_nd_n, float(l2_nondb)),
                jac=True,
                method="L-BFGS-B",
                bounds=nd_bounds,
                options={"maxiter": 350},
            )
            w_nondb = res_nd.x.astype(np.float64)
            tau_nondb = _fit_temperature_1d(
                X_nd @ w_nondb, beg_nd, end_nd, pos_nd, gw_nd_n, tau_lo=max(1.0, tau_db), tau_hi=2.5
            )
        else:
            w_nondb = np.zeros(X_nd_full.shape[1], dtype=np.float64)
            tau_nondb = max(1.0, tau_db)

        u_db = X_db_full @ w_db
        u_nondb = X_nd_full @ w_nondb

        # 3) Compute per-query matrices for P_omitted, P_absent, and P_cov
        uq, X_omi, X_abs, X_cov, aux = _compute_query_state_matrices(qids, u_db, u_nondb, feat_map)
        y_abs = np.array([1.0 if q_c3_map.get(int(q), False) else 0.0 for q in uq.tolist()], dtype=np.float64)
        qw = np.array([q_weight_map.get(int(q), 0.0) for q in uq.tolist()], dtype=np.float64)
        qw_valid = qw > 0.0
        qw_norm = np.where(qw_valid, qw / max(float(np.mean(qw[qw_valid])), 1e-12), 0.0)

        c3_prior_rate = (
            float(np.clip(np.sum(qw[qw_valid] * y_abs[qw_valid]) / max(float(np.sum(qw[qw_valid])), 1e-12), 0.05, 0.85))
            if qw_valid.any()
            else 0.35
        )
        b_absent_empty = float(math.log(c3_prior_rate / (1.0 - c3_prior_rate)))

        order_all = np.argsort(qids, kind="mergesort")
        q_ord = qids[order_all]
        beg_all = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0]) if len(q_ord) > 0 else np.zeros(0, dtype=np.int64)
        end_all = np.r_[beg_all[1:], len(q_ord)] if len(q_ord) > 0 else np.zeros(0, dtype=np.int64)

        db_has_truth: dict[int, bool] = {}
        nd_has_truth: dict[int, bool] = {}
        wri_has_truth: dict[int, bool] = {}
        is_wri_row = (feat_map["is_written_route"] > 0.5) & is_nondb
        for b, e in zip(beg_all, end_all, strict=True):
            idx = order_all[int(b) : int(e)]
            q_id = int(q_ord[int(b)])
            db_has_truth[q_id] = bool((t_mask[idx] & is_db[idx]).any())
            nd_has_truth[q_id] = bool((t_mask[idx] & is_nondb[idx]).any())
            wri_has_truth[q_id] = bool((t_mask[idx] & is_wri_row[idx]).any())

        # 3a) Fit calibrated `P_omitted(S, slate_DB)` via omitted-truth augmentation on DB-present queries
        rng = np.random.default_rng(seed)
        omi_X_rows: list[np.ndarray] = []
        omi_y_rows: list[float] = []
        omi_w_rows: list[float] = []
        for qi, q in enumerate(uq.tolist()):
            if not qw_valid[qi] or y_abs[qi] > 0.5 or not aux["has_db"][qi]:
                continue
            omi_X_rows.append(X_omi[qi])
            omi_y_rows.append(0.0 if db_has_truth.get(int(q), False) else 1.0)
            omi_w_rows.append(float(qw_norm[qi]))

        keep_non_truth = ~(is_db & t_mask)
        if omit_aug_frac > 0.0 and keep_non_truth.any():
            del_qids = [
                int(q)
                for qi, q in enumerate(uq.tolist())
                if qw_valid[qi] and y_abs[qi] < 0.5 and db_has_truth.get(int(q), False)
            ]
            if del_qids:
                n_del = max(1, int(round(len(del_qids) * omit_aug_frac)))
                chosen = set(rng.choice(del_qids, size=min(n_del, len(del_qids)), replace=False).tolist())
                # Recompute DB-anchored features & u_db cleanly on truth-deleted slates (exact inference parity!)
                row_sel = np.array(
                    [int(qids[i]) in chosen and not (bool(is_db[i]) and bool(t_mask[i])) for i in range(len(qids))],
                    dtype=np.bool_,
                )
                if row_sel.any():
                    sub_df = tape_df.filter(pl.Series(row_sel))
                    sub_fmap = build_native_feature_matrices(sub_df, reg, c1_gate_thr=c1_gate_thr)
                    sub_udb = np.column_stack([sub_fmap[c] for c in DB_POSTERIOR_FEATURES]) @ w_db
                    sub_und = np.column_stack([sub_fmap[c] for c in NONDB_POSTERIOR_FEATURES]) @ w_nondb
                    uq_d, X_omi_d, _, _, _ = _compute_query_state_matrices(
                        sub_df["qid"].to_numpy().astype(np.int64), sub_udb, sub_und, sub_fmap
                    )
                    for qi, q in enumerate(uq_d.tolist()):
                        if int(q) in chosen:
                            omi_X_rows.append(X_omi_d[qi])
                            omi_y_rows.append(1.0)
                            omi_w_rows.append(
                                float(q_weight_map.get(int(q), 0.0) / max(float(np.mean(qw[qw_valid])), 1e-12)) * 0.25
                            )

        if omi_X_rows and len(set(omi_y_rows)) >= 2:
            Xo = np.vstack(omi_X_rows)
            yo = np.asarray(omi_y_rows, dtype=np.float64)
            wo = np.asarray(omi_w_rows, dtype=np.float64)
            omi_mu = np.mean(Xo, axis=0)
            omi_sd = np.std(Xo, axis=0)
            omi_sd = np.where(omi_sd < 1e-6, 1.0, omi_sd)
            Xo_s = (Xo - omi_mu) / omi_sd
            res_omi = minimize(
                _logistic_nll_grad,
                np.zeros(Xo_s.shape[1] + 1, dtype=np.float64),
                args=(Xo_s, yo, wo, float(l2_omitted)),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 300},
            )
            w_omitted = res_omi.x[:-1].astype(np.float64)
            b_omitted = float(res_omi.x[-1])
        else:
            omi_mu = np.zeros(X_omi.shape[1], dtype=np.float64)
            omi_sd = np.ones(X_omi.shape[1], dtype=np.float64)
            w_omitted = np.zeros(X_omi.shape[1], dtype=np.float64)
            b_omitted = -3.0

        # 3b) Fit calibrated `P_absent(S, slate)` strictly on training queries with `has_db = True`!
        abs_m = qw_valid & aux["has_db"]
        if abs_m.any() and len(set(y_abs[abs_m].tolist())) >= 2:
            Xa = X_abs[abs_m]
            ya = y_abs[abs_m]
            wa = qw_norm[abs_m]
            abs_mu = np.mean(Xa, axis=0)
            abs_sd = np.std(Xa, axis=0)
            abs_sd = np.where(abs_sd < 1e-6, 1.0, abs_sd)
            Xa_s = (Xa - abs_mu) / abs_sd
            res_abs = minimize(
                _logistic_nll_grad,
                np.zeros(Xa_s.shape[1] + 1, dtype=np.float64),
                args=(Xa_s, ya, wa, float(l2_absent)),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 350},
            )
            w_absent = res_abs.x[:-1].astype(np.float64)
            b_absent = float(res_abs.x[-1])
        else:
            abs_mu = np.zeros(X_abs.shape[1], dtype=np.float64)
            abs_sd = np.ones(X_abs.shape[1], dtype=np.float64)
            w_absent = np.zeros(X_abs.shape[1], dtype=np.float64)
            b_absent = b_absent_empty

        # 3c) Empirically calibrate `rho_cov_edit` & `rho_cov_written_only` AND fit evidence-based `P_cov(S, K_nonDB)`!
        c3_edit_num = c3_edit_den = 0.0
        c3_wri_num = c3_wri_den = 0.0
        n_wri_c3 = 0
        cov_X_rows: list[np.ndarray] = []
        cov_y_rows: list[float] = []
        cov_w_rows: list[float] = []
        for qi, q in enumerate(uq.tolist()):
            if qw_valid[qi] and y_abs[qi] > 0.5 and aux["has_nondb"][qi]:
                has_nd_t = nd_has_truth.get(int(q), False)
                if aux["has_edits"][qi]:
                    c3_edit_den += float(qw[qi])
                    if has_nd_t:
                        c3_edit_num += float(qw[qi])
                if aux["has_written"][qi]:
                    c3_wri_den += float(qw[qi])
                    n_wri_c3 += 1
                    if wri_has_truth.get(int(q), False):
                        c3_wri_num += float(qw[qi])
                if aux["has_scored_nondb"][qi]:
                    cov_X_rows.append(X_cov[qi])
                    cov_y_rows.append(1.0 if has_nd_t else 0.0)
                    cov_w_rows.append(float(qw_norm[qi]))

        rho_cov_edit = float(np.clip(c3_edit_num / max(c3_edit_den, 1e-12), 0.25, 0.96)) if c3_edit_den > 0 else 0.80
        if c3_wri_den > 0:
            emp_wri = c3_wri_num / max(c3_wri_den, 1e-12)
            shr = min(1.0, n_wri_c3 / 10.0)
            rho_cov_written_only = float(np.clip(shr * emp_wri + (1.0 - shr) * rho_cov_edit, 0.15, 0.95))
        else:
            rho_cov_written_only = rho_cov_edit

        if len(cov_X_rows) >= 12 and len(set(cov_y_rows)) >= 2:
            Xc = np.vstack(cov_X_rows)
            yc = np.asarray(cov_y_rows, dtype=np.float64)
            wc = np.asarray(cov_w_rows, dtype=np.float64)
            cov_mu = np.mean(Xc, axis=0)
            cov_sd = np.std(Xc, axis=0)
            cov_sd = np.where(cov_sd < 1e-6, 1.0, cov_sd)
            Xc_s = (Xc - cov_mu) / cov_sd
            cov_bounds = [(0.0, 3.0) for _ in COVERAGE_QUERY_FEATURES] + [(-3.0, 4.0)]
            res_cov = minimize(
                _logistic_nll_grad,
                np.zeros(Xc_s.shape[1] + 1, dtype=np.float64),
                args=(Xc_s, yc, wc, 5.0),
                jac=True,
                method="L-BFGS-B",
                bounds=cov_bounds,
                options={"maxiter": 250},
            )
            w_cov = res_cov.x[:-1].astype(np.float64)
            b_cov = float(res_cov.x[-1])
        else:
            cov_mu = np.zeros(len(COVERAGE_QUERY_FEATURES), dtype=np.float64)
            cov_sd = np.ones(len(COVERAGE_QUERY_FEATURES), dtype=np.float64)
            w_cov = np.zeros(len(COVERAGE_QUERY_FEATURES), dtype=np.float64)
            b_cov = float(math.log(max(rho_cov_edit, 0.05) / max(1.0 - rho_cov_edit, 0.05)))

        return cls(
            w_db=tuple(float(x) for x in w_db),
            w_nondb=tuple(float(x) for x in w_nondb),
            w_bridge=tuple(float(x) for x in w_cov),
            b_cov=b_cov,
            cov_mu=tuple(float(x) for x in cov_mu),
            cov_sd=tuple(float(x) for x in cov_sd),
            w_absent=tuple(float(x) for x in w_absent),
            b_absent=b_absent,
            b_absent_empty=b_absent_empty,
            w_omitted=tuple(float(x) for x in w_omitted),
            b_omitted=float(b_omitted),
            tau_db=tau_db,
            tau_nondb=tau_nondb,
            rho_cov_edit=rho_cov_edit,
            rho_cov_written_only=rho_cov_written_only,
            c1_gate_thr=float(c1_gate_thr),
            engines=reg.engines,
            absent_mu=tuple(float(x) for x in abs_mu),
            absent_sd=tuple(float(x) for x in abs_sd),
            omitted_mu=tuple(float(x) for x in omi_mu),
            omitted_sd=tuple(float(x) for x in omi_sd),
        )

    def score_posterior(
        self,
        tape_df: pl.DataFrame,
        *,
        registry: JudgeRegistry | None = None,
        c3_prior_shift: float = 0.0,
        enforce_no_lightgbm: bool = True,
    ) -> tuple[np.ndarray, pl.DataFrame]:
        """Compute exact 4-state Bayesian Open-Support posterior `P(k = truth | S, slate)` for every canonical key.

        Guarantees:
          - Exact 4-state conservation: `p_in_db + p_omitted_mass + p_absent_cov + p_absent_unwritten == 1.0`.
          - Strict disjoint support: `sum(key_prob[is_db]) == p_in_db`, `sum(key_prob[~is_db]) == p_absent_cov`.
          - Exact `0.0 ULP` DB-score & posterior invariance when adding unsupported/unscored writers.
          - Empty DB slate (`has_db=False`): `p_in_db == 0.0` and `p_omitted_mass = 1 - p_absent > 0` cleanly separated.
        """
        if enforce_no_lightgbm:
            assert_no_lightgbm_loaded("OpenSupportKeyPosterior.score_posterior")
        assert_zero_lgbm_columns(tape_df.columns, context="OpenSupportKeyPosterior.score_posterior")
        reg = JudgeRegistry(self.engines) if registry is None else registry
        feat_map = build_native_feature_matrices(tape_df, reg, c1_gate_thr=self.c1_gate_thr)

        n = tape_df.height
        qids = tape_df["qid"].to_numpy().astype(np.int64)
        is_db = feat_map["is_db"]
        is_nondb = feat_map["is_nondb"]

        w_db = np.asarray(self.w_db, dtype=np.float64)
        w_nd = np.asarray(self.w_nondb, dtype=np.float64)
        u_db = np.column_stack([feat_map[c] for c in self.db_feature_names]) @ w_db
        u_nd = np.column_stack([feat_map[c] for c in self.nondb_feature_names]) @ w_nd

        # Activate any registered plug-in pure-physics judges (e.g. SpecUni v30, URA v2.1) directly at inference!
        default_names = {e.name for e in DEFAULT_PHYSICS_ENGINES}
        plugin_specs = [e for e in reg.engines if e.name not in default_names and f"z_plugin_{e.name}" in feat_map]
        if plugin_specs:
            core_phys_cols = {
                "phys_consensus", "z_su_nr", "z_su_fwd", "z_fwd5", "z_fwd6b",
                "z_fwd45", "z_fwd40_bilat", "z_e2e_v2", "z_e2e_v10", "z_tc3_nr", "z_tc_v7b",
            }
            db_phys_gain = max(
                0.5,
                sum(float(w) for c, w in zip(self.db_feature_names, self.w_db, strict=True) if c in core_phys_cols),
            )
            nd_phys_gain = max(
                0.5,
                sum(float(w) for c, w in zip(self.nondb_feature_names, self.w_nondb, strict=True) if c in core_phys_cols),
            )
            p_delta = np.zeros(n, dtype=np.float64)
            for ps in plugin_specs:
                p_delta += float(ps.weight) * feat_map[f"z_plugin_{ps.name}"]
            u_db = u_db + db_phys_gain * p_delta
            u_nd = u_nd + nd_phys_gain * p_delta

        uq, X_omi, X_abs, X_cov, aux = _compute_query_state_matrices(qids, u_db, u_nd, feat_map)
        omi_mu = np.asarray(self.omitted_mu, dtype=np.float64)
        omi_sd = np.asarray(self.omitted_sd, dtype=np.float64)
        abs_mu = np.asarray(self.absent_mu, dtype=np.float64)
        abs_sd = np.asarray(self.absent_sd, dtype=np.float64)
        cov_mu = np.asarray(self.cov_mu, dtype=np.float64)
        cov_sd = np.asarray(self.cov_sd, dtype=np.float64)

        p_omi_raw = np.clip(
            _sigmoid(((X_omi - omi_mu) / omi_sd) @ np.asarray(self.w_omitted, dtype=np.float64) + float(self.b_omitted)),
            1e-4,
            0.95,
        )
        p_abs_raw = np.clip(
            _sigmoid(
                ((X_abs - abs_mu) / abs_sd) @ np.asarray(self.w_absent, dtype=np.float64)
                + float(self.b_absent)
                + float(c3_prior_shift)
            ),
            1e-4,
            0.995,
        )
        p_abs_empty = float(
            np.clip(_sigmoid(np.array([float(self.b_absent_empty) + float(c3_prior_shift)]))[0], 1e-4, 0.995)
        )
        w_cov_arr = np.asarray(self.w_bridge, dtype=np.float64)
        use_cov_model = bool(np.any(np.abs(w_cov_arr) > 1e-9))
        p_cov_raw = np.clip(
            _sigmoid(((X_cov - cov_mu) / cov_sd) @ w_cov_arr + float(self.b_cov)),
            0.05,
            0.96,
        )
        rho_fallback = np.where(
            ~aux["has_nondb"],
            0.0,
            np.where(aux["has_edits"], float(self.rho_cov_edit), float(self.rho_cov_written_only)),
        )

        nq = len(uq)
        key_prob = np.zeros(n, dtype=np.float64)
        p_in_db = np.zeros(nq, dtype=np.float64)
        p_omitted_mass = np.zeros(nq, dtype=np.float64)
        p_absent_cov = np.zeros(nq, dtype=np.float64)
        p_absent_unwritten = np.zeros(nq, dtype=np.float64)
        p_abs = np.zeros(nq, dtype=np.float64)
        p_omi = np.zeros(nq, dtype=np.float64)

        order = np.argsort(qids, kind="mergesort")
        q_ord = qids[order]
        beg = np.flatnonzero(np.r_[True, np.diff(q_ord) != 0]) if n > 0 else np.zeros(0, dtype=np.int64)
        end = np.r_[beg[1:], n] if n > 0 else np.zeros(0, dtype=np.int64)

        for qi in range(nq):
            idx = order[int(beg[qi]) : int(end[qi])]
            db_i = idx[is_db[idx]]
            nd_i = idx[is_nondb[idx]]
            h_db = len(db_i) > 0
            h_nd = len(nd_i) > 0
            h_sc_nd = bool(aux["has_scored_nondb"][qi])

            pa = float(p_abs_raw[qi]) if h_db else p_abs_empty
            po = float(p_omi_raw[qi]) if h_db else 1.0
            if not h_sc_nd:
                rc = 0.0
            elif h_db and use_cov_model:
                rc = float(p_cov_raw[qi])
            else:
                rc = float(rho_fallback[qi])

            p_abs[qi] = pa
            p_omi[qi] = po
            p_in_db[qi] = (1.0 - pa) * (1.0 - po) if h_db else 0.0
            p_omitted_mass[qi] = (1.0 - pa) * po if h_db else (1.0 - pa)
            p_absent_cov[qi] = pa * rc if h_nd else 0.0
            p_absent_unwritten[qi] = pa * (1.0 - rc) if h_nd else pa

            if h_db:
                ud = u_db[db_i] / max(float(self.tau_db), 1e-4)
                mx_d = float(np.max(ud))
                ex_d = np.exp(np.clip(ud - mx_d, -40.0, 0.0))
                key_prob[db_i] = p_in_db[qi] * (ex_d / max(float(np.sum(ex_d)), 1e-30))
            if h_nd and p_absent_cov[qi] > 0.0:
                un = u_nd[nd_i] / max(float(self.tau_nondb), 1e-4)
                mx_n = float(np.max(un))
                ex_n = np.exp(np.clip(un - mx_n, -40.0, 0.0))
                key_prob[nd_i] = p_absent_cov[qi] * (ex_n / max(float(np.sum(ex_n)), 1e-30))

        q_states = pl.DataFrame(
            {
                "qid": uq,
                "p_in_db": p_in_db,
                "p_omitted_mass": p_omitted_mass,
                "p_absent_cov": p_absent_cov,
                "p_absent_unwritten": p_absent_unwritten,
                "p_absent": p_abs,
                "p_omitted": p_omi,
                "has_db": aux["has_db"],
                "has_nondb": aux["has_nondb"],
            }
        )
        return key_prob, q_states

    def issue_top25(
        self,
        tape: ProposalTape,
        *,
        registry: JudgeRegistry | None = None,
        k: int = 25,
        c3_prior_shift: float = 0.0,
        enforce_no_lightgbm: bool = True,
    ) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray]:
        """Direct canonical-key Top-25 issuance sorted strictly by `P(k = truth | S, slate)`."""
        key_prob, q_states = self.score_posterior(
            tape.rows, registry=registry, c3_prior_shift=c3_prior_shift, enforce_no_lightgbm=enforce_no_lightgbm
        )
        # Fail-closed NaN check
        if not bool(np.all(np.isfinite(key_prob))):
            raise ValueError("Non-finite posterior probabilities detected in OpenSupportKeyPosterior.issue_top25")

        scored = tape.rows.select("qid", "metric_key", "smiles").with_columns(
            pl.Series("__prob", key_prob, dtype=pl.Float64)
        ).sort(["qid", "__prob", "metric_key"], descending=[False, True, False], nulls_last=True)

        qids_out: list[int] = []
        smiles_out: list[list[str]] = []
        for (qid,), grp in scored.group_by("qid", maintain_order=True):
            seen: set[str] = set()
            picked: list[str] = []
            for mk, sm in zip(grp["metric_key"].to_list(), grp["smiles"].to_list(), strict=True):
                if not mk or not sm or mk in seen:
                    continue
                seen.add(mk)
                picked.append(sm)
                if len(picked) == k:
                    break
            qids_out.append(int(qid))
            smiles_out.append(picked)
        issued = (
            pl.DataFrame({"qid": qids_out, "smiles": smiles_out}, schema={"qid": pl.Int64, "smiles": pl.List(pl.String)})
            if qids_out
            else pl.DataFrame(schema={"qid": pl.Int64, "smiles": pl.List(pl.String)})
        )
        return issued, q_states, key_prob


def _average_standardized_linear(
    ws: Sequence[Sequence[float]],
    bs: Sequence[float],
    mus: Sequence[Sequence[float]],
    sds: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], float, tuple[float, ...], tuple[float, ...]]:
    """Exact affine average of standardized linear logits: mean_k(w_k @ (x - mu_k)/sd_k + b_k)."""
    w_effs = []
    b_effs = []
    for w, b, mu, sd in zip(ws, bs, mus, sds, strict=True):
        w_a = np.asarray(w, dtype=np.float64)
        mu_a = np.asarray(mu, dtype=np.float64)
        sd_a = np.asarray(sd, dtype=np.float64)
        we = w_a / sd_a
        be = float(b) - float(np.dot(we, mu_a))
        w_effs.append(we)
        b_effs.append(be)
    we_avg = np.mean(w_effs, axis=0)
    be_avg = float(np.mean(b_effs))
    mu_avg = np.mean([np.asarray(m, dtype=np.float64) for m in mus], axis=0)
    sd_avg = np.mean([np.asarray(s, dtype=np.float64) for s in sds], axis=0)
    sd_avg = np.where(sd_avg < 1e-6, 1.0, sd_avg)
    w_out = we_avg * sd_avg
    b_out = be_avg + float(np.dot(we_avg, mu_avg))
    return (
        tuple(float(x) for x in w_out),
        float(b_out),
        tuple(float(x) for x in mu_avg),
        tuple(float(x) for x in sd_avg),
    )


def average_posteriors(models: Sequence[OpenSupportKeyPosterior]) -> OpenSupportKeyPosterior:
    """Exact affine average of fold-fitted `OpenSupportKeyPosterior` logits into one deployment artifact."""
    if not models:
        raise ValueError("Cannot average empty model sequence")
    m0 = models[0]
    for m in models[1:]:
        if (
            m.db_feature_names != m0.db_feature_names
            or m.nondb_feature_names != m0.nondb_feature_names
            or m.bridge_feature_names != m0.bridge_feature_names
            or m.absent_feature_names != m0.absent_feature_names
            or m.omitted_feature_names != m0.omitted_feature_names
            or m.c1_gate_thr != m0.c1_gate_thr
        ):
            raise ValueError("Cannot average OpenSupportKeyPosterior models with mismatched schemas or c1_gate_thr")

    tau_db_avg = float(math.exp(float(np.mean([math.log(max(m.tau_db, 1e-4)) for m in models]))))
    tau_nd_avg = float(math.exp(float(np.mean([math.log(max(m.tau_nondb, 1e-4)) for m in models]))))
    w_db_eff = np.mean([np.asarray(m.w_db, dtype=np.float64) / max(float(m.tau_db), 1e-4) for m in models], axis=0)
    w_nd_eff = np.mean([np.asarray(m.w_nondb, dtype=np.float64) / max(float(m.tau_nondb), 1e-4) for m in models], axis=0)

    w_cov, b_cov, cov_mu, cov_sd = _average_standardized_linear(
        [m.w_bridge for m in models], [m.b_cov for m in models], [m.cov_mu for m in models], [m.cov_sd for m in models]
    )
    w_abs, b_abs, abs_mu, abs_sd = _average_standardized_linear(
        [m.w_absent for m in models], [m.b_absent for m in models], [m.absent_mu for m in models], [m.absent_sd for m in models]
    )
    w_omi, b_omi, omi_mu, omi_sd = _average_standardized_linear(
        [m.w_omitted for m in models], [m.b_omitted for m in models], [m.omitted_mu for m in models], [m.omitted_sd for m in models]
    )
    return replace(
        m0,
        w_db=tuple(float(x) for x in (w_db_eff * tau_db_avg)),
        w_nondb=tuple(float(x) for x in (w_nd_eff * tau_nd_avg)),
        w_bridge=w_cov,
        b_cov=b_cov,
        cov_mu=cov_mu,
        cov_sd=cov_sd,
        w_absent=w_abs,
        b_absent=b_abs,
        b_absent_empty=float(np.mean([m.b_absent_empty for m in models])),
        w_omitted=w_omi,
        b_omitted=b_omi,
        tau_db=tau_db_avg,
        tau_nondb=tau_nd_avg,
        rho_cov_edit=float(np.mean([m.rho_cov_edit for m in models])),
        rho_cov_written_only=float(np.mean([m.rho_cov_written_only for m in models])),
        absent_mu=abs_mu,
        absent_sd=abs_sd,
        omitted_mu=omi_mu,
        omitted_sd=omi_sd,
    )


def score_pure_physics_swapguard(
    right_df: pl.DataFrame,
    perm_df: pl.DataFrame,
    registry: JudgeRegistry,
    *,
    w_db_phys: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate strictly candidate-symmetric pure-physics judge scores on SwapGuard `(right, perm)` tables."""
    r_p = compute_common_scale_physics(right_df, registry)
    p_p = compute_common_scale_physics(perm_df, registry)
    if w_db_phys is None:
        return r_p["phys_consensus"], p_p["phys_consensus"]
    r_sc = np.zeros(right_df.height, dtype=np.float64)
    p_sc = np.zeros(perm_df.height, dtype=np.float64)
    for k, w in w_db_phys.items():
        if k in r_p and k in p_p:
            r_sc += float(w) * r_p[k]
            p_sc += float(w) * p_p[k]
    return r_sc, p_sc
