"""`v10-Native`: Zero-LightGBM, 100%-Coverage Stage-2 Serving Engine.

Replaces legacy Stage-2 LightGBM (`s2`), legacy `e0` (`E2E-v10.2` + `TreeCross-v7b`),
and standalone `Forward-v4/v5` with one unified FP16 `SpecUni` pass (including
`SpecUni-C1-Unified v3` readout & Head-4 `p_absent`) over 100.0% of the channel-balanced
top-`K` (`K=64`) unique `metric_key` candidate union (DB shortlist + guided edits + C3
writer hypotheses), followed by a low-DOF, shift-invariant posterior + calibrated
`p_absent` cross-channel 25-slot allocator.
"""

from casmi.v10_native.serve import (
    DEFAULT_SPECUNI_CKPTS,
    LEGACY_FORBIDDEN_SCORE_COLS,
    V10NativeConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    pack_v10_native_candidates,
    sanitize_v10_slots,
    score_v10_native_specuni,
    select_v10_native_slate,
    serve_v10_native,
)
from casmi.v10_native.specgen_serve import (
    DEFAULT_SPECGEN_V4_CKPT,
    DEFAULT_SPECGEN_V4_DONOR_STORE,
    BlindFormulaPlanConfig,
    BlindFormulaTarget,
    C3GateConfig,
    SpecGenServeConfig,
    decode_specgen_v4_blind,
    inject_c3_gated_written,
    load_specgen_v4_bundle,
    merge_c3_pass2_scores,
    plan_blind_formula_targets,
    project_kaggle_2xt4_minutes,
    retrieve_specgen_v4_donors_blind,
    select_c3_gate_queries,
)

__all__ = [
    "BlindFormulaPlanConfig",
    "BlindFormulaTarget",
    "C3GateConfig",
    "DEFAULT_SPECGEN_V4_CKPT",
    "DEFAULT_SPECGEN_V4_DONOR_STORE",
    "DEFAULT_SPECUNI_CKPTS",
    "LEGACY_FORBIDDEN_SCORE_COLS",
    "SpecGenServeConfig",
    "V10NativeConfig",
    "V10NativeDecisionParams",
    "allocate_v10_native_slots",
    "decode_specgen_v4_blind",
    "inject_c3_gated_written",
    "load_specgen_v4_bundle",
    "merge_c3_pass2_scores",
    "pack_v10_native_candidates",
    "plan_blind_formula_targets",
    "project_kaggle_2xt4_minutes",
    "retrieve_specgen_v4_donors_blind",
    "sanitize_v10_slots",
    "score_v10_native_specuni",
    "select_c3_gate_queries",
    "select_v10_native_slate",
    "serve_v10_native",
]
