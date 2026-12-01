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

__all__ = [
    "DEFAULT_SPECUNI_CKPTS",
    "LEGACY_FORBIDDEN_SCORE_COLS",
    "V10NativeConfig",
    "V10NativeDecisionParams",
    "allocate_v10_native_slots",
    "pack_v10_native_candidates",
    "sanitize_v10_slots",
    "score_v10_native_specuni",
    "select_v10_native_slate",
    "serve_v10_native",
]
