"""`v10-Native` / `v11`: Zero-LightGBM, 100%-Coverage Stage-2 Serving Engine & Clean Meta-Calibrator.

Replaces legacy Stage-2 LightGBM (`s2`), legacy `e0` (`E2E-v10.2` + `TreeCross-v7b`),
and standalone `Forward-v4/v5` with unified FP16 `SpecUni` (`SEv2-406k` + `C1PeakFormer v3`
readout & Head-4 `p_absent`) over 100.0% of the channel-balanced unique `metric_key` candidate
union, optional 100%-coverage orthogonal physics (`E2E-TTA`, `TreeCross-v2` formula-local,
`Forward-v4.0b`), and `v11` head-decomposed / context-gated / OOF Plackett-Luce meta-consensus
feeding the calibrated `p_absent` cross-channel 25-slot allocator.
"""

from casmi.v10_native.formula_v11 import (
    FormulaHeadV11Config,
    build_rescued_slate_from_fh,
    run_v11_formula_head_and_rescue,
)
from casmi.v10_native.meta_v11 import (
    V11_DEFAULT_B4_CONFIG,
    V11_DEFAULT_PL_META_5M_CONFIG,
    V11_DEFAULT_PL_META_6M_CONFIG,
    V11_FLAGSHIP_SPECUNI_5M_CKPTS,
    V11_FLAGSHIP_SPECUNI_6M_CKPTS,
    MonotoneGBDTMetaRanker,
    PlackettLuceMetaRanker,
    V11HeadDecompConfig,
    V11LinearConfig,
    extract_v11_meta_features,
    fuse_v11_head_decomp_consensus,
    fuse_v11_hybrid_consensus,
    fuse_v11_linear_consensus,
)
from casmi.v10_native.serve import (
    DEFAULT_SPECUNI_CKPTS,
    DEFAULT_TCV2_CKPT,
    LEGACY_FORBIDDEN_SCORE_COLS,
    V10NativeConfig,
    V10NativeDecisionParams,
    allocate_v10_native_slots,
    fuse_v10_or_v11_consensus,
    pack_v10_native_candidates,
    sanitize_v10_slots,
    score_v10_native_specuni,
    select_v10_native_slate,
    serve_v10_native,
)

__all__ = [
    "DEFAULT_SPECUNI_CKPTS",
    "DEFAULT_TCV2_CKPT",
    "FormulaHeadV11Config",
    "LEGACY_FORBIDDEN_SCORE_COLS",
    "V10NativeConfig",
    "V10NativeDecisionParams",
    "V11_DEFAULT_B4_CONFIG",
    "V11_DEFAULT_PL_META_5M_CONFIG",
    "V11_DEFAULT_PL_META_6M_CONFIG",
    "V11_FLAGSHIP_SPECUNI_5M_CKPTS",
    "V11_FLAGSHIP_SPECUNI_6M_CKPTS",
    "V11HeadDecompConfig",
    "V11LinearConfig",
    "MonotoneGBDTMetaRanker",
    "PlackettLuceMetaRanker",
    "allocate_v10_native_slots",
    "build_rescued_slate_from_fh",
    "extract_v11_meta_features",
    "fuse_v10_or_v11_consensus",
    "fuse_v11_head_decomp_consensus",
    "fuse_v11_hybrid_consensus",
    "fuse_v11_linear_consensus",
    "pack_v10_native_candidates",
    "run_v11_formula_head_and_rescue",
    "sanitize_v10_slots",
    "score_v10_native_specuni",
    "select_v10_native_slate",
    "serve_v10_native",
]
