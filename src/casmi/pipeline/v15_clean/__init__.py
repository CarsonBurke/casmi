"""Clean 5-Engine Equal-Evidence Flagship (`v15-clean-5eng`) live serving package.

Combines:
  - Engine 1: Forward-v6b-v2-AliasClean (`ema_best.pt`)
  - Engine 2: SpecUni v33-AliasClean (`ema_stage2a.pt`, `cap120k + chunk_k=24` + intact Top-32 duel)
  - Engine 3: SpecDelta v2 (`best.pt`) + SpecEmbed-v3 open-library analog retrieval
  - Engine 4: E2E-v10.2 + E2E-v2 Equal-Evidence (`max_scans=16`, `coalesce_sawri`)
  - Engine 5: C1BagGraphMatcher v5 (`bag_graph_v5/best.pt`) against pinned `library_open_v2`
  - Aux:      Stage1-Unified v5 (`s1u_v5`) + FormulaHead (`fh_logp`, `fh_prob`, `fh_rank`, `abs_ppm`)
  - Issuer:   UnifiedExactKeyIssuer v3.2 (`v32_5eng_coalesce_sawri`)

ZERO NIST, ZERO third-party weights, ZERO `s2`/`pc_sids`/`in_library`, ZERO sealed `H2` access.
"""

from __future__ import annotations

from casmi.v15_clean.serve import (
    FORBIDDEN_V15_COLS,
    PINNED_V15_CHECKPOINT_SHA256,
    V15ServingConfig,
    assert_no_forbidden_v15_cols,
    issue_v15_top25_and_submission,
    prepare_v15_stagea_slate,
    score_v15_shard_live,
    sha256_file,
    verify_v15_checkpoint_provenance,
)

__all__ = [
    "FORBIDDEN_V15_COLS",
    "PINNED_V15_CHECKPOINT_SHA256",
    "V15ServingConfig",
    "assert_no_forbidden_v15_cols",
    "issue_v15_top25_and_submission",
    "prepare_v15_stagea_slate",
    "score_v15_shard_live",
    "sha256_file",
    "verify_v15_checkpoint_provenance",
]
