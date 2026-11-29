"""v8-unify: Exact-issuance final cross-channel decision layer over v7-fix + new physics engines.

Replaces v7-fix's blind ``z(s2) + 2*z(c2_q)`` within-formula straitjacket and rigid ``slot_fill``
member/hypothesis channel wall with a low-DOF, query-calibrated final decision layer that reads:
  - v7-fix legacy features (held-fold ``s2``, decomposed ``c2_pmi`` & ``c2_prior``, ``f0``, ``a``),
  - clean physics consensus (``E2E v10.2``, ``TreeCross-v7b``, ``Forward-v4.0/4.4/4.5`` + ``bilat_log``,
    ``Writer V5``), and
  - drop-in plugin score parquets (``Forward-TTA``, ``IonizeBayes``, ``Forward-v5``, ``SpecDuel``).

Hard invariants enforced everywhere:
  - Strict zero ``pc_sids`` runtime check on all inputs, features, and plugin tables.
  - Strict H2 seal enforcement via ``casmi.specworld.data.check_unsealed``.
  - Exact literal top-25 distinct ``metric_key`` issuance matching v7-fix bit-for-bit at baseline.
"""

from __future__ import annotations

from collections.abc import Iterable

FORBIDDEN_FEATURE_TOKENS: tuple[str, ...] = ("pc_sid", "pc_sids")


def assert_no_forbidden_features(columns: Iterable[str], *, context: str = "input") -> None:
    """Refuse any feature or input column derived from disallowed ``pc_sids``."""
    bad = sorted(
        col for col in columns
        if any(tok in col.lower() for tok in FORBIDDEN_FEATURE_TOKENS)
    )
    if bad:
        raise ValueError(f"forbidden pc_sids column(s) detected in {context}: {bad}")


__all__ = ["FORBIDDEN_FEATURE_TOKENS", "assert_no_forbidden_features"]
