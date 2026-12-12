from __future__ import annotations

from collections.abc import Iterable

FORBIDDEN_FEATURE_TOKENS: tuple[str, ...] = ("pc_sid", "pc_sids")


def assert_no_forbidden_features(columns: Iterable[str], *, context: str = "input") -> None:
    bad = sorted(
        col for col in columns
        if any(tok in col.lower() for tok in FORBIDDEN_FEATURE_TOKENS)
    )
    if bad:
        raise ValueError(f"forbidden pc_sids column(s) detected in {context}: {bad}")


__all__ = ["FORBIDDEN_FEATURE_TOKENS", "assert_no_forbidden_features"]
