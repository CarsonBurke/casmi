"""Bind declared-only precursor retrieval to the observed serving run."""

from __future__ import annotations


def check_physics(precursor_physics: str | None, *, disabled: bool = False) -> None:
    if precursor_physics is not None:
        from casmi.retrieval.precursor_hypotheses import OBSERVED_ION_POLICY

        if precursor_physics != OBSERVED_ION_POLICY or disabled:
            raise ValueError("Invalid or disabled alternative precursor physics policy")


def check_precursor_policy(
    disabled: bool,
    policy: dict | None,
    report: dict,
    *,
    precursor_physics: str | None = None,
) -> None:
    """Legacy products default to enabled. Declared-only needs positive evidence."""
    if (
        type(disabled) is not bool
        or (policy is not None and policy.get("disable_alt_hyps", False) is not disabled)
        or report.get("disable_alt_hyps", False) is not disabled
    ):
        raise ValueError("Different alternative precursor policy")
    check_physics(precursor_physics, disabled=disabled)
    if any(
        obj.get("precursor_physics") != precursor_physics
        or ("precursor_physics" in obj) != (precursor_physics is not None)
        for obj in (report, policy) if obj is not None
    ):
        raise ValueError("Different precursor physics policy")
    count = report.get("n_alt_pass1")
    if (disabled or precursor_physics is not None or count is not None) and (type(count) is not int or count < 0 or (disabled and count != 0)):
        raise ValueError("Invalid alternative precursor count before Pass-1")


def is_alternative(candidate: dict) -> bool:
    return (
        bool(candidate.get("is_alt_precursor_hyp"))
        or (candidate.get("precursor_hyp_type") or "declared") != "declared"
    )
