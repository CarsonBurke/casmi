"""Model validation shared by v33 joint training and checkpoint staging."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def check_all_validation_gates(val_report: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Verify ALL mandatory validation gates passed and are non-vacuous for a joint checkpoint."""
    failures: list[str] = []

    kg = val_report.get("k_grad_probe_auc") or {}
    if kg.get("status") != "ok" or not bool(kg.get("passed", False)):
        failures.append(
            f"k_grad_numerics_parity/leak(status={kg.get('status')}, max_abs={kg.get('max_abs_diff')}, "
            f"hyb={kg.get('hybrid_max_abs_diff')}, pre_sub={kg.get('pre_sub_max_abs_diff')}, auroc={kg.get('probe_auroc')})"
        )
    elif (
        float(kg.get("max_abs_diff", 1.0)) > (1e-4 if bool(kg.get("bf16_tested", False)) else 0.0)
        or float(kg.get("hybrid_max_abs_diff", 1.0)) != 0.0
        or not bool(kg.get("pre_sub_passed", False))
    ):
        failures.append(
            f"k_grad_numerics_parity_strict(max_abs={kg.get('max_abs_diff')}, hyb={kg.get('hybrid_max_abs_diff')}, "
            f"pre_sub_passed={kg.get('pre_sub_passed')})"
        )

    sw = val_report.get("joint_sf_swap") or {}
    sw_phys = sw.get("ll_phys") or {}
    sw_tot = sw.get("ll_total") or {}
    if (
        sw.get("status") != "ok"
        or not bool(sw.get("passed", False))
        or sw_phys.get("status") != "ok"
        or not bool(sw_phys.get("passed", False))
        or sw_tot.get("status") != "ok"
        or not bool(sw_tot.get("passed", False))
    ):
        failures.append(
            f"joint_sf_swap(status={sw.get('status')}, ll_phys_auc={sw_phys.get('same_formula_auroc')}, "
            f"ll_total_auc={sw_tot.get('same_formula_auroc')})"
        )

    rb = val_report.get("train_truth_rival_bias") or {}
    if rb.get("status") != "ok" or not bool(rb.get("passed", False)):
        failures.append(
            f"train_truth_rival_bias(status={rb.get('status')}, mean_bias={rb.get('mean_bag_bias_nats')}, "
            f"n_bags={rb.get('n_compared_bags')})"
        )

    return (len(failures) == 0), failures


def _has_verdict(row: Any) -> bool:
    if not isinstance(row, Mapping):
        return False
    report = row.get("val")
    return (
        "gates_passed" in row
        or "failed_gates" in row
        or (isinstance(report, Mapping) and "k_grad_probe_auc" in report)
    )


def _gate_failures(row: Mapping[str, Any]) -> list[str]:
    report = row.get("val")
    if not isinstance(report, Mapping):
        return ["missing validation report"]
    try:
        _, failures = check_all_validation_gates(report)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return ["malformed validation report"]
    if not failures and (row.get("gates_passed") is not True or row.get("failed_gates") != []):
        return ["missing or inconsistent validation verdict"]
    return failures


def checkpoint_gate_failures(ckpt: Mapping[str, Any]) -> list[str] | None:
    """Read best.pt or the exact final epoch of last.pt, regardless of filename.

    None preserves the contract of older exports and Forward initializers without
    joint gate evidence. A joint trainer payload with skipped validation fails.
    """
    args = ckpt.get("training_args")
    history = ckpt.get("history")
    known_trainer = (
        isinstance(args, Mapping)
        and {"k_grad_max_auroc", "swap_max_auroc", "rival_bias_max_nats"} <= args.keys()
    )
    if (
        not known_trainer
        and not _has_verdict(ckpt)
        and not (isinstance(history, list) and any(_has_verdict(row) for row in history))
    ):
        return None
    if "history" not in ckpt:
        return _gate_failures(ckpt)
    if not isinstance(history, list) or not history or not isinstance(history[-1], Mapping):
        return ["missing final validation record"]
    final = history[-1]
    if (
        final.get("epoch") != ckpt.get("epoch")
        or final.get("steps") != ckpt.get("step")
        or ckpt.get("epoch") is None
        or ckpt.get("step") is None
    ):
        return ["final validation epoch or step differs from checkpoint"]
    failures = _gate_failures(final)
    if _has_verdict(ckpt):
        failures.extend(_gate_failures(ckpt))
    return failures
