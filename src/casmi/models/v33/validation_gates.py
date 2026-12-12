"""Model validation shared by v33 joint training and checkpoint staging."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

_RELEASE_MAXIMA = {"k_grad_max_auroc": 0.52, "swap_max_auroc": 0.52, "rival_bias_max_nats": 0.15}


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


def _bounded(value: Any, upper: float, *, signed: bool = False) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and 0 <= (abs(value) if signed else value) <= upper
    )


def _positive_count(value: Any) -> bool:
    return type(value) is int and value > 0


def _release_failures(report: Mapping[str, Any], args: Mapping[str, Any] | None) -> list[str]:
    """Check actual evidence independently of the trainer's configurable verdicts."""
    failures = []

    def valid_limit(name: str, recorded: Any) -> bool:
        # Swap AUROCs and rival bias are rounded in the report. A relaxed run
        # can round down to the standard boundary, even if it exceeded it.
        cap = _RELEASE_MAXIMA[name]
        if not _bounded(recorded, cap):
            return False
        return args is None or (_bounded(args.get(name), cap) and args[name] == recorded)

    probe = report["k_grad_probe_auc"]
    bf16 = probe.get("bf16_tested")
    max_probe = probe.get("max_auroc_threshold")
    relative = probe.get("pre_sub_max_rel_limit")
    absolute = probe.get("pre_sub_max_abs_limit")
    if args is not None:
        # Outside-target bags may have no issued truth. Require real scored
        # examples without pinning release to the size of one development set.
        full = report["eval"]["full_total"]
        if not (
            _positive_count(full.get("n_bags"))
            and _positive_count(full.get("n_scored"))
            and full["n_scored"] <= full["n_bags"]
            and _bounded(full.get("mrr25"), 1.0)
        ):
            failures.append("empty or invalid evaluation")
    if not (
        valid_limit("k_grad_max_auroc", max_probe)
        and probe.get("passed") is True
        and _bounded(probe.get("probe_auroc"), max_probe)
        and type(bf16) is bool
        and _bounded(probe.get("max_abs_diff"), 1e-4 if bf16 else 0.0)
        and (
            args is None
            or (
                probe.get("train_mode_tested") is True
                and probe.get("per_key_diff")
                and all(_bounded(d, probe["max_abs_diff"]) for d in probe["per_key_diff"].values())
            )
        )
        and _bounded(probe.get("hybrid_max_abs_diff"), 0.0)
        and probe.get("pre_sub_passed") is True
        and _bounded(relative, 0.05 if bf16 else 1e-3)
        and _bounded(probe.get("pre_sub_max_rel_diff"), relative)
        and (
            # Prior diagnostic exports may omit the absolute-error fields.
            (args is None and absolute is None and "pre_sub_max_abs_diff" not in probe)
            or (
                _bounded(absolute, 1e-2 if bf16 else 1e-4)
                # BF16 uses relative error here, FP32 also enforces absolute error.
                and _bounded(probe.get("pre_sub_max_abs_diff"), math.inf if bf16 else absolute)
            )
        )
    ):
        failures.append("k_grad_numerics_parity/leak outside release limits")

    swap = report["joint_sf_swap"]
    max_swap = swap.get("max_auroc_threshold")
    if not (
        valid_limit("swap_max_auroc", max_swap)
        and swap.get("passed") is True
        and (
            args is None
            or (_positive_count(swap.get("n_matched_bags")) and _positive_count(swap.get("n_pairs")))
        )
        and all(
            head.get("passed") is True
            and _positive_count(head.get("same_formula_n_pairs"))
            and (args is None or head.get("n_pairs") == swap["n_pairs"] >= head["same_formula_n_pairs"])
            and all(
                _bounded(head.get(key), max_swap)
                for key in ("overall_auroc", "per_bag_auroc", "same_formula_auroc")
            )
            for head in (swap["ll_phys"], swap["ll_total"])
        )
    ):
        failures.append("joint_sf_swap vacuous or outside release limits")

    bias = report["train_truth_rival_bias"]
    max_bias = bias.get("max_bias_threshold_nats")
    if not (
        valid_limit("rival_bias_max_nats", max_bias)
        and bias.get("passed") is True
        and _positive_count(bias.get("n_compared_bags"))
        and (
            args is None
            or (_positive_count(bias.get("n_seen_rivals")) and _positive_count(bias.get("n_unseen_rivals")))
        )
        and _bounded(bias.get("mean_bag_bias_nats"), max_bias, signed=True)
    ):
        failures.append("train_truth_rival_bias vacuous or outside release limits")
    return failures


def _gate_failures(row: Mapping[str, Any], args: Mapping[str, Any] | None) -> list[str]:
    report = row.get("val")
    if not isinstance(report, Mapping):
        return ["missing validation report"]
    try:
        _, failures = check_all_validation_gates(report)
        if not failures:
            failures = _release_failures(report, args)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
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
    if not isinstance(args, Mapping) or _RELEASE_MAXIMA.keys().isdisjoint(args):
        args = None
    if (
        args is None
        and not _has_verdict(ckpt)
        and not (isinstance(history, list) and any(_has_verdict(row) for row in history))
    ):
        return None
    if "history" not in ckpt:
        return _gate_failures(ckpt, args)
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
    failures = _gate_failures(final, args)
    if _has_verdict(ckpt):
        failures.extend(_gate_failures(ckpt, args))
    return failures
