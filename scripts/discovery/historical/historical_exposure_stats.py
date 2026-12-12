"""Paired, fixed-roster attribution of historical exposure sensitivity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process

ROOT = Path("data/tmp/historical_exposure_20261211")
SHA = "06e12c1992355c9eef0780d87e976a42fa0fc50c10fd335e7c6a35e650a2641e"
ARMS = ("v32", "v13_raw_window", "v13_oracle", "v13_c2off_raw")
DIFFS = {"raw": (1, 0), "oracle": (2, 0), "c2off": (3, 0), "raw_minus_c2off": (1, 3)}


def touched_families(groups, touched):
    return np.isin(groups, groups[touched])


def exposure_masks(d):
    def any_hit(*cols):
        return np.logical_or.reduce([d[k].to_numpy() > 0 for k in cols])

    prior = any_hit("trunk_prior_draws", "branch_prior_draws")
    synth = any_hit("trunk_synth_draws", "branch_synth_draws")
    raw = any_hit(*(f"{k}_{s}_draws_raw" for k in ("trunk", "branch") for s in ("prior", "synth")))
    measured = any_hit("c2_scan", "c2_mirror", "c2_measured_member", "v13_measured_pool", "v13_f0_pool")
    eligible13 = any_hit("c2_prior_rows", "aprime_prior_rows") | measured
    eligible32 = any_hit(
        "v32_real_pool",
        "v32_distill_pool",
        "v32_e_pool",
        "v32_e_alias_pool",
        "v32_panel_crossfold",
        "v32_extra_crossfold",
    )
    bad_db = d["masked_c3"].to_numpy() & any_hit("v13_db_candidate", "v32_db_candidate")
    require(not ((prior | synth) & ~eligible13).any(), "A-prime draw outside covering pool")
    require(not (raw & ~(prior | synth)).any(), "raw hits omitted")
    return {
        "aprime_selected": prior | synth,
        "aprime_selected_raw_keys": raw,
        "aprime_prior": prior,
        "aprime_synth": synth,
        "aprime_both": prior & synth,
        "aprime_added_alias": (prior | synth) & ~raw,
        "c2_added_unsampled_aprime": any_hit("c2_appended_eval") & ~(prior | synth),
        "v13_measured": measured,
        "v13_possible": eligible13,
        "v32_possible": eligible32,
        "masked_db": bad_db,
        "common_selected": prior | synth | measured | eligible32 | bad_db,
        "common_possible": eligible13 | eligible32 | bad_db,
        "common_upper": eligible13 | eligible32 | bad_db | any_hit("v32_real_upper", "v32_distill_upper"),
        "writer_only": d["v13_writer_only"].to_numpy().astype(bool),
    }


class Paired:
    """One family draw shared by every model, population, and exclusion."""

    def __init__(self, groups, masked, values, draws=8192):
        self.values = values
        require(
            values.shape == (len(groups), len(ARMS)) and len(groups) == len(masked),
            "different grade and family rosters",
        )
        require(np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1, "invalid RR")
        self.masked = masked
        require(masked.dtype == bool and masked.any() and (~masked).any(), "missing primary class")
        self.weight = np.where(masked, 0.15 / masked.sum(), 0.85 / (~masked).sum())
        self.g, self.index = np.unique(groups, return_inverse=True)
        n = len(self.g)
        self.boot = (
            np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
        )

    def _means(self, mask):
        n = int(mask.sum())
        k = int(len(np.unique(self.index[mask])))
        if not n:
            return {"owners": 0, "families": 0, "scores": None}, None
        by = np.zeros((len(self.g), self.values.shape[1] + 1))
        np.add.at(by, self.index[mask], np.c_[np.ones(n), self.values[mask]])
        sums = np.vstack([by.sum(axis=0), self.boot @ by])
        means = np.divide(
            sums[:, 1:], sums[:, :1], out=np.full_like(sums[:, 1:], np.nan), where=sums[:, :1] > 0
        )
        return {"owners": n, "families": k, **self._summarize(means)}, means

    @staticmethod
    def _summarize(means):
        valid = np.isfinite(means).all(axis=1)
        result = {}
        for name, (i, j) in DIFFS.items():
            delta = means[:, i] - means[:, j]
            result[name] = {
                "difference": float(delta[0]),
                "ci": np.quantile(delta[1:], [0.025, 0.975]).tolist() if valid.all() else None,
            }
        return {
            "scores": dict(zip(ARMS, means[0].tolist(), strict=True)),
            "contrasts": result,
            "empty_bootstraps": int((~valid).sum()),
        }

    def grade(self, keep):
        members, m = self._means(keep & ~self.masked)
        masked, x = self._means(keep & self.masked)
        exact = self._summarize(0.85 * m + 0.15 * x) if x is not None and m is not None else None
        return {"members": members, "masked": masked, "mixed": exact}

    def contribution(self, touched):
        values = (self.values * (touched * self.weight)[:, None]).sum(axis=0)
        return {
            "credit": dict(zip(ARMS, values.tolist(), strict=True)),
            "contrast": {name: float(values[i] - values[j]) for name, (i, j) in DIFFS.items()},
        }


def evaluate(panel):
    groups = panel["merged_family"].to_numpy()
    masked = panel["masked_c3"].to_numpy()
    grades = Paired(groups, masked, panel.select(ARMS).to_numpy())
    masks = exposure_masks(panel)
    counts = {}
    for name in panel.columns[panel.columns.index("alias_count") :]:
        if name in ARMS or name == "v32_panel_fold":
            continue
        values = panel[name].to_numpy()
        counts[name] = [
            int(np.sum(values[c] > 0)) if not name.endswith("_expected") else float(np.sum(values[c]))
            for c in (~masked, masked)
        ]
    for name, val in masks.items():
        counts[name] = [int((val & ~masked).sum()), int((val & masked).sum())]
    comparisons = {"all": grades.grade(np.ones(len(groups), bool))}
    for key in (
        "aprime_selected",
        "v32_possible",
        "v13_possible",
        "common_selected",
        "common_possible",
        "common_upper",
        "masked_db",
    ):
        comparisons[f"without_{key}"] = grades.grade(~masks[key])
        comparisons[f"without_family_{key}"] = grades.grade(~touched_families(groups, masks[key]))
    for key in ("aprime_selected", "aprime_both", "c2_added_unsampled_aprime", "writer_only"):
        comparisons[key] = grades.grade(masks[key])
    # Exposed and unexposed contributions always use the original denominators.
    contributions = {k: grades.contribution(v) for k, v in masks.items()}
    return {
        "ledger": SHA,
        "selection_eligible": False,
        "scope": "Writer and upstream exposure only. See decision.json for downstream training overlap.",
        "count_order": ["members", "masked"],
        "counts": counts,
        "comparisons": comparisons,
        "contributions": contributions,
        "masked_writer_only_exposed": {
            k: int((masked & masks["writer_only"] & v).sum()) for k, v in masks.items()
        },
    }


def main():
    panel = pl.read_parquet(checked(ROOT / "ledger.parquet", SHA))
    report = evaluate(panel)
    report["usage"] = process()
    (ROOT / "comparisons.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        "counts",
        {k: v for k, v in report["counts"].items() if "expected" not in k and not k.endswith("_raw")},
    )
    print("masked writer exposures", {k: v for k, v in report["masked_writer_only_exposed"].items() if v})
    for key, comp in report["comparisons"].items():

        def stat(label, comp=comp):
            c = comp[label]
            if c is None or c["scores"] is None:
                return "absent"
            summary = c["contrasts"]["raw"]
            conf = summary["ci"]
            return f"{c.get('owners', 0)} {summary['difference']:+.5f}" + (
                f" [{conf[0]:+.5f},{conf[1]:+.5f}]" if conf else " [n/a]"
            )

        print(key, stat("members"), stat("masked"), stat("mixed"))
    print(report["usage"])


if __name__ == "__main__":
    main()
