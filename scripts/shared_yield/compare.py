"""Compare frozen relative-yield diagnostics at identical inference support."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from casmi import receipt
from scripts.iso_unified.evaluate import paired
from scripts.shared_yield.diagnose import KEY, score_wins

PAIR = ("pair_id", "cohort", "panel", "bag_id", "qid", "family_component",
        "truth_row", "truth_ik14", "rival_row", "rival_ik14")
ARMS = ("yield_margin", "tight_yield_margin", "truth_kl", "rival_kl", "sqrt_yield_margin",
        "shared_signal_mass_margin", "shared_gate_delta", "outside_native_margin")


def sealed(root, marker, key, file):
    path = root / file
    if marker[key] != receipt.file_digest(path):
        raise ValueError(f"sealed diagnostic output changed: {path}")
    return path


def compare(parent, child, replay_parent, replay_child):
    scopes = []
    for root in (replay_parent, replay_child):
        stamp = root / "replay.json"
        scopes.append((root, json.loads(stamp.read_text())))
    left, right = (manifest for _, manifest in scopes)
    if (left["checkpoint"] != right["pair_checkpoint"] or left["fit_guard"] != right["fit_guard"]
            or left["panels"].keys() != right["panels"].keys()):
        raise ValueError("treatment does not bind the frozen parent panel scope")
    checks = {}
    noise_drift = {}
    for panel, before in left["panels"].items():
        after = right["panels"][panel]
        if before["stage"] != after["stage"] or before["peak_sidecar"] != after["peak_sidecar"]:
            raise ValueError(f"{panel}: treatment staged physical inputs changed")
        frames = []
        for root, release in scopes:
            item = release["panels"][panel]["outputs"]["peaks"]
            path = sealed(root, item, "digest", item["file"])
            frames.append(pl.read_parquet(path).select(
                *KEY, "peak_ordinal", "mz", "weight_sqrt", "noise_logit",
                pl.col("log_signal").is_finite().alias("native_support"),
                pl.col("tight_log_signal").is_finite().alias("tight_support"),
            ))
        a, b = frames
        if not a.drop("noise_logit").equals(b.drop("noise_logit")):
            raise ValueError(f"{panel}: retained peaks or support changed")
        noise_drift[panel] = (a["noise_logit"] - b["noise_logit"]).abs().max()
        if noise_drift[panel] > 1e-5:
            raise ValueError(f"{panel}: frozen observation-only gate changed")
        checks[panel] = len(a)

    reports = [json.loads((root / "report.json").read_text()) for root in (parent, child)]
    for (root, _), report in zip(scopes, reports, strict=True):
        if receipt.file_digest(root / "replay.json") not in report["inputs"].values():
            raise ValueError(f"diagnostic was not reduced from {root}")
    frames = [pl.read_parquet(sealed(root, report["outputs"], "pairs.parquet", "pairs.parquet"))
              for root, report in zip((parent, child), reports, strict=True)]
    base, fitted = frames
    if not base.select(*PAIR, "eligible_scans", "native_shared_tic").sort("pair_id").equals(
        fitted.select(*PAIR, "eligible_scans", "native_shared_tic").sort("pair_id"),
    ):
        raise ValueError("paired cohorts or eligible common support changed")
    table = base.join(fitted.select(*PAIR, *ARMS), on=PAIR, suffix="_fit", validate="1:1")
    results = {}
    for (cohort, panel), frame in table.partition_by("cohort", "panel", as_dict=True).items():
        same = frame.filter("same_formula")
        groups = {"all": frame, "same_formula": same,
                  "physically_shared_only": same.filter(pl.col("native_exclusive_peaks") == 0),
                  "archived_tight_shared_only": same.filter(pl.col("tight_peak_class") == "shared_only"),
                  "close_tight_shared_only": same.filter(pl.col("close_isomer") & (pl.col("tight_peak_class") == "shared_only"))}
        summary = {}
        for name, group in groups.items():
            cells = {}
            for arm in ARMS[:2]:
                live = group.filter(pl.col(arm).is_not_null())
                if not len(live):
                    continue
                a, b = [score_wins(live[x].to_numpy()) for x in (arm, f"{arm}_fit")]
                delta = b - a
                cell = {"n": len(live), "parent": float(a.mean()), "treatment": float(b.mean()),
                        "delta": paired(delta, live["family_component"].to_numpy()),
                        "rescues": int((delta > 0).sum()), "losses": int((delta < 0).sum())}
                if arm == ARMS[0]:
                    cell["mean_deltas"] = {x: (live[f"{x}_fit"] - live[x]).mean() for x in ARMS[2:]}
                cells[arm] = cell
            if cells:
                summary[name] = cells
        results[f"{cohort}/{panel}"] = summary
    paths = [root / "report.json" for root in (parent, child)] + [root / "replay.json" for root, _ in scopes]
    return {"parent": left["checkpoint"], "treatment": right["checkpoint"], "identical_peak_support": checks,
            "max_absolute_gate_drift": noise_drift,
            "strata": results, "inputs": {str(p): receipt.file_digest(p) for p in paths}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "child", "replay-parent", "replay-child", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    args = cli.parse_args()
    result = compare(args.parent, args.child, args.replay_parent, args.replay_child)
    receipt.write(args.out, result)
    print(result["identical_peak_support"], flush=True)


if __name__ == "__main__":
    main()
