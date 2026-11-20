"""Render the requirement plot with the system Python's Matplotlib."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot(out):
    curves = {}
    with (out / "calibrated_requirement.csv").open() as stream:
        for row in csv.DictReader(stream):
            curves.setdefault(row["panel"], []).append((float(row["auc"]), float(row["delta_w1"])))
    auc = np.array([x for x, _ in curves["judge"]])
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), sharey=True, layout="constrained")
    for ax in axes:
        ax.axhline(0, linewidth=.8, color="#3d4651")
        ax.set(xticks=[.5, .6, .7, .8, .9, .95], xlabel="Pairwise provenance AUC")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(title="Offline panels", ylabel="MRR@25 change vs W1")
    for key, label, color in (("uniform", "Uniform", "#166b99"), ("judge", "Native judge", "#a74221")):
        axes[0].plot(*zip(*curves[key], strict=True), "o-", label=label, color=color, markersize=3)
    axes[1].set_title("Public mix24 witnesses")
    all_mix = np.array([[d for _, d in curve] for key, curve in curves.items() if key.startswith("24_")])
    axes[1].fill_between(auc, all_mix.min(axis=0), all_mix.max(axis=0), color="#918dd2", alpha=.22,
                         label="Range across 12 witnesses")
    for key, label, color in (("24_4_full_pool_absence_1", "9.7% absent", "#166b99"),
                              ("24_4_full_pool_absence_-1", "39.5% absent", "#a74221")):
        axes[1].plot(*zip(*curves[key], strict=True), "o-", label=label, color=color, markersize=3)
    for ax in axes:
        ax.legend(frameon=False, loc="upper left")
    fig.savefig(out / "calibrated_requirement.png", dpi=170)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    plot(parser.parse_args().out)
