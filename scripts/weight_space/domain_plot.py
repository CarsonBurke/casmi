"""Figure: the timstof domain-row swap, inverse vs forward (different metrics, so two panels, never one axis).

    uv run --with matplotlib python -m scripts.weight_space.domain_plot
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.weight_space.poe_read import ROOT

WS = ROOT / "data/tmp/weight_space_20261108"
BLUE, ORANGE, AQUA, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#52514e"  # as poe_plot
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ecebe7", "grid.linewidth": 0.6, "figure.dpi": 130})
inv = json.loads((WS / "inverse/results.json").read_text())["findings"]["F1_timstof_domain_is_e180_identity"]["npx"]
fwd = json.loads((WS / "forward/domain_probe/results.json").read_text())["arms"]
# (label, inverse arm, forward arm); "never-trained" is a random-init row in both models
ROWS = [("qtof", "qtof", "qtof"), ("orbitrap", "orbitrap", "orbitrap"), ("itft", "itft", "itft"),
        ("mean hi-res", "meanhr", "hires_mean"), ("zero", "zero", "zero"), ("never-trained", "unknown", "unknown")]

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True)
y = range(len(ROWS))
for off, ck, col, lab in ((-0.15, "frag", BLUE, "W1 (v3_frag)"), (0.15, "mined8x", ORANGE, "A3 (v3_mined8x)")):
    for i, (_, a, _) in enumerate(ROWS):
        e = inv[ck][f"dom_timstof_as_{a}"]["val_sum"]
        axes[0].plot(e["ci95"], [i + off] * 2, color=col, lw=1.6)
        axes[0].plot([e["delta"]], [i + off], "o", color=col, ms=6, label=lab if i == 0 else None)
for i, (_, _, a) in enumerate(ROWS):
    e = fwd[a]["np"]
    axes[1].plot(e["ci90"], [i, i], color=AQUA, lw=1.6)
    axes[1].plot([e["delta_macro"]], [i], "o", color=AQUA, ms=6, label="forward v2" if i == 0 else None)
axes[0].set_xlim(-0.005, 0.165)  # room for the legend right of the CIs
axes[1].set_xlim(-0.095, 0.03)
axes[0].set_yticks(list(y), [r[0] for r in ROWS])
axes[0].invert_yaxis()
axes[0].set_title("Inverse: within-formula sum MRR delta, npx (95% CI)", fontsize=9, color=INK)
axes[1].set_title("Forward: np macro MRR@25 delta, dev lists (90% CI)", fontsize=9, color=INK)
for ax in axes:
    ax.axvline(0, color=INK2, lw=0.8)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_xlabel("change vs serving (timstof row)")
fig.suptitle("Replacing the timstof domain row on test-instrument spectra: helps the inverse, hurts the forward",
             fontsize=9.5, color=INK)
fig.tight_layout()
out = WS / "fig_domain_swap.png"
fig.savefig(out)
print("wrote", out)
