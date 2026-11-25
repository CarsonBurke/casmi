---
date: 2026-11-24
line: gems-pl
arm: peak-grounding
status: completed
result: "At .90 grounding, 359/554 truth-absent windows and 222/361 inserted truths pass; true formula beats all open rivals on only 26/361 measured positive cases."
topics: np-chemistry, formula-adduct, spectrum-density, eval-protocol
---

## 2026-11-24 · Grounding channel on measured positive calibration windows

Use the existing formula-conditioned `casmi.quality.explained_share` routine on the top 60 peaks of each measured case. The channel measures the fraction of square-root fragment intensity supported by any subformula under a particular adduct assumption. For the same observed spectrum, formula and adduct it is shared exactly by isomers. One calculation per distinct case/formula/adduct suffices for both the open and closed control. Use those controls whose open window contains one to seven hypotheses, including cases where the truth cannot be inserted. [Window staging](2026-11-24_gems-pl_calibration-windows.md) · [Historical open-set feasibility](2026-11-17_legacy_unlabelled-spectra-as-supervision-for-the-writer-feasibility.md)

**Prediction before computing.** Best apparent open rivals will pass .9 grounding on at least 25% of windows, and the true formula/adduct will strictly beat the best rival on fewer than 55% of paired windows. This is an absolute plausibility feature for a future consensus. Its ROC or pass counts alone do not estimate chemical identity precision. Count all registered thresholds even if the prediction fails.

**Compute.** One subformula annotation per distinct formula/adduct/acquisition and one small row ledger. Expected 4 CPU-s, minimum .6 CPU-s, with ~.7 GiB anon peak and .3 GiB minimum including warmed annotation imports. Two CPUs, 2.5 GiB cap, zero GPU.

`24930` computed 1,639 distinct case/formula/adduct values across 554 open cases and 361 paired cases. At a .90 floor, 359/554 (64.8%) open windows have a passing rival, compared with 222/361 (61.5%) passing inserted truths. At .98 the counts are 242/554 (43.7%) and 119/361 (33.0%). The truth strictly exceeds the best open rival in 26/361 (7.2%) and ties it in 205/361 (56.8%). Formula support is appropriate as a quality check, with little standalone power to reject the plausible near-mass rivals. CPU 2.07 s, .51 GiB peak anon (2.38 GiB including page cache). [Grounded values and threshold receipt](../../data/tmp/gems_pl_20261124/peak-grounding-v1/manifest.json)
