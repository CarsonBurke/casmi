---
date: 2026-12-12
line: discovery
arm: observed-precision-path
status: running
result: unknown
topics: inverse, architecture, eval-protocol, dev-panels, formula-adduct, training-recipe
code: scripts/discovery/observed_matched_grade.py, scripts/discovery/observed_precision_path_grade.py
scratch: data/tmp/discovery_observed_event_20261212/precision_path_issue/
---

## 2026-12-12 · Does calibrated mass discrimination transfer across acquisitions?

Searches for precision-path, 40153 and 40002 found [the proposed measurement law](2026-12-12_discovery_precision-path.md), [40153 censoring](2026-12-12_discovery_observed-residual-clips.md), [40059/60 fixed mass kernels](2026-12-12_discovery_observed-residual-background.md), [40002 scan reliability](2026-12-12_discovery_observed-scan-marks.md) and [the precision analysis](2026-12-12_discovery_precision-mechanism.md). Earlier chemistry improved over the simple cross reader, but assigned the wrong first place more often across formulas in prospective and historical behavior differed. All observed clipped events had an unresolved precursor. Separate those few owners from any evidence of a broadly better measurement model.

The fit author issued [40244](../../data/tmp/discovery_observed_event_20261212/precision_path_issue/issue/receipt.json) `93d116234bb55dae36089c25d69a58bd7ae39297afbf4faf39553dc58baedce8` on 40231 `bf04fb76261cb14033b614f9aec5d17cb5f31a7e8947d510525159f3db6334fb` via observed_event_direct. 22.22 CPU-s, 3.12 GiB RSS, 2.23 anonymous and 1.79 device reserved. Maximum difference 7.63e−6 across independently batched placements shared between policies. Before any outcomes, verify chemistry, cross and repeat against 40008, complete, quality, cross and repeat against 40002, cross and repeat against 39862, and repeat against 39322 bitwise at identical batching. No protected, held or test roles.

Use the twelve raw contrasts from precision_path_issue, add conditioned vs quality and surviving vs zeroed, both policies plus products − full on calibrated and chemistry. Primary products calibrated vs chemistry on 1,438 prospective and historical 845 (.85 members .15 masked). Include every denied answer at zero. 8,192 family draws and simultaneous 95% bands across 30 RR@25, 42 retained NLL per policy (formula, structure, total) and 56 isomer preference contrasts per role. Physical and posterior preferences over all isomers and the symmetric strongest competitor, each eligible owner weighted equally. Formula preferences descriptive. Include heavy, multi-scan, low-literature and source breakdowns. Compare calibrated vs surviving on owners and offer slots with censored events per 40153 and count changes outside. Drift proxy from the retained scan-context features before any scores. Compute RMS of predicted_shift over anchors with positive corrected_support. Separate owners with no positive RMS and split positive RMS at the panel median, higher strictly above. This proxy includes recurrence, response support and regularization. It does not measure true drift. All cells are descriptive.

Model author predicts +.002 to +.004 products RR, at least .05 nat historical retained total NLL reduction and calibrated vs conditioned within .002. My forecast .733/.515 vs .72926/.51137, .001 RR above conditioned, historical NLL −.06, <.001 RR difference from surviving in either population. Expect a larger calibration NLL reduction in high vs low estimated drift, with weaker ranking changes. Conditional NLL can improve even when exact first choices do not.

CPU fixtures 2 CPUs 3 GiB 33s .002 CPU-h .65 GiB anonymous vs .48 imports. Grades per role cpujob 2 CPUs 5 GiB 52s .007 CPU-h 3.3 GiB RSS 1.7 anonymous vs 40250/51 17.13–18.43 CPU-s 2.96 RSS and 1.37 anonymous, adding a second K1/K2 placement projection and scans to count clipping. No new training or scoring here.
