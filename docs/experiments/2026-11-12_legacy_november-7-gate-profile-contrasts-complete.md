---
date: 2026-11-12
line: legacy
arm: november-7-gate-profile-contrasts-complete
status: legacy
result: gate-profile swap/full +.0013 [-.0028,+.0054] headline, LB +.0010; no replacement promoted (gate_add is the qualified arm); all six gate contrasts complete
topics: decision-layer-2q, forward-model
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7453 at b2b89c7b
---
### November 7: gate-profile contrasts complete

The residual-bearing full swap (`18278`) completed all five folds: headline .595961 versus
.594619, LB mix .669773 versus .668738. Same frozen-list and paired 2,000-draw interval contract:

| readout | gate swap/full delta [90% CI] |
|---|---:|
| headline | +0.001342 [-0.002762, +0.005430] |
| LB mix | +0.001035 [-0.004023, +0.006018] |
| np/C1 | +0.015695 [-0.015418, +0.048628] |
| np/C2 | +0.003211 [-0.013174, +0.021451] |
| np/C3 | -0.002585 [-0.009444, +0.003071] |
| pub/C1 | -0.017380 [-0.035520, -0.001061] |
| pub/C2 | +0.001149 [-0.004525, +0.006834] |
| pub/C3 | +0.005275 [+0.001253, +0.009577] |

Command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`
with `--tag gate_swap_full --extra data/tmp/refactor_20261106/fwd_gate_profile.parquet
--drop fwd_ll fwd_explained`. Fit/readout elapsed 377.544145 s; bindings and unrounded results:
`data/tmp/refactor_20261106/gate_swap_full_paired.json`. As above, this timer excludes extra
validation, generation, waiting and other attempts.

All six gate contrasts are complete. Gate_add is the qualified/preferred synthesis arm.
Residual-bearing swap has positive mixture points in both protocols but unresolved intervals,
and fails the route-free LB lower-bound gate. Pure gate-free replacement has negative mixture
points in both protocols. Neither replacement is promoted. Swapping explicit columns while
keeping their algebraic residual/readout does not retire their information; the added profile's
qualification concerns evidence fusion on this fixed substrate.

Pending status at this entry: readout producer bundle `18280`, matched full-readout preparation
`18281`, four control/treatment fits `18282`–`18285`, and comparison `18286` are queued, not
completed quality evidence. The restored-readout fits replace the unrun no-readout fit plan.
Remaining v3/scaled-CSLS/analog route-free comparisons and final synthesis are still pending.

Chimera calibration prerequisite, added before any C3 MRR claim: a read-only audit found no
numerical parity evidence between the current main v2 scorer and the historical W1 density/LL
artifacts. The older P1 parity check compared archived implementations against archived
implementations; it does not establish this new boundary. Append 96 truth-blind old C3 candidates,
using their exact W1-source SMILES, to the new density dump through an additive calibration
helper. Compare their LL, explained share, peak support, float16 density tails and ordering
before running/interpreting the readout heads. The frozen scorer, evaluator and b09ac12f readout
producer remain unchanged. If the predeclared calibration envelope fails, stop interpretation
of the full-readout comparison and diagnose the discrepancy; no generator-MRR conclusion is
available from a failed calibration.

Calibration thresholds frozen before measurement: eight queries in each of np/pub/e180, four
same-formula candidates per query, give 96 truth-blind rows with hashed selection. Pooled
Pearson r over physical LL values must be >=.99999. Normalized candidate error is
`abs(LL_current - LL_W1) / SD_q(LL_W1)`, using all finite historical SHORT rows of that query
and sample SD (ddof=1). Retain raw query offsets: no centering. Median error must be <=.001,
95th percentile <=.01, maximum <=.05; all LL values must be finite and float16 density finite-support
masks must match exactly. Exclude low/zero-SD queries at preparation with their count recorded.
Report query/pool/formula/within-query correlations, pair ordering, explained-share differences,
90/95/99/max error tails, density bit/absolute/ULP differences. Density errors exceeding
`max(1 float16 ULP, 1e-4 absolute)` flag review before any parity claim, rather than silently
passing from the LL gate alone. Pre-measurement prediction: algebraically equivalent
mixed-precision scoring passes. A failure also confounds attributing current-v3 versus
historical-v2 differences purely to architecture; a complete PoE contrast can still measure the
tested scoring recipe's predictive effect without isolating fragment-set attention.

The calibration gate will not be relaxed after observing results. If it fails, diagnose first;
possible subsequent contrasts are a frozen-W1 new-row producer or a current-code rescore of
ALL C3 LL/explained/densities/readout for matched control and treatment, retaining separate
original-reference shifts. Neither contingency is selected, performed or queued at this point.

Queue critical short leases `18262`/`18274`/`18280`/`18281` move to priority 12 from 11 so
bounded inference/preparation is not repeatedly delayed by newly queued long GPU training at
priority 11. This does not modify or preempt external jobs; exclusive GPU and memory caps remain.

