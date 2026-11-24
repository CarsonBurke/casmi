---
date: 2026-11-07
line: legacy
arm: weight-first-checkpoint-reading
status: completed
result: static weight reading (665 tensors, no model run) motivates candidate-list and calibration tests, establishes no bottleneck or edit; forward v2 train NLL .601670 -> .556529 while EMA val LL -1.373019 -> -1.388463
topics: checkpoints-ema, architecture
moved_from: ABLATIONS.md line 8409 at b2b89c7b
---
## Weight-first checkpoint reading, 2026-11-07

ID/status: `weight-reading-20261107`, completed static diagnosis; no model execution,
training, weight edit, new ranking score or adoption. User requested direct weight reading,
independent red team, sub-review and a report; code-based semantic checks were separated
from the main reading. Protocol: `docs/history/weight-reading-protocol-2026-11-07.md`;
pre-unblinding predictions: `docs/history/weight-reading-predictions-2026-11-07.md`.

Targets: research inverse `runs/inverse/v3_mined8x/best.pt` (EMA6156, SHA256
`7073e34b02752e7879197e69b5ceb42f781b1afd2fb8af49e65b5d6231a611f9`),
submitted incumbent `runs/inverse/v3_frag/best.pt` (EMA5130,
`844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7`),
`runs/forward/v2/best.pt` (EMA5180,
`e8a7d6f43cea866c33f735410274ab9a4eeb45ce1d763ea49ad31e02c0171a74`),
and five-fold `data/models/readout_fwd_v2_g.pt`
(`5c4078a7f3bb976f5a50e01949706ab6823e2aed56fb6ba678901efae5badec5`).
Supplementary exploratory reading covered all15 W1 stage1/guided-stage1/stage2
LightGBM text files (600trees/fold); hashes and explicit feature-family rules retained.
No common initializer is bound by the inverse metadata, so numerical comparisons are
checkpoint endpoint differences, not measured training updates.

Observation:665 saved tensors inventoried; all floating coordinates finite. Repeated
inverse frequency index30 has analytic period1.00113Da, holding8.03%/9.65%/9.50%
of peak/loss/precursor Fourier-map weight energy. The fragment-code map's first four
singular directions hold93.66% energy; reserved zero rows31–40 are unreachable
three-cut codes in the selected two-cut recipe. Annotation69 holds21.04% raw matrix
weight energy but represents signed error/10ppm, requiring a units correction.
Forward item-output mean-row energy44.68%; centered participation rank13.673 versus
raw4.394. Across-fragment normalization makes this shared direction potentially useful
fragment propensity, not a removable gauge. Forward formula-map halves are
log1p(count)/presence: the initial fragment/complement hypothesis was falsified.
Readout final-score vectors put96.40–98.62% energy along the middle matrix's leading
left singular vector; input2 (candidate-relative peak-density deficit) has the largest
first-map column norm in all5folds. Readout aliases receive54.53% of stage2 training
split gain; this is not causal importance. Domain calibration defaults correspond to
excluded low-resolution/unknown domains, not demonstrated competition failures.

Interpretation/decision: specific candidate-list/calibration/fragment-propensity tests
are motivated; no behavioral bottleneck, failed molecule class, causal importance,
new generalization claim or justified surgical edit is established. No model change
adopted. Independent weight-only and staged-source semantic red teams completed;
fresh final sub-review and presentation checks are recorded in the final report.

Artifacts/code: `reports/weight-reading-2026-11-07.html`, portable evidence JSON and
standalone SVGs alongside it; `scripts/weight_reading{,_controls,_trees}.py` and
`scripts/render_weight_reading.py`; full static data in
`data/tmp/weight_reading_20261107/`. Static small-matrix CPU artifact algebra used
2threads, no GPU or model forward pass. Checkpoint/script/tree hashes, independent
float32/float64 rank agreement, report links/anchors and JavaScript syntax passed.
Other in-progress workspace changes were preserved.


**User-requested extension, same date.** Added a dark report and read the complete
Goodfire essay `https://already-clean.goodfire.com/` (downloaded text/appendix/figure
captions27,084words; source SHA256 recorded in the portable report evidence).
Existing TensorBoard events and within-run best/final EMA endpoints were examined
only after the original weight-first predictions; no new model execution or training.
`weight_reading_training.py` retains all scalar trajectories, event/config hashes,
raw/EMA distinction, selected steps and duplicate audit (one event file/run, no
repeated scalar steps). `weight_reading_endpoints.py` checks equal saved configs and
baseline-specific EMA tensor order/count/shape before comparing hashed endpoints.

Forward v2 online train NLL improves .601670@5100→.556529@6300 while EMA validation
LL falls −1.373019@5180→−1.388463@6364. This is a late density-objective overfitting
signal with selection/sampling uncertainty; it is not proof of exact-example
memorization or poorer ranking. Raw validation LL is a noisy plateau: its favorable
maximum−1.388943@5032 is above final−1.402040, but raw at EMA selection5180 is
−1.406531, below final. Do not present maximum-to-final raw decline as independent
proof of a sustained raw trend. No forward ranking scalar trajectory is saved.

Inverse v3_frag raw joint validation MRR improves .747185@5130→.755293@7182 while
EMA joint changes .760536→.758232. Its last raw cross interval falls .766205@6156→
.763181@7182 alongside improving train cross CE (.151311@6100→.123910@7100), a
localized late-head effect. Mined8x EMA hard joint falls .691899@6156→.686522@7182;
raw hard joint changes .684609→.684074, and raw hard cross improves .691709→.695909.
A blanket inverse-ranking-overfit verdict is unsupported. These historical isomer
validation MRRs use untruncated midrank RR averaged over spectra, not expected-tie
RR@25 or deployment MRR. Scalar logs do not preserve per-query uncertainty/population
sizes or independently establish the old producer's exact source bytes.

Best/final EMA parameter drift is distributed (forward graph10.59%, other heads11.02%,
conditions4.37% relative Frobenius drift); it does not identify the cause of the dev
likelihood change. Each run retains only best.pt and last.pt, with no dense checkpoint
sequence or native-neuron response history inspected. Recursive generalization is
therefore unestablished; the report distinguishes testable candidate mechanisms from
observed developmental branching. First fresh sub-review found no material defect in
the original static pass; expanded content receives a focused follow-up review.


**Final review/validation.** Fresh independent sub-review reproduced key weight
calculations and independently decoded saved event trajectories; no material
quantitative or semantic defect found. Its minor scalar-completeness finding was
accepted by removing tag filtering: all36/36,72/72,41/41 scalar tags and their points
are now retained, including gradient/noise/logit/measurement diagnostics. Main quoted
numbers are unchanged. All six analysis/render script hashes match receipts.
The dark report was checked in a real background browser:665 tensor entries,5SVGs,
filtering and lazy numeric expansion work; source/target/link/anchor and JavaScript
checks passed. Remaining limits are no native-neuron activation history, no causal
intervention or new outer-ranking test, and incomplete historical producer binding.


