---
date: 2026-10-09
line: legacy
arm: v11-ranking-evidence-probes-preregistration
status: completed
result: v11 probes all stopped at gates: intensity-shape concordance .459 (gate .60) and CE .336 fail permutation control; chemistry swap-oracle headroom +.0146 < .025; frozen-density attention residual -.0114 vs W1
topics: board-probes, neural-ranker, c3-absent-truth
moved_from: ABLATIONS.md line 990 at b2b89c7b
---
### v11 ranking evidence probes: preregistration (2026-10-09)

Following W1's 0.484 public result and the user's instruction to proceed fully, test two economical
ranking-evidence paths. Neither changes W1 or submits a new kernel. New model selection uses pub
outcomes; NP/e180 outcomes remain reserved for validation gates. Historical upstream W1 models used
NP labels, so cached-input diagnostics are conditional frozen-pipeline evidence, not an untouched-NP
pipeline test. All stages use normal-priority mlq, maxParallelRuns 2, at most ten minutes for these probes.

**Conditional peak-shape and matched-ion CE information.** Reuse W1's cached per-peak densities, observed
intensities and four baseline prediction arrays. Primary shape statistic is negative Jensen-Shannon
divergence between normalized raw observed intensities and the unit-noise-floor forward density proxy,
normalized separately over each spectrum's retained observed peaks. A separately fixed CE statistic
compares observed versus predicted log intensity changes of mutually unique matched ions across distinct
singleton energies within the same query/library/domain/adduct. These are observed-support density
surrogates, not calibrated predicted intensities or complete spectrum likelihoods. The current readout
is additive and does not expose spectrum/CE identity; previous B2 feature-block runs also used additive
pooling. Earlier W3 likelihood, z-score, vote and polarity aggregations are controls, not new discoveries.

Before execution, fix each primary's cost-control gate: original-world lost same-formula pair weighted
concordance >=0.60, 90% lower bound >0.50, improvement >=0.05 over both incumbent fwd_readout and fixed
within-formula permutation with positive paired-bootstrap lower bounds, plus covered pub conditional
oracle headroom H_pub >=0.025. Score-swap headroom uses exact expected MRR@25 and identical score multisets;
all 1,500 pub queries, including missing truths, remain in the denominator. Frozen historical composition
and full metadata importance weights are reused without conditioning on W1/W0 results. Both hypotheses
are reported separately; neither's passing is adoption evidence. Protocol/code:
`data/tmp/v11_intensity/{PROTOCOL.md,probe.py}`. No new neural inference or training in this phase.

**Measured spectral decision: stop both arms before ranking fits.** Initial feature pass mlq 12255
completed in about seven seconds, then stopped at reporting on a NumPy-index/Polars interface error.
The completed feature table was retained; mlq 12257 reconstructed baseline parity, rechecked all input
metadata and peak-layout assertions, reused those features, and completed reporting in 2.36 s.
No neural inference, GPU training or density-feature recomputation was performed. Independent result
review found no measurement defect requiring recomputation.

| Original-world lost same-formula pair diagnostic | Intensity-shape JS | Matched-ion CE residual |
|---|---:|---:|
| Available pairs / effective size | 626 / 131.6 | 57 / 22.5 |
| Weighted truth concordance | 0.45853 | 0.33594 |
| 90% query-bootstrap interval | [0.39323, 0.52383] | [0.21475, 0.49537] |
| Fixed permutation concordance | 0.46719 | 0.43916 |
| Covered PUB-conditional swap-oracle H_pub | 0.22342 | 0.01832 |

Both concordance/permutation gates fail. The CE covered headroom also misses 0.025; this number is
specific to the prescribed truth/rival score swap, not a universal ceiling for CE-based reranking.
Intensity-shape beats fwd_readout on these *selected incumbent errors* (0.45853 versus 0.26614), but
fails against permutation; that difference is not evidence of overall ranking improvement. Cleared-world
concordances 0.46407 / 0.41655 also fail. Shape has 1,336 available pairs overall, 710 won/tied and 164
queries without a pair; all 1,500 PUB queries remain in headroom denominators. Features, pairs, oracle RR,
coverage, frozen report and post-run provenance supplement are in `data/tmp/v11_intensity/`.

Conclusion applies to these fixed observed-support density surrogates. It does not establish that raw
spectra, rearrangement modeling or other intensity objectives lack discriminative information. Cached
upstream models historically used NP training; the result is conditional PUB diagnostic evidence, not
an independent NP-held-out pipeline validation. No quality fits, adoption or submission from either arm.

**Seed-controlled chemistry contrast.** First measure PUB-only oracle headroom within retained exact
(qid, guided seed, edit, product formula) groups, before and after requiring seed/product generic Murcko
family equality. Preserve incumbent score slots and all other candidates. Stop before any corpus build
unless H_pub >=0.025. If it passes, test preregistered radius-3 gained-minus-lost environment contrast
against fixed global-count and within-group permutation controls, using the frozen W3 PubChem background,
full metric-key eval leave-out and own-record subtraction. Require concordance >=0.62 and increment >=0.05
with positive 90% lower bounds over both controls before proposing fresh ranking fits. Protocol:
`data/tmp/v10_edit/next_probe.md` and its pre-execution authorization amendment. Database frequency remains
a surrogate, not biological validity. No extra enumeration or unrestricted background expansion.

**Measured chemistry decision: stop before background construction.** Exact score-slot oracle
PUB-conditional headroom was +0.01672 before family filtering and **+0.01463** after it, below
the preregistered +0.025 gate (corrected composition: +0.01371). Filtering reduced truth-containing
query/route groups from 873 to 831. This rejects this constrained contrast's available headroom;
it does not establish that natural-product chemistry priors in general cannot help. Job 12254's
successful attempt used 17.24 seconds of script time after a formula-identity preflight correction;
no background corpus construction, ranking fit or submission followed. Artifacts:
`data/tmp/v10_edit/chem_oracle/{report.json,manifest.json}`.

**Frozen-density learned residual: preregistered separate experiment.** Following the explicit
continuation instruction, compare a width-32 spectrum-attention residual against a near-matched
additive spectrum-token control, with unchanged W1 scores as external loss/ranking anchors.
Both use complete PUB candidate lists, the original five-fold query assignment and fixed 20 epochs;
no shortlist sampling, coefficient sweep, epoch selection or new density inference. First full
paired fit must improve W1 and beat the additive control before extending to four paired anchors.
The four-pair compute gate is mean PUB-conditional gain >=0.016, at least three positive pairs,
increment over control >=0.005 with positive 90% paired-query lower bound and no clear C1/C2 harm.
These are conditional screens: cached upstream anchors have second-order cross-fold dependence,
so passing would still require properly nested upstream validation before adoption. Historical
critics already used spectrum attention/residual scoring; this tests a smaller frozen-density
head on complete real lists. Protocol: `data/tmp/v11_set/PROTOCOL.md`. Layout job 12258 completed
in 6.56 seconds wall time; paired training job 12259 has normal priority, exclusive queue admission
and a hard 29-minute cap. No production replacement or submission is implied by this screen.

**Measured learned-residual decision: stop after the first complete pair.** All five folds of both
heads completed the fixed 20 epochs, covering all 1,500 PUB queries and 746,319 candidate rows.
Conditional frozen historical-composition points: W1 0.410139, additive 0.401930, attention 0.398780.
Attention minus W1 is **-0.011360**, with fixed-composition paired-query 90% interval
[-0.017192, -0.006204]; additive minus W1 is -0.008209. Attention minus additive is -0.003151
([-0.007326, +0.001101]). Original-world C1/C2 differences are -0.02418/-0.03266; C3 gains +0.00825.
Both initial extension conditions fail. No remaining three pairs, NP/e180 outcome inspection,
production change or submission. This is one conditional pair, not an eight-pair nested estimate;
its failure rejects this implemented residual recipe rather than spectrum interactions generally.

Operationally, job 12259 stopped twice at BF16 spectrum-order checks before any quality report.
An eager FP32 check on the retained full fold found max error 1.53e-5 versus BF16 0.125; evaluation
was amended to FP32 before MRR inspection, with architecture/optimization fixed. The successful
attempt reused trained additive folds 0–2 and regenerated all their predictions, then completed the
remaining folds in **58.03 seconds** script time, peak tensor allocation **2.41 GiB**. Earlier attempts
were about 34 seconds each; only the first lost fold had to be retrained because its initial guard
preceded checkpoint saving. All final order checks pass (max 1.91e-5), checkpoints load strictly,
and zero-residual incumbent RR parity is exact. Parent code, manifests and logs are retained;
future complete models persist before evaluation checks. Artifacts: `data/tmp/v11_set/fit0/` and
`data/tmp/v11_set/PROTOCOL.md`. No repeated density inference, unrelated-job changes or submission.

