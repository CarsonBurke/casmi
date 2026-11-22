---
date: 2026-11-21
line: ranker
arm: the-set-ranker-red-team-fixes-before-its-first-fit
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30871 at b2b89c7b
---
### 2026-11-21 · ranker: the set ranker, red-team fixes before its first fit · revision, pre-registration

A red-team read of `setrank.py` and `lab.fit_set` before any fit found one bug that confounds the registered control,
and design risks. The first n-m1 fit was cancelled at its start, and both arms run on the fixed code.
- **Weight decay missed the transformer (bug).** `decay_groups` exempted names starting with "b", which caught every
  `blocks.*` weight. So n-m1's ~393k attention and FFN weights were undecayed, while n-row's whole trunk was decayed.
  n-m1 minus n-row (prediction 2) would then mix list context with regularisation. Decay is now by module type, on
  every linear layer's weight and nothing else, with a test listing the names.
- **Scores in bf16.** The head ran under autocast, so scores were rounded to bf16 and close rivals tied. Measured on
  e-m1's OOF, that is about 5% of queries with a tie at the truth and +.0002 RR, so negligible. The head now runs in
  fp32.
- **Weight tail against 16-list steps.** Fold 0 has 2,235 lists but a Kish ESS of 326 at mean-1 weights. The largest
  weight is 25.8× the mean, and 1% of the lists carry 19% of the weight, so a handful of lists dominated each step's
  gradient (LightGBM's gradient is full-batch). Lists are now drawn in proportion to their weight, with replacement,
  and the loss is unweighted. That is the same objective in expectation at far lower gradient variance.
- **Guided-trace leak.** Attention could pool the guided-route traces across a formula group (the leak test showed
  that half the m1 C3 gain is those features). The lead then made e-m1 with the guided features the default and
  noguide its control (the singleton-family test removed the reason to prefer noguide). So n-m1 and n-row keep the
  guided features and are read against e-m1, and **n-m1-noguide** against e-m1-noguide checks whether attention
  draws more from the traces than the GBDT does.
- **Fit diagnostic.** At each ladder epoch the log carries the training lists' weighted RR. It is a diagnostic only,
  never a read or a rung selection.

The registered predictions 1–4 stand. Added: n-m1 minus n-m1-noguide on C3 within ±.03 of e-m1 minus e-m1-noguide
(+.088 np/C3, +.037 pub/C3 at +2q). A larger gap means attention amplifies the trace.

Limits of the read, stated before it:
- One seed per arm. At n=97, np·non's 95% CI between two GBDT arms is about ±.06, so prediction 2's +.01 cannot be
  resolved at one seed. n-m1 and n-row share the encoder sample and seed, so their difference is paired. A result
  inside the CI is reported as unresolved, not as a loss or a win.
- The GBDT's 800-round rung was chosen on dev, while the set ranker is read at its fixed last epoch. That favours the
  GBDT slightly.
- The `+2q~1` (one-drawing) read is biased against a loss that trains each key's best drawing only (117 of 248 np
  queries have truths with several drawings). Only the best-of read, and the raw score beside it, count.
- CUDA runs are not bit-reproducible (attention backward, atomic scatters).

