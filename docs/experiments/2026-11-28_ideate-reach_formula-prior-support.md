---
date: 2026-11-28
line: ideate-reach
arm: formula-prior-support
status: completed
result: "NP 12M→36M gains median 13.34 sequence nats on 131 routed z_np misses. Same-formula pair wins fall 25.20→18.24%; measured36 gives 19.88%. No evaluated spelling mass reaches .00044."
topics: c3-absent-truth, generation, writer, np-chemistry
scratch: data/tmp/ideate_reach_20261128
---

## 2026-11-28 · Predictions before inference

The [matched-dose record](2026-11-28_np-denovo_prior-dose.md) has held
formula-only token NLL 1.0968→.7900 on measured selection when increasing
NP exposure from 12M to 36M tokens. Equal-dose measured-owner NLL is
.6701→.3726. These means cannot be transferred to far PubChem-absent
structures. At 512 attempts the clean signed baseline has zero full-key
draws on the 131 already-routed V5/MSG residuals. The original
[draw frontier](2026-11-28_ideate-reach_raw-draw-frontier.md) separates
exact structure availability from ranking. Measure qualified
formula-only snapshots on that residual and the wider panel.

Load the published NP 12M, NP 36M and measured-owner 36M graph-prior
snapshots against the same fixed native Writer V5 modules and the
admission and vocabulary hashes. No treatment spectral checkpoint
is used before plateau. Score the canonical stereo-free drawing
plus up to two deterministic alternative traversals of all 204
z_np truths, and the canonical spellings of the top four frozen
same-formula Writer rivals on the 131 routed V5/MSG residuals.
Use the known formula only in this oracle likelihood assay. Use
unclipped teacher-forced full-vocabulary logits, BOS to EOS, in
float32 on CPU. Do not approximate absent spellings as zero-key
probability. Report canonical log mass, sum over the distinct
evaluated truth spellings, paired changes in full sequence nats,
and exact ordinal rank against these archived candidate spellings.
The finite rank is conditional on the V5 sample, not rank among
all graphs or reach under constrained decoding.

Predict NP36 improves median canonical z_np truth NLL by ≥4
sequence nats over NP12, and remains worse than the measured
prior on average on z_np (the far transfer could falsify this).
Predict fewer than 10 of the 131 residual truths have an
enumerated spelling mass greater than .00044. This is about
20% draw probability at 512 independent attempts all assigned
to the correct formula, before nomination. It is only a scale
check because actual sampling uses formula routes and masks.
Predict fewer than 20% of qualified residual truths win
against their frozen same-formula rivals under NP36.
Continue the proposal mechanism if the same-formula residual
likelihood improves over both dose and source controls, or if
the audit identifies a clear predictor of high exact-key rank
that survives an independently measured spectrum contrast.
Likelihood alone cannot qualify the gate.

Forecast 70–240 CPU-s, analytical floor ~60 based on one decoder
forward for about 1,000 sequences at each of three checkpoints.
Use token-length buckets (16 tokens wide), 32 rows per batch,
two CPU threads under cpujob, 2.75 GiB cap and 290s wall.
No fit, GPU or new draw generation.

### 2026-11-28 · Result

CPU 29975 scored 1,098 distinct query-role/spelling rows per arm
without exclusions. The 204 truth canonicals have 12,791 live targets.
On the 131 routed misses, 122 have four fixed same-formula rivals.

| Prior | Held measured selection NLL/token | All z_np NLL/token | Residual z_np NLL/token | Residual median canonical NLL | Median rank among truth + four rivals | Top 1 / 122 |
|---|---:|---:|---:|---:|---:|---:|
| NP 12M | 1.0968 | 1.0259 | 1.0116 | 51.69 | 4 | 10 |
| NP 36M | .7900 | .6973 | .6971 | 36.60 | 5 | 5 |
| Measured 36M | .3726 | .7969 | .8011 | 37.51 | 5 | 6 |

The paired median NP 12M→36M gain is 15.54 nats on all 204
and 13.34 on the 131. NP36 improves median vs measured36 by
2.74 and 2.24 nats respectively. The measured-selection ranking
reverses on z_np, missing the preregistered source comparison.
The dose improvement, low observed spelling mass and low
rival-win predictions hold. Against frozen rivals, truth pair
wins fall from 25.20% to 18.24% as NP dose increases. Measured36
gives 19.88%. The dose improves absolute truth likelihood and
favors the rivals more.

No evaluated true key has a combined spelling-mass floor above
.00044. For the median NP36 residual the evaluated sum is about
1.27e−16. This reflects a few spellings under unclipped logits
before formula/grammar masking or any spectral evidence. The result
gives neither upper bounds on exact-key probability nor evidence
that actual beam or sampling rank would remain fifth.

CPU scope used 195.68 CPU-s and 1.076 GiB anon. The result is an
independent read of np-denovo's released graph-only checkpoints.
Its spectral treatment was not plateau-qualified at scoring.
Registered receipts: formula-prior-support.json and the per-query
Parquet of the same basename.

Failure locus: objective for using absolute teacher-forced NLL as a reach proxy
