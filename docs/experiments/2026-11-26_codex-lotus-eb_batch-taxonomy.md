---
date: 2026-11-26
line: codex-lotus-eb
arm: batch-taxonomy
status: completed
result: LOTUS EB abstained on 48 matched single-family and mix queries (+.00000), missed the +.030 bar, and lost .00309 on NP500 right (swap .09436). Revealed-family diagnostic +.01929.
topics: catalogue-prior, np-chemistry, eval-protocol, shortcut-leakage
code: scripts/lotus_eb/run.py
scratch: data/tmp/codex_lotus_eb_20261126
---

## 2026-11-26 · Label-free LOTUS batch prior within spectral ties

[Direction 5](../../data/tmp/neon/DIRECTIONS.md) proposes test-batch
taxonomy for cases where MS/MS leaves positional rivals unresolved.
[Prior co-occurrence audit](2026-11-18_legacy_organism-and-collection-co-occurrence-among-truths-as-a.md)
already tested leave-one-out fused posteriors, with genus lift near
zero, a self-confirmation effect and a missing-annotation shortcut.
Here confident frozen spectral leaders supply the context, the model
can abstain by rank, and only positions shared by annotated candidates
inside the original same-formula margin can move.

Build the ten-rank index from frozen raw LOTUS, with the existing
collection-prior LOTUS/COCONUT species and genus as fallback. Reserve
exact LOTUS taxonomy for the random-catalogue census and for building
the retrospective single-family challenge. The metadata joins to the
archived drawing InChIKey14. Identity exclusion, de-duplication and RR
operate on metric keys throughout the signed model panels.

Use the copy-closed Forward-v3.1 native peak-mono likelihood tapes
from [the frozen acquisition read](2026-11-26_codex-tta-cal_frozen-acquisition.md)
on H1 K128, NP500 K64 right and swap, and W1 disjoint. The scores
sum per-scan peak-weighted log likelihoods. Treat the 2-nat threshold
as a margin on this objective, whose values are not calibrated log
odds. Require a gap greater than 2 between distinct finite keys
for an anchor. Keep one vote per predicted canonical key and remove
the target's predicted key, including repeated predictions, from its
context and from the activation check. Fit swap context from swap
scores. Public rehearsal only measures annotation coverage and
concentration from the archived visible-test model predictions with
a native score gap of at least 2. Its spectral copies prevent an
out-of-sample score claim. The census uses the taxon collision
probability of distinct annotated top keys, compared with the exact
expectation from two distinct random annotated LOTUS keys.

Each annotated anchor contributes one vote split equally among its
taxa at a rank. Shrink count proportions toward the equally
weighted catalogue reference with 20 pseudo-keys. Allow a rank to
act only with at least four remaining annotated anchors and positive
cross-validated predictive log lift above its 1.645 SE threshold.
The activation diagnostic predicts each context anchor from the
remaining context. Blend the rankwise log ratios with fixed weights
.15 order, .35 family, .35 genus and .15 species. Bound each term
in [−2,+2]. Apply the tilt only to keys with the leader's formula
within 2 objective nats; permute the native score slots among
candidates with matching observed rank availability. This preserves
the positions of unmapped candidates and those outside the gate.

Build distinct-key single-family batches from held, raw-LOTUS
plant family support before reading lift. Give scoring only opaque
batch assignments. Mix the exact same queries into size- and
panel-matched batches with family diversity as the negative control.
Truth annotations define these synthetic sampling populations and
never enter their batch posterior. Verify whether the scoring
archives provide a physical extract identity. In its absence report
the single-family read as a synthetic extract surrogate. Keep
point-estimate kill bars of MRR@25 delta >= −.002 on the uniform-mix
control, >= +.030 on the focused cohort, and NP500 swap <= .100.
Report full-panel paired expected-tie MRR@25 and family uncertainty,
the number of altered near-ties, and where source coverage runs out.

Predict +.000 to +.002 on pooled panels and modest coherent-family
gains below +.030 if paired annotation support is sparse. Expect
the uniform-mix shrinkage and rank-slot constraint to meet −.002.
The minimum work is one streaming read of the compressed taxonomy
columns, one aggregation per rank, and frozen-score and context reads.
Budget .04 CPU-h, 0 GPU-s and 4 GiB inclusive memory (minimum
roughly .9 GiB for the compact parser and sparse count tables).
Declare 6 GiB and two CPU slots. Compare measurement with these
estimates and retain the signed index, report and per-query outcomes.

### 2026-11-26 · Frozen stage definitions

Build the index and read the panels in separate capped jobs
with `python -m scripts.lotus_eb.run index` and `read`.
The index budget is 40 CPU-s, 1.5 GiB expected inclusive
memory and a 95 wall-s limit. The panel read budget is
100 CPU-s, 4 GiB expected inclusive memory and a 180 wall-s
limit. Both use two CPUs and zero GPU.

The synthetic control caps each retained family at the size
of the smallest qualifying family, with at least eight
independent held identities per family. Deterministic
proportional mixing keeps the exact within-panel batch counts.
Report the achieved family concentration. Less than two
qualifying families or any pure mixed batch invalidates the
uniform control.

H1's source report identifies acquired standards. The frozen
W1 and NP500 score tapes lack physical extract identifiers.
LOTUS paper-and-organism co-occurrence provides occurrence
provenance for separately acquired spectra, so it cannot
certify real extract membership. The +.030 focused-family
test is recorded as a surrogate. The verified physical-extract
gate remains unmeasured with these archives.
[H1 acquisition provenance](../../data/tmp/toys_20261119/astra/challenge_f0_placement/policy/external_sources/PROVENANCE.md).

### 2026-11-26 · Read binding correction

The first read failed before scoring because H1 uses
string family labels and NP500 and W1 use integer labels.
Convert all to panel-qualified strings for resampling.
Keep the same frozen policy, admission, budget and
registered scores. Include W1 cells in the report.
W1 C3 uses simulated database removal and raw LOTUS
can still annotate some of those drawings. Treat that
slice as a full-annotation diagnostic. The native
two-nat slot operation keeps literal equal scores tied.
The rank activation SE is a heuristic because its
leave-one-out predictions share context.

### 2026-11-26 · Post-read opportunity diagnostic

The focused and mixed estimates are both zero. No
focused batch has more than one distinct confident
anchor, below the required four at every rank.
Measure a label-informed optimistic bound entirely
outside the calibration. On the exact same held
synthetic slate, exchange the truth's score for the
highest native slot among eligible keys that share one
observable rank. Read exact family alone and any of
the four allowed ranks, with the same margin and
annotation rules. Never feed these results to the
registered prior. This distinguishes an anchor
shortfall from a pool with no usable rank slots.
Predict some nonzero opportunity but fewer than
five changed truth ranks in 48 queries. Minimum is
one frozen-slate verification and one linear pass over
the existing candidates. Allow 50 CPU-s, 4 GiB
inclusive, a 100 wall-s limit and zero GPU.

### 2026-11-26 · Frozen read

The raw index contains 709,740 rows and 151,885
structure keys over all taxa. The merged index has
479,944 keys. Exact family, genus and species cover
146,414, 150,201 and 136,642 raw keys. Pooled COCONUT
and LOTUS annotations add 38,173 genus and 53,338
species keys outside the corresponding exact coverage.

| Label-free top-1 census | Confident distinct keys | Exact family annotated | Family collision / random LOTUS | Genus collision / random LOTUS |
|---|---:|---:|---:|---:|
| H1 K128 | 9 | 0 | undefined | undefined |
| NP500 right | 91 | 16 | 1.82× | .97× |
| NP500 swap | 42 | 5 | 0× | 0× |
| W1 disjoint | 21 | 0 | undefined | undefined |
| Public rehearsal | 166 | 0 | undefined | undefined |

The exact random-LOTUS collision rates conditional
on each rank's coverage are .03177 order, .02176
family, .004276 genus and .0002685 species. NP500
right's observed order and family collision rates
are .04167 and .03958. With only 16 annotated keys,
the family ratio is descriptive. The visible census
uses served v7 predictions on 400 public bags, with
all 1,213 physical IDs and all 400 top predictions
bound to the archived run. Zero exact annotations
among the 166 anchors means concentration is undefined.

| Full-population expected-tie MRR@25 | Queries | Forward-v3.1 | + taxonomy | Delta |
|---|---:|---:|---:|---:|
| H1 K128 | 154 | .20295 | .20295 | .00000 |
| NP500 right | 500 | .57976 | .57667 | −.00309 |
| NP500 table_perm | 500 | .09436 | .09436 | .00000 |
| W1 disjoint | 1,713 | .28339 | .28339 | .00000 |
| Synthetic single-family | 48 | .26778 | .26778 | .00000 |
| Matched uniform mix | 48 | .26778 | .26778 | .00000 |

NP500 right changed 47 orders, including 11 leaders.
Eight truth ranks improved and ten worsened. The
paired family interval for its delta is
[−.01058,+.00343], conditional on the realized batch
and the fitted prior. Right–swap median Spearman is
.20706 in both arms (416 usable bags). No W1 cell
changed. All four panel baselines reproduce the
prior frozen Forward-v3.1 read.

The six synthetic families each hold eight distinct
metric keys. The mixed batches contain four to six
families, max family share .25–.375 and HHI
.1875–.2813. Each allocation has 45 queries with
nontrivial same-formula margins. At most one
confident key per batch means the treatment abstains
in both allocations. The diffuse safety result is
therefore a no-op. The focused lift misses +.030 and
the NP500 swap passes .100. This closes the tested
confidence-and-shrinkage policy.

Index job 27355 used 11.17 CPU-s, 1.76 GiB sampled
peak anon and 3.35 GiB inclusive. The eager gzip
decode and parsing buffer account for the index
memory estimate being low. Read job 27358 used
12.22 CPU-s, 1.43 GiB sampled peak anon and 3.01 GiB
inclusive. Fixture job 27356 passed seven tests.
No GPU ran. The failed first read 27357 exited
before any scoring or outputs.

[Index receipt](../../data/tmp/codex_lotus_eb_20261126/index/taxonomy.json).
[Frozen report and source bindings](../../data/tmp/codex_lotus_eb_20261126/read/report.json).
[Per-query reciprocal ranks](../../data/tmp/codex_lotus_eb_20261126/read/query-rr.parquet).

### 2026-11-26 · Opportunity scope extension

The first optimistic slot diagnostic gives +.09541
on 16 queries. Test how much of that bound a
revealed family could realize. The diagnostic gives
all seven hypothetical peer votes to the cohort's
known family, with the same 20 pseudo-keys, .35
weight, log-ratio bound and family-only slots.
Actual family labels remain outside the label-free
ranking. Predict less than half the unconstrained
slot bound because annotated rivals frequently
share the target's occurrence family.

Include the full copy-guarded W1 census on 2,736
queries from the signed native tape. As in W1
disjoint, this census takes spectra and scores with
no truth labels for inference. Predict that fewer
than five confident winners have exact family
coverage. This is census-only and leaves the W1
disjoint ranking result in place. Budget 50 CPU-s,
4 GiB inclusive and 120 wall-s on two CPUs, zero GPU.

### 2026-11-26 · Slot opportunity and full W1 census

The known-family diagnostic gained +.01929 MRR@25
on the same 48 queries, improving seven. Free choice
of an eligible family-annotated rank slot yields
+.09541 on 16 queries, with the same result when
allowing any one of the four ranks. The pooled test
has rank headroom. In these batches the spectral
anchors cannot recover the context, and the tested
family tilt misses +.030 even when handed the
cohort's family. The arbitrary-slot bound assumes
the answer and provides no estimate of a realizable
taxonomic effect.

Full copy-guarded W1 has 26 confident distinct
winners among 2,736 queries, none with an exact
LOTUS annotation at any rank. Its random-baseline
ratio is undefined as on W1 disjoint. The census
does not estimate the biological concentration of
unmapped queries or any hidden batch.

The final opportunity and full W1 census job 27360
used 11.91 CPU-s, 1.37 GiB sampled peak anon and
3.22 GiB inclusive. The precursor slot-only job
27359 used 10.16 CPU-s, 1.32 GiB peak anon and
2.20 GiB inclusive. The signed primary evaluation
remained unchanged.
[Opportunity diagnostic and full W1 census](../../data/tmp/codex_lotus_eb_20261126/read/opportunity.json).
