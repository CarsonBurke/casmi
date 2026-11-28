---
date: 2026-11-28
line: ranker-union
arm: clean-writer-formula-center
status: completed
result: "Formula-relative K16 W1 MRR .638→.728, chemistry .808→.820 (+.012 [.002,.022]), C3 .360→.570. H1 −.052 and historical NP500 −.024. Matched SwapGuard fails at perm .318, rho .824."
topics: writer, neural-ranker, formula-adduct, eval-protocol, shortcut-leakage
parent: 2026-11-28_ranker-union_clean-writer-reach-and-order.md
scratch: data/tmp/ranker_union_20261128/clean-writer-formula-center/
---

## 2026-11-28: clean-writer-formula-center (ranker-union)

Reuse the 876,213 exact drawings and five frozen W1 family
folds from the clean Writer K16 replay. Center each Writer
log score at its query/formula mean, retain log issuance
rank and add the explicit independent append source flag.
The previous four-feature replay centered on the query.
Use the same 300-round capped-prior Stage2-v5.3 recipe.
Predict the formula-relative variant retains at least .010
chemistry-weighted gain against the official archived .80782,
with absolute change below .005 from the query-centered replay.

Fit an all-W1 export for diagnostic H1 and NP500, never training
on those panels. Use the complete frozen historical parent
and signed blind K16 Writer offers for both. The historical
NP500 parent uses supplied formulas. Keep the 154- and
500-query denominators and report this scope explicitly.
Use same-acquisition and permuted clean outputs for the
matched historical NP500 guard. The incumbent capped prior
already fails the fixed-shelf guard, so predict this recipe
will also fail unless the added evidence changes that order.
Release qualification requires a separate served comparison.

The W1 floor is one read of 876,213 draws, one feature matrix
per fold, and five 300-round booster fits. Estimate
900–1,200 CPU-s, 5.8–6.7 GiB anon and 225–320 elapsed seconds.
Use four CPUs, 8 GiB cap and 390 seconds via cpujob. Full
export is one additional 300-round fit, 220–360 CPU-s,
5–7 GiB anon, four CPUs, 8 GiB cap and 150 seconds. No GPU
for ranking. H2 stays sealed.

The H1/NP500 canonical reader needs 2,447/7,984 issued
drawings across 1,997/3,569 existing scans. Its floor is
20,862 conditional/prior likelihoods in total. The W1
reader already timed 54,578 likelihoods in 61.57 seconds
with 3.18 GiB anon and 2.73 GiB reserved. Shared GPU
startup and shape capture add to the implied 24 seconds
of work. Predict 50–130 wall seconds and up to 3.4 GiB anon
and 3.0 GiB device for both panels in one admitted lease.
Declare 4.25 GiB host and 4 GiB device, four CPUs and 180 s.
For the held ranks, the floor is one feature/prediction
pass on 21,913 H1 and 32,258 NP500 drawing rows, plus
paired family resampling. Predict 6–25 CPU-s and .7–1.2
GiB anon, two CPUs, 1.75 GiB cap and 60 s.
The SwapGuard reuses kaggle-v8's exact right and permuted
candidate and canonical tapes. Its floor is two prediction
passes on 500 complete fixed K64 owners with at most 8,000
clean rows per view, and one common-key rank comparison.
Predict 6–30 CPU-s and .7–1.3 GiB anon, two CPUs, 2 GiB cap
and 80 seconds. Keep both the original .090/.12 gate and
the release owner's .100/.25 gate in the report.

[Previous paired replay](2026-11-28_ranker-union_clean-writer-reach-and-order.md) ·
[Prior shortcut guard](2026-11-28_ranker-union_incumbent-plus.md).

### 2026-11-28 · Feature and physical read receipts

The five new fields are formula-relative conditional canonical
log likelihood, canonical PMI, and issued log likelihood, plus
log issuance rank and independent append provenance. The mean
for each log score uses finite values from the appended draws
within one query and normalized issue formula. A singleton
has zero centered score. Original parent drawings retain
their features, including when a Writer offer shares their
metric key. All five fields follow the historical Writer
dropout. This arm tests the source flag and the formula
centering together.

GPU 29165 scored the unchanged 2,447 H1 and 7,984 NP500
offers against their signed physical bags and donor plans.
All offered rows remain, with 5/9 null canonical scores.
The BF16 read used 8.40/9.75 reader seconds and
1.92/2.65 GiB reserved device memory. Peak anon was 2.96
GiB across the job. The held read appends 2,210/7,471 new
exact keys to the respective historical fixed shelves.
The clean Writer always inferred its formula from spectra.

[H1 canonical reader](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/canonical/h1-k128/manifest.json) ·
[NP500 canonical reader](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/canonical/np500-k128/manifest.json).

### 2026-11-28 · W1 family-held ranker

All five frozen folds held out their own families. The
formula-relative and query-centered fits score identical
exact candidate keys. MRR@25 uses expected ties. Intervals
use 5,000 paired family resamples.

| W1 read | Archived v5.3 | Formula-relative | Paired gain, 95% CI |
| --- | ---: | ---: | ---: |
| Disjoint | .63792 | .72767 | +.08975 [.07506,.10530] |
| Chemistry-weighted | .80782 | .82029 | +.01247 [.00173,.02245] |
| Board class mix | .64052 | .72419 | +.08367 [.07027,.09750] |
| C1 | .70958 | .72930 | +.01972 [−.00760,.05148] |
| C2 | .85883 | .85637 | −.00246 [−.01079,.00569] |
| C3 | .36029 | .56957 | +.20928 [.17688,.24119] |

In the chemistry weighting, newly reachable keys contribute
+.02419 [.02035,.02938] and ordering shared keys contributes
−.01172 [−.02136,−.00357]. Compared with query centering,
the combined formula/source change loses .00505 unweighted
[−.00963,−.00050] and .00126 chemistry-weighted
[−.01032,.00745]. CPU 29164 used 1,038.78 CPU-s, 270
scoped wall seconds and 6.67 GiB peak anon.
[OOF receipt](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/fit/oof/manifest.json).

### 2026-11-28 · External fixed-shelf transfer

The 1,713-query export has the same features and fits only
W1, while the external controls are the separately signed
all-W1 incumbent on the same original parent drawings.
All 154 H1 families were unseen in W1. None of the held
exact truth keys occurs in the W1 ranker roster.

| Panel | Incumbent MRR@25 | Formula-relative K16 | Paired gain, 95% CI |
| --- | ---: | ---: | ---: |
| H1 historical K128, 154 | .52220 | .47059 | −.05160 [−.07780,−.02746] |
| NP500 supplied-formula parent, 500 | .78269 | .75918 | −.02351 [−.03775,−.00910] |
| NP500 unseen W1 families, 148 | .78493 | .77191 | −.01301 [−.04201,.01434] |

H1 retains the same 126 reached truths. On NP500, four new
truth keys increase reach from 475 to 479. The proposal term
adds .00233 [.00000,.00696] and the shared ordering term
loses .02584 [−.03953,−.01223]. These controls use archived
reader values on original drawings. The new rows carry clean
Writer evidence, with no fabricated historical reader values.
The results qualify neither a blind NP500 parent nor live
Stage 2 parity.

Restrict the extended scores to the original parent keys
after scoring the full shelf. H1 then scores .51004 versus
.52220 on the incumbent, a change of −.01215
[−.03121,.00526]. The appended false rivals account for the
other −.03945 [−.05460,−.02624]. NP500 on original keys
scores .76575, down .01694 [−.02983,−.00439]. Its appended
rivals cost .00890 [.00489,.01356] on shared truths before
crediting the four newly reached truths. This post-score
restriction fixes the comparative feature context.
[Append displacement](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/displacement.json).

CPU 29168 exported the diagnosis model in 253.55 CPU-s and
5.23 GiB peak anon. CPU 29169 scored both panels and published
the full paired query outcomes, including those without hits.
[Export](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/fit/export/manifest.json) ·
[H1 held read](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/held/h1/manifest.json) ·
[NP500 held read](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/held/np500/manifest.json).

### 2026-11-28 · Read the 123-feature release recipe on the same external shelves

The lead set a lower 95% confidence bound of −.01 on
both transfer panels for the earlier query-centered arm.
Reuse its already exported guard-preflight predictor on
the identical parent and clean offer inputs. Expect the
H1 false-rival displacement to persist. No new fit or
GPU scoring enters this 54,171-row read. Predict 6–25 CPU-s,
two CPUs, 1.75 GiB cap and 60 seconds.

CPU 29171 scores both external cohorts with the signed
123-feature W1 predictor. It gives H1 .46389 versus .52220,
delta −.05831 [−.08380,−.03487], and historical NP500 .76033
versus .78269, delta −.02235 [−.03714,−.00709]. Both lower
bounds miss the −.01 requirement. This resolves the fixed
held gate for the earlier arm on these identical shelves.
The release owner received the read and controls any fallback.
[H1 query-centered](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/held-query-centered/h1/manifest.json) ·
[NP500 query-centered](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/held-query-centered/np500/manifest.json).

### 2026-11-28 · SwapGuard retry admission

Job 29170 hit its 2 GiB host allocation while preparing
the original NP500 parent. The aligned right/perm scorer
also streams the projected structure metadata from the
2.5 GiB catalogue file for the historical feature values.
The original memory estimate included only the two scored
outputs. Cancel the throttling attempt before any score
publication and rerun once under 4.75 GiB, two CPUs and
120 s. The full preflight, which also fitted a W1 booster,
measured 5.29 GiB anon. Forecast 20–60 CPU-s and 2.1–3.8
GiB anon for the replay alone.

CPU 29173 scored both official 500-query acquisition
assignments with their independent blind K16 outputs.
Right MRR@25 is .75918 and permuted MRR@25 is .31809.
The median common-key Spearman is .82418 over 429 usable
queries and 9,646 common finite keys. Both the original
.090/.12 and release .100/.25 thresholds fail. The right
view adds four truths and the permuted view adds none.
The transfer harm and the guard close this 124-feature arm.
The 123-feature query-centered recipe also fails the
release guard at .32178 permuted MRR and .84242 rho.

The retry used 7.35 scoped CPU-s and 2.44 GiB peak anon.
This guard uses the official NP500 donation, fixed
historical parent geometry and fresh Writer on both
assignments. It does not qualify blind live Stage 1 or
an additional shuffle. No T4 release run or submission
was made. H2 stayed sealed.

[Formula-relative SwapGuard](../../data/tmp/ranker_union_20261128/clean-writer-formula-center/guard/swapguard.json) ·
[Query-centered SwapGuard](2026-11-28_kaggle_active-v8-clean-writer.md#2026-11-28-matched-swapguard-rejects-the-frozen-recipe).
