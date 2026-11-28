---
date: 2026-11-28
line: ranker-union
arm: isotope-lattice-selector
status: completed
result: "Selector replacement fails: raw formula top-3 .767 W1 and .760 H1 against legacy top-1 .939 and .974. Versus old raw Top3, V7 K128 recall falls .138 [-.180,-.095] on chemistry-weighted W1 and .104 [-.182,-.032] on H1."
topics: formula-adduct, retrieval-recall, forward-model, training-recipe, eval-protocol, speed
parent: 2026-11-28_ranker-union_formula-picker.md
scratch: data/tmp/ranker_union_20261128/isotope-lattice-selector/
---

## 2026-11-28: isotope-lattice-selector (ranker-union)

Predict a formula directly from observed acquisitions. Enumerate the
registered native composition index within 20 ppm of each plausible
adduct's neutral mass. Use recorded valid adducts and bounded common
adducts of the recorded polarity when the adduct is missing. Across
each query, deduplicate formulas and preserve every candidate through
scoring. Include measured precursor isotope residuals where observed,
and count each product peak once when the Physics-v6 formula lattice
can explain its mass. Retain a top-two or top-three output from
the same menu. The legacy shortlist has no role in fitting.

Reuse the v6 residue-index matcher and native carrier and isotope
geometry. Group compatible formula hypotheses by element support.
Search their shared envelope once, then intersect the exact matched
fragment counts with each original count box. Require parity with
the existing single-formula matcher. Fit a small supervised ranker
on the signed V4 family/copy routes. Score each fold from an
excluded-fold fit and reserve independent selection owners. Fit a
full V4 model for the held reads. H2 stays sealed.

The previous stock picker on raw W1 reached .8202/.9060 and on H1
.6948/.9221 at one/three. Predict that the new evidence improves
at least one of those top-three reads by .015 on the comparable
window. The baseline targets are .939 W1 and .974 H1 for legacy
top one. Predict that top three can approach H1 but that top one
will remain lower on both. W1 raw physical precursor and exact
archived neutral-mass replay are separate. The archive supplies a
frozen context for pairing and uses a simulated precursor policy
on part of W1. Report menu reach, top one, top three, and paired
family intervals on the complete 1,713 W1 and 154 H1 denominators.

Measure exact held feature preparation first. Earlier monoisotope
H1 took 18.2 CPU-s for 16,297 formulas. The native lattice scan on
known formulas took 9.79 CPU-s for 9,848 acquisitions with additional
controls. Exact envelope sharing should reduce the per-hypothesis
cost. Predict 15–160 CPU-s on H1 (3 CPU-s feature/I/O floor), two
CPUs, 2.5 GiB host, and 180 wall seconds. W1 raw and archived-mass
contexts share the same measurement store. Predict 30–260 CPU-s per
W1 context (6 CPU-s floor), two CPUs, 2.5 GiB and 240 wall seconds.
Estimate all-V4 cost from that physical work before queueing full
feature tapes and fits. No GPU work for the first extraction.

[Previous raw picker](2026-11-28_ranker-union_formula-picker.md) ·
[Native lattice audit](2026-11-28_specworld_physics-v6-ceiling.md).

### 2026-11-28 · Match the held precursor context

Project the same frozen W1 pool query masses that the legacy
formula archive used. The pool has a constant mass per query
for 1,712 of the 1,713 signed owners. Retain the unmatched owner
with an empty matched menu. Build an independent raw context on
all owners. Both keep the exact 4,282 signed W1 scans. H1 keeps
the 154 measured owners and 1,997 scans. No target enters the
projected window data. Expect 3–15 CPU-s from one 1.245 GB
receipt check and projected read, with a 1–2 CPU-s floor,
.6–1.0 GiB anon, two CPUs, 1.5 GiB and 45 wall seconds.

CPU 29020 verified both W1 lanes have byte-identical physical
scan ordinals and found 1,060 different neutral window centers.
The projection took 1.293 CPU-s and .572 GiB anonymous.

Price complete V4 extraction with a label-free profiling sample
across mass and acquisition-count strata from the signed fold
roster. Measure actual formula rows and physical geometry with
the production scorer and count matches without exporting training
features. Use 300–1,000 physical query bags, preserve stratum
weights for extrapolation, and report fixed costs separately
from scoring. Expect 8–110 CPU-s with around 3 CPU-s minimum for
metadata and residue-index reads, under 1.25 GiB anonymous, two
CPUs, a 2.5 GiB cap and 150 wall seconds. Full-V4 work awaits
the observed profile. This profile supplies no fit or accuracy
evidence.

CPU 29021 measured 34.97 CPU-s at .675 GiB anonymous for 154 H1
queries, 1,997 scans and 16,611 distinct formula rows, with 206,815
admitted formula/adduct/acquisition observations. On the 600 V4
owners, CPU 29022 measured 32.28 scoring CPU-s for 40,290 rows from
1,679 scans and 113,993 admitted observations. Peak anonymous was
.723 GiB. The projected full V4 cost is 12,935 CPU-s for about
16.14M rows and 45.67M observations with the serial reader.

Compare the exact same V4 600-owner stratum sample once with one
worker and once with four. Reuse shared read-only peak/index maps
and one bounded lattice cache per worker. Verify feature bytes
match in publication order. Price 60–110 CPU-s total, with an
8.1 s ideal four-worker wall floor and 12–27 s expected four-worker
scoring wall. Allow .9–1.3 GiB anonymous, four CPUs, 2.5 GiB host
and 150 seconds. Formula matching retains the same response law.

### 2026-11-28 · Full routed extraction and fit budget

CPU 29024 reproduced the exact feature digest at one and four
workers. The scored sample took 30.33 wall seconds and 30.26
CPU-s at one worker, and 12.49 wall seconds and 43.79 CPU-s at
four, with .89 GiB peak anonymous. Project about 17,546 CPU-s
for all four production roles. The observed serial scorer
projects about 12,125 CPU-s of identical work, or 3,031
aggregate wall seconds at perfect scaling on four CPUs.
Expect 1,240–1,320 seconds per production role before output
and variation. Allow 2,100 seconds and 2.5 GiB per four-worker
job, with about .7 GiB of resident maps and runtime fixed
state before worker scratch and output chunks. The 134-owner
selection role uses one CPU, 1.5 GiB and 90 seconds, with
about 8 scored CPU-s projected and roughly .6 GiB fixed state.

Train one stock model and four excluded-fold models on the
same signed tape. The stock fit consumes about 16.1M rows
and each complement about 12.1M. Twelve float32 columns
account for about .72 GiB and .54 GiB respectively, before
groups and learned histograms. Budget 200–700 CPU-s per fit
for parquet materialization, binning and bounded histogram
passes, with an estimated 100–300 CPU-s floor for binning
and the measured selection-plateau hypothesis. Expect
2.6–3.7 GiB anonymous for stock and 2.1–3.2 GiB for a fold.
Allow four CPUs, 5 GiB and 360 wall seconds each. Expect the
held replay and paired bootstrap to cost 2–30 CPU-s per panel,
with roughly 1 CPU-s input/aggregation floor and .6 GiB
expected anonymous (two CPUs, 1.5 GiB and 90 seconds). OOF
aggregation processes the complete four folds in one pass.
Budget 10–70 CPU-s, floor about 6 CPU-s for signed inputs and
key joins, around 1.5 GiB expected anonymous (two CPUs,
3 GiB and 150 seconds). This phase uses no GPU work.

Re-extract H1 on the production implementation and check the
first H1 profile's feature bytes. The earlier profile preceded
parallel publication and fallback-adduct corrections. Expect
30–45 CPU-s, about 3 CPU-s of fixed work, roughly .7 GiB anonymous,
one CPU with a 1.5 GiB cap and 90 wall seconds.

### 2026-11-28 · Sealed held features

H1 production replay CPU 29043 exactly matched the original
features and query Parquet bytes. It took 40.25 CPU-s at .672
GiB anonymous and retained 16611 formula rows across 154 owners.
The raw W1 tape (CPU 29025) retained 164601 rows and 1711
nonempty menus, using 143.17 CPU-s and .967 GiB anonymous.
The archived-mass W1 tape (CPU 29027) retained 155839 rows
and 1712 nonempty menus, using 165.10 CPU-s and 1.040 GiB
anonymous. Owner 910 has no archived center and remains in the
denominator. The signed selection tape (CPU 29032) retains all
134 owners, with 12790 rows, 21.62 CPU-s and .981 GiB anonymous.
The full production tapes are jobs 29028–29031, complement and
stock fits 29033–29037, held reads 29038–29040, and the OOF read
29041. The 32 focused tests passed in CPU job 29042.

Before fitting, the complete W1 menu contains the exact
formula for 1666/1713 (.97256) raw and 1700/1713 (.99241)
archived-mass owners. All 34 coverage changes favor the archive
context, paired delta +.01985 [.01328,.02711]. The analogous
chemistry-weighted reach is .97657 and .99489, delta +.01832
[.01200,.02533]. The raw and archived top-one nearest-mass
controls are 431 and 300 queries, respectively. The two contexts
change which candidates compete for rank even when both admit
the truth. No held read changes the fitting recipe.

### 2026-11-28 · Fixed V7 hedge

After the formula read, run the first three raw formula lanes
through the stock V7 encoder on W1 disjoint and H1. Keep one
global K128 after exact-key deduplication and reuse the same
posterior-rank allocation as the older Top3 arm. Use the W1
catalogue exclusion ledger for all 739 C3 owners, including
for any proposed matching exact key. Compare against the signed
old raw Top3 and first-legacy-formula V7 at K128. Expect to
improve on old Top3 only if enough additional correct formulas
surface in the three lanes without diluting the key budget.
Predict that H1's old .584 R@128 will rise by at most .03 and
that first-legacy-formula V7 will remain stronger on H1.

H1/W1 previously ran 455/5093 formula lanes. A held prep costs
about 1–6 CPU-s (1 CPU-s floor), about .6 GiB anonymous,
two CPUs, a 1.5 GiB cap and 60s. Prior GPU encodes took
9.79/24.96 seconds including setup; budget H1 10–35 and W1
23–60 GPU-s, with a 4/12 GPU-s floor for the physical spectra
and batched formula heads. Use gpuscope 2.5 GiB host and 2 GiB
VRAM, two CPUs and per-attempt limits of 75/105 seconds. The
same old K512 source scored about .34M/8.29M drawing comparisons
in 4.96/374.87 wall seconds. A smaller K cuts key lookups
while the formula pools can change the dense comparison work.
Allow H1 15–135 CPU-s and W1 240–1500 CPU-s, floors 7/60 CPU-s
for cached comparisons and exact key reads. Allocate four CPUs,
2.5/3.5 GiB, and 110/660 wall seconds for scoring, issuance
and the paired family read. Expect about .9/1.6 GiB anonymous.
This is a proposal and fixed source-order test, with no learned
set ranker or release step.

### 2026-11-28 · Sealed V4 production tapes

| Fold | Owners with nonempty menus | Formula rows | CPU-s | Peak anon (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 60941 | 4329335 | 5079.83 | 1.375 |
| 1 | 59370 | 4480765 | 5609.50 | 1.382 |
| 2 | 61107 | 4438108 | 5465.71 | 1.918 |
| 3 | 58982 | 4411524 | 5440.28 | 1.632 |

All 240400 owners have menus. The full tape is 17.66M rows and
.789 GiB of dense float32 features. Total extraction used
21595.32 CPU-s (6.00 CPU-hours), 23% above the sample projection.
The full fold tapes contain 9.4% more rows than projected.
The longest extraction used 1624 wall seconds. Tape construction
is a one-time cost independent of tree fitting.

### 2026-11-28 · Extend the first fit to the registered loss plateau

Stock and the first three complements reached the original
imported 300-tree limit with independent selection NLL still
improving. The stock NLL at rounds 250, 275 and 300 was
1.23088, 1.20859 and 1.18952. The stock job used 572.8 CPU-s,
with 148.11 tree-fit wall seconds and 3.3 GiB anonymous.
Complements used 467.6–481 CPU-s. The fit refused to publish
any capped checkpoint, so no held outcome was read. Cancel
and replace the remaining cap-limited complement.

Keep the same features, training objective, selection NLL,
30-round patience and tree parameters. Increase the safety
limit to 2400 rounds, based solely on the independent selection
curve. The measured rates are about .49/.40 wall seconds and
1.9/1.6 CPU-s per stock/complement tree, including binning
amortized over the first 300. Price the worst case at
4600/3850 CPU-s and 1195/980 wall seconds with observed input
materialization. Use 5 GiB and four CPUs per fit, with
1350/1150 wall-second caps. Expect 3.3 GiB stock and 2.8 GiB
complement anonymous, with a .789/.59 GiB bare feature-matrix
minimum. The exact registered binning and full-row tree passes
must be repeated once because the first attempt published no
checkpoint. Read the held panels only from proven plateau fits.

### 2026-11-28 · Held formula result

CPU 29057 selected stock round 1211 after 1241 complete full-row
rounds, with NLL 1.01760 on the 126 covered selection owners.
Tree fitting took 610.68 wall seconds, including bin construction.
The complete fit used 2301.85 CPU-s and 3.465 GiB anonymous.
The fit selected no parameter from held queries. The held reads
29062–29064 use the sealed stock model.

| Signed panel | Menu reach | Selector top 1 | Selector top 3 | First legacy formula | Old raw picker top 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W1 raw, 1713 queries | .97256 | .56976 | .76708 | .93929 | .90601 |
| W1 raw, board chemistry | .97657 | .50359 | .69906 | .94193 | .91121 |
| W1 raw, board class mix | .96300 | .56344 | .75114 | .94487 | .89729 |
| W1 archived mass, 1713 queries | .99241 | .47869 | .71687 | .93929 | — |
| H1 raw, 154 queries | .99351 | .42857 | .75974 | .97403 | .92208 |

Raw selector top-three minus old raw picker is −.13894
[−.15756,−.12105] on W1 and −.16234 [−.23721,−.09150]
on H1. The chemistry-weighted W1 delta is −.21215
[−.26505,−.15819]. All intervals are paired 95% family
bootstrap. Against first-legacy-formula accuracy, top-three
deltas are −.17221 [−.19320,−.14997] raw W1, −.22242
[−.24620,−.19883] W1 archived mass, and −.21429
[−.28481,−.14283] H1. Archived mass replay raises menu
reach by 34 W1 queries and puts 86 fewer formulas in the
top three. The raw W1 menu misses 47 truths and ranks 352
present truths below three. H1 misses one in the menu and
ranks 36 present truths below three.

The registered improvement did not materialize. Formula
ordering accounts for most misses in this arm. The held
comparison changes the feature set, fit distribution and
scorer together. It does not isolate an effect from isotope
or fragment evidence. The replacement gate failed.

[Raw W1](../../data/tmp/ranker_union_20261128/isotope-lattice-selector/reads/w1-raw/manifest.json) ·
[Archived-mass W1](../../data/tmp/ranker_union_20261128/isotope-lattice-selector/reads/w1-legacy-mass/manifest.json) ·
[H1](../../data/tmp/ranker_union_20261128/isotope-lattice-selector/reads/h1-k128/manifest.json).

### 2026-11-28 · V7 proposal and fixed source order

The 455 H1 and 5098 W1 lanes used the same stock V7 checkpoint
and the sealed Top3 receiver. Both issue one global K128. H1
issued 13492 unique query-key rows and W1 188128. The W1 catalogue
mask covered all 739 C3 owners with zero exact truth hits
from those rows. Ranks are the issued ordinal, including the
fixed posterior-rank allocation, and ties use the issued order.

| Signed panel | Selector V7 R@128 | Old Top3 V7 R@128 | First-legacy-formula V7 R@128 | Selector V7 MRR@25 | Old Top3 V7 MRR@25 | First-legacy-formula V7 MRR@25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 disjoint | .38762 | .45417 | .48511 | .17427 | .23500 | .26708 |
| W1 board chemistry | .48360 | .62131 | .65123 | .21601 | .35979 | .40278 |
| W1 board class mix | .40701 | .48816 | .53148 | .18229 | .24855 | .28904 |
| H1 | .48052 | .58442 | .69481 | .09360 | .12195 | .18863 |

Against the old Top3 picker on W1 chemistry, the K128 recall
delta is −.13771 [−.18050,−.09526]. Its MRR delta is −.14378
[−.18132,−.10880], with −.09292 [−.12996,−.05912] due to
changed coverage and −.05086 [−.07334,−.03306] on jointly
covered truths. On H1 the recall delta is −.10390
[−.18239,−.03226] and MRR delta −.02835 [−.05574,−.00494],
with point contributions −.02067 and −.00768. Against
first-legacy-formula V7, MRR changes by −.18677
[−.22338,−.14982] on W1 chemistry and −.09504
[−.13620,−.05534] on H1.

The local GPU V7 encode attempts took 10.13 seconds on H1
and 11.66 seconds on W1, including setup and publication.
CPU nomination took 8.54 and 74.65 wall seconds respectively.
The 26.03 and 90.51 second CPU jobs include issuance and the
paired family read. This is local component timing. The formula
replacement gate stopped the learned set ranker and its end-to-end
Kaggle eligibility read. H2 stayed sealed.

[H1 V7](../../data/tmp/ranker_union_20261128/isotope-lattice-selector/v7/h1-k128/read.json) ·
[W1 V7](../../data/tmp/ranker_union_20261128/isotope-lattice-selector/v7/w1-raw/read.json).

### 2026-11-28 · Complete family/copy-routed OOF

| Fold | Best round | Rounds run | Tree fit wall seconds | Full-job CPU-s | Peak anon (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 978 | 1008 | 393.08 | 1641.75 | 3.237 |
| 1 | 1437 | 1467 | 555.10 | 2341.72 | 2.959 |
| 2 | 1427 | 1457 | 522.80 | 2198.06 | 3.063 |
| 3 | 1350 | 1380 | 467.84 | 1930.07 | 3.273 |

The four complements score 240400 unique excluded owners with
240391 covered formula menus. CPU 29065 verified each fit's exact
owner, key, copy group and family ancestry. Exact formula top-one
is 164994/240400 (.68633) and top-three is 212310/240400 (.88315).
Nearest absolute precursor error is .29086/.49243 and fragment
TIC alone is .11281/.18277. No model used a legacy Stage-1 value
or held-panel outcome for fitting. All five fits reached the
independent loss plateau before the safety limit. These are CPU
tree fits, with full-row rounds averaging .34–.49 wall seconds.

[OOF receipt](../../data/tmp/ranker_union_20261128/isotope-lattice-selector/reads/oof/manifest.json) ·
[Stock fit](../../data/tmp/ranker_union_20261128/isotope-lattice-selector/fits/stock/manifest.json).
