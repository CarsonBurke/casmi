---
date: 2026-12-12
line: discovery
arm: reaction-breadth
status: completed
result: "41735 B4-internal 9618 of 11512 O4 N-free sites long H-rich. Site NLL FIT .8881, pooled .6474, homolog-blocked .6699. Measured reciprocal changes 25 at .66, 10245 N-bearing .846."
topics: library-matching, inverse, forward-model, instrument-shift
code: scripts/discovery/reaction_memory_breadth.py
scratch: data/tmp/discovery_reaction_memory_20261212/
---

## 2026-12-12 · Does the supplemental effect span chemical families?

Records find homolog series returned none. [41724](2026-12-12_discovery_reaction-supply.md) and [41672](2026-12-12_discovery_reaction-memory.md) motivate a concentration check on this [attempt](../ideas/reaction-memory.md). Same signed anonymous B4 internal deployment-only training diagnostics as 41724, no score or row exports, inference, evaluation, promotion, outside comparisons, or exposed/protected data. Extend 41724 in-memory geometry with its already loaded composition and two side masses, and inspect max-normalized peak ratios via the measured signed scan table. Verify exact 41724 event counts, NLL, and changed-partition accuracy before reading additions.

Four recording/skeleton-component exclusions retained. On top of each leave out B4 donors with (i) identical full formula, (ii) identical C/H-homolog series, same non-C/H counts and same H−2C, (iii) identical counts of all heteroatoms allowing any C, H, (iv) all other nitrogen-free owners. Fixed FIT table remains constant. Profile N-free ≥4 O, its long H-rich subset (C≥18 and 2H≥3C), remainder, and those marked forced. Series are proxies, not scaffold identity. Read concentration by formula, series and R2 context. Decompose matched discrimination into side-blind activation and direction. For reciprocal assignment, require same exposed opportunity, same held quarter, same formula but different measured owner, identical two masses within .0002 Da, different R2 context. Within 1 mDa rounded cells, form disjoint site pairs in signed owner order and report support. Compare ordered log likelihood to swapping observations, and rank measured log ratios of complementary side base-peak fractions by the predicted log side activation ratio. Require the same ≥1% ion and precursor criteria. Use a .01 floor and highlight ≥ln(2) changes in log ratios. Multiple positions can vote on one owner pair. Changed sides are not necessarily certified positional isomers.

Predict large concentration (>60% N-free ≥4 O opportunities from long H-rich) and ≥.04 nats of improvement remaining after homolog exclusion. Among remaining non-long examples predict lower benefit than long ones. Expect <100 informative reciprocal measured outcomes and limited firm inference from ratios. CPU only, 3 threads 6 GiB 70s .006 CPU-h 3 GiB RSS/1.7 anonymous vs 41724 10.77 CPU-s 2.65 RSS/1.53 anon, plus pass over matching peaks, extra formula-key tables for same contexts and reciprocal diagnostics. Fixture for masking and ratio 1 CPU 3G 35s .002 CPU-h and .75 GiB anonymous vs 41723 7s/.62. Only aggregate output.

### 2026-12-12 · Transfer beyond series, concentrated by chemistry

41732 passed eight fixtures including side-ratio signs. [41735](../../data/tmp/discovery_reaction_memory_20261212/breadth.json) aea9f75d, 14.70 process CPU-s, 2.61 GiB RSS/1.96 anonymous. The full physical arrays remained resident through frequency estimation in order to query ratios, accounting for excess anonymous memory. Move their reduction ahead of fitting in follow-ons. Added optional in-memory enrichment callback to 41724 source. Matched all reference strata in events, changed comparisons, conditional NLL and paired discrimination before reading further. Every scan's maximum was 1, all paired response marks agreed with measured directional peaks.

Only B4 donor chemistry was blocked. FIT counts were constant. Oxygen-rich denotes N-free ≥4 O. H-rich subset C≥18, H≥1.5C. The hetero exclusion matches every non-C/H count simultaneously. Every B4 complement also excludes the full receiving quarter.

| Oxygen-rich subset | Opportunities / usable owners | FIT NLL | Pooled | Exclude formula | Exclude homolog | Exclude hetero | Only N-bearing extra |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 11512 / 1100 | .8881 | .6474 | .6512 | .6699 | .7177 | .7660 |
| H-rich | 9618 / 717 | .8378 | .5649 | .5662 | .5844 | .6413 | .6909 |
| Other | 1894 / 383 | 1.1436 | 1.0664 | 1.0825 | 1.1038 | 1.1056 | 1.1478 |

The top ten of 367 homolog groups account for 3,220 opportunities. Top ten of 1,321 R2 environments account for 4,146. Owner-average difference under homolog blocking −.2395 SE .0147 H-rich and −.05185 SE .01434 others. On 465 changed partitions against selected native rivals, FIT .4860, pooled .5860, formula-blocked .582, homolog-blocked .574, hetero-blocked .551, only N-bearing extra .545. Direction-only .545, side-blind .569, reversed .534. H-rich 317 pairs .464→.601, remainder 148 pairs .534→.554. This suggests some local chemistry persists across related series but the largest gains concern a restricted group.

Measured same-composition paired observations use half credit for ties. Counted 105 oxygen-rich differing-site paired observations on 75 owners, 25 with different outcomes .540→.660 (.620 homolog-blocked), no opposite single-side activations. Twenty-nine ≥2-fold side peak-ratio changes .517→.586 (16 formula clusters, SE .083, .552 homolog-blocked), including only 13 outside H-rich on three formulas. Weak evidence for relative side strength. The N-bearing control yielded 20,027 matched site pairs, 10,245 differing outcomes .820→.846 (.844 homolog-blocked), 912 opposite single-side activations .911→.930, 12,894 ratio changes .645→.656 (.653 homolog-blocked). Ratio changes include censored responses, so their performance can come from activation. This is not an independent test of quantitative intensity.

Deployment-only anonymous training statistics. No protected or exposed comparison, evaluation, promotion, inference or score export.
