---
date: 2026-12-12
line: discovery
arm: reaction-shift
status: completed
result: "41704 same 496 historical retained owners, direct K1 RR .25913→.20610 in W1, paired family SE .01203. Truth price identical 491. W1 4646 of 6944 rivals generated. N-free ≥4 O W1 R1 support 16.0% vs 88.8% pooled held."
topics: forward-model, inverse, library-matching, eval-protocol
code: scripts/discovery/reaction_memory_shift.py
scratch: data/tmp/discovery_reaction_memory_20261212/
---

## 2026-12-12 · What changes when opponents change?

[41692](2026-12-12_discovery_reaction-transfer.md) and [41672](2026-12-12_discovery_reaction-memory.md) via records find reaction-transfer. [Idea](../ideas/reaction-memory.md). W1 and history have the same spectra but W1 directly falls below chance on retained 15-way likelihood (exploratory point), history above. Hold fixed the same owners and retained answers across both. Is the gap direct evidence of shifts in competition or caused by availability? Use unweighted retained expected reciprocal under random ties, break out member and generated (anything outside member and not written) opponents, prevalence, pairwise win rate with ties weighted half. Include intervening W1 offers against history truth alias only where both camps grade the same exposed owner, and separately expose any differences in the signed answer price indicating different chemistry. Read chemistry and ion density, true and rival coverage and activation relative to donor counts, native marginal K1 entropy and likelihood ratios for all six 41688 tapes. Direct truth vs opponents and support measured using frozen targets solely as an explanation, no new issuance, no configuration choice or protected access.

Predict raw discrepancy −.046 of which ≥.020 survives matched retention. Generated W1 opponents will tie more often, and have greater mean independent evidence than history opponents. Expect oxygen-rich targets on W1/NP500/H1 to have ≥2× fewer R1 donors than FIT and a reduced or inverted site likelihood advantage. 3 CPUs, 6 GiB cap, 86s .008 CPU-h, 4 GiB mapped RSS/1.55 anonymous. Minimum from 41688+41692 without recalibration, issuer compilation and bootstrap ~15 CPU-s, ~3.44 GiB mapped RSS/.9 anonymous. No GPU, only aggregate audit preserved.

### 2026-12-12 · More evidence on the wrong structures

[41704](../../data/tmp/discovery_reaction_memory_20261212/shift.json) 2da671fb, 17.96 process CPU-s incl imports, 3.52 GiB RSS/1.12 anonymous. Reproduced all six independent direct reads exactly from frozen counts and chemistry. Exploratory unweighted truth-retained top-15, random ties. All comparisons below use independent log likelihood minus exposure without the incumbent.

**Same historical queries.** Of 845, history and W1 both retain 496 in 371 families, history alone 17, W1 alone 266. All 496 have W1 member truths. Direct RR .25913→.20610, Δ −.05303, paired family SE .01203, versus −.04612 unmatched. Among 491 with identical answer prices within 1e−9, Δ −.05323 SE .01164. W1-only .22160, history-only .214. Selection of retained answers attenuates the gap. On the 496, rival mean evidence .260→.580 vs answer .645→.644. Rival activation .368→.464 vs answer .493, true-vs-rival win .5631→.5094, tied pair share .2745→.3774. The scores do not reliably identify the best candidate even with pairwise accuracy slightly above .5.

W1 candidates flagged member and unwritten in the signed archive are members. The remaining 4,646 of 6,944 rivals are treated as generated. Generated rival evidence .694, activation .509, member .350 and .343 respectively. These are rival-weighted means. Against generated opponents alone, the 496 truths achieve RR .30587 vs .31474 random conditional on their slate widths, pair win .50855 with .378 ties. Against member opponents alone, 378 owners have ≥1 rival, RR .40196 vs .42368 random, pair win .47624 with .472 ties. These give each eligible owner equal weight. Both classes are difficult. Generated prevalence alone does not explain the contrast. No randomized intervention isolates the upstream ranking and selection mechanisms.

**Regime and chemistry.** Mean raw peaks include all scans, site statistics only precursor-compatible [M±H] scans. Support counts an owner as covered if at least one usable K1 partition exists. Activation and R1 and R2 support count site-polarity opportunities. NLL is exposure then full conditional on correct structures. N-free O4 denotes no nitrogen and four or more oxygens.

| Retained | N-free O4 / total | Scans | Peaks | Coverage | Sites | Active truth / wrong | R1 / R2 | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FIT-held | 3/3531 | 5.9 | 1018 | .988 | 5.84 | .697 / .404 | .888 / .588 | 1.287→.954 |
| Prospective | 63/1223 | 6.1 | 1098 | .901 | 5.07 | .653 / .491 | .736 / .424 | 1.269→1.011 |
| History | 167/513 | 2.4 | 422 | .719 | 4.14 | .491 / .367 | .458 / .203 | 1.151→1.000 |
| W1 | 224/762 | 2.5 | 477 | .739 | 4.06 | .545 / .514 | .522 / .230 | 1.189→1.023 |
| H1 | 91/122 | 13.0 | 515 | .434 | 2.25 | .533 / .498 | .354 / .131 | 1.200→1.165 |
| NP500 | 183/474 | 7.1 | 1703 | .698 | 3.63 | .538 / .490 | .340 / .120 | 1.223→1.148 |

N-free O4 W1 R1/R2 .160/.035, NLL 1.128→1.108, NP500 .195/.048, 1.206→1.196, H1 .293/.098, 1.161→1.144. FIT-held contains 3,521 N-bearing truths of 3,531. Density alone is inadequate. Even on 516 N-bearing W1 queries, with NLL 1.209→1.011, RR .216 and pair win .533 lag the 332 nitrogen-bearing history queries (.293, .609). The next discriminative test should choose similar, strong, often generated competitors from the outset and broaden measured reaction support in allowed chemistry before extrapolating a FIT-held result.
