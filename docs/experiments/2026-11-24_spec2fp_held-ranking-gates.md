---
date: 2026-11-24
line: spec2fp
arm: held-ranking-gates
status: completed
topics: inverse, dev-panels, eval-protocol, shortcut-leakage, np-chemistry
code: scripts/spec2fp/score.py
result: Promotion fails. H1 .0240, np500 .2341 and fused −.0028, np500 permutation rho .481 and shuffle rho .979, W1 non-member NP −.0116 and pub +.0005, union-128 −11 truths, clean-z .1830.
---

## 2026-11-24: held-ranking-gates (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Held-out reader gates

Use the full fixed-budget [checkpoint](2026-11-24_spec2fp_resident-fit.md) and [signed evaluation rosters](2026-11-24_spec2fp_held-roster-packs.md). Calibrate a formula-prior inverse temperature on the 766 internal identities over {.5, .7, .85, 1, 1.2, 1.4, 1.7} and then a spectral residual multiplier over {.2, .35, .5, .7, .85, 1, 1.2, 1.4} by minimum weighted independent Bernoulli BCE. Each identity receives one equal weight after averaging its acquisition-block logits. Keep equal weight per fingerprint family. Test exact weighted log-ratio as primary, contrastive cosine separately, fixed within-query blend, and cross-formula null-centered projection as diagnostics. Null centering preserves within-formula rank. The log-ratio includes the all-zero offset across hypotheses.

On np500 use the untouched 500-query denominator, nearest-neighbor .6 and .8 slices, fixed Kin2 plus .5 S1-P then add .5 Spec2FP z-score. Bind the archived permutations to each original candidate formula. Independently use a within-acquisition cyclic rotation of the formula annotations and peak weights relative to m/z, keeping formula, observed m/z, coverage, CE and precursor fixed. Retaining their marginal distributions makes this a test of peak associations specifically. Report right/permuted and right/association-shuffled within-query median Spearman on groups with at least 10 candidates and varying scores. On H1 read full and exact-formula available rivals with 154 total queries, compare archived Omni, analog and S1-P, and add .5 spectral z-score within formula slots to Omni. On W1 add .5 spectral z-score within formulas to the frozen step-300 noprov ranker (no fit) and add the reader to the archived four-channel SetRank nomination at the same 128-key cap. On clean-z read full exact-formula buckets and the frozen z_np and z_other cells, against a tied slate control.

Carry over the preregistered [reader predictions](2026-11-24_spec2fp_formula-residual-reader.md) and promotion gates. Predict H1 .17–.25, np500 .45–.61 standalone and fixed fusion change −.01 to +.035, permuted rho .05–.20 and fixed-formula association-shuffle drop at least .05 MRR. W1 NP and pub non-members and union-128 recall should improve if the spectral evidence transfers. Standalone and fixed fusion gains must both clear their respective gates.

**Compute forecast.** Stage H1, np500 and calibration in one priority-2 GPU job with 2.7 GiB host and 3.2 GiB VRAM, at most 95 s. The device-resident floor is .37 GiB candidate bits, two compact blocks of evidence and one projection batch. Roughly 16,500 block encodes and just under one million candidate projections require at least 1.5 GPU-s at the measured shape; forecast 3–12 GPU-s plus cold score projection compilation and staging. Host peak about 1.1–2 GiB, with .8 GiB floor. The short scoring lease includes compile and publishing overhead. Stage W1 and clean-z together after the CPU pack timings and this GPU score measurement. Their lower bound is roughly 2.3 GiB resident bit rows and evidence tiles, with separate panel processing. For report jobs use CPU only, a 5 GiB cap and four CPUs. Compute floor is linear reread of scored rows and keyed joins plus the archived nomination, roughly 15 CPU-s for the large read. Forecast 20–75 CPU-s and about 1.5–3.5 GiB resident for the full W1 join and nomination. Limit the joint large read to 100 s and the small read to 45 s.

The first scoring request (25089) was cancelled before starting. The compiled projection now checks packed bytes with a Boolean predicate so empty drawings publish nulls. A unit test confirms valid packed-bit sums and empty-row handling. The retry retains the same frozen scientific protocol and the same 95 s, 2.7 GiB host and 3.2 GiB VRAM declarations.

The review found repeated acquisitions with identical metadata in 625 of 1,399 np500 right blocks. The second scoring request (25093) was cancelled before starting. The control now uses signed physical scan counts and exact lane boundaries, preserving the registered within-acquisition intervention when precursor, CE and adduct are identical between scans. Neither original nor permuted evidence is altered. Same compute forecast.

## 2026-11-24 · Large serving score forecast

Submit the remaining panels after the completed W1 and clean-z input pack and the small job's calibrated checkpoint read. W1 binds 44,887 candidate formulas and 54,984 acquisition blocks. Expect fewer than 60k block encodes across both panels and 3.21M candidate fingerprint projections. The largest single physical bit bank is approximately 1.91 GiB for clean-z, and W1's block arrays are about .16 GiB. The analytic floor is those resident bits plus about .15 GiB projection and model workspace and approximately 3 GPU-s for the encodes, gathers and projections. Forecast 5–20 useful GPU-s, 2.4–3.5 GiB process VRAM, and 1.2–2.4 GiB anon with roughly .9 GiB host runtime plus native table floor. Declare 4.5 GiB VRAM, 3.1 GiB host, priority 2 and a 130 s attempt. Each panel is processed sequentially under one lease. Peak memory, compile and lease activity will be audited.

## 2026-11-24 · Internal calibration and small score execution

The 766 signed internal identities select 1.0 for both multipliers. Weighted bit BCE is .11081 for the formula prior and .08542 for the posterior. Job 25103 scored the full H1 and np500 grids and both np500 controls. The short cold lease took 18 s, 1.8 GiB anon and 2.0 GiB process VRAM. Its 1% GPU-busy measurement includes Python import, score compile, staging and publishing. The three np500 scoring windows after the H1 compile were .077, .105 and .424 s. These are full-panel windows and contain asynchronous host launches, so they are not exclusive kernel timings.

## 2026-11-24 · Small ranking read

CPU job 25110 used 2.94 CPU-s and .91 GiB peak anon. H1 exact log-ratio MRR@25 is .02397 across 154 full slates versus .05649 S1-P inverse and .16450 Omni. Within the exact truth formula it is .05357 versus .07406 and .17767. Full H1 fixed fusion is +.00963 [−.02261, +.04230], and exact-formula fusion is +.00362 [−.03030, +.03708].

np500 standalone is .23408 versus .60017 Kin2. Fixed fusion is .63379 versus .63663 (−.00284 [−.01470, +.00893]). The >=.6 and >=.8 nearest-rival groups show −.01094 and −.00635 fixed fusion, respectively. Spectrum permutation reduces .23408 to .13758, paired loss .09650 [.07147, .12202]. Median right/permuted rho is .481 on 452 groups, above .25. The fixed-formula association shuffle retains .22467, loss .00941 [−.00367, .02237], with rho .979. The contrastive arm is .13224 right and .13212 shuffled with rho .993. This checkpoint misses both primary promotion panels and both registered shortcut gates. The altered bags change composition information available to the reader, while association rotation specifically shows weak dependence on the corresponding fragment, m/z and intensity relationships.

The formula-protocol query table has 500 unique formulas and zero eligible exact-formula foreign swaps. Record the compatible archived-permutation slice (30 queries) and the separate S1-P inverse baseline by replaying the CPU report without scoring again. The measured CPU floor is 2.94 CPU-s. Forecast 3–6 CPU-s, .9–1.2 GiB anon and a 35 s bound, with two workers and 2 GiB total cap.

The comparator replay (25111) adds the frozen np500 S1-P columns on the same keyed candidates: inverse cosine .43720 and forward cross-entropy .53833. The fixed z fusion uses the registered cross-entropy column and reproduces .63663. On 30 archived swaps with a shared adduct and precursor within .02 Da, median right/permuted rho is .49835, with IQR [.00025, .77670]. No exact-formula swap is available. The brief's independent promotion threshold remains .5977.

Host telemetry for the small scoring lease was 307 W mean board power and 65% whole-device activity over the sampled overlap. The concurrent workload accounts for most device activity. The score process used 2.0 GiB peak VRAM.

## 2026-11-24 · Large scoring execution

Job 25105 scored all 1,371,319 W1 and 1,842,040 clean-z rows from the same frozen checkpoint and calibration. The sequential scoring windows were 4.20 s for W1 and .23 s for clean-z after the first projection call warmed its graph. Peak device allocation was 2.65 GiB, peak caching-allocator reservation 3.73 GiB, and process VRAM 4.4 GiB. Peak anon was 2.0 GiB. This 17 s lease was 4% GPU-busy. The observed process VRAM leaves less margin than the 25% declaration target. A future identical launch needs 5.5 GiB declared or a proven allocator reduction.

## 2026-11-24 · Final held-out gates

CPU job 25122 read all W1 and clean-z results in 32.88 CPU-s with 1.78 GiB peak anon.

| Panel | Queries | Spec2FP MRR@25 | Fixed fusion change | Paired 95% interval for fusion |
|---|---:|---:|---:|---:|
| H1 full | 154 | .02397 | +.00963 | [−.02261, +.04230] |
| H1 exact formula | 154 | .05357 | +.00362 | [−.03030, +.03708] |
| np500 | 500 | .23408 | −.00284 | [−.01470, +.00893] |
| np500 nearest rival ≥.8 | 96 | .21854 | −.00635 | [−.04141, +.02635] |
| W1 all | 2,750 | .07061 | +.00409 | [−.00011, +.00830] |
| W1 NP non-member | 97 | .10485 | −.01162 | [−.04271, +.01725] |
| W1 pub non-member | 603 | .08317 | +.00052 | [−.00895, +.00971] |

W1 SetRank union-128 goes from 2,107 to 2,096 retained truths, with 15 gained and 26 lost. The result reproduces the archived four-channel baseline. NP/C3 remains 92/97. Pub/C3 falls from 408/585 to 400/585.

Full clean-z standalone is .18298 versus .07152 against tied candidates, paired +.11146 [.09078, .13262]. For z_np it is .27275 versus .09232 over 171 full buckets, paired +.18043 [.12757, .23117]. For z_other it is .15329 versus .06464 over 517 buckets, paired +.08865 [.06754, .11030].

The fixed fit fails promotion. Its internal spectral posterior improves per-bit BCE by .02538. Its held structure ranks change under foreign spectra, and the fixed-formula association control retains nearly all the ranking. H1 remains weak after removing cross-formula comparisons. These reads indicate that the current objective and token reader learn some acquisition-level fingerprint evidence with limited use of matched peak chemistry. The diagnosis applies to this fitted reader and these controls. The contrastive arm shares the same peak-association failure despite a low training list loss. Full score and summary receipts are under data/tmp/spec2fp_20261124/{scores-small,scores-large,gates-small.json,gates-large.json}.

Host telemetry measured 108 W mean board power over 20 s sampled for the large scoring lease. The process peaked at 4.4 GiB VRAM and 4.1% job-attributed SM activity over the same sample window.
