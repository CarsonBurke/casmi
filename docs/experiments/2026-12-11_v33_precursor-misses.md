---
date: 2026-12-11
line: v33
arm: precursor-misses
status: completed
result: "14 indexed misses include two rounding-compatible and two charged forms. Synthetic mode hides one recoverable key. Source polarity rescues 13 of 27 independent conflicting training scans vs 0 of 27 controls, zero new owners after pooling."
topics: formula-adduct, retrieval-recall, eval-protocol
---

## 2026-12-11 · Mechanisms behind the fourteen indexed member misses

[Matched support](2026-12-11_v33_precursor-support.md) found 16 unsupported members of 607 on the signed raw 845. Fourteen identities are in the visible isomer store, 4/14 recoverable at 100 ppm, none by reinterpreting a scan with another competition carrier. The [prior rounding audit](2026-11-21_recall_amendment-c3-reach-traced-on-w1-s-pipeline-roster-v2-s-edits.md) traced misses in a separate NP panel to low precursor precision. [v13 vs v30](../v13_vs_v30_detail_diff.md) flags multiply charged interpretation. The [current raw roster](2026-12-11_v33_training-slates.md) includes a signed independent training source for any proposed control. The local competition example copies training spectra per docs/data.md and cannot establish a hidden precision distribution.

Do a diagnostic only. Read signed raw acquisitions from the registered 845, plus corpus metadata restricted by their exact split IDs. Apply global reference and DB masks, then join external keys. Before any mechanism diagnosis, require exact reproduction of 591/607 supported members, 14 visible-index misses and 2 index absences. Classify each indexed miss using the theoretical observed ion m/z of the nearest exact metric-key drawing in the visible index, and separately the corpus formula and stored formal charge. Verify signed source precursor and carrier, precision, library, instrument, raw MS2 surviving parent and conflicts between formulae. Distinguish exact decimal rounding (≤2 places and nearest grid match), rounding interval plus ordinary ±20 ppm or .004 Da residual, and a charge, multimer, isotope or common neutral-loss match at the nominal tolerance. Report overlapping mechanisms explicitly. A compatible center alone cannot establish a cause. Count unassigned cases and never guess identities. Predict ≥5 exact coarse rounding matches, 0–3 alternate molecular-form agreements and ≥3 unexplained. Stop on a null mechanism.

Predeclare a diagnostic for independent training, before reading residuals. Use the signed fold-1 6,810-owner raw inputs excluding overlaps with the 845 by key and family where available. Verify source and mask receipts. Compare visible DB support under pinned observed-ion retrieval to (1) adding the per-scan declared window extended by half the measurement grid for precursors recorded at ≤2 decimals, (2) adding only narrow windows on measured centroid peaks in those same intervals, (3) an unconditioned same-width search as a cost control. Compare incremental DB visits after merging overlapping intervals. Run only if rounding or centroid error is plausible, and leave serving unchanged. A future likelihood should integrate over recorded bins without giving a wider interval a score bonus. No adaptive fitting, hidden-set inference, answer-conditioned proposals, ranking, scored model, competition reads, protected 992 owners, or admission changes.

CPU only via cpujob. For fixtures budget 3G/2 CPUs 51s, predict 4–9 CPU-s (.0025 CPU-h) ~.8 GiB RSS vs ~3 CPU-s/.5 GiB imports. For the signed census and source diagnosis budget 6G/2 CPUs 56s, predict 10–24 CPU-s (.0067 CPU-h), 3.8 GiB RSS vs 9.76 CPU-s/3.38 GiB measured on 36958 for the same raw tape and exact literal keys. If applicable, the independent training census gets 6G/2 CPUs 85s, estimate 16–45 CPU-s (.0125 CPU-h), 3.7 GiB RSS vs ~8 CPU-s/1 GiB minimum for signed inputs and one indexed join. Use existing exact key and skeleton stores. No new persistent artifacts.

### 2026-12-11 · Relevant prior discovered before execution

A broader records search for precursor-peak calibration found [independent precursor rescue](2026-12-11_discovery_precursor-rescue.md), which has already tested a strong blind centroid and common-loss proposal on 33 high-error public controls. Reuse its pinned controls.json evidence, including blind and oracle compatibility, instead of repeating that search. Its residual selection is based on archived retrieval. Confirm its overlap with the 14 exact indexed misses under the new physical audit. Test only the registered acquisition, chemical form, charge, rounding and incremental-cost controls. A near power-of-ten transcription shift is a descriptive flag only given the earlier w1:23469 observation.

### 2026-12-11 · Source permission clarification

The exclusion on competition reads concerns the test set and hidden outcomes. The permitted corpus source is the released training table, indexed by corpus spec_id. Compare its molecular_formula and adduct_orig for just the authorized residual scans against parsed corpus metadata and exact drawing support. No alternate labels or extra acquisitions are retrieved. Competition test files remain untouched.

### 2026-12-11 · Development classifications and independent transfer design

37048 caught an incorrect fixture assumption. The electron-mass difference between oppositely signed radicals is below .004 Da. 37052 passed five corrected tests, .45 GB anonymous peak. 37054 reproduced 591/607 eligible and exactly 14/14 prior high-error misses as indexed misses, two e180 absent. All 14 indexed misses have public QTOF or Orbitrap acquisitions. Two fit the nominal rounding interval, also two under added ordinary tolerance. None fit the additional multimer, multiply charged, radical, isotope or common neutral-loss menu. Of 14, twelve have a visible formula matching the corpus formula. The two exceptions are +1 corpus structures with HCl-like +35.975136 Da and −2.014053 Da ion residuals. The latter also has a deposited formula disagreement. The −100.000014 Da case is consistent with changing one digit. No scan had a disconnected normalized spelling or a carrier different from adduct_orig. The independent source record was used only to check disagreements. 9.60 CPU-s, 3.74 GiB RSS and 1.13 GB anonymous under 6G. Inspect exact element differences for the two charged exceptions in the next diagnostic, including the original formula, charge and polarity per acquisition. Use the existing exact indexed row results to check the two forms alone. Budget as in original source diagnosis.

[The acquisition census](2026-12-11_v33_augment-acquisitions.md) establishes that original training scans use a 20 ppm filter. Reading only those scans would condition away the mechanism. Audit the registered measurements and also the bound clean epoch of 62,850 scans on those 6,810 training owners before applying a formula filter. Require source checks, quarantine and exclusion of signed development aliases and skeletons. Report direct single-scan support and distinct owners separately. A rescue on one scan may be redundant when another scan already reaches the answer. Keep the timing and memory budget from the first registration. For a broad width matching control, apply the same guard widths to observations of similar mass by cyclically shifting widths in mass order, without labels. Include an unconditional ±0.5 Da bound as well. Keep only the measured scan's own carrier and independently count unioned incremental DB rows over observed-ion alternatives. Resolve exact competition keys under the shared training mask.

Search found [paired chloride fragments](2026-11-28_ideate-chem_paired-carrier-products.md), no direct evaluation of the two apparent precursor residuals. Freeze a separate independent transfer check of +HCl and −H2 on positive-mode carriers, each versus its sign reflection at the same 20 ppm/.004 Da tolerance. Expected ≤3 new owners for either across the epoch. A positive mass coincidence does not identify gas-phase chemistry. Mixed carrier and peak interpretations stay with the prior study. Preserve exact polarity and report how much extra search would be incurred. No tuning from this result.

### 2026-12-11 · Charge, molecular form and disagreement before transfer

37112 (9.90 CPU-s, 3.09 GiB RSS, 1.01 GB anonymous) reproduced the same indexed and non-indexed results. For w1:31803 the annotated structure is C28H31N2O3+, the exact DB drawing C28H30N2O3. All four source scans are positive with 479.21 [M+H]+ and 501.19 [M+Na]+, both shifted by approximately HCl relative to the DB form. No deposited disconnected salt. For w1:169108 the chosen corpus representative is C23H25O12+, while all three deposited formulae and the visible exact drawing are C23H24O12. The original adduct is [M+H]+ in all three. Two source modes are negative at 491.1 and 491.12, one positive at 491.119. The source disagreement is directly observable. scripts/kaggle/run_v33_gate2_replay.py derives the entire mode column from adduct sign and src/casmi/v32/input.py discards mode when parsing any known adduct. The signed development asset therefore lacks the disagreement evidence.

Add a separate training diagnostic only if the source mode is independently available, comparing nominal H polarity to the alternate proton polarity whenever instrument mode contradicts parsed sign. Never infer mode from spectra or alter the signed replay. At most one additional window under a contradiction. Report mode availability and distinguish conflicts in the source annotation from gains available to the current input contract. Expect ≤5 exact ownership rescues. Source-positive HCl and reflected shifts remain unconditional controls.

The precision placebo uses a fixed lag of 127 scan positions in precursor-mass order to break repeated acquisition blocks. It preserves the multiset of half-grid widths across the signed source. Count incremental rows as physical DB rows outside the merged observed-ion hypotheses of the same single scan. All comparisons reuse this union. C3 answers must remain invisible. No branch receives a learned score.

### 2026-12-11 · Training census implementation correction

37148 passed 7/7 fixtures including open interval and polarity controls, .45 GB anonymous peak. I stopped 37151 at 57s (1.49 GB peak anonymous) when the direct skeleton lookup started extending the shared digest prefix for unrelated graph IDs. No transfer result was read. Use the already verified family skeletons in the signed split and the existing read-only, one-off skeleton API for unresolved source families. Retain the original admission and cost budget.

### 2026-12-11 · Independent support results and matched mode check

37174 validated 6,810 signed owners, excluded 121 from the signed quarantine plus one during the alias, family and valid-skeleton check, left 6,688 owners and 61,510 epoch recordings. It issued all intervals before matching 11,027 candidate rows. C3 remained invisible. 10.09 CPU-s, 3.50 GiB RSS, 1.58 GB anonymous. Single-scan observed-ion coverage is 44,992/45,711 indexed scans. Costs are incremental unique query–DB rows over 3,225,556,733 nominal alternative-union rows. The same previously uncovered scan can be available to multiple diagnostic arms.

| Additional policy | DB rows added | New scan hits | Owners with a scan hit | Owners newly covered across all recordings |
|---|---:|---:|---:|---:|
| Display grid | 158,529,633 | 284 | 24 | 0 |
| Lagged display width | 170,913,835 | 53 | 9 | 0 |
| Unconditional ±0.5 Da | 13,678,359,942 | 331 | 48 | 0 |
| Observed centroids within display tolerance | 18,565,107 | 123 | 13 | 0 |
| +HCl | 533,326,785 | 53 | 2 | 0 |
| −HCl | 621,893,169 | 0 | 0 | 0 |
| −H2 | 614,567,864 | 28 | 23 | 0 |
| +H2 | 581,092,625 | 2 | 1 | 0 |
| H polarity from conflicting source mode | 121,548 | 13 | 11 | 0 |

Among the 15,086 original selected scans, all 10,029 indexed scans were covered. The epoch timsTOF subset has 7,500 recordings, 5,555 indexed, all 5,555 covered and 0 mode conflicts. These owners were selected to have training-eligible observations. Their complete-recording recall is therefore a poor estimate for a new owner with only conflicting metadata. Pooling is a support union across single-scan controls and does not reproduce a packed multiscan bag.

Source mode disagreed with parsed adduct on 42 epoch scans. Freeze the polarity test with a stronger negative control. For each conflict with a [M+H]+ or [M−H]− carrier, choose a distinct mode-consistent scan with the same carrier and instrument, a different owner, nearest m/z then smallest row ordinal. No identities other than owner separation, no labels. Apply the identical polarity swap and report unmatched counts. On the 845 signed replay compare recorded source mode versus synthetic file mode across all signed rows by the original split ordinals. Validate every mass, adduct, domain and assigned owner. Keep all observed-ion windows and add a single opposite proton carrier at observed m/z only on a measured conflict. Count extra DB rows before judging, then join visible exact DB support with the same key audit. Expect at least one extra answer on development only under source modes, zero under the current contract. This development case motivated the check. It is neither independent nor grounds to change the contract silently. Retain the training budget (prior read 10.09 CPU-s) and development budget (9.90 CPU-s). Estimate joint CPU 21–36 s (.010 CPU-h), ~4 GiB RSS, 6G/2 CPUs 72s vs prior ~20 CPU-s/3.74 GiB serial. No holdout, model, outputs or shared edits.

### 2026-12-11 · Mapping check

37204 passed 8/8 fixtures (.43 GB anonymous). 37209 refused to issue a result because the opaque IDs cannot be reconstructed by assuming every panel UID uses the same prefix. Read just the UID column of the pinned panel and retain its original namespaces exactly. Require a bijection onto the signed opaque IDs and verify all corresponding scan fields before the catalogue pass. Repeat under the same admission.

### 2026-12-11 · Matched source polarity read

37217 validated all 2,053 signed acquisition rows in sequence against the assigned source metadata. There were 0 discrepancies between adduct sign and the **synthetic** mode and 2 discrepancies between adduct sign and the **recorded** mode, both on one owner. The recorded-mode intervention issues the opposite singly protonated carrier only for [M+H]+ or [M−H]− conflicts, in addition to every observed-ion window. This adds 17,805 distinct query–DB rows (+.0428%) on one owner and one new visible exact answer, conditional on restoring the original mode. The current contract cannot recover that answer through this trigger. On training, 27 of 42 conflicts are eligible for the proton swap. Every one matched an independent observation with the same instrument class, same carrier and a different owner. Correcting 27 contradictions recovers 13 single-scan hits on 11 owners versus 0/27 on controls (121,548 vs 175,481 new rows). The original epoch totals reproduced exactly. No additional owners after pooling and no observed conflicts on the training timsTOF subset. 16.12 CPU-s, 3.77 GiB peak RSS, 1.15 GB anonymous.

An evidence partition for the 14 public indexed misses, with source assignments verified independently of the former archive, follows. The categories below are disjoint. They describe explanatory opportunities, with no causal inference from mass alone.

| Cases | Evidence |
|---:|---|
| 2 | Decimal grid suffices for the 49.703 and 144.889 mDa discrepancies. Both lacks of nominal precision remain compatible with metadata errors. |
| 1 | Positive adduct contradicted by two source-negative annotations. The exact DB form predicts 491.11950 as [M−H]− versus the observed 491.12. The third scan says positive. |
| 1 | +HCl predicts 479.20960 and 501.19154 at H and Na carriers, consistent with the four coarsely recorded scans. Salt retention remains hypothetical. |
| 2 | The [previous blind center plus existing alternatives](2026-12-11_discovery_precursor-rescue.md) already exposed one sodium and one halogen isotope key. The sodium case has a measured expected parent at 38.35% of base intensity. |
| 1 | A weak centroid plus radical and isotope interpretation recovers only under the earlier oracle. |
| 1 | −100.000014 Da, consistent with a transcription problem. |
| 5 | Other small disagreements of +6.312, −20.046, −37.507, −151.970 and −209.234 mDa without established measured correction. |
| 1 | −44.013150 Da unexplained by the registered common losses or other ion assignments. |

The two unindexed e180 answers agree with their corpus formula under the current carrier. No mass window can retrieve a drawing absent at all masses from that DB. Neither their status nor imperfect public annotations justify removing any question.

### Decision and normalization

Preserve original mode in a separately signed raw contract if the source supplies it. Retain both carrier hypotheses at conflicts and compare the actual issued answers in a fresh matched contrast. Original modes are permitted in a retrospective source diagnostic. Feeding missing source-mode side information to the current registered replay, silently substituting labels or using identities as gates would invalidate the comparison. Never replace a carrier on the strength of one annotation alone. The current timsTOF evidence supplies no grounds to enable broader chemistry or width changes in a submission.

Compare likelihoods in the same observed-ion ppm units on every scan, including unaltered scans and the branch-specific theoretical m/z. For an ambiguous carrier, marginalize the two likelihoods with prior probabilities summing to one, deduplicate structures, and preserve the matched mean log-likelihood reduction across scans. A repeated acquisition annotation is one piece of evidence for a carrier assignment. Its correction should not earn a new prior on every duplicate. Neither source nor acquisition assigns a validated probability to a metadata mistake. This diagnostic uses no hand-set prior.

For a recorded m/z half-grid h and theoretical ion m, let w = 10^6 h/m in ppm. A normalized rounding kernel averages the Student-t density over that interval, using [F(error+w) − F(error−w)]/(2w) and the continuous density at w=0. F is the production CDF with the same offset and scale. At m=500 and the default scale 2 ppm with four degrees of freedom, a 0.01 Da grid lowers the maximum density from .1875 to .04963 per ppm (−1.33 nats) and a 1 Da grid to .00050 (−5.93 nats). Precision inferred from trailing digits is an upper bound, so estimate uncertainty from independent acquisition context before using such a kernel. The empirical support counts price only the candidate expansion. They measure no gain from changing a likelihood.

Reproduce under cpujob with `python -m scripts.v33.precursor_misses` for source chemistry and `python -m scripts.v33.precursor_polarity` for signed development and independent transfer. The latter includes all epoch arms. `python -m scripts.v33.precursor_transfer` also reports original-selection and timsTOF counts. No scored model, GPU, protected 992, competition test access, persisted predictions, or submission change.

### 2026-12-11 · Final verification

37225 passed all 14 focused fixtures on the complete source and support scripts, .47 GB anonymous peak. Ruff lint and formatting passed. The mapping and chemistry controls are CPU-only. No change was made to historical measurements.
