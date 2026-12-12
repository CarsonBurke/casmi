---
date: 2026-12-12
line: discovery
arm: structure-envelope
status: completed
result: "38456. Zero full fingerprint collisions among TRAIN catalogue answers, 22 Morgan-2 collision owners. Exposed 845 RR@25 oracle over any per-query nonnegative branch ratio .27346 vs .18211 native. 638/792 reached answers Pareto dominated."
topics: inverse, architecture, dev-panels, metric-key
code: scripts/discovery/structure_envelope.py
---

## 2026-12-12 · Which distinctions can Structure still express?

Search for full-fingerprint found [the sampled fitting rivals](2026-12-11_board_isomer-support.md). No branch ratio or channel compression matches. [38364](2026-12-12_discovery_adaptive-grade.md) gains .01529 RR on the full 18,038 by enlarging the learned structure comparison. The [raw matrix audit](2026-12-12_discovery_capacity.md) reports .60% linear energy above 256 and [38072](2026-12-11_discovery_isomer-mechanism.md) found little gain cancelling shared fingerprint margins on an earlier network. [38377](2026-12-12_discovery_challenge-live.md) issued each component separately on 845 historical menus.

**Fix the populations before access.** On TRAIN fold 0 with supplied formula reuse the complete [38041 ≥.65 Morgan-2 ledger](2026-12-11_discovery_isomer-grade.md). Because all positives have positive popcount, any equal vector has similarity one and is in the ledger. Compare packed bytes only at those owners. Report how many rivals retain exactly identical prefixes after each channel, weighted effect of ties on ideal per-query RR@25, examples from the stored SMILES table, and answer scoring checks against 38420's archived Structure count. Hypothesis: at least 10 owners with identical Morgan-2 rivals, fewer than five with all channels equal, full-vector ceiling penalty <.0002 on all 18,038. Also quantify raw differences between correct answers and Structure's best wrong leaders (first non-target of 25) to see whether winner confusion survives many discriminating bits. Check static Structure checkpoint weights by channel and norm, independently verifying the reported linear alignment. No CPU neural inference. Predict the learned stem column squared mass is >30% atom-pair and active bit share >40% atom-pair.

On the distinct 845 exposed historical queries with 34,615 retained keys compute the exact ranking envelope of the two components inside the single Structure checkpoint. Use only the signed 38377 components and key order. For each answer and rival the pair order depends affinely on one nonnegative normalized component ratio. Evaluate all intervals and equality boundaries at which the answer rank can change. Compute best global and per-query ratios using labels as diagnostic upper bounds. Repeat by replacing cosine-normalized explicit evidence with its unnormalized active logit gain. Compare with Pareto losses, i.e. at least one rival strictly outranks the answer on both. Keep the .85/.15 members/masked RR@25 weighting, all 53 unreachable answers at zero. Expect any global ratio to yield ≤.015 improvement over native .182112, even an independent per-query oracle to reach <.35, and over 400 of 792 reachable answers to have a Pareto dominator. These data are repeatedly inspected. None of the diagnostics estimates hidden-set gains.

**Resources.** Read the pre-indexed coordinate list and signed compact result files. Use one cpujob with 2 CPUs, 5 GiB and 56s cap. Expect 5–18 CPU-s (.005 CPU-h), 2.1 GiB process RSS and .9 GiB sampled anonymous against an import, digest and read minimum ~3 CPU-s / .55 GiB anonymous. CPU synthetic algebra fixtures 1 CPU 3 GiB 32s, expected 2–8 CPU-s (.0023 CPU-h), .9 GiB RSS vs 1.5s and .4 GiB imports. Retry any correctness fix under the same budgets. No new store or GPU use.

### 2026-12-12 · 38453 and 38456

38453 passed all three synthetic tests, including opposing crossings, exact ties, and a ratio solving one query while hurting another (.50 GiB anonymous). 38456 took 10.712 process CPU-s / 1.967 GiB process RSS and .873 GiB sampled anonymous. Command `python -m scripts.discovery.structure_envelope` under the declared cpujob. All score reads were post-grade and label-assisted.

Across [the original ≥.65 ledger](../../scripts/discovery/isomer_grade_control.py) there were 23 exactly identical Morgan-2 rivals affecting 22 owners, two of those rivals affecting the same owner. All 23 differed on Morgan-3. The tie penalty for an otherwise ideal Morgan-2-only ranker is .000313 over all 18,038. It falls to zero with the first two channels. Among 9,363 reached owners where the displayed first drawing was a rival, 9,362 scored strictly above the answer. Counts of different bits in all four channels, 10th/50th/90th percentiles 102 / 250 / 404. 8,503 differed in at least 100 positions. Medians by channel 44, 71, 103, 31. Of 17,592 covered owners, 16,320 with identical training and catalogue bit drawings had .59684 RR, 323 with torsion-only mismatch .64291 and 949 with different as-drawn identities .48408. Replacing every one of the last group's rankings with rank one would add .02714, versus .36476 of population loss on exact bit matches.

Reproduced the static Structure matrix alignment .286775. Radius-2, radius-3, pair and torsion channels comprise 16.30%, 22.00%, 50.53%, 11.17% of active answer bits. Their squared column norms as shares of the learned projection were 21.47%, 48.42%, 18.84%, 11.27% and squared row norms of the explicit readout 24.51%, 45.70%, 19.05%, 10.75%. The candidate-stem pair-weight prediction failed. Summed squared norms ignore coactivation, downstream normalization and nonlinearities.

On exposed 845, native and separate components recombined in float64 both .182112. The learned term alone scores .167553 (58 first), normalized explicit term .179791 (69). Across all 9,859 answer-order crossings, best fixed ratio .191578, best label-assisted ratio per owner .273464. 638/792 present answers have a rival strictly winning both components, another 23 can never win even in the absence of such a rival, leaving 131 attainable firsts. Unnormalized active gain gives .174166 alone, .187510 global bound, .267226 independent bound and 128 attainable firsts. These are exact extrema for the issued FP32 terms with lexicographic key ties. A nonnegative static recalibration has little room. A network change need not lie in that family.

### 2026-12-12 · Before attributing the .303626 archival M2 lead

The archive already proves a stronger earlier Morgan-2-only prediction under the exposed 845 selection. Locate that gap by whether at least one rival dominates the answer on both current channels. Compute its contribution to RR change, count strict dominators beaten by this other evidence, how many previously dominated owners win and how many current wins the older evidence loses. Compare with Structure's own Morgan-2 posterior. Expect ≥.08 of the .12151 gap to come from dominated owners and ≥65 of the 638 to become first, but <20 using Structure's own Morgan-2 posterior. Family bootstrap the pair of changes and contributions via [system_grade](../../scripts/discovery/system_grade.py). This diagnostic is conditional on frozen errors, not evidence for an ensemble. CPU admission with 2 CPUs 4 GiB 34s, estimated 3–10 CPU-s (.0028 CPU-h), 1.4 GiB RSS and .7 GiB anonymous vs 2.2s/.55 GiB for preverified compact prices and owner links. Fixture 1 CPU 3 GiB 32s under the same earlier forecast. No GPU or new stores.

### 2026-12-12 · 38471 and 38474

Four fixtures passed in 4.16 pytest seconds and .49 GiB sampled anonymous. [Blocker attribution](../../scripts/discovery/structure_blockers.py) used 4.627 CPU-s, 1.452 GiB peak RSS and .935 GiB sampled anonymous under the registered CPU limits. Use `python -m scripts.discovery.structure_blockers`. The archival prices are the precomputed active sum on the same retained slots. Structure's own bit-only test uses its prior-restored and clipped Morgan-2 coordinates. No averaging or fitting.

| Component | Historical mixed RR@25 | First of 845 | Strict blockers beaten of 5,540 | Owners beating all blockers of 638 | First on those 638 | Native firsts lost of 72 |
|---|---:|---:|---:|---:|---:|---:|
| Structure | .182112 | 72 | 0 | 0 | 0 | 0 |
| Structure Morgan-2 posterior | .175549 | 65 | 1,611 | 52 | 17 | 40 |
| Archived v4 Morgan-2 posterior | .303626 | 155 | 3,394 | 210 | 110 | 48 |

All forecasts for this read held. The 638 owners' contributions retain the full 845 denominator. The four paired differences share a simultaneous 95% maximum standardized band across 8,192 draws of 581 family groups.

| Contrast against native | Overall | Contribution of the 638 |
|---|---:|---:|
| Same-network M2 | −.00656 [−.02799,+.01486] | +.01739 [+.00365,+.03113] |
| Archive M2 | +.12151 [+.08414,+.15889] | +.14871 [+.11976,+.17767] |

The archive loses .02720 on the complement by subtraction. The 638 are selected using native errors, so any alternative can look disproportionately good there. The stronger statement concerns feasibility. There exist 110 actual cases in which the answer was impossible to promote to first with these two issued price coordinates and yet only the earlier spectrum-derived Morgan-2 likelihood was needed to promote it. A graph architecture's superiority does not follow from this observation. [Full interpretation and next control](../reports/opt-structure-2026-12-12.md).
