---
date: 2026-12-11
line: v34
arm: slate-inputs
status: completed
result: "All 34,615 slots × 2,053 scans by owner. Strict oracle Δ+.06083 RR25 on 845, +.03089 on 247 fully held slates. Missing positive energy accounts for .02853 omitted upside among 135 members."
topics: eval-protocol, shortlist, shortcut-leakage, forward-model
code: scripts/v34/slate_inputs.py
scratch: data/tmp/v34_slate_20261211/
---

## 2026-12-11: slate-inputs (v34)

The [locked contestant read](2026-12-11_v33_response-transfer.md) exposed just .00955 recoverable RR in the strict cross-channel pairs, while [the larger Direct census](2026-12-11_board_loss-atlas.md) left .13562 in same-formula ordering. Widen the read to every retained key and all acquisitions before any selection. [Earlier full-support fitting](2026-12-11_discovery_wide-rank.md) used 429,665 search-union keys. Here the standalone competitor receives all 34,615 keys on the actual deployed Direct support and does not know which are incumbent favorites. The study concerns this fixed offer set.

### 2026-12-11 · Lock before projection

Read the pinned Direct source and W1 opaque development scans only, including every writer-only proposal. Verify availability in the existing MolStore and the exact 10,749 previously exported unique scan and graph instances. Source roster, weights, endpoint drawing and observed-ion selection must match the earlier Direct and response studies. No label-dependent preselection. Project every available drawing against all raw acquisitions, retaining unscorable owners and all misses. Preserve the older acquisition-support condition separately. Overall coverage and scoring are over 845 owners, not only answer-present or scoreable questions. Use the mean of per-scan scores for a scored key and the mean of per-peak scores inside each scan for a scalar per-peak model. Keep raw scores and counts. Distinguish owner and endpoint exposure outside the prediction path. Never pass status, labels or chemistry exclusions to the reader. No access to protected owners.

First cost check via cpujob 3G, two CPUs, 29s. Floor original Direct projection ~2 CPU-s/.6 GiB, estimated 3–8 CPU-s and 1.4 GiB RSS. Predict >80% of graphs exist already. Resolve genuine cache misses once and price further work from these counts. No GPU.

### 2026-12-11 · Cache inventory and remaining costs

Job 36826 took 2.77 CPU-s, 1.357 GiB RSS and .46 GB peak anonymous. Of 34,387 distinct drawings in 34,615 slots, 28,441 existed in the store (26,642 ordinary and 1,799 heavy). All 5,946 absent names, covering 5,947 slots, are writer-only. Resolve them once through the shared drawn graph and MolStore caches. Keep explicit failures as offers without physical evidence. Estimate 6–55 CPU-s and 1.8 GiB RSS for the cache fill against one lookup plus one graph featurisation per miss (~5 CPU-s/1.3 GiB floor), 4 CPUs/5G/98s. Estimate 4–12 CPU-s and 1.9 GiB RSS for projection (floor prior 2.77 CPU-s/1.36 GiB plus indexed assignment of ~85k instances), 2 CPUs/4G/41s. Estimate 30–70 CPU-s/4 GiB RSS for acquisition and graph ancestry under 4 CPUs/6G/115s, floor one pass over the same training owners as the response study (~20 CPU-s/2 GiB), extending the exposure masks to every endpoint. Unit assertions on tiny fixtures under 2 CPUs/3G/30s cost ~3 CPU-s/.7 GiB against interpreter/import floor ~2 CPU-s/.5 GiB. All jobs zero GPU.

### 2026-12-11 · Grid and ancestry lock

36862 added the 5,946 missing drawings once via MolStore in 10.05 CPU-s / 1.465 GiB process RSS, .70 GB peak anonymous. Every drawing has a technical record. 32,319 unique regular and 2,068 heavy. 36891 [projected](../../data/tmp/v34_slate_20261211/receipt.json) 84,107 distinct scan–graph instances on 34,615 Direct slots × all acquisitions per owner, covering 3,245,385 fragment observations, including 18 scans without selected fragments. Reuse index includes every archived instance (10,749). 1,639 of 2,053 acquisitions across 620 of 845 owners meet the response study's condition. No acquisition filter on the all-scan grid. Missing formulas for 19 offers assigned singleton groups to avoid inventing formula agreements. 3.78 CPU-s / 1.814 GiB RSS / .86 GB peak anonymous. Slot hash 1cf1dad8, receipt 7bf65f43.

Before grading, separately require the earlier paired holdout projections on their original endpoints and aliases, unmodified. The previous paired study excluded 267 of 3,499 challenges with unresolved drawn identity digests. The extended grid includes writer-only graphs. To avoid excluding every slate containing one, recover unresolved **heavy-atom skeletons** from cached atom and bond arrays. Require all fit skeletons resolved and reject any collision under either resolver, in addition to alias and available identity checks. Admit a missing drawn identity only when complete heavy-atom disjointness makes identity impossible. Keep registered-digest sensitivity separately. For either formula exclusion, reject an unknown formula. Close all owner flags over family. Keep the old 16,850 fit and selection exclusion plus historical V5 family exclusion for response, Fold A base + extra and fitted-scan checks for Forward, and the acquisition-support switch separately. Never apply exclusions to candidate choice or scoring. Use the prior ancestry budget.

### 2026-12-11 · Exposure audit and power registration

36931 [ancestry](../../data/tmp/v34_slate_20261211/ancestry.json) c9e8e164 authenticated the archived exclusions on all 3,499 old duels. Recovered 9,941 missing drawn skeletons and 74 of 74 missing Fold A skeletons. In 959 Fold A cases a drawn identity was unavailable. The fitted skeleton union and aliases screen their potential matches. 43 owner skeleton hits, one acquisition copy and 567 owner formula hits against Fold A, overlapping. No direct owner, scan ID, known identity or alias overlap. Response excludes both fitted (27,292) and selected (6,408) observations, plus historical V5 family intersections. [Private masks](../../data/tmp/v34_slate_20261211/masks.npz) and [recovered certificates](../../data/tmp/v34_slate_20261211/certificates.npz) are unavailable from the scoring reader. Audit cost 58.41 scope CPU-s, 3.907 GiB process RSS, .94 GB peak anonymous, 5.70 GB with mapped cache. 36944 passed all seven fixtures, .45 GB peak anonymous. Future identical audits should reserve two CPUs from the 1.46 measured peak and retain the mapped-cache allowance. All inputs remain development-only, upstream Direct and proposals were previously fitted and inspected.

| Exclusion | Owners | Families | Eligible slots on held owners | All candidates eligible | Also any supported scan |
| --- | ---: | ---: | ---: | ---: | ---: |
| Response formulas and Forward skeletons | 379 | 324 | 15,027 | 247 | 162 |
| Both skeletons | 677 | 556 | 27,278 | 429 | 329 |
| Both formulas | 188 | 166 | 7,135 | 135 | 83 |

Before opening any physical scores, quantify whether the enlarged design can measure more than the .00955 gain available to the [old intervention](2026-12-11_v33_response-transfer.md). For every slot compute its exact expected reciprocal rank if assigned to the truth, accounting for numerical ties and the top-25 cutoff. All candidate scores stay in place, including untouched slots. For each eligible owner containing a truth, the largest, smallest and mean of that value over permitted slots are the perfect, worst-case and uniform assignment limits. All other owners keep their original expected RR. Compare free exchanges, same formula only, same channel only, and same formula plus same channel. Report .85/.15 weighted deltas over the original 845, number of owners with any possible improvement, effective merged-family count by gain concentration, and gross gain at risk. Show separately the effect of the older condition, any endpoint exposure, the previous unresolved graph policy and the various owner scopes. Predict strict owner-and-slot gain >.03, and all-eligible plus earlier instrument condition <.03. This consumes labels at the judge. No learned predictions or choice of policy. A slot-wise judge does not remove other candidates' influence on model inference.

CPUjob 2G / one CPU / 22s each for judge and fixture checks, zero GPU. Minimum one ~1.4M score comparison plus candidate grouping and ~.25 GiB imports, .6 CPU-s. Expect 1–5 CPU-s and .65 GiB RSS.

### 2026-12-11 · Recoverable score on held movement

36980 [power](../../data/tmp/v34_slate_20261211/power.json) 728549ba, .184 process CPU-s, .143 GiB RSS. 36990 passed nine tests including exact permutations, ties and truncation, .42 GB peak anonymous. These are label-consuming movement ceilings under exchange of incumbent scores, high among the many keys the old disjoint pairs could never promote. They are not gains from a model. Direct started at .787209 over all 845.

| Allowed movement | Owners | Owners with upside | Free gain | Same formula | Same channel | Both | Credit at risk |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 845 | 216 | .151665 | .137508 | .108597 | .096727 | .787153 |
| Both skeletons | 677 | 154 | .099644 | .086869 | .070321 | .059833 | .636858 |
| Strict owners, any endpoint | 379 | 90 | .066358 | .055809 | .050933 | .041422 | .371336 |
| Strict owners and endpoints | 379 | 84 | .060827 | .051678 | .046032 | .037922 | .371336 |
| Strict plus earlier acquisition | 244 | 56 | .032302 | .028637 | .019607 | .016352 | .236779 |
| Strict complete | 247 | 45 | .030887 | .024889 | .023138 | .017548 | .259420 |
| Strict complete plus earlier acquisition | 162 | 34 | .019970 | .016306 | .012921 | .009665 | .163968 |
| Both formulas | 188 | 31 | .021721 | .017462 | .016860 | .012601 | .202383 |

In the strict scope, 63.36 effective families contribute upside under reciprocal summed squared gain shares. For technically unrestricted exchange that figure is only 36.34 across 154 improving families. Under the earlier digest-only policy, just one owner has every eligible endpoint, zero upside. Resolving the drawings enables clean-slate tests on 247. Slot-only movement on partially exposed slates still depends on spectra and rivals outside the eligible subset.

The earlier acquisition screen removes 135 of 309 strict members and **zero of 70 strict masked**. Identify the source of this asymmetry without reading proposals or physical scores. [The raw acquisition study](2026-12-11_board_acquisition-shift.md) found 496 timsTOF owners. Attribute omitted development support and gain separately to positive known collision energy, high resolution, recorded adduct agreement and seen instrument/adduct under the original fit roster. Require all active conditions on a single scan. Average over all orders with the exact subset formula. Split by library, masked/member and strict, complete and technical controls. Predict a majority of missing opportunities outside the two Enveda libraries, especially unknown energies. No test or confirmation data. Cost of one pinned metadata read plus 16 indexed counts ~2 CPU-s/.7 GiB minimum, estimate 3–10 CPU-s/1.5 GiB RSS under cpujob 3G/two CPUs/38s, zero GPU. Repeat fixtures at previous test budget.

### 2026-12-11 · Selection mechanism and decision

37012 [acquisition decomposition](../../data/tmp/v34_slate_20261211/selection.json) 59c62139 took 1.70 CPU-s and 1.061 GiB RSS. 37020 passed all ten fixtures, .42 GB peak anonymous. Among 845 owners, the historical acquisition rule removes 224 members and one masked owner. Missing positive energy accounts for 221 owner-equivalents and .057194 of the .058497 lost movement gain. Seen instrument/adduct accounts for the remaining four and .001303. High resolution and recorded adduct agreement contribute zero. These are fractional attributions when conditions overlap.

| Strict source | Owners | No supported scan | Potential | Omitted potential |
| --- | ---: | ---: | ---: | ---: |
| Enveda-180 | 50 | 0 | .004821 | 0 |
| Enveda NP | 106 | 0 | .013546 | 0 |
| GNPS | 83 | 83 | .018293 | .018293 |
| MassBank | 10 | 0 | .001634 | 0 |
| MoNA | 36 | 31 | .004819 | .004119 |
| MS-DIAL | 4 | 0 | .002801 | 0 |
| Pluskal | 26 | 0 | .002334 | 0 |
| RIKEN | 48 | 8 | .007586 | .001120 |
| Spectraverse | 16 | 13 | .004993 | .004993 |

Under strict exclusions, missing positive energy accounts for all .028525 omitted movement upside. The two Enveda sources together carry .018367 potential across 156 owners, or .009788 across 96 if every candidate must also be held out. Preserve both the broad and complete-slate contrasts, and separate the Enveda sources from older acquisition failures. An improvement concentrated on unsupported synthetic conditions would need additional evidence before extrapolation to leaderboard data. The [downstream judge](2026-12-11_v34_slate-judge.md) owns model contrasts. No leaderboard estimate, selection or protected read here.

The [projection](../../scripts/v34/slate_inputs.py) and [fill](../../scripts/v34/slate_inputs_fill.py), [eligibility](../../scripts/v34/slate_inputs_ancestry.py), [power](../../scripts/v34/slate_inputs_power.py), [source checks](../../scripts/v34/slate_inputs_selection.py) and [tests](../../tests/test_v34_slate_inputs.py) use signed inputs and immutable outputs. The [projection directory](../../data/tmp/v34_slate_20261211/) holds 5.4 MiB excluding the separate physical export. Keep all of its signed arrays for dependent studies.
