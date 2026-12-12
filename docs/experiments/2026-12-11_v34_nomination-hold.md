---
date: 2026-12-11
line: v34
arm: nomination-hold
status: completed
result: "2,998 multiway scans, 312 components. Complete .993740 MRR vs selection .993240 Δ−.000500 [−.001159,0], 3 top-one harms and zero rescues. Selection beats binary fit +.002882 [.001384,.004427]."
topics: forward-model, eval-protocol, neural-ranker
code: scripts/v34/nomination_hold.py
scratch: data/tmp/v34_nomination_hold_20261211/
---

## 2026-12-11 · Independent acquisition choices on complete held cells

The records search found [36921](2026-12-11_v34_nomination-grid.md), 13,730 fit scans with at least four measured candidates. [36159](2026-12-11_v33_paired-ion-teacher.md) matched 16,850 disjoint pairs, split by formula and skeleton. [36744](2026-12-11_v33_physical-correction.md) and [36856](2026-12-11_v33_response-coverage.md) compared two-way decisions only. [The transfer](2026-12-11_v33_physical-transfer.md) used a different multiway candidate distribution. Here evaluate the effect of nomination against actual multiple available measured alternatives. No other experiment answering that comparison on this roster was found.

Use the d1911516 pairs' **local component fold zero only**, 3,204 pairs in 1,190 components of upstream skeleton fold 1. This is an already explored internal development population. No competition rows, protected owners, 992, leaderboard labels, direct comparisons or transfer tapes. Connect pairs exactly when formula, library, instrument domain, adduct ID, charge, full normalized positive finite CE vector and packed library code agree. Verify metadata, owner uniqueness, separation of formula, component, owner, scan and graph IDs, and archived FoldA exclusion policy [0,1]. Preserve the original two partners and complete each cell with every matching decoy. One independent decision per scan, all drawings in that cell eligible. No use of another acquisition at scoring, no assignment across scans. Measure the size of this case-control set, with one truth per scan and a guaranteed matching candidate. Results condition on retrieval and cannot validate production score.

Census before projection. Predict >2,000 held scans at width ≥4. Authenticate 36695 FoldA pair physics and 36159 lineage. Preserve original two scores and local observations exactly. Only compute missing scan × graph combinations under the archived source, preprocessing and checkpoint. Require agreement on observed centroids, bounds, global channel broadcasts, scan and molecule order, repeated-pair recovery, missing flags and numeric validity. Physical evidence may be prepared before model freeze. The learning script owns fit folds 1–4. Freeze model digest, inference sources and projection digest before invocation. Shuffle query order and independently shuffle candidate order per query. The inference interface accepts anonymous query and centroid boundaries plus physical arrays only. Verify permutation equivariance, isolated-query reproduction, and finite scores. Seal all six output arrays before resolving truths. No held fit, threshold selection or model adjustment. Pack provenance differences can change BF16 rounding between archived and supplemental positions. No provenance feature is exposed.

Primary is selection minus complete on all real k≥4 scans, expected MRR, top-1 and negative log likelihood with natural logarithms. A tie is ordered uniformly at random and graded analytically. Report raw, pair, complete, nominee, independent, selection. Report changes in winner sets, directional gains and losses and RR improvement and damage. All paired 95% intervals use 4,096 resamples of whole held formula/skeleton components. Also report selection against pair, other controls, width 2, 4, 6–8 and ≥10, and the pre-existing ≥.50 similarity pair subset within multiway. These are diagnostic secondary reads. Predict small absolute |ΔMRR| < .01 versus complete, with larger change against the binary fit. Require a positive lower paired bound for evidence of a gain. Even a supported gain requires separate deployment evidence.

### 2026-12-11 · Compute registration

Census CPUjob 3G/2 CPUs/38s. Cost .5–3 CPU-s, .65 GiB RSS vs ~.3s/.25 GiB metadata and hash minimum. Synthetic checks 3G/2 CPUs/43s, forecast 1–6 CPU-s and .6 GiB RSS vs .8s/.3 GiB import and arrays. Proof with pinned source 5G/2 CPUs/72s, minimum 4 CPU-s and .7 GiB plus mappings for the geometric plan and a real parity fixture, forecast 8–27 CPU-s (.0075 CPU-h) and 3.4 GiB RSS. Lead-only GPU launch after proof. At 14–25k missing pairs expect 12–32 GPU lease seconds and 9–26 CPU-s, 2–3 GiB anonymous and 4 GiB RSS, 3–5 GiB CUDA memory. Analytic minimum one frozen Forward per genuinely missing pair, ~4–8 busy GPU-s, .85 GiB host plus runtime and two gathers. Verify issued projection via cpujob 4G/2 CPUs/45s, forecast 3–10 CPU-s and 1.5 GiB RSS vs 1.5s/.5 GiB file-read minimum. Register actual counts and post-fit CPU budget before prediction.

### 2026-12-11 · Projection ready for the lead

36984 [independent census](../../data/tmp/v34_nomination_hold_20261211/census.json) SHA-256 80711c468c7e8f654758aff97dd58a6861134d08a450c47ce5227f4d98c61417. .59 CPU-s, .39 GiB RSS. 2,224 acquisition cells, 6,408 scans. 2,998 have at least four eligible choices in 312 formula/skeleton components, including 226 scans from original close pairs. Width frequencies from 4 through 26 are 1,284 at 4, 498 at 6, 464 at 8, 230 at 10, 132 at 12, 112 at 14, 128 at 16, 54 at 18, 44 at 22 and 52 at 26. 3,410 binary controls. All 29,448 positions are distinct scan × graph combinations. Recover 12,816 originals, score 16,632 missing.

37004 [CPU proof](../../data/tmp/v34_nomination_hold_20261211/proof.json) SHA-256 2f33cd50889ba02aedaba46009397f7f690c08ff1a3706e6a982383f3d84dc67. 5.66 CPU-s, 1.90 GiB RSS, .70 GiB anonymous. Every held original observation context matched. All 773,170 additional ion positions use stable slots. Paired and flat two-column CPU parity exact on 48 selected observed positions. Graph-first packs 1,432,812 distinct-per-batch fragments across 61 blocks (minimum 1,410,458, scan order 7,254,994), 7,877,372 expanded. All new keys have status zero. Request lead issue with archived 12ab76b29 CASMI_SRC and PYTHONPATH, 5G host/3 CPUs/6 GiB VRAM/69s including warmup and queue variation. Scoring ~4–8 busy GPU-s, estimated 12–32 lease seconds and 9–26 CPU-s. Same declared CPU verifier.

### 2026-12-11 · Anonymous issue contract

37025 issued the signed [held extension](../../data/tmp/v34_nomination_hold_20261211/physics/receipt.json) SHA-256 5980bb34db704f1e904214222d0806e78b2d29f6aada35f7a4e69b1d085c2eed, using .995s load, 7.72 scoring seconds, 1.16 GiB allocated/1.94 GiB reserved CUDA, 9.54 CPU-s, 3.71 GiB RSS and 2.20 GiB anonymous. This leaves the original two-way arrays unchanged. 37029 independently [verified](../../data/tmp/v34_nomination_hold_20261211/verified.json) all 29,448 positions and 1,333,790 measured rows with per-position source checks and linear array hashes. 1.04 CPU-s and .72 GiB RSS.

Do not expose candidates, nominal truth assignment, group metadata, order, pair identity or index. Use a deterministic pseudorandom permutation derived from the extension digest. Require finite six-arm float64 scores with exact raw Forward identity. Rescore the slate after a second independent permutation and each represented width separately on its first anonymous example. Require every within-slate pair relation unchanged and score deviations ≤1e−11. If violated, report the specific issue before using the scores. All issued scores and layout are sealed before grading. Use one declared nomination fit with its released source digest. In addition to the locked aggregate reads, count how often the original binary partner versus another drawing wins over the truth, giving ties fractional credit. No model adjustment on these measurements.

CPUjob issuance 4G/2 CPUs/51s. Floor one verified grid plus two full bounded reductions and eleven single-query checks, ~2 CPU-s and .5 GiB. Forecast 4–16 CPU-s (.0045 CPU-h) and 1.4 GiB RSS. CPUjob sealed judge 3G/2 CPUs/32s, minimum .6 CPU-s/.25 GiB hash and metadata floor, forecast 1–6 CPU-s and .65 GiB RSS. No additional GPU work.

### 2026-12-11 · Freeze the one model and the acquisition-copy sensitivity

37044 [fit](../../data/tmp/v34_nomination_20261211/fit.json) SHA-256 9f8c774f429b684a4e93fc4678cf4d4f254fa7136d26a20d9a3e9ca24d331c8e on fit grid 6e4de7cb, issuer source 9f4721dd. Lock [anonymous issue](../../scripts/v34/nomination_hold_issue.py) SHA-256 fff457040c63a62ae059acb921a3e7075c6c6ed5f78fc5d8c30c58f9057d8d94. In addition to the primary full matched read, include a sensitivity excluding entire components flagged by the independent [acquisition audit](2026-12-11_v34_nomination-audit.md). This prevents within- and cross-role copies from creating a spurious preference. Compute that row from its signed mask only. It is a sensitivity analysis even if more favorable.

### 2026-12-11 · Predictions sealed

37060 froze [receipt](../../data/tmp/v34_nomination_hold_20261211/issued.json) 14ff310621269abce64ce18c4d01a998c399991289defb1091e5e0c2c0a94a2f, [tape](../../data/tmp/v34_nomination_hold_20261211/issued.npz) 964aabbe5530a408ee65e53e56770d097cb7f854909a31be13d76be321253097. 2.66 CPU-s, .66 GiB RSS, .38 GiB anonymous. Every within-query relation including ties unchanged across two independent permutations on 29,448 positions and isolated calls on 11 widths. Maximum score difference 7.11e−15 after permutations, 1.78e−15 isolated. 37087 passed all five fixtures. The independent [audit](../../data/tmp/v34_nomination_audit_20261211/census.json) b67a3ab1 identified one cross-role copy edge, no directly marked multiway scans. Removing the full affected component removes 20 multiway decisions, leaving 2,978 from 311 components. The effective component count falls from 152.51 to 151.52 because some contribute many scans. Report both matched populations. Frozen [grader](../../scripts/v34/nomination_hold_judge.py) ecf14fcabacc3260cef80d9a8367eaa8bbb7d2a57be725cc7358461109a5372a. Scores are assigned to their canonical columns before resolving truths.

### 2026-12-11 · Held judgments

37097 [grade](../../data/tmp/v34_nomination_hold_20261211/grade.json) SHA-256 90ede04295479541e0dd98efa8b9aa619472d9ee31a00f8d2e86031d78ec75ee, .87 CPU-s, .40 GiB RSS, .23 GiB anonymous. Selection minus complete on the 2,998 multiway queries changed expected MRR −.000500 [−.001159,0], top-1 −.001001 [−.002318,0], NLL +.000308 [−.000235,+.000734]. All three changed winners lost their previous correct top-1. Relative to the paired model, selection improved .002882 [.001384,.004427] MRR and .005337 [.002547,.008231] top-1, with 22 changes (18 rescues, 2 harms, 2 both wrong). All multiway top-1s were unique. Selection and independent agreed in every multiway top-1 and RR. Their mean NLL difference was −.000166 [−.000437,+.000215]. Relative to raw, selection gained .003848 [.001717,.006159] MRR and .006338 [.002721,.010278] top-1, with 41 changes (28 rescues, 9 harms, 4 both wrong).

| Model | Multiway MRR | Top-1 | NLL | Original partner wins | Other wins | Close MRR |
|---|---:|---:|---:|---:|---:|---:|
| FoldA raw | .989391 | .980987 | .321032 | 38 | 19 | .929204 |
| Binary fit | .990358 | .981988 | .047625 | 40 | 14 | .929204 |
| Complete | .993740 | .988326 | .036524 | 27 | 8 | .949115 |
| Nominee | .993518 | .987992 | .036697 | 27 | 9 | .949115 |
| Independent | .993240 | .987325 | .036997 | 29 | 9 | .944690 |
| Selection | .993240 | .987325 | .036832 | 29 | 9 | .944690 |

| Population | Scans | Components | Complete MRR | Selection MRR | Δ [95% paired] |
|---|---:|---:|---:|---:|---|
| Component copy exclusion | 2,978 | 311 | .993698 | .993195 | −.000504 [−.001119,0] |
| Close partner | 226 | 87 | .949115 | .944690 | −.004425 [−.011261,0] |
| Width 4 | 1,284 | 258 | .990914 | .990135 | −.000779 [−.001972,0] |
| Width 6–8 | 962 | 109 | .996396 | .996396 | 0 [0,0] |
| Width ≥10 | 752 | 39 | .995168 | .994504 | −.000665 [−.002301,0] |
| Binary | 3,410 | 1,119 | .988123 | .988563 | +.000440 [0,.001026] |
| All | 6,408 | 1,190 | .990751 | .990751 | 0 [−.000389,+.000389] |

The complete ordinary likelihood is the strongest multiway comparator here. Exactly 23/35 complete errors are on the 226 close scans. The training selection law provides no measured improvement over complete here, yet the binary fit gives up meaningful accuracy even with the same multiway inference input. The study mixes objective and evidence-context changes in that contrast. The candidate distribution is favorable. The truth is guaranteed, and only eight complete errors come from outside the preselected pairs. This read has limited power for production-like correlated retrieval or rare omitted candidates. It cannot authorize a submission.

### 2026-12-11 · Independent reconciliation

37133 [independent replay](../../data/tmp/v34_nomination_audit_20261211/replay.json) SHA-256 84c6c3b6c1b89ba96895564323440ea0bd2849495abe7ee9b07adf2aed0f6667 reproduced raw, complete and selection MRR and top-1. Three changed winners occupy three different components. The audit also found candidate-level differences in protected measured weight on 2,421 multiway queries. Maximum discrepancy below 1.5e−7. The [V34 scorer](../../scripts/v34/nomination_model.py) explicitly averages protected weight across candidate replicas before computing features. Other readers of this grid should check this rounding channel.

### 2026-12-11 · Final independent comparison

37157 reconciled 90 shared means with [the independent audit](2026-12-11_v34_nomination-audit.md), maximum absolute difference 1.12e−15. Re-evaluated candidate scores agreed within 1.43e−14 and every truth rank credit agreed.
