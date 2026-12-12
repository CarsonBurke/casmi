---
date: 2026-12-11
line: posterior
arm: owner-quarantine
status: completed
topics: eval-protocol, metric-key, shortcut-leakage, neural-ranker
result: "Excluding six exposed owners, G vs matched control on 238 masked +.04437 [.02488,.06559], 845-key exact +.00443 simultaneous [−.00339,+.01233]. Full −.00469."
---

## 2026-12-11: owner-quarantine (posterior)

Can [owner quarantine](../ideas/proposal-embargo.md) change the conclusion of [grouped odds](2026-12-11_posterior_grouped-odds.md)? The six masked training owners exposed by job 36065 have catalogue aliases equal to their truth after canonicalization. [GC-v5](2026-12-05_specworld_gc-v5-guided-search-verifier.md) required a distinction between raw and canonical aliases and [C1-v6](2026-12-06_c1_matcher-v6.md) extended the embargo to alias closure. A deleted proposal cannot undo a seed's effect on the slate. Quarantine the entire affected owner including all training views, with common support across all interventions. Count hits and matching donors as exposures on the original input. This controls known exposure on the given slates and does not certify unobserved donor paths or upstream model nesting.

Before fitting rebind all 1,808 training questions, targets and tensors. Check every retained masked owner against the entire archived candidate table before alternate-precursor filtering and deduplication. Compare cached seeds by canonical metric key. Expect at least the six known violations. Freeze the exact row numbers and new input binding. Remove quarantined owners from every training tensor before transfer, recompute training-only weights, preserve every retained slot's batch, dropout and optimizer step, and replace deleted positions with ignored padding. Fit the original eight grouped-odds arms with the same 928 updates and no interim scoring. Compare the prespecified full vs source_open contrast and component edges. Also compare repaired vs original on the active arms and the change in the full vs source_open contrast.

Primary full 1,012 development roster with missing answers at zero, expected ties RR@25 and original .85 member plus .15 masked mix. Alongside it apply the same paired evaluation to common support excluding affected development owners identified by the independent transfer census. Report exact owner IDs, original exposure counts and the number removed in each population. Do not relabel or post-filter the primary score. Use 16,384 paired family draws. Predict the change in full and source_open within ±.01 exact, masked within ±.03. Larger effects indicate sensitivity to this intervention. No leaderboard or independent validation claim.

Under data/tmp/rival_attention_20261211/canonical use quarantine.json for the prepared exclusion receipt and repaired/ for training and grading with scripts/posterior/repair.py. CPU minimum one source projection and cached identities ~4 CPU-s / .45 GiB. Estimate 11–25 CPU-s / 2.8 GiB RSS with 5G cap, three CPUs, 0 GPU. Fixture tests <8 CPU-s and 1 GiB beyond imports. Reuse compiled 36055 graph, estimated 7–20 GPU-s training plus 10–75s setup, .03 CPU-h vs about 5 GPU-s of memory traffic. As in grouped odds ~1.2 GiB torch vs .3 GiB input floor, 2.4 GiB device and 4G host cap with four CPUs, 145s. Parent manages submission. External grade two verified releases and paired family draws ~6 CPU-s / 1.4 GiB against ~2 CPU-s and .4 GiB minimum.

### 2026-12-11 · Locked owner list and pre-fit contrast

36078 via scripts.posterior.quarantine projected 301,822 catalogue slots from every precursor hypothesis for 589 retained masked training IDs. Exactly six primary catalogue aliases, no further hits. All 3,588 recorded analog seeds had cached keys, no matches. No Spec2FP seeds. Owner and family closure leaves 1,802 questions with 1,575 hits. [Receipt](../../data/tmp/rival_attention_20261211/canonical/quarantine.json) SHA-256 fc12a882d3511ebf10dbaec594e4e6ebafa2952838bee4dcd44c935271da2f75. Exclude zero-based train positions 11, 47, 99, 331, 402, 1143. Job used 13.74 CPU-s and 2.31 GiB RSS, 1.37 GB anon. The independent [leaderboard census](2026-12-11_posterior_leaderboard.md) job 36074 reports zero affected development questions.

After the original grouped result but before the repair fit, designate G vs source_open as the single mechanism contrast, alongside the full-system primary read. Evaluate (G−source_open) repaired minus (G−source_open) original. Original G +.04678 masked and +.00639 exact. Predict repaired masked gain +.025 to +.065 and the interaction within ±.015 masked and ±.007 exact. No new architecture or model selector.

### 2026-12-11 · Repaired fit and paired result

36091 passed 14/14 CPU tests including exact assignment and RNG preservation. 36092 verified the real retained tensors, 1.93 CPU-s and .85 GiB RSS. All six removals affect the catalogue neither-NP-nor-literature cell, reducing it from 882 to 876. The other three cells retain 58, 67 and 202. [36095 fit](../../data/tmp/rival_attention_20261211/canonical/repaired/train.json) via python -m scripts.posterior.repair train on GPU. Warm .803–1.092 ms/update, .656 GiB torch peak, 2.00 GiB RSS and 18.85 CPU-s. [36103 readback](../../data/tmp/rival_attention_20261211/canonical/repaired/report.json) via python -m scripts.posterior.repair_grade, 4.85 CPU-s and .56 GiB RSS / .43 GB anon. 36107 passed all seven repair fixtures including the paired interaction and whole-owner exclusion. Within each fit all eight spectral streams are bit-identical. The older factorial vs grouped control drift remains a caveat, so compare within the matched study only.

On development all 238 masked questions were checked, with 193 hits and zero canonical catalogue exposures across both full and declared-only precursor sets. There were zero matches to target canonical or IK keys among all 1,461 recorded masked BRICS analog seeds. No Spec2FP donors. Affected development owner list empty. Thus primary and common-support results coincide for all 1,012 views, including the 607 member and 238 masked components of the exact mix. All 103 roster misses stay at zero. The training UIDs excluded were ex_enveda_series:103378:c3, ex_enveda_series:118540:c3, ex_enveda_series:133223:c3, ex_enveda_series:209554:c3, ex_enveda_series:240141:c3 and ex_np_series:45624:c3.

| Arm | Exact mix | Members | Masked C3 | NP250 |
|---|---:|---:|---:|---:|
| source_open | .75591 | .80376 | .48478 | .67388 |
| formula | .75894 | .80651 | .48937 | .69166 |
| support | .76035 | .80114 | .52915 | .70982 |
| balance | .73542 | .77828 | .49256 | .64417 |
| formula_support | .75838 | .79896 | .52845 | .72091 |
| formula_balance | .74085 | .78565 | .48698 | .65688 |
| support_balance | .75045 | .78924 | .53066 | .71088 |
| full | .75122 | .78995 | .53175 | .70830 |
| v32 | .77032 | .80948 | .54837 | .79734 |
| v13 raw window | .78051 | .79792 | .68181 | .90703 |

Full vs matched source_open −.00469 simultaneous 95% [−.02212,+.01323] exact, +.04697 masked and −.01380 members. Clearing catalogue priors, +.00762 [−.00414,+.02144] exact. B alone −.02049 [−.03984,−.00157] exact with NP250 −.02971. F alone +.00303 [−.01041,+.01509] exact. G alone +.00443 [−.00339,+.01233] exact. For G alone the marginal 95% family intervals are +.04437 [+.02488,+.06559] masked and −.00261 [−.00700,+.00193] members. Across the four G edges the masked gains are +.03810 to +.04477. These are fixed-slate measurements on adaptive development questions.

For each intervention subtract the matched control in each study before differencing the studies. The change in G effect is −.00195 simultaneous 95% [−.00619,+.00057] exact and −.00240 marginal 95% [−.00759,+.00075] masked. The corresponding full-model changes are −.00048 [−.00706,+.00646] and −.00029 [−.00672,+.00620]. The G masked advantage survives this repair. The probe bundles extra scores, generator-path observations and source recalibration. A control with the same active head and randomized proposal observations within generated candidates would test their distinct contribution. The exact interval remains compatible with no gain. This result cannot resolve exposure paths outside the audited records or transfer to the board.
