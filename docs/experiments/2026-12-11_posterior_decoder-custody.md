---
date: 2026-12-11
line: posterior
arm: decoder-custody
status: completed
topics: eval-protocol, writer, generation, shortcut-leakage
result: "Five of 238 masked match the decoder synthetic corpus, contributing .00220 of +.04437. Excluding matched identities and copies leaves +.04307 [.02325,.06482] on 233."
---

## 2026-12-11: decoder-custody (posterior)

Does the [route effect](2026-12-11_posterior_proposal-intervention.md) survive owner and acquisition checks on IsoRefine? The [distillation record](2026-12-03_distill_fwd5-coconut-and-isorefine-v1.md) identifies 406,094 synthetic structures and two stages of IsoRefine training. [SpecGen initialization](2026-12-03_specgen_v4-analog-cond.md) and the [SpecUni trunk](2026-12-01_specuni_data10x-v1.md) have distinct ancestry. [Writer audit](2026-12-11_discovery_writer-complement.md) found historical copies in a different writer. [Slim issuer](2026-12-06_specworld_clean-slim-issuer-v23-phys-arbiter.md), [C2 and arbitration](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) and [training slates](2026-12-11_v33_training-slates.md) motivate separating actual route identity, evidence, selection and clean proposal processes. Test [decoder custody](../ideas/decoder-custody.md) using only the repaired frozen posterior and its adaptive development population. No new fit, score adjustment, locked data or held-out roster.

Trace the archived generator to v11_distill_real_ls0, v11_distill_ls0, SpecGen v4 and the SpecUni trunk. Bind file hashes and recorded counts. Check owner registry intersections on the 1,802 retained training and 1,012 development questions, plus the 845-key primary roster. Use the saved real filter and full synthetic source pool conservatively. Pair stores used to sample training targets are absent, so membership means possible exposure. Check recorded ancestor pools and donor keys separately. Build transitive aliases through the corpus, reference indices, raw and canonical identifiers. On the 845 exact owners also check the real filter for copies using the previous acquisition predicate, including records outside the library. Keep unresolved historical ancestry, selection and sampling explicit. All role information stays in the external judge.

Compare the sealed repaired support arm with its matched source_open, expected tie RR@25 at fixed reach, absent zero. Retain the whole exact mix. Describe masked supported, affected, unaffected and supported unaffected subsets with dedicated counts for pure decoder, mixed and other truths. Inspect changes in generated source probability, odds and truth-conditional probability. Resample by whole families with 16,384 paired draws. Preserve zero or tiny strata as such. No effect attributed to a group absent from the sample. Predict at most a few masked identity collisions, more training overlaps, and a remaining masked advantage above .02. Report separate direct and broad sensitivities. A small overlap bounds its ability to explain the gain on these questions and cannot prove other paths valid.

CPU only via cpujob. Input hash and schema pass floor one sequential read over ~1 GiB plus metadata, predict 1–6 CPU-s and .45 GiB RSS, 2 CPUs 2G cap. Main scripts.posterior.route_audit pass one training rebind, owner-key joins, projected acquisition search and paired replay. Minimum 6 CPU-s / .8 GiB mapped inputs. Predict 22–65 CPU-s and 3.5 GiB RSS, 3 CPUs 6G cap, 125s. Tests <8 CPU-s beyond imports, <1 GiB. Keep data/tmp/rival_attention_20261211/canonical/route_audit.json only.

36151 verified SHA-256 hashes and inventory layouts (.85 CPU-s, .17 GiB RSS). Separate the owner reconstruction in scripts.posterior.route_audit_inputs from scripts.posterior.route_audit so a frozen judge-only input can be audited independently. Keep canonical/route_owners.json as well. Same combined CPU estimate plus one readback, ~4 CPU-s and .7 GiB RSS. Check the recorded 237,795 real filter, 406,094 synthetic corpus, 235,183-owner same-source SpecUni proxy and 379,638-entry SpecGen donor inventory separately. A pool overlap need not imply a gradient update. The SpecUni file comes from the same source reconstruction, without a signed checkpoint binding. Neither it nor the donor inventory establishes training membership. The old selector used a different held-out collection, which remains unopened here.

### 2026-12-11 · Population binding before reading ranks

36156 [owner census](../../data/tmp/rival_attention_20261211/canonical/route_owners.json) took 23.92 CPU-s / 2.88 GiB RSS and 1.46 GB anon. No matching real owners, SpecUni proxy owners or SpecGen donors. The synthetic source corpus has 63 matching development views, five among the 238 masked, and 37 of 1,802 retained training views, including 16 masked. The real eligibility filter contains 1,557,350 scans, with 454,729 records outside the mapped reference library. Copy checks find five mapped and three additional matches, limited to three member owners. The two chosen IsoRefine checkpoints are steps 100 real and 250 synthetic. Both original pair stores and proposal caches are missing. Treat all synthetic matches as affected, regardless of isomer-pair eligibility, but check how many actually have another candidate of the formula in the synthetic pool. Record raw versus canonical overlap to localize how identities entered. Use the transitive development family mapping from the cumulative leaderboard. Report family-wide exclusion as additional sensitivity. Exposure-only sets below ten families get descriptive points and numerator contributions, with no narrow interval claim. On the fixed test vectors compare G against source_open, including generated source log odds against catalogue and probability of the true key conditional on generation. No new training or route features. Readback CPU estimate expanded to 6–18 CPU-s / 1.7 GiB RSS, 3 CPUs 4G cap 55s, for the targeted canonical alias pass on the already warmed caches.

36170 passed four fixture checks. 36171 stopped before writing when the summary attempted to aggregate the raw key columns along with the boolean checks. Restrict the summary to the four declared indicator columns and repeat with unchanged readback settings.

### 2026-12-11 · Eligibility, acquisition and pathway outcomes

[36173 paired report](../../data/tmp/rival_attention_20261211/canonical/route_audit.json) used 9.46 CPU-s / 2.34 GiB RSS, .85 GB anon. 36175 passed 5/5 fixtures including the regression test. The [distillation builder](../../scripts/distill/build_coconut_lotus_fwd5.py) filters the IK column at line 244. Neither raw truth nor IK matches any of the 406,094 synthetic records. Canonicalizing the drawings reveals 63/1,012 development views including 43/607 members and 5/238 masked. Of the 63, 56 have another synthetic candidate with the same formula, including all five masked. The latter are w1:106570:c3, w1:150280:c3, w1:21625:c3, w1:262992:c3 and w1:64009:c3. Only w1:150280:c3 is a mixed decoder truth. The others have no recorded decoder hit on the truth. The six-owner ranker quarantine covered upstream catalogue aliases on training slates. It did not remove the decoder's possible historical training overlaps.

The copy predicate flags eight pairs under w1:83286, w1:128737 and w1:172922. All are members. Seven have a single matched peak and one has three. Flag these conservatively despite uncertain provenance. Among 238 masked queries there are five potentially exposed hits. Even a full unit of extra RR per hit accounts directly for at most .02101. The five actually contribute +.00220 to the overall masked +.04437, with two gains and three ties. This bound applies to these five outcomes, without constraining indirect effects on other questions.

| External exclusion | Members | Masked | Masked Δ and 95% | Exact Δ and 95% |
|---|---:|---:|---:|---:|
| None | 607 | 238 | +.04437 [.02465,.06593] | +.00443 [−.00054,+.00989] |
| Eligible owners | 564 | 233 | +.04307 [.02320,.06537] | +.00435 [−.00088,+.01019] |
| Owners and copies | 561 | 233 | +.04307 [.02325,.06482] | +.00433 [−.00084,+.01022] |
| Their full families | 456 | 200 | +.04760 [.02632,.07064] | +.00553 [−.00054,+.01196] |

These are marginal 95% intervals with the 581-family transitive closure. The separate strata below use family draws within each stratum. Differences are frozen G minus matched source_open. The log odds compare generated versus catalogue mass. Within-source RR counts only generated alternatives. Missing questions stay at zero in the primary measurement.

| Masked support after owner and copy exclusion | n | Wins/losses | ΔRR and 95% | Δlog odds | Δwithin-source RR |
|---|---:|---:|---:|---:|---:|
| All hits | 188 | 40/9 | +.05338 [.02896,.08014] | +.294 | +.0514 |
| Exclusive IsoRefine | 82 | 0/0 | .00000 [.00000,.00000] | −.033 | .0000 |
| IsoRefine and another route | 34 | 15/2 | +.06216 [.00745,.12929] | +.110 | +.0720 |
| Other generation only | 72 | 25/7 | +.11004 [.05582,.16757] | +.753 | +.1002 |

The known eligibility and copy intersections do not account for the masked gain on these outputs. For other generation only, both log odds [+.511,+.974] and conditional RR [+.03455,+.17127] improve. Discovery-path discrimination merits a test on a fresh, common producer with verifiable exclusions. Exclusive IsoRefine truths show no rank improvement despite changes in conditional probability. This does not test removing the decoder, since its proposals can influence competing scores and even the viable set of alternatives. Neither route-specific weights nor explicit decoder collisions have release clearance. Residual risks include actual historical sample membership, donor use, cached proposals without a signed parent hash, ancestor coverage, checkpoint selection and adaptation on this roster. Repair the producer by excluding canonical aliases before pair construction and recording realized sampling and proposal lineage.
