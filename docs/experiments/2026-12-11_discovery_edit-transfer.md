---
date: 2026-12-11
line: discovery
arm: edit-transfer
status: completed
result: "NP97 retrospective v13 no-writes vs v32 +.34206, generated-only +.14704 [.0643,.2327], common generated +.08082 [.0268,.1379]. c2 still orders all 384,048 retained scores. Replacing inherited gap and rank costs .02523 NP."
topics: generation, c3-absent-truth, eval-protocol, catalogue-prior
---

## 2026-12-11: edit-transfer (discovery)


### Before measurement

Why does v13 win so decisively on the 97 masked natural products? [The audit](2026-12-05_audit_stack-knockout-s2-dissection.md) measured strong relative effects of stage-two physics and priors and warned about a direct library-membership shortcut. [The slate geometry study](2026-11-25_w1-autopsy_slate-geometry.md) attributed .112 NP nonmember loss to a combined retrieval and edit-provenance family. Neither identifies what happened inside the current generated alternatives. [The v32 channel read](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) targeted cross-channel theft. Use [evidence across proposals](../ideas/proposal-conditioned-graph-repair.md) on the existing physical tapes.

Pin the 845 development acquisitions, historical raw-window no-writes v13, its original no-writes and shipped lists, seven W1 comparator stage-two lanes and the v32 frozen primary scored tape with canonical keys. Separately observe label-free route rates and feature availability before reading outcomes. Use `member` to recognize a historical catalogue choice and `is_c3` to recognize a modern nonmember proposal, aggregating duplicate canonical aliases without multiplying a vote. Keep generated and guided annotations separate, including their overlap. Report count and expected RR@25 for NP masked, Enveda masked, members and NP members, with missing targets always zero. No raw `in_library`, candidate labels, owner or acquisition identities, mask classes, unobserved parent identities or oracle formula in any rank score.

Decompose the v13 no-writes to v32 gap through (a) respective generated-only sets, (b) their exact intersection, (c) corresponding guided-only and common guided support. Distinguish missing access, dilution by competing proposals and within-shared-key order. Test fixed v32 placements by preserving every DB and non-DB position and only reordering eligible generated keys. Compare guided-first, seed similarity, log support and their reciprocal-rank agreement with native score. On common keys transplant historical order into existing slots. Move only common candidates, then test corroboration by admitting common candidates to the first generated slots. Compare historical single-column order within those slots (stage-one, stage-two, forward score, inverse, route count, seed provenance and any available pre-writer evidence). Separate common guided slots from all common nonmembers. No refitting or optimizing placement from these answers. Report family-paired changes and member damage.

I expect the NP gap to reflect over .10 within generated ranking beyond reach and channel positions. I expect both membership in the historic generated slate and actual historical rank to contribute. Raw seed count alone will miss much of it, given the selection of v32 seeds by physics and the separate NP-only proposal route in v13. A gain on the common support motivates carrying scoring features, a support-only gain motivates reproducing selection.

`python -m scripts.discovery.edit_transfer` under cpujob with two CPUs and 4 GiB, no GPU, 0 GPU-s. One projected parquet scan per release, ~0.5M scored rows and small stage-two lists. Minimum ~2 CPU-s and .3 GiB for string columns and compressed index joins, expect 8–35 CPU-s (.002–.010 CPU-h) and 1.6 GiB RSS. A separate unlabelled schema and join audit under the same cap may need ~4 CPU-s and ~.8 GiB with a ~1 CPU-s, .25 GiB floor. Array tests under cpujob ~3 CPU-s and .35 GiB for imports and fixtures. Store no prediction files.

### 2026-12-11 · Corrections and registered held interventions

The projected audit 36387 cost .81 CPU-s and .584 GiB process RSS. The first reader 36404 assumed one nonempty no-writes order per owner. It stopped before reporting outcomes. Read 36406 retained all 25 historically empty orders as misses, cost 3.44 CPU-s, 1.22 GiB process RSS and .83 GiB peak anonymous under a 4 GiB cap. NP97 no-writes .77011 vs .42806 raw v32, generated alone .90302 vs .75598, common generated .86598 vs .78516, guided .87347 vs .39562, common guided .39433 vs .37500. The fourth cell was erroneously the union of two catalogue attributes (428), discarded. Replace with the acquisition NP pool intersected with historical C1/C2 (99). First effect of historical raw `stage2_score` sorting within common generated positions +.03381 on NP is **invalid as held evidence**. [The v8 correction](2026-11-28_ideate-system_forward-ensemble-full-v2.md) established that this field averages boosters trained on W1. Keep this value only as a contamination diagnostic. The main no-writes reference uses the separate issued tape, checked independently.

Before rerunning, use control-lane held scores from the v8 refit, replay the published parent for each query's fold on historical issued representatives in the common generated support and require parity with those scores. A raw held score remains a diagnostic because upstream feature and selection lineage is not certified here. Zero raw library membership and formula membership, then rotate each coherent feature group to the next generated key in the same owner by lexical canonical key. Compare loss to the zero-library held control. Groups are edit provenance, candidate and literature priors, forward, inverse, Omni, analog, relative and all physical evidence. Coupling across groups and off-manifold perturbations preclude a causal interpretation. Expect held +.01 or more NP, larger losses from the physical or relative block than from edits alone. Measure support volumes and identify which other proposal supplied the key when guided overlaps. Same 845 denominator, 2 CPUs under cpujob with 4 GiB, no GPU. Project and hash seven held feature lanes, filter before prediction. Minimum ~4 CPU-s and .45 GiB working set, expect 9–40 CPU-s (.0025–.011 CPU-h), 1.8 GiB process peak and 0 GPU-s. No new artefacts.

### 2026-12-11 · Held read and registration of the historical mechanism

36448 reproduced all 14,556 common generated held scores exactly. Held within-slot transfer reversed to −.01282 NP [−.0599,+.0295] vs +.02865 [−.0062,+.0668] for the historical issued order. Rotating edit provenance costs .09357, all physical .29440 and relative features .27107 relative to held with direct library columns zeroed. Peak 1.14 GiB process, .80 GiB anonymous, 6.89 CPU-s. [Exposure audit](2026-12-11_discovery_historical-exposure.md) now establishes downstream historical training exposure for **every** owner. No historical scores qualify for independent model selection. The reader is restricted to mechanism.

Inspect the difference between held stage two and the exposed historical no-writes ordering before changing any serving code. Reconstruct listed-hypothesis SlotFill plus Arm1 F0 terms with writer q and prior zero and writes excluded, leaving out the final small centered physics adjustment. Compare full versus deleting F0, A′, generated indicator, earlier release and score evidence. Include each raw score as a sanity check. [Earlier transfer](2026-12-11_discovery_incumbent-transfer.md) studied cross-channel prices and shared order, not local composition in generated-only slots. I predict the reduced reconstruction will explain the historical gain to within .01 NP and at least one of F0 or A′ will matter. Test also untrained geometric agreement of ordinal ranks of v32 and held stage-two or F0, A′ on shared generated slots, resolving ties by native order. No answer-conditioned choice, no optimized blend. Report family-paired uncertainty. Anticipate ~11 CPU-s (.003 CPU-h, ~6 CPU-s floor from replay), 1.7 GiB peak (minimum ~1 GiB matching 36448), 2 CPUs, cap 4 GiB, 0 GPU-s. No persistent scores.

### 2026-12-11 · Earlier writer fusion persists

36464, 6.75 CPU-s, 1.18 GiB process RSS and .84 GiB anonymous, saw the reconstructed combined Stage A ordering match the scored transfer deltas exactly, +.02865 NP and +.01011 Enveda. Removing A′ terms costs .02285 NP, F0 .01262, the generated indicator .00295, releasing all earlier order evidence .06799. [The v8 factorial](2026-11-29_c2-next_final-order.md) isolated writer reads earlier than the historical control used here. The frozen writer fuses the held ranker's values with c2 within each formula **before** the rank and score read by SlotFill. The historical nominal c2-off/no-writes control zeros q, prior, pmi and Arm1 c2 weights but retains those earlier values.

Register a final fixed-position check. On unchanged no-writes rows replace the score gap and log-rank terms in the reduced SlotFill model with pre-fusion held stage two. Compare with leaving both, clearing either term alone, and raw q. Verify how often z(held)+2 z(q) within formula reproduces the earlier order on retained rows. Recompute ratios on both the modern fixed shared positions and the historical fixed hypothesis positions. Estimate impact, not an exact c2-free speaker, since historical twin and membership decisions and other exposure persist. I expect loss >.01 on NP among common generated slots, with both the score and rank communicating the earlier read. CPU-only, ~7 CPU-s floor from 36464, expected 12 CPU-s (.003 CPU-h), RSS ~1.8 GiB vs previous 1.18, 4 GiB cap, 2 CPUs, 0 GPU-s.

### 2026-12-11 · Replay before twin removal

36470, 7.35 CPU-s and 1.16 GiB RSS (.84 GiB anonymous), saw the earlier-rank replacement cost .02523 NP on the reduced no-writes decision, .01031 NP on v32 shared positions. Of 384,048 retained rows, 363,952 disagree in within-formula rank between held and stored post-fusion s. Recomputing z(held)+2z(q) on **retained only** leaves 83,453 disagreements. Discard that as an exact replay. Standardization belongs on the original group before twin removal. Reconstruct on pre-filter stage-two candidates using pinned raw c2 sources with the writer's exact precedence from v8_writer_cpu_frozen.py. Compare retained ranks after that reconstruction. No changes to ranking proposals. Predict >99% within-formula rank agreement and unchanged NP/Enveda deltas. Same 2 CPU / 4 GiB budget, ~7 CPU-s lower bound with existing replay, predicted ~11 CPU-s (.003 CPU-h), ~1.6 GiB RSS over 1.16 minimum, 0 GPU-s.

### 2026-12-11 · Full-source parity

36479, 8.91 CPU-s, 1.06 GiB process and .69 GiB anonymous, reproduced all 384,048 stored within-formula rank positions precisely, with no change to the measured deltas. Keep this equality, finite held inputs and contiguous query blocks as executable requirements. Label library-column-zero explicitly. Six tests passed in 36490. Re-run under the same 2 CPUs and 4 GiB for a final regression, expected 9 CPU-s (.0025 CPU-h), 1.15 GiB RSS with prior run as floor, 0 GPU-s. Expect identical output.

### 2026-12-11 · Result and decision

**Retrospective mechanism only.** All 845 historical decision labels entered training, as the [decision audit](2026-12-11_discovery_historical-exposure.md) establishes. The comparison uses historical raw-window emulation with previously computed features and proposals. It preserves 25 empty no-writes orders and all misses as zero, does not regenerate the raw precursor run and cannot certify transfer. The diagnostic scores refer to ranked distinct evaluator keys at 25, not raw InChIKey aliases. All intervals are 95% paired family bootstrap, 8,192 draws over the original matched owners. They describe sampling variation on this panel and do not correct exposure or multiple comparisons.

| NP97 set | v13 no-writes reach | RR | v32 primary reach | RR | v13 − v32 |
|---|---:|---:|---:|---:|---:|
| Original | 94 | .77011 | 88 | .42806 | +.34206 [.2568,.4210] |
| Generated alone | 94 | .90302 | 88 | .75598 | +.14704 [.0643,.2327] |
| Generated intersection | 86 | .86598 | 86 | .78516 | +.08082 [.0268,.1379] |
| Guided within generated | 90 | .87347 | 41 | .39562 | +.47785 [.3690,.5863] |
| Guided intersection | 39 | .39433 | 39 | .37500 | +.01933 [−.0108,.0513] |

The no-writes score differs from shipped v13 .76548. The v13 no-writes generated-only order places 85 answers first, v32 70. Common generated keys still differ by 83 vs 73 firsts. The observed gap splits arithmetically into ~.195 extra loss when catalogue competitors enter v32, .08082 common generated order, and .06622 combined changes in reach and competition from admitting unshared generated keys. This decomposition restricts orders and changes competitor counts. A [channel sequence intervention](2026-12-11_discovery_incumbent-transfer.md) answers a different question.

**Selection mechanisms.** The frozen [v13 stage one](../../data/kaggle/casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix/src/casmi/submit.py#L239) ranks after merging initial NP products with database hits. Its [second pass](../../src/casmi/generate/guided.py#L185) selects seeds in each edit mass window by similarity to those candidates. [Merging](../../src/casmi/eval/pool.py#L72) retains original and guided route evidence as distinct fields and the guided ranker scores the expanded pool. [v32](../../src/casmi/v32/c3.py#L1303) takes first-pass database references only, then [limits products](../../src/casmi/v32/c3.py#L1458) by seed support and, when enabled, Spec2FP. A hit can [annotate an earlier generated key](../../src/casmi/v32/c3.py#L1532) without adding a structure. The median NP97 generated slate shrank 282 → 109, guided 228 → 13. Median common generated size was 23 and common guided size four.

* The historical 94 generated answers split into 78 from both routes, 12 guided alone and 4 NP alone. Of the eight lost in v32, five had both, two guided and one NP. Two other keys entered v32. Among v32's 41 guided hits, only one originated there. Forty arrived previously, 29 with the analog delta route including its BRICS overlap. Route counts measure the archived surviving paths. They do not establish that other policies would find the same structures or that the seeding change alone caused losses.
* Enveda141 has 37 no-writes answers, all guided. V32 has 105 generated answers, 77 via isorefine, with only three marked guided and none guided alone. The smaller v32 menu, median 42 generated and zero guided, wins .63114 vs .22849 including competitors. Common generated RR goes .22482 v13 vs .21418 v32 on 33 shared hits. Shipped v13 with writes was .62424. Members607 score .79340 no-writes vs .80948 v32. The separate NP99 acquisition members score .96405 vs .97587.

**Keep every v32 database position fixed.** Reorder only the listed positions. The NP99 member subset changed by zero in every row. All remaining controls use the 607 historical members, including two whose v32 answer is generated.

| Eligible generated positions and order | Δ NP97 | Δ Enveda141 | Δ members607 |
|---|---:|---:|---:|
| All, guided first | −.01436 | −.03833 | −.00144 |
| All, support first | −.04918 | −.18828 | −.00141 |
| All, seed similarity first | −.09042 | −.37755 | −.00317 |
| All, agreement of native, seed and support ranks | +.01115 | −.07300 | −.00110 |
| All, historical keys first in their order | +.02602 | −.15633 | −.00157 |
| Shared, historical issued order | +.02865 [−.0062,.0668] | +.01011 | 0 |
| Shared guided, historical issued order | +.01564 [−.0043,.0431] | −.00177 | 0 |
| Shared, summed old route counts | −.01207 | −.06679 | 0 |
| Shared, old guided seed similarity | −.13426 | −.06293 | 0 |
| Shared, old stage one | +.01318 | −.02190 | 0 |
| Shared, held stage two | −.01282 [−.0599,.0295] | −.00437 | 0 |
| Shared, geometric agreement native and held ranks with library columns zeroed | +.01480 [−.0094,.0416] | −.00473 | 0 |
| Shared, raw c2 score | −.01420 | −.00969 | 0 |
| Shared, post-c2 s alone | +.01265 | +.00538 | 0 |
| Shared, reduced SlotFill including inherited c2 | +.02865 | +.01011 | 0 |
| Shared, reduced SlotFill with pre-c2 score and rank | +.01834 | +.00479 | 0 |

**Physical evidence and provenance interact.** In the held stage-two replay, clearing direct library columns changed no aggregate score. Against that control, within-owner rotation of the 18 edit and pathway fields cost .09358 [.0447,.1496] on NP and .01006 on Enveda. The 18 remaining prior fields cost zero. The 139 physical fields cost .29440 [.2148,.3832] on NP and .13362 on Enveda. Rotating the overlapping 120 relative fields cost .27108 and .12730. Among the physical blocks, analog cost .03977 and Omni .02794 on NP, but Omni cost .09554 on Enveda. These are sensitivities of an existing model where rotation can break correlations. The simple provenance rules above fail, and the fitted held ranker alone does not beat v32 in these positions.

**The historical c2-off control carries the writer's spectral read.** [The archived replay](../../data/tmp/v13_baselines_20261209/run_v13_baselines.py#L123) removes writes and zeros q, prior, pmi and Arm1 c2 weights. Earlier, `v8_writer_cpu_frozen.py` had already assigned held scores by [z(held) + 2 z(c2)](../../src/casmi/fusion.py#L67) in each query and formula, then saved the reassigned s and the corresponding order after insertions as release. The [hypothesis model](../../src/casmi/absent/slotfill.py#L96) still sees both. Numerical evidence ranks 384,048/384,048 retained rows identically with the inherited s when replayed before duplicate removal. Held scores alone change 363,952 positions. The release and s differ in 424 within-formula positions. This finding concerns the archived W1 control.

On the v13 no-writes rank positions, the reduced decision (without the small final centered physics residual) scores .77049 NP. Replacing s-gap alone costs .00763, log-rank alone .00945, both .02523 [.0028,.0540], giving .74526. Both cost .00738 on Enveda and zero on members. Those substitutions retain upstream alias and candidate selection and the old cross-channel order. They cannot measure a completely writer-free retrain or replay. On v32 fixed shared generated positions, both cost .01031 [.0013,.0235] and .00532 respectively. Removing both terms entirely instead of restoring pre-writer values costs .06799 [.0329,.1121] and .02468. A′ deletion costs .02285 [.0035,.0518] NP, F0 .01262 [−.0053,.0396], generated indicator .00295. The narrow downstream comparison supports retaining a within-formula writer likelihood as a further observation in a held design. No evidence here justifies blindly promoting guided candidates.

Run `python -m scripts.discovery.edit_transfer` through cpujob. [Replay](../../scripts/discovery/edit_transfer.py), [held controls and writer sources](../../scripts/discovery/edit_transfer_held.py), [fixtures](../../tests/test_discovery_edit_transfer.py). Job 36494 passed all parity checks and reproduced the full 36479 numerical report, 8.29 CPU-s, 1.09 GiB process RSS, .66 GiB anonymous. No GPU, 992, serving change, new data product or independent promotion result.

Failure locus: comparison

### 2026-12-11 · Route subtotal correction

The 36494 NP origin table gives **30** of the 40 prior routes carrying an analog delta flag, including 13 analog-only and 17 analog with BRICS (13 + 1 + 1 + 2 across historical origin cells). The earlier subtotal missed one joint route. The 40 overlaps and every score are unchanged.
