---
date: 2026-12-11
line: discovery
arm: wide-rank
status: completed
result: "839 purged leave-library Direct on all keys. Wider training +.000809 exact [−.001472,+.003562]. Tail count forecast 60.0→30.9 vs 23 observed, omitted top-25 recoveries 3→2."
topics: shortlist, retrieval-recall, decision-layer-2q, eval-protocol, shortcut-leakage
code: scripts/discovery/wide_rank.py
scratch: data/tmp/wide_rank_20261211/
---

## 2026-12-11: wide-rank (discovery)

Does fitting [Direct](2026-12-11_discovery_choice.md) to all 429,665 offered canonical keys correct training censoring? [Scoring after widening alone](2026-12-11_discovery_shortlist.md) recovered 2/24 omitted answers, with at most .000567 possible for perfect subset selection. The median penalty from original search rank and score-gap terms alone was 4.848 logits versus rank one. [Earlier wider nomination](2026-11-26_codex-s1-rescue_nomination-autopsy.md) also lost at issuance. The [historical decision refit](2026-12-11_discovery_decision-refit.md) moved differently on masked and member questions. The [support posterior](../ideas/open-support-key-posterior.md) should use the seen search evidence to distinguish censored from genuinely absent answers. No prior controlled refit matching this full Direct union surfaced in records search.

### 2026-12-11 · Comparison locked before scoring

Pin [Direct](../../data/tmp/discovery_20261211/choice.json), original menu, and [frozen projection](../../data/tmp/shortlist_20261211/report.json). Extend every omitted exclusive key using the exact drawing, signed retrieval score, Morgan fingerprint, cached spectrum logits and measured physical terms as in the projection. Preserve initial per-question maxima and all 34,615 original numeric rows. No score-based screening at training or evaluation. Build the whole design before attaching any answers. Check the resulting old coefficients and both old-support and all-key held scores against the two prior comparisons. Keep all 845 owners including 29 true misses. The 24 available answers beyond rank 25 previously trained the outside event. No answer insertion. Empty writer keeps the legacy fallback.

The matched control refits unit-L2 listwise conditional logit including outside event on all writer and the first 25 exclusive search keys. The treatment changes only training support to every offered key. Cross old and new training support with old and new inference support to separate head reorder from added opportunities and distractors. Diagnostic third fit adds one penalty offset to previously truncated rows, allowing the cross-entropy to learn their total mass independently of the slope of head rank. No cutoff fit. Compare this to plain expanded fit. Measure per-owner log loss of the answer or outside event on the common full universe, rank penalties to the unchanged leader and contribution to exact from the 24 recovered opportunities. Log loss of raw models before the common empty-writer fallback. Report controls and fit coefficients plus all held scores and binding keys.

Use the five original held folds and separately leave one library out, excluding every merged family touched by each receiving split from its training data. Repeat with the six owners of the three historical V5 match families removed from both training and evaluation. **Primary** on 839 owners, leave-library wide-trained minus old-trained issued on all keys. Also report on old inference support and against the original control. Bootstrap 8,192 paired merged-family draws, all 85/15 exact contrasts adjusted within population and pointwise intervals for members, masked, masked NP97, masked Enveda-180 and standard slices. The 845 full run reproduces published panel and library scores. This inherited development archive includes fitted upstream search and writer models, possible non-nested training and legacy copy exposures. A ranker split cannot undo upstream training. No protected data, test labels, promotion, or v13 fit.

Predict absolute primary mixed change under .005. Expect a lower median penalty, smaller full-universe log loss, and fewer than eight newly credited answers among the 24. The added tail intercept may change calibration more than top order. Preserve the result even if the prediction fails.

Run the numeric projection first through cpujob 2 CPUs, 5G, 95s. Prior 36503 took 8.5 CPU-s/1.41 GiB RSS for ~133k projected rows, 17k new molecules, and bootstrap. Floor one ~3 CPU-s join and sparse summation through all 395,050 tails plus ~.3ms per missing drawing, 1.4 GiB RSS. Estimate 8–42 CPU-s (.012 CPU-h), ~1.9 GiB RSS, ~1 GB anon. Save a reusable numeric tail projection independent of answers. Fitting floor for 52 wide and 26 narrow fits ~400GB matrix passes and ~1.5 billion score terms, ~10 CPU-s plus data loading, 1.4 GiB RSS. Estimate 25–80 CPU-s (.023 CPU-h), 2.1 GiB, 1.4 GB anon, 5G/2 CPUs/120s. One BLAS thread per independent fit. Tests floor .7 CPU-s/.2 GiB imports, estimate 2–7 CPU-s/.5 GiB, 3G/2 CPUs/28s. No GPU.

### 2026-12-11 · Projection correction before any label read

36558 reached the complete census and hit an empty fingerprint. Stopped before training or writing candidate observations. Nine seconds wall and .66 GB anonymous. [Archived drawings](2026-11-24_spec2fp_held-roster-packs.md) can be unparseable and the shared cache stores a zero row. Keep all rows. Count them, compare stored retrieval with direct sparse evaluation on every key and verify cosine range before relying on inversion. Use the literal encoder on an empty fingerprint, yielding the normalized bias embedding and zero matched bits. If archived retrieval disagrees on any subset, quantify this before grading. Bounds assuming nonempty bit sets in the previous shortlist were a potential concern, so require that its score reproduction also holds on the resulting measured full census. Cached retry with a 3G cap and two CPUs for 39s, floor ~3 CPU-s/1.4 GiB and 20M active-bit embedding sums, expected 5–15 CPU-s (.005 CPU-h)/1.8 GiB. No GPU.

36567 [projection receipt](../../data/tmp/wide_rank_20261211/projection.json) measured all 395,050 rows in 5.95 CPU-s, 1.685 GiB RSS, .66 GB anon. 339,547 came from the v32 fingerprint archive, 55,503 via the shared cache, fully populated after the first attempt. Two empty beam2step drawings are exactly the two retrieval mismatches >.0001, max 1.155. All other rows agree within .0001. Freeze the directly evaluated inverse features for all 395,050, keep both exceptions, verify the frozen grades and use no archive inversion on new rows. Feature construction independent of all training and evaluation answers.

Serving follow-up requested before model fitting. Read the two failures by joining the frozen projection and UID-key binding without using any answers. Report raw and canonical keys, SMILES and encoder scores to the serving worker. Floor one 3 CPU-s/1.4 GiB archive read. Estimate 3–7 CPU-s / 1.6 GiB via cpujob with 3G, 2 CPUs, 23s.

36610 found both drawings under one query w1:125517, shared log_L_E −10000 and raw score −1408.7. Sent the examples to the serving worker. 2.97 CPU-s, 1.00 GiB RSS, .77 GB anonymous. 36624 passed six synthetic tests. 36626 verified all 13 old fit coefficients for the 845 set then failed validating the name of the NP masked cell. No treatment grades printed or written. CPU 19.15s at last report, 1.02 GiB RSS, .63 GB anonymous. Align both output names to the earlier np97 and e180_masked controls and check the schema before any fitting. Retry unchanged comparison with 3G and 2 CPUs for 65s, measured estimate 38–50 CPU-s / 1.25 GiB RSS.

### 2026-12-11 · Registered result and follow-up prediction

36634 produced the [report](../../data/tmp/wide_rank_20261211/report.json) and the two full held tapes in 27.16 CPU-s, 1.02 GiB RSS, .70 GB anonymous. Every coefficient in the 26 old control fits matched exactly. All registered control scores matched to 1e−10 including the full-slate read evaluated directly without a bound. Primary wide minus old on 839 leave-library owners, both issued on full support, is +.000809 [−.001472,+.003562]. Full log loss improved from 1.47431 to 1.43631 but loss on the 24 omitted answers increased from 7.33302 to 7.69899.

Post-read prediction. Search for outside tail mass found [old shelf locations](2026-11-29_retrieval-tail_incumbent-locations.md) but no such probability accounting. Expect old to overpredict the total probability of omitted answers on full support and the treatment to reduce this excess. Decompose log loss into the event that the answer is in the head, tail, or absent, plus its conditional identity within that event. Keep the split, cohort and forecasts fixed. Verify all saved per-owner scores, fit rosters and the ranks of the two malformed drawings. No refitting or empirical policy changes. One pass over 47 MB of held projections, ~.5 CPU-s/.2 GiB floor, 1–4 CPU-s/.6 GiB expected via cpujob 2G, 2 CPUs, 21s. Zero GPU.

### 2026-12-11 · Wider training recalibrates support and increases rank penalties

36649 independently verified the saved owner grades, per-owner log loss and every family exclusion digest in .86 CPU-s, .47 GiB RSS and .01 GB reported anonymous. The two malformed examples never ranked above 450. The [full held scores](../../data/tmp/wide_rank_20261211/full_held.parquet) cover 429,665 keys. Their [owners](../../data/tmp/wide_rank_20261211/full_owners.parquet) give family, split, outside logits and grades. The [exposure-purged scores](../../data/tmp/wide_rank_20261211/refit_held.parquet) and [owners](../../data/tmp/wide_rank_20261211/refit_owners.parquet) cover 426,487 keys. Each key tape contains all six raw logits, original support membership and the common fallback. Correction to the initial result above. Of the 24 omitted truths on 845, **23** remain after excluding the three known exposure families. This also reduces the masked NP subgroup to 94.

| Owners and holdout | Old fit, old support | Wide fit, old support | Old fit, all keys | Wide fit, all keys | Wide − old on all keys, 95% |
|---|---:|---:|---:|---:|---:|
| 839 leave-library | .781177 | .781926 | .781659 | .782468 | +.000809 [−.001472,+.003562] |
| 839 panel | .787857 | .790021 | .788275 | .790516 | +.002241 [−.001691,+.007332] |
| 845 leave-library | .778125 | .779134 | .778624 | .779622 | +.000998 [−.001828,+.004357] |
| 845 panel | .787209 | .786958 | .787570 | .787453 | −.000118 [−.005547,+.005833] |

Primary paired resampling of 578 merged families. Simultaneous interval [−.002763,+.005004] across 14 exact comparisons. With both the training and inference support changed, Δ+.001291 [−.001185,+.004237] from the original control. Changing only training and keeping the existing shortlist costs no extra inference work and gives +.000749 [−.001558,+.003459]. The main comparison contains 33 wins, 25 losses, gross +.004038 and −.003229. Members +.000314, masked +.003618. Masked Enveda-180 +.008477 [+.001965,+.017512] and NP −.003672 [−.010246,+.001291] pointwise. The subgroup intervals omit multiplicity adjustment. No resolved primary improvement.

The median rank and score-gap penalty against the **same retained leader** increased from 4.867 to 5.539 logits, contrary to prediction. Mean log-rank slope nearly doubled (.355→.699) while the log-gap slope fell (2.272→1.936). Wide training reduced primary recoveries among omitted answers from three to two, both members. Their total exact contribution fell .000622→.000557. The gain elsewhere mostly came from reordering already retained keys.

| Primary fit | Predicted head / tail / absent | Event NLL | Identity NLL | Tail identity NLL | Mixed RR |
|---|---|---:|---:|---:|---:|
| Old | 726.6 / 60.0 / 52.4 | .25137 | 1.22294 | 5.27264 | .781659 |
| Wide | 773.5 / 30.9 / 34.7 | .21473 | 1.22158 | 5.18912 | .782468 |
| Wide + tail intercept | 778.6 / 25.7 / 34.7 | .21507 | 1.22454 | 5.24543 | .781640 |

Observed counts 787 / 23 / 29. Summing forecast probabilities over owners gives expected counts. Event NLL measures which of these three groups contains the answer. Identity NLL measures the conditional key in that group with zero conditional cost on absent answers. The first two NLL columns sum to ordinary full-universe mean log loss. A reduction of .03664 in event NLL explains 96.4% of the aggregate improvement, while conditional key resolution barely changes. The extra intercept further closes the count mismatch and loses .000828 [−.001817,+.000051] exact relative to wide. On full 845 leave-library that loss is .001206, simultaneous [−.002665,−.000091]. Neither improved group calibration nor more training keys solved conditional discrimination on this read. These results concern an already adapted upstream census. They do not validate a leaderboard proxy or justify a submission.

Reproduce with `python -m scripts.discovery.wide_rank_inputs`, `python -m scripts.discovery.wide_rank` and `python -m scripts.discovery.wide_rank_audit` under cpujob with single-thread BLAS. Existing products are write-once. The final command reads the pinned held tapes independently.
