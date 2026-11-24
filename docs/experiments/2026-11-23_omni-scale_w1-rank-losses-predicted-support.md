---
date: 2026-11-23
line: omni-scale
arm: w1-rank-losses-predicted-support
status: completed
result: on W1's 52 rank losses fwd-v2's rival has the thinner predicted support (lower effective peak count 65% [52, 77], less predicted mass off the observed peaks 73% [60, 83], against 45% and 41% in 2,164 population pairs), and wins where both explain a peak (A+D carries the margin in 80%; the rival-only class C in 22%), so the matched-term (truth misprediction) alternative is rejected; lower support favours the rival 15.8 points [5.7, 26] more in sparse than dense queries (difference in differences); the margin's location (A+D) does not separate losses from the population (−.005 [−.13, +.11], prediction 8 fails), the rival's density concentration at co-explained peaks does (88% against 40%); renormalising the likelihood to the observed support (probe 3) repairs 15% of losses but costs more population pairs at every lam, so the next lever is fwd's training data (sparse/single-scan augmentation)
topics: omni, forward-model, likelihood-q, spectrum-density
parent: 2026-11-21_omni-scale_m1-diagnosis-rival-composition-np-likeness-and.md
code: none (scratch scripts over main's casmi.forward.predict host_inputs, compile_static, GraphedForward)
runs: mlq 23785 (stage 2 export, GPU), 23788 / 23798 (reads, CPU); 23723 and 23767 cancelled (cost, below)
scratch: data/tmp/omniscale_20261121/w1loss/ (prediction.md, stage1.py, stage2.py, read1.py, read2.py, read2b.py, read3.py and their outputs)
---

## 2026-11-23: w1-rank-losses-predicted-support (omni-scale)

**Question.** The lead's mechanism for W1's rank losses: fwd_ll (and omni's ll) are normalised densities over
the observed peaks. A rival whose predicted mass sits on few m/z loses little when the query has few peaks. The
truth predicts fragments the compound really makes but the sparse scan did not record, so its mass sits on
unobserved m/z and it pays for that. Does fwd-v2's predicted support show this on the 52 losses (ranker's
funnel58 loss_shortlist pairs), against population non-loss pairs from the same pools and classes?

**Predictions.** Registered before any read in data/tmp/omniscale_20261121/w1loss/prediction.md: items 1–5, the
stage-1 addendum 6–11, and the correction that moved 6 and 8 to stage 2. Each is quoted with its reading below.

**Method.**
- Stage 1 (CPU) used the existing per-peak export of gate-free item log densities at the observed peaks for every
  W1 candidate. Per peak, the classes are: A, both explain the peak; B, the truth only; C, the rival only; D,
  neither. "Explains" means an item density above 1e-3 of a uniform over 1000 Da.
- Stage 2 (GPU) exported, for each of the 4,432 candidates (the 52 losses' and the 2,164 population pairs' truths
  and rivals, on 2,216 queries), per spectrum:
  - eta, fwd-v2's own noise share;
  - H, the entropy of the item distribution, whose exp is the effective predicted peak count;
  - matched, the item mass on items with an edge to an observed peak.

  It ran on main's host collation, `compile_static` and `GraphedForward` at fp16, through a wrapper that reads the
  model's mixture terms.
- The reads rebuild the mixture margin per peak, log((1 − eta) e^dens + eta), and split it over A–D.
- Intervals are Wilson 95% intervals; differences are bootstrap 95% intervals (4,000 draws).

**Validity.**
- Stage 2's fwd_ll against the W1 score table, over 4,432 candidates: corr .999996, |diff| median .006, q99 .064,
  max .155 (fp16 against the table's precision).
- Item mass totals lie in [.99991, 1.000003].
- The per-peak margin rebuilt from the export and eta, against stage 2's margin: corr .99994 over 2,215 pairs.
- The first stage-1 run read `dens.npy` as densities and failed this check (corr .78). It was discarded before any
  conclusion was drawn; see prediction.md's correction.

**Results.** Shares are of the 52 losses unless marked as population (pop, 2,164 pairs).

| # | Prediction (P) | Reading | Verdict |
|---|---|---|---|
| 1 | rival's effective peak count below truth's in ≥ 65% of losses; pop ≤ 55% (.55) | 65.4% [51.8, 76.8]; pop 45.1% [43.0, 47.2]. Median neff: losses truth 112 vs rival 88; pop 63 vs 64 | holds, at the threshold's edge |
| 2a | rival's unobserved predicted mass below truth's in ≥ 65% (.60) | 73.1% [59.7, 83.2]; pop 40.8%. Median unobserved: losses truth .72 vs rival .57; pop .31 vs .33 | holds |
| 2b | the unobserved-mass term carries ≥ half the margin in ≥ 60% (.45); alternative, the matched term dominant (.35) | not measurable as written: the margin decomposes over observed peaks, not predicted mass. The alternative's signature (C carries ≥ half) holds in 21.7% of the 46 rival-ahead losses | alternative rejected |
| 3 | rival explains ≥ truth's query intensity in 40–60% (.5) | 75.0% [61.8, 84.8], but 40% are ties (neither side explains a peak alone). Strictly more: 34.6% | fails as stated |
| 4 | among pop pairs with lower rival support, rival ahead ≥ 15 points more often in the sparsest peaks_med tercile than in the densest (.55) | 50.9% vs 34.3%: +16.6 [8.9, 24.1]. Control, rival support higher: +0.8 [−5.9, 7.5]. Interaction (difference in differences): +15.8 [5.7, 26.0] | holds |
| 5 | C2 single-scan losses go the same way as C3 on 1–2 (.6) | C2 (n 16): 75%, 88%; C3 (n 26): 65%, 62% | holds (small n) |
| 6 | A+D carries ≥ half the margin in ≥ 60% (.45); C ≥ half in ≥ 50% (.35); D alone ≥ half in ≥ 50% (.25) | A+D 80.4% [66.8, 89.3]; C 21.7%; D 21.7%. Median share: A .86, D .02 | first holds; the other two fail |
| 7 | the truth explains at least as many peaks (by weight) as the rival in ≥ 50% (.55) | C > B in 34.6%, so the truth explains as much or more in 65.4% | holds |
| 8 | pop's A+D share lower than the losses' by ≥ .15 (.5) | pop 80.9%; loss minus pop −.005 [−.128, +.105] | fails |
| 9 | at co-explained peaks the rival's item log density exceeds the truth's in ≥ 60% (.5) | 87.8%; median +.59 nats | holds |
| 10 | C weight > B weight in ≥ 55% (.5) | 34.6% | fails |
| 11 | pop's share for 9 lower by ≥ .15 (.45) | pop 39.8% (−48 points) | holds |

**Reading.**
- Losses are rival wins at peaks both candidates explain. The rival's item density there is higher (9: 88% against
  40% in the population) because its predicted mass is spread over fewer items (1) and less of it falls off the
  observed peaks (2a). The truth explains at least as much of the query as the rival (7, and 3's strict share).
  This is the normalisation mechanism's signature. Truth misprediction (C dominant, 10, 6's C) is the minority:
  about 1 loss in 5.
- Prediction 8 failing says where the margin lives (A), not whether the mechanism holds: in every rival-ahead pair,
  loss or not, the margin sits at co-explained peaks. What separates losses is how concentrated each side's density
  is there (9 against 11).
- Sparsity matters as an interaction, not only as a main effect. With the rival's support lower, sparse queries
  favour it 16 points more than dense ones; with its support higher, they make no difference (4's control).
- It is not sparsity alone. Population pairs matched to the losses' sparsity (peaks_med ≤ 81.5, n 1,109) show
  47% on 1 and 42% on 2a, against the losses' 65% and 73%.
- Caveats:
  - The losses are selected on the outcome (rival ahead by bands 26–100 and > 100), so contrasts against the
    population include that selection.
  - n = 52: 1 sits at its threshold and its interval spans it.
  - Effective count and unobserved mass come from one model (fwd-v2). omni's emission was not exported, so the
    omni half of the question is open.
- Decision rule (prediction.md): "if 1 and 2 hold and 4 holds, the support-normalised likelihood (or
  sparse/single-scan augmentation) is the next lever; price both". That branch is taken. Probe 3 below prices the
  first lever at zero model cost.

**Cost, and why stage 2's first submission failed.**
- Job 23723, stage 2 as first written, sat at its 8 GiB cap for 16 of 20 min with no output. Its anon was 8.25 GB,
  with 1.46 M memory.high events, and it held every mlq start on the host. I cancelled it.
- The cause: to pick 4,432 candidates it read all 41.5 M rows of data/eval_v2g/pool.parquet with SMILES, plus all
  of rows_full, and then took `unique` over the pool.
- The rewrite selects lazily:
  - rows_full is semi-joined on the funnel58 row ids;
  - the pool is scanned with a projection to (qid, ik14, smiles) and a qid filter, which prunes row groups because
    the pool is sorted by qid with statistics;
  - a semi-join then keeps the selected keys.

  Measured alone (cpujob 23747), the selection took 2.2 s with an anon peak of 0.16 GB.
- The first resubmission (23767, declared 4 GiB) was cancelled by capwatch at its plan stage: 3.62 GiB in the scope
  under 64% host memory-full, with rss.py's anon peak at 2.48 GB.
- At 6 GiB, 23785 ran in 54 s wall:
  - selection 4 s, store 8 s, plan 18 s;
  - 6 batches and 10,778 acquisitions, none unwritten;
  - CPU 40 s, anon peak 2.1 GiB.

  Predicted: 3–6 min wall and 2–3 GB anon. The analytic minimum is under 10 GPU-s for the forward. The remaining
  ~40 s is host planning, the CUDA context and the compile.

**Probe 3: the support-normalised likelihood, priced without a model change.** This is the first lever the
decision rule names. Its predictions 12–14 were registered in prediction.md before the run (read3.py, mlq 23814,
3 s CPU).
- Per spectrum, the item distribution is renormalised to the item mass the query observes: per peak,
  log((1 − eta) e^dens / m^lam + eta), with m floored at 1e-3.
- Validity: lam 0 reproduces the rebuilt margin exactly (max |diff| 0 over 2,215 pairs).

The table gives the truth-ahead share of each pair set.

| lam | rival-ahead losses flipped (n 46) | losses | pop | pop sparse | pop mid | pop dense | all 2,215 |
|---|---|---|---|---|---|---|---|
| 0 | 0 | .115 | .581 | .549 | .566 | .627 | .570 |
| 0.5 | .065 | .154 | .568 | .534 | .572 | .599 | .559 |
| 1 | .152 | .212 | .553 | .537 | .544 | .577 | .545 |

Readings against the predictions:
- 12 fails. lam 1 flips 15% of the rival-ahead losses (predicted ≥ 30%) and lam 0.5 flips 6.5% (predicted ≥ 15%).
- 13: the dense-tercile half holds (−5.0 points at lam 1). The sparse half fails: −1.2 points, against a predicted
  drop under 1.
- 14 fails: the share over all pairs falls at both lams.

The renormalisation costs more population pairs than it repairs losses, at every registered lam and in every
tercile, so no sparsity-gated form is warranted by these numbers. By the registered decision, the lever is the
model's training data, not the likelihood: sparse and single-scan augmentation of fwd's training, a retrain.

One alternative stays untested here: matched, H and eta as ranker features. A learned interaction is not ruled out
by a fixed renormalisation failing. It would need a stage-2-style export over the W1 pool. 4,432 candidates took
54 s, mostly fixed cost, so the pool's cost scales with its distinct (candidate, spectrum) count.

**Follow-up.** The support terms as ranker features: [w1-support-ranker-features](2026-11-23_omni-scale_w1-support-ranker-features.md). They fail the qf rule, so the fwd retrain is next.
