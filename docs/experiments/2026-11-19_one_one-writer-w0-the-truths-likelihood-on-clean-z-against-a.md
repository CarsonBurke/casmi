---
date: 2026-11-19
line: one
arm: one-writer-w0-the-truths-likelihood-on-clean-z-against-a
status: completed
result: "w0's truth log-likelihood matches A at the median (E -21.7, D -22.0 vs -20.4) but rarely concentrates mass (share > -10: .023 vs .174); decoder D-E -0.4, so the model limits writing; w0 parked"
topics: writer, likelihood-q, c3-absent-truth
---
## 2026-11-19: one writer w0, the truths' likelihood on clean z against A (model or decoder?)
- Question: did the reach no-go above come from the model, or from the decoder and the estimate? Pre-registered in data/tmp/aligned_20261116/predictions.md ("one writer w0: model or decoder?").
- Setup:
  - The 688 clean z_np + z_other truths A was read on. Checkpoint final.pt (step 19000). Code 9e57255: the joint-feasible decoder ff4e88b with compaction.
  - Jobs 21471 (E) and 21472/21473 (D); outputs in runs/one/writer/w0/holdout_truth_{elbo,decode}.
  - Paired rows: data/tmp/aligned_20261116/agents/one/truth_read_rows.parquet. A is arm A's writer_canon on the identical table rows.
- The labelling correction is log(prod_e n_e!/|Aut G|) + log q(L), with prod_e n_e! and not N! because the element layout is fixed.
  - Both w0 numbers include it. Uncorrected per-labelling numbers, such as the 91-nat NELBO and reach's truth_logp, are not structure probabilities.
  - A's number is one spelling's log q, so it is a lower bound.
- Two w0 numbers:
  - E = labellings - NELBO (K 64): a lower bound on the network's own any-order model, with no decoder.
  - D = labellings + log mean of 8 relabelled forced decodes: the sampler's probability, at budget 1 and 256 steps.

| paired median, w0 - A [95%] | all 688 | z_np 171 | z_other 517 |
|---|---|---|---|
| E | -3.2 [-3.8, -2.1] | +2.0 [-0.2, 3.1] | -4.5 [-5.4, -3.6] |
| D | -3.7 [-4.4, -2.8] | +1.3 [-0.5, 3.3] | -5.4 [-6.1, -4.4] |

- Medians: w0 E -21.7, D -22.0; A -20.4. w0 is above A on 34-36% of truths (55% on z_np).
- The upper tail is the difference. Share of truths above -10: E .023, D .015, A .174. Above -15: .177 / .141 / .347. w0's best truth is -2.7 (E) or -8.1 (D), against A's -0.9.
  - The model matches A at the median but almost never concentrates mass on a truth. That is the part sampling needs. It is consistent with 0/65 written, and the decoder is not the cause.
- Decoder: D - E has median -0.4, so the joint-feasible decoder loses nothing against the model on the median.
  - Per truth, sd(D - E) = 12 and corr .88. That is mostly E's noise: the per-draw sd is 58 nats, so the standard error at K 64 is about 7. D's per-labelling sd is 3.5.
  - The spectra help: the truth's pmi under E has median +4.9, and 78% are above 0.
- Coordinator's rule: not CLOSE (both are well within -15). E is within -5, so the model is "sound" by the median criterion. The GO still needs a bucket RR of at least .289 on z_np, which is not read.
  - The decoder fix is not what limits writing: D is close to E. A writer would need a sharper model, with more mass on the truth.
- Cost: E 32 GPU-s, D 353 GPU-s, both eager.
  - D's time is 90% trunk passes: 652,559 rows passed, 118 a decode row against 114 mean steps, so compaction holds the tail to about 4%. 10% is the draw loop.
  - GPU peak 4.8 GB (E) and 1.0 GB (D); main RSS 5.5-6.0 GB, anon 3.0-3.7 GB.
- Open:
  - Whether w0 ranks a bucket well on z_np, where it matches or beats A on the truth.
  - At about 0.06 GPU-s per decode row, the bucket (1.84M rows) is out of reach by decode. E's 58-nat per-draw sd makes the ELBO useless per row at affordable K. A bucket read needs a lower-variance estimator first.
  - Scope: one checkpoint, clean z, budget 1.
- Follow-up, same day:
  - The decision: w0 is parked, closed as a writer and untested as a scorer. A z_np scorer read on 87 whole small buckets (40 GPU-min) was cancelled, because its predicted outcome (w0 - A +.00 ± .08) could almost never clear its own rule.
  - Measured on the way (CPU):
    - D's per-row SE on z_np: median 1.1 nats, q90 2.5.
    - The truth-plus-64-sampled-rivals RR estimator is model-dependently biased. Plug-in gives .409 for A (exact .289) and .866 for scratch-energies (exact .792); a Jeffreys posterior gives .236 and .521. Any scorer comparison here needs exact buckets.
  - Details: data/tmp/aligned_20261116/predictions.md, under "w0 as a scorer of NP-like chemistry".
