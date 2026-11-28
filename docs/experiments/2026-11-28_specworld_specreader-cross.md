---
date: 2026-11-28
line: specworld
arm: specreader-cross
status: planned
result: unknown
topics: architecture, neural-ranker, shortcut-leakage, training-recipe, speed
code: src/casmi/specworld/specreader.py, src/casmi/specworld/specreader_batch.py, src/casmi/specworld/specreader_data.py, scripts/specworld/specreader_prep.py, scripts/specworld/specreader_fit.py
scratch: data/tmp/specreader_cross_20261128
---

## 2026-11-28: SpecReader B, a fragment-free deep cross-encoder

**Question.** Can one deep joint transformer over peak tokens and molecular-graph tokens rank same-formula
structures from the spectrum alone, with no fragment enumeration, no candidate prior and no provenance? Arm A
([specreader-frag](2026-11-28_specworld_specreader-frag.md)) matches enumerated fragments to peaks; this arm
leaves that to attention.

**Roster and first read.** The full shared roster (root manifest sha256 5ca2e6ab…) sealed before any fit
started, so this fit uses all four folds. At the lead's direction the first read is cut to about 1.5 h:
- no priors: b = 0, a plain listwise softmax over f + offset. One small prior is added only if SwapGuard shows
  a structure problem.
- pretraining capped at 20 min of wall clock.
- K = 12, three listwise epochs, with held W1-disjoint MRR of f read every epoch for monitoring only. Selection
  stays on validation.

The fit continues to a plateau, resuming exactly from its checkpoint, only if W1 is clearly rising and already
above Forward-v4's .457.

**Prediction.**
- On the 1,181 competitive W1-disjoint same-formula bags, reader f alone scores .47 (80% interval .42–.52) at
  plateau. The 3-epoch first read scores .44 (80% interval .38–.50).
  Forward-v4.0 scores .4574 and Physics v5 .4123 on identical bags.
- The +.10 bar (≥ .557) has roughly a 10% chance.
- NP500 and H1 same-formula move in the same direction as W1.
- SwapGuard passes with about 70% probability (perm ≤ .090, rho ≤ .12), and about 55% without the priors.
  The residual risk is a structure term f learns by memorising V4 truths.

**Treatment.** One sequence per (spectrum unit, candidate): `[CLS | ≤64 peaks | atoms and bonds]`.

- *Spectrum unit.* Up to four acquisitions of one adduct and resolution, interleaved across collision
  energy. Peaks are merged across acquisitions (10 ppm with a 2 mDa floor, or 0.3 Da at low resolution) and the
  top 64 are kept, each with per-acquisition intensity and CE.
- *Peak token.* m/z, mass defect and loss to the precursor. Every exact subformula of the precursor ion within
  tolerance (up to four, RDBE ≥ −0.5) is decoded on the device to element counts. Each is paired with its
  neutral-loss complement and ppm error, so the neutral-loss tokens are folded into the peak token.
- *Molecule tokens.* Atoms and bonds. A learned per-head, per-layer attention bias is indexed by
  shortest-path distance (AA, AB and BB codes, distance clipped at 15), which encodes ring and branch geometry
  positionally.
- *Depth.* A 2-layer spectrum stem runs once per unit and a 2-layer molecule stem once per candidate. Then 12
  joint layers of full attention, d 256 and 8 heads; 13.3M parameters. The score is read from CLS.
- *Anti-prior construction.* Four structure-only PriorNets b_k are cross-fitted on the ranker-union family
  folds: b_k never trains on fold k and scores only fold k. The listwise softmax is taken over
  f + a·b + offset, with b frozen and a a learned scale. Ranking uses f alone, so f is paid only for evidence
  beyond structure plausibility. f + mean b is reported as a diagnostic.
- *Exposure rule.* A rival that is itself a V4 truth stays only inside its owner's fold, so no b_k meets a
  fold-k truth. A validation owner's truth never enters a training pool. Embargoed keys are excluded
  everywhere. Units without peaks are not trained on or scored.
- *Pretraining (truth-conditioned).* Hide the intensity of 25–100% of annotated peaks. Add up to 16 isomer
  decoys, ions that another owner of the same ion formula shows and this owner never does. Hidden peaks and
  decoys show only their top annotation at exact mass, so only the structure and the visible peaks separate
  them. Predict presence (BCE) and per-acquisition sqrt intensity (MSE). Plateau on validation loss.
- *Listwise phase.* K = 16 per owner: the truth plus 15 negatives drawn by priority sampling from the owner's
  pool, weighted by the reader's last posterior f + a·b for each entry (unseen entries first), refreshed on
  every visit. Horvitz–Thompson offsets make the sampled normaliser estimate the full pool. Without them the
  proposal tempers the softmax and pushes f toward −b.
- *Pool sources* (≤ 192 per owner, capped per source):
  - legacy signed lists: up to 64 catalogue rivals and 32 measured V4 truths
  - ranker-union's shared three-source roster, common to all three reader arms: the V7 same-formula catalogue
    (K40), up to 8 clean Writer V5 samples and up to 3 formula-preserving truth edits
- *Selection.* EMA weights. Validation is ~4.5k family-hashed V4 owners. Select the best f-only pool MRR among
  epochs whose validation SwapGuard (the same pools under another owner's spectrum, of the same formula where
  possible) has median right/wrong Spearman ≤ .12. Stop at the plateau (+.003, patience 2).

**Control.** Forward-v4.0 and Physics v5 on identical bags, with the W1 recipe of `read_lattice_hybrid.w1`.
The controls reproduce exactly on our rows: 1,181 bags, v5 .412292, Forward-v4.0 .457396.

**Evaluation.**
- Same-formula MRR per panel (max per metric key; bags with a truth and more than one key) on W1-disjoint,
  NP500-table, NP500-k128 and H1-k128.
- Paired reader-minus-control with 5,000 family bootstraps.
- SwapGuard with v5's own `eval_report`/`swap_report` on NP500-table versus its perm, f in the scored column.
- Then hand-off to ranker-union for the Stage-2 feature test on v7-fix's frozen slot-fill path. H2 sealed.

**Compute, registered before the fit.** Profiles are engineering on real V4 batches, not evidence. They ran on
a shared RTX 5090; our process measured about 10% NVML-busy, which includes compile time.
- *Attention fix.* Accumulating the bias-table gradient through flex attention into one (8 × 53) table cost
  16.9 ms per layer, against 1.9 ms with 64 position-addressed fp32 replicas. The replica gradient matches fp32
  math to rel err .0018.
- *Pretraining.* 64.9 ms per 40k-token step, projecting 67 s per V4 epoch.
- *Listwise phase.* 92 ms per 39k-token step on the main bucket, projecting 825 s per epoch on the
  catalogue-only profile pack (161k ranked owners). With the full roster about 235k owners are ranked, so
  about 1,140 s at K = 16. The kernel trace puts 38% of a step in the flex backward, 2.0 ms per joint layer, from atomic bias
accumulation. Atomic-free biases, a one-hot code tensor times the table, are slower at the listwise shape
(B 304, L 128). Math attention takes 4.10 ms forward and backward, SDPA with a dense mask 4.74 ms and flex with a
dense bias 4.03 ms, against 2.05 ms for the replicas (gradient rel err .0006), so the replicas stay. K is set from
the profile on the fold-0 pack: K = 16 if an epoch fits in 720 s, else K = 12.
- *First-read budget.* Pretraining 20 min, three K = 12 epochs of about 14 min each with a W1 read per
  epoch, then held scoring: about 1.3 GPU-h. The fit host holds about 12 GiB and the device about 15 GiB.
- *Analytic minimum.* About 84 MFLOP per training token (16 layers × 1.74 MFLOP forward, ×3). One K = 16
  epoch is 235k × 16 × 128 padded tokens, about 40 PFLOP: 190 s at 210 TF/s dense bf16.
- *Peak memory.* 9 GiB device reserve. The fit host holds 7–10 GiB RSS while the pool table loads.
- *Priors.* Each of four folds costs about 0.6 reader-epoch-equivalents per epoch.
- *Held scoring.* About 530k (unit, row) forwards, under 5 GPU-min.
- *Prep (CPU).* Units took 26 s. Shared-roster featurisation
  (8.53M graphs) is about 1.5 CPU-h. Pools need 16 GiB.
