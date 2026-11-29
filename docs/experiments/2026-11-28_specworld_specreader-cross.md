---
date: 2026-11-28
line: specworld
arm: specreader-cross
status: stopped
result: negative. Read 1 is void (bf16 mass rounding). Read 2, with exact masses, reached W1-disjoint f .244 after 2 epochs. A CPU 2x2 traced the gap to the rivals: held slates are truth-near isomers, training pools far. Read 3, on near-first re-mined pools with online hardest-k, is worse: W1 .221, -.237 [-.259, -.214] vs Forward-v4 .457, falling to .210. On one paired 200-bag sample it scores .271 vs read 2 .332 and Forward .584. Held SwapGuard fails (perm .125, rho .41)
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

## Results: the 3-epoch first read (job 29420; diagnosis jobs 29423, 29426). INVALID, an implementation bug

**Invalidated after the read.** A red-team of the held scoring path found that precursor m/z
(`Units.gather`) and the hidden- and decoy-ion masses (`_exact_mass`) were float32 matmuls inside bf16 autocast.
They were rounded to 2 Da between 256 and 512 Da and to 4 Da between 512 and 1024. That corrupted every
neutral-loss feature (Fourier, log1p), the m/z ratio and the CLS precursor features. Training and held data were
hit alike, but held precursors are heavier. The share above 512 Da is 6% in V4, 16% in W1, 47% in NP500 and 32%
in H1. Fixed in 87081561: float64 element-wise sums, plus a regression test under autocast. The read below is
kept as a record of the broken model, not of the idea. The identical cut read was rerun with the fix (job 29427,
below). Artefacts are in `run1-bf16-pmz/`.


**Throughput.** Measured on the RTX 5090 with this job alone on the card, NVML 97% busy.
- Pretraining: 65.9 ms per 40k-token step, 63.5 s per V4 epoch, 14 epochs in the 20-min budget. Validation
  presence BCE went .521 → .228, and P(real) − P(decoy) among hidden ions .196 → .710.
- Listwise ranking at K = 12: 45.5 ms per step, 427 s per V4 epoch (epoch 0 took 633 s including compile).
  235,891 training owners, 9,368 steps per epoch.

**Per epoch.** Validation is pool MRR of f on 4,509 owners, with SwapGuard on the same pools. W1 is held,
read for monitoring only.

| epoch | train loss | val MRR | val perm MRR | val median rho | W1 f | W1 − Forward-v4 (95%) |
|---|---|---|---|---|---|---|
| 0 | 2.265 | .534 | .078 | .193 | .190 | −.268 [−.291, −.245] |
| 1 | 1.607 | .584 | .080 | .193 | .240 | −.218 [−.241, −.194] |
| 2 | 1.327 | .604 | .080 | .193 | .268 | −.189 [−.213, −.164] |

No epoch met the validation rho cap of .12, so nothing is selected. The held reads below use
`reader-unconstrained.pt` (epoch 2), for diagnosis only.

**Held same-formula MRR of f**, with 5,000 family bootstraps. Without priors, reader + prior equals reader.

| panel | bags | f | Forward-v4.0 | Physics v5 | f − Forward | f − v5 |
|---|---|---|---|---|---|---|
| W1-disjoint | 1,181 | .268 | .457 | .412 | −.189 [−.213, −.165] | −.144 [−.168, −.121] |
| NP500-table | 470 | .485 | .625 | .611 | −.140 [−.175, −.103] | −.126 [−.164, −.088] |
| NP500-k128 | 475 | .464 | .617 | .603 | −.153 [−.190, −.115] | −.138 [−.177, −.099] |
| H1-k128 | 126 | .108 | .264 | .220 | −.156 [−.213, −.103] | −.112 [−.166, −.059] |

The W1 controls reproduce exactly. 128 bags of the full W1 panel (before the disjoint filter) have no spectral unit; their rows tie at f = 0.

**Held SwapGuard** (NP500-table against its perm, v5's `eval_report`/`swap_report`): f fails with perm@25
.140 (gate .090) and median rho .527 (gate .12). Forward-v4 gives .096 and .201 on the same rows.

**Where it fails (probe `probe/source_mrr.py`).** Validation truth MRR against each negative source alone,
right vs wrong spectrum. Random is about .04 at 132 negatives, .11 at 37, .43 at 4.7 and .60 at 2.9.

| source | negatives per owner | right | wrong |
|---|---|---|---|
| legacy catalogue | 131.9 | .899 | .124 |
| measured V4 truths | 4.0 | .971 | .543 |
| V7 catalogue K40 | 36.9 | .707 | .173 |
| clean Writer V5 | 4.7 | .582 | .457 |
| graph edits (1–3 moves) | 2.9 | .930 | .663 |

- **No structure shortcut.** f is spectrum-conditioned and is not a "measured compound" detector: it beats
  measured rivals .971 vs .543 under the wrong spectrum.
- **Coarse compatibility only.** It reads coarse spectrum–structure compatibility, which separates the
  catalogue and the edits.
- **Near chance on near-isomers.** It is close to chance against Writer V5's spectrum-conditioned
  near-isomers (.582 vs .457 under the wrong spectrum, random .43).
- **Held slates fall back to structure.** The held K≈128 slates are all near-isomers of that kind, so f's
  ranking there falls back on a structure term (held rho .53 against .19 on validation pools, which are 77%
  easy legacy catalogue).

**Reading.**
- **W1 is far from Forward.** It rose +.050 then +.028 per epoch. A plateau near .30–.33 would still sit
  about .13 under Forward-v4. This was not run, by the lead's rule: continue only if clearly rising and
  already above .457.
- **The prediction (.44 at three epochs) was too high.** Its 80% interval (.38–.50) missed. The
  SwapGuard-pass probability (55%) was also wrong in direction.
- **What failed.** Fragment-free attention, at this depth and with 3 epochs of listwise training, learned a
  compatibility score rather than the fine fragment-intensity evidence that orders near-isomers.
  Pretraining's masked-ion presence, AUC proxy .71, did not transfer to that.
- **Untested here** (each costs more than this read): much longer listwise training on Writer-heavy pools;
  near-isomer-only slates; the priors.

Code at the first read: c7cba3c8 (+ the score/report `--checkpoint`/`--held` options for diagnosis).

## Results: read 2, exact masses (job 29427, cancelled by the lead during epoch 3)

The identical cut read with the mass fix. Pretraining ran 14 epochs (63.5 s each): validation presence BCE
.519 → .226, P(real) − P(decoy) .197 → .711. Rank epochs took 526 s and 482 s.

| epoch | val MRR | val perm | val rho | W1 f | W1 − Forward-v4 (95%) |
|---|---|---|---|---|---|
| 0 | .548 | .079 | .189 | .195 | −.262 [−.286, −.238] |
| 1 | .592 | .080 | .196 | .244 | −.213 [−.236, −.188] |

The lead cancelled it during epoch 2: the W1 score could not change the decision, and its 14 GiB was blocking
the queue. Artefacts are in `run2-cancelled/`.

## Diagnosis on CPU (lead's 2x2, read 2 epoch-1 checkpoint)

**Featurisation is not an artifact.** 534,552 metric keys exist in both pack blocks (kmine2 store and the
shared roster featuriser). On a 400-graph sample their atom and bond features are identical. W1-vs-pack
differences (1.5–3%) are alternate H/charge forms under one connectivity key (`probe/featurizer_match.py`).

**Pools differ from deployment.** WL radius-2 environment Jaccard of each rival to its truth, computed the
same way for every store:

| pool | sim median |
|---|---|
| W1 same-formula slates | .387 |
| H1-k128 | .359 |
| NP500-table | .117 |
| V4 training candidates | .146 |

- Legacy lists are already each formula's whole catalogue.
- The near rivals are the few Writer V5 (≤ 8, sim .50) and edits (≤ 3, .46) per owner.
- The miner gave every unseen entry the same top priority. With 11 draws per visit, 3 epochs explored about 33
  of 190 entries per owner, uniformly, so the "model-mined" negatives were effectively random.

**2x2.** 200 queries per cell, truth plus 63 sampled rivals, one spectral unit per query, 95% bootstrap
(`probe/swap2x2.py`). This was the first, non-deterministic sample. Its W1 cases are kept as a historical
receipt, Forward .6023 @25.

| cell | MRR | rival sim |
|---|---|---|
| W1 query × W1 slate | .323 [.274, .374] (Forward-v4 .603) | .378 |
| W1 query × training roster (a same-formula V4 owner's catalogue) | .785 [.735, .830] | .182 |
| val query × training roster | .824 [.778, .866] | .160 |
| val query (single acquisition) × training roster | .686 [.635, .737] | .160 |
| val query × a borrowed same-formula W1 slate | .917 [.883, .949] | .142 |
| val query × its 63 most truth-similar union rivals | .392 [.351, .436] | .335 |

**Reading.**
- Swapping queries costs .04; truth-near rivals cost .43. The cause is near-isomer density.
- A borrowed W1 slate is far from another truth (.142), so W1 slates are built around their own truth.
- Single acquisitions cost .14 on validation, but W1's own query mix costs only .04 overall.
- Single views cut from merged units keep 28 peaks against 34–37 in native singles. So the query
  augmentation stayed off.
- Run 1's per-stratum W1 gap (−.08 to −.22 in every acquisition, CE and mass stratum, largest at many keys)
  fits the same cause.

## Results: read 3, near-first pools with online hardest-k (job 29577)

**Treatment.** Prep stage `remine` (CPU, 6.3 min, 14.3 GiB peak) re-mines every owner's pool:
- from the union of every owner's lists for its formula, ranked by WL Jaccard to its truth;
- keeping its own Writer and edit rivals whole and 31 per-owner-random far rivals;
- filling the rest with the nearest, up to 192 per owner.

The validation exposure rule extends to rivals generated for validation owners. A red-team found that leak.
The fold rule is opt-in, because only cross-fitted priors need it. A job gate showed no rival shares its
owner's metric key (40.1M entries). Pool sim median is .217 and the mean pool 167.

Each step:
- draws 24 entries, with unseen ones proposed near-first (UNSEEN + 12 × sim);
- scores them without gradient, remembering every score;
- trains a hard-negative listwise softmax, with no sampling offsets, on the truth against the hardest 11.

Read 2's `pretrain.pt` was reused. There were no priors, no query mix and 2 epochs.

**Wall-clock.**
- Pool key gate: 19 s.
- Rank phase: 47.5 min, epoch 0 at 1,413 s including compile and epoch 1 at 975 s, at 104–140 ms per step
  against 45.5 ms in read 2. The screen cost 2.3× per step, not the 1.7× projected.
- Held scoring: 1.7 min.
- Probes: 4.7 min.
- Total: 54 min launch to result, against the 30-min target.

| epoch | train top-1 vs mined | val MRR (near pools) | val perm | val rho | val single-acq | W1 f | W1 − Forward-v4 (95%) |
|---|---|---|---|---|---|---|---|
| 0 | .312 | .356 | .043 | .212 | .310 | .221 | −.237 [−.258, −.214] |
| 1 | .855 | .320 | .038 | .245 | .285 | .210 | −.248 [−.268, −.226] |

Nothing met the rho cap. The held read uses `reader-unconstrained.pt` (epoch 0, best val), for diagnosis
only.

| panel | bags | f | Forward-v4 | f − Forward (95%) |
|---|---|---|---|---|
| W1-disjoint | 1,181 | .221 | .457 | −.237 [−.259, −.214] |
| NP500-table | 470 | .378 | .625 | −.247 [−.282, −.210] |
| NP500-k128 | 475 | .353 | .617 | −.264 [−.301, −.227] |
| H1-k128 | 126 | .093 | .264 | −.171 [−.227, −.118] |

Held SwapGuard fails: perm@25 .125, median rho .41. Forward-v4 gives .096 and .20 on the same rows.

**Paired 2x2** on the deterministic sample (cases sha256 66099cb7…, shared with Arm C):
- 200 W1-disjoint bags, Forward-v4 .584 on these slates (Arm C's canonical RR@25 .5833);
- 200 validation owners.

| cell | read 2 (epoch 1) | read 3 (epoch 0) |
|---|---|---|
| W1 query × W1 slate | .332 [.283, .383] | .271 [.227, .318] |
| W1 query × training roster | .792 | .690 |
| val query × training roster | .856 | .794 |
| val query (single) × training roster | .730 | .607 |
| val query × borrowed W1 slate | .933 | .887 |
| val query × nearest-63 | .441 [.395, .486] | .378 [.342, .416] |

**Per source, read 3** (validation, right vs wrong spectrum):

| source | negatives | right | wrong |
|---|---|---|---|
| legacy catalogue | 31.0 | .781 | .183 |
| measured V4 truths | 3.9 | .909 | .489 |
| V7 K40 | 107.9 | .636 | .085 |
| own Writer V5 | 4.6 | .522 | .423 |
| own edits | 2.9 | .891 | .653 |
| a formula-mate's Writer or edit isomer | 31.4 | .799 | .186 |

**Reading.**
- **Worse everywhere.** Near negatives made the reader worse in every cell, near and far, not just failing to
  help. Training top-1 against the mined set rose .31 → .86 while validation on near pools fell .356 → .320,
  so the hardest near isomers were fitted rather than generalised from.
- **No "generated" shortcut.** Generated isomers of formula-mates are rejected only with the right spectrum
  (.80 vs .19).
- **Near isomers stay at chance.** The reader is still near chance against Writer V5 isomers (.52 vs .42), as
  in reads 1 and 2.
- **Confound.** The hard-negative softmax dropped the Horvitz–Thompson offsets in the same read, so the
  negatives and the objective changed together.
- **Budget miss.** It ran 54 min, not 30. The screen forward was profiled only by estimate.
- **Prediction miss.** Plateau W1 .47 (.42–.52) was never in reach. The best read is .244.

Code: c7cba3c8, 87081561, da827ba7 (remine, hardest-k, query mix flag), e9a4a6b1 (fold rule opt-in).

Failure locus: negatives. Near-isomer negatives (the diagnosed cause) with online hardest-k made every cell
worse. The objective change (no offsets) is confounded with them.

