---
date: 2026-11-22
line: inverse2
arm: s1-architecture-pair-pre-registration
status: planned
result: pre-registration only: S1-RoPE (np +.04 [0,+.08]) and S1-AttnRes (np113 +.01) on the S1 winner; red-team revised S1-PF to a frozen cross-fitted b(lib, domain, m) and deferred PM (no e180-class rivals: np113 MRR +.000); measured on f844f216's run: step 4805 beats 6727 at every cross weight (.778 vs .769), late grad norm 1.87-3.05; optimiser arms W2/W8/MP/NC registered, none run
topics: architecture, training-recipe, domain-token, checkpoints-ema
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### S1 architecture pair, pre-registration (lead-funded, 70 GPU-min; run as S1 arms on the winning domain recipe, after item 2)

Both arms share one control: the winning S1 domain arm, rerun only if its config changes. Same steps and selection
as the control, at matched compute: neither arm adds more than 3% to the step (to be profiled on invfast's path
before queueing; if it adds more, the control gets the same wall-clock budget instead).
- S1-RoPE, the scout's arm C (mass-RoPE plus cross-CE bag packing): q/k rotated by peak m/z after QK-norm, with
  float64 phases and periods log-spaced from 1 mDa to 2,000 Da (the Fourier bank's). 2 of the 8 heads stay
  content-only. All scans of a bag, across CEs, are packed into one attention segment, so peaks attend across
  energies; the condition token carries each scan's CE. The scout's arm B (RoPE without packing) is dropped to
  stay in budget: C minus control answers whether the combined change pays, and a win would then justify the B
  attribution read. Lead-registered predictions: NP catalogue xe MRR@25 C - A +.04 [0, +.08]; e180 within +-.01.
  Kill if C - A < +.01 on both np and e180, or if the gain survives a swapped-spectrum control.
- S1-AttnRes (lead's trunk arm). Attention residuals in both trunks, the SpectrumEncoder and the graph tower's
  GraphEncoder: each sublayer's input is a softmax-weighted mix of the embedding and every earlier sublayer's output,
  replacing the fixed residual sum. The weights are alpha_l = softmax_i(w_l . RMSNorm(v_i)), with a learned
  d-vector w_l per sublayer, initialised to 0 (a uniform mix at the start). The final LayerNorm reads the same mix.
  Hyper-connections (mHC) were rejected for this arm: 4 residual streams quadruple residual-stream activations on
  a step already at 22-24 GiB of 31.4. Prediction: np113 joint_mean +.01 [-.01, +.03]; e180 +.005 [-.005, +.015];
  pub C2 +.005. Mechanism expected to be small at 6 layers: the model's losses are shortcuts and rival choice, not
  depth. A null here closes this implementation at this depth, not trunk upgrades.
Reads: np113 and e180 matched packs, catalogue, as issued plus one-representative, NP-member stratum; the winner
also gets the shortlist read and a lab.py integration read.

#### S1 design red-team (independent subagent; scripts `data/tmp/inverse2_20261121/redteam_s1/`) and the revised design (supersedes the PF head, the checks and the decision rule above)

Findings (verdict; evidence):
1. Breaks: the within-precursor shuffle. np113's 111 formulas and e180's 489 share one. Corpus donors exist for 17 of
   113 np queries, all of them Enveda-180 training spectra. And a donor from population P brings P's chemistry in its
   fragments, so the shift it causes is evidence, not prior.
2. Breaks: the decision rule was circular. The allowed e180 loss was set by the arm under test.
3. Weakens: the head inputs. With precursor m/z (and CE, which stores NCE x prec / 500 for Orbitrap,
   massbank.py:106-109) b can learn mass matching. It then solves the cross-formula in-batch negatives and leaves s no
   cross-formula gradient, which hurts mined rivals, val_mixed and foreign decoys. It also strips real adduct and CE
   chemistry associations that are measured at test time. b's planned inputs alone reach AUC .9997 for Enveda-180.
4. Weakens: training b alongside s. Concurrent b can memorise positives and starve s. The prior is chemistry class:
   never-trained e180 rivals shift like trained ones (-.537 against -.543 under qtof). So a small, cross-fitted b is
   enough.
5. Weakens: S1-P is not identity-free. Its conditioning (precursor, CE, adduct) reaches AUC .995 for Enveda-180.
   Precursor alone gives .793 (Enveda-180 is 250-432 m/z, 1-99%), CE alone .973 and peak cues alone .943. 30% of
   np-examples spectra are called e180, and 52% of np-examples scans use Enveda-180 CE sets. Two corrections to the
   registration above: pluskal_ms2 has 1.83 CEs per spectrum and msdial-orbitrap 1.63, not "1.0-1.05 elsewhere"; and
   mona-orbitrap's median is 240 peaks (62% at or above 128), not "6-66 elsewhere". The encoder doesn't read n CE today
   (model.py:178-184), and adding it adds identity.
6. Weakens: an embedding source probe can't separate the arms. Every arm encodes the instrument signature, which is
   all Enveda-180 for timsTOF. It is reported, never decided on.
7. Weakens: power. e180-train rivals sit in 17 of 113 np queries. np113 intervals are about +-.06, so a PF-P
   contrast near +.04 can't be resolved there.
8. Weakens: unspecified pieces. Selection must be on s, and validation is about two-thirds Enveda-180 structures.
   b_null is the training marginal, about 67% Enveda-180 by structure, so s + b_null re-imports the prior.
9. Holds, with an attribution caveat: serving is symmetric (both panels are served as timstof + unknown library).
   But S1-P minus S1-A bundles three things: the domain token, the library token, and the unknown-library serving
   mismatch.
10. Holds (negligible): np-examples m/z values are unrounded, while training is rounded to 4 decimals.
11. PM addendum: PM can't replace PF. With 7 of 15 slots pooled, the e180-class boost saturates at log(15/7), about
    .76 nats, but the 8 random decoys keep the graded "how e180-like" ordering at full strength. That ordering is
    where np's loss sits: removing every Enveda-180-class rival from the np113 rosters changes MRR by +.000 under all
    three tokens (`pm_ceiling.py`), and e180-class rivals outrank the truth in only 2 queries. PM's pools also need
    building from the trainer's training spectra (my count included 28 excluded np-examples molecules), and keying on
    (lib, domain) with fallback: within qtof and orbitrap, physics names the library at .775 and .885 accuracy, and NP
    share runs from .11 to .84 across those libraries.

Revised arms (all on the novel-z splits, below; selection on the served score):
- S1-A: unchanged (f844f216's recipe).
- S1-P: domain and library tokens removed; condition on precursor m/z, CE (has, mean, spread) and adduct only. No n CE.
- S1-PF: S1-P with a fixed, cross-fitted library prior removed from the score (logit adjustment). First train
  b(lib, domain, m) = <e(lib, domain), h(m)>, where h is a small fingerprint MLP, with no acquisition inputs and no
  precursor m/z. b is trained on the same batch layout without the spectrum encoder, in 2 structure folds (by metric
  key hash). Then train S1-PF with logits s + b_out-of-fold added to both heads (retrieval and cross); each spectrum
  uses the b of the fold that did not train on its positive's structure. At the optimum
  s = log p(m | x) - log p(m | lib): the population prior leaves, while within-library adduct and CE associations and
  cross-formula discrimination stay. Serve s. b's own out-of-fold validation MRR per library is reported as the
  direct measure of prior strength, with its train/validation gap. Per-library b columns go to stage 2 as
  diagnostics under the ranker's popularity concern, not b_null. Extra cost: the b pre-training is about 2-3 GPU-min
  (two fingerprint-MLP fits).
- S1-PM: deferred. It is not run standalone, since by finding 11 it targets a regime worth +.000 on np113. If PF
  wins, PM+PF (b fit under PM's negatives) is the coherent follow-up, read as a hard-negative effect against PF.
  This banks about 35 GPU-min.
- The domain_dropout arm (finding 9's attribution) is not funded; S1-P minus S1-A is reported as the bundle it is.
Training set, all S1 arms (gen's request, lead-coordinated): bench's guarded splits plus the novel_z v3 hold-out
(`structure` and `twin` rows) as protected owners and keys. Prepared by bench's code through
`scripts/inverse2/refit/prepare_arm.py novel-z` (a1c1c2a5; 121 CPU-s, 1.74 GB anon peak) into
`data/tmp/inverse2_20261121/refit/s1-novel-z/inverse-prepared`. It is a strict superset of bench's exclusions:
train_excluded_mols +1,644, train_excluded_spectra +5,524, val_spectra -12, decoy vetoes 40,713 (bench 40,280).
About 0.3% of training scans, so the f844f216 parity check stays at +-.02, reported as a diagnostic.

Revised checks:
- Counterfactual interventions on the same spectrum (chemistry held fixed), read as the rival-class within-query
  z-shift (NP-member and e180-train classes, query-clustered intervals):
  (a) CE metadata swap: Enveda CE sets ({20}, {40}, {60}, {20,40,60}) on np113/e180 replaced by a non-Enveda single
      CE (30 eV) and, on public QTOF spectra, the reverse;
  (b) peak truncation to the top 30 peaks plus a 1% base-peak floor, so Enveda spectra look like typical QTOF.
  Predicted |NP-member rival shift| under (a) and (b): S1-A .05-.15 (its main channel is the token); S1-P .10-.25
  (the identity moved into CE and peaks); S1-PF < .05.
- The 76 same-truth bags (timsTOF against QTOF spectra), as the natural experiment: rival-class shift as above.
- np113 split by the physics-only probe's P(e180) of each query's spectra: S1-P should recover mainly where the probe
  does not call the spectrum e180, and S1-PF in both groups.
- val_mixed_mrr (cross-formula): S1-PF - S1-P >= -.01. Otherwise b leaked mass, and the arm is closed as implemented.
- Held np-series same-formula panel (bench's NP-series scope), for power beside np113.
- Source probe on embeddings: reported, not decided on.
Revised predictions (joint_mean, catalogue, as issued, against S1-A served as its own):
- S1-P: np113 +.04 [-.02, +.10]; e180 -.03 [-.06, .00].
- S1-PF: np113 +.08 [+.02, +.14]; e180 -.05 [-.09, -.01]; pub C2 0 +- .03; PF - P on the NP-member rival
  z-shift (own minus qtof-swap convention) about half of S1-A's +.21.
- b's out-of-fold MRR: Enveda-180 far above the other libraries (it carries the prior); its train/validation gap
  under .02.
Decision rule, fixed before training. An arm ships if it wins at stage 2 on np, with np C2 or np·member gaining and
its interval mostly above 0. It must also hold e180 C2 at -.010 or better at stage 2 (the lab's guard) and e180 at
-.06 or better standalone (1.5x the untrained-token swap's -.039). Between P and PF, prefer P if its counterfactual
|NP-member rival shift| is below .10 under both interventions. Losses are read against the honest reference
(S1-A), with the e180 loss attributed to the shortcut only where the interventions show it.
Budget: S1-A, S1-P and S1-PF are about 75 GPU-min of training, 3 of b pre-training and 30 of reads (108 in all,
against the 140 registered). The interventions add 2 x 10 GPU-min of reads per arm read (np113 and e180 under (a)
and (b)), so they run on the two arms that matter after the standard reads: about 40 more.

#### S1 checkpoint selection (amendment, before any S1 arm trains; lead inbox item 1, modded-nanogpt comparison)
val_mrr ranks on scale*cos + 1.0*cross, so its channel weight moves with the learned scale. On
guarded-w1-whole-source-v2 (EMA weights, step 4805 = best.pt against 6727 = last), the numbers are:

| channel | step 4805 | step 6727 |
|---|---|---|
| bi MRR | .703 | .716 |
| bi CE | 1.334 | 1.379 |
| cross MRR | .7875 | .7866 |
| cross CE | .954 | 1.032 |
| sum MRR, cross weight 1 | .778 | .769 |
| sum MRR, cross weight 2 | .785 | .778 |
| sum MRR, cross weight 4 | .787 | .782 |

So 4805 wins at every measured weight and on cross alone, and 6727 wins only on bi alone. The scale was 56 at step
4800 and 60 at 6700 (23 at step 1000), so late drift moves the effective weight about 10%. On that run, selection
was a real bi-against-cross trade-off, not a scale artefact. The S1 arms can differ in scale trajectory, so S1
uses a scale-free criterion all the same:
- Selection: val_mix_mrr, the max over w of MRR(bi + w*cross) on a log grid 2^(k/4), w from 1/16 to 64, plus each
  channel alone, recording the chosen w.
- Every EMA candidate (epochs 5, 7, final) is kept.
- Bi CE is recorded over scale x {.5, .75, 1, 1.25, 1.5, 2} (comparison item 3).
- Arms are compared both on the val_mix-selected checkpoint and on the final EMA checkpoint (same epoch, no
  selection). If the verdicts differ, both are reported and no arm ships on that read.
- Diagnostic read, beside S1: last.pt's EMA against best.pt through the shortlist read and lab.read. No prediction
  on sign, since the ranker refits channel weights and the sum, the selection metric, favours best.pt by
  .005-.009 while bi favours last by .012.

#### Optimiser arms from the modded-nanogpt comparison (lead inbox items 2-5), pre-registration
All on S1-A's recipe and novel-z splits, with S1-A as the shared control, selected and read as S1 (val_mix_mrr and
final EMA). Grad clip stays at 1.0 in every S1 and optimiser arm: changing it would confound them against S1-A. The
outlier-level clip (about 5x the median pre-clip norm) goes to the next new-recipe arm after S1.
- W2, W8: muon_wd .2 and .8. muon_wd was never retuned after muon_lr fell 4x, so .05 now decays 2.5e-4 per step.
  Cost about 2 x 12-14 GPU-min on invfast's path.
  - Read: the per-epoch validation curve (needs the per-epoch EMA evaluations, not just epochs 5/7/final; about
    +1 GPU-min each), the peak epoch, the peak val_mix_mrr, and whether bi/cross CE still rise after the peak.
  - Predictions (val_mix_mrr at the peak, against S1-A):
    - W2: +.005 [-.005, +.012], with the peak one epoch later.
    - W8: +.003 [-.015, +.015]. Its CE rise is halved or gone, at some risk of underfitting.
  - Stage-2 np/e180 reads only for an arm at +.005 or more on validation.
- MP: Muon parity, one bundled arm. Q, K and V are orthogonalised separately (no fused sqrt(3) scale), and the
  c_proj:c_fc learning-rate ratio goes from .5 to 2. The change goes behind a flag in src/casmi/optim.py,
  coordinated with maint, default off until the arm reads.
  - Prediction: +.003 [-.003, +.008] at the peak, reached about an epoch earlier.
  - Cost about 13 GPU-min.
- Per-head learnable attention scale: not its own arm. It enters S1-RoPE as a separate factor (applied to the QK
  logits after QK-norm, initialised at 1), not folded into the mass bias B. The registered mass-RoPE read then
  compares RoPE+scale against S1-A, and the scale alone is attributed only if RoPE wins.
  - Prediction for the scale's share: +0 to +.005.
- Scale grid (item 3): no arm. The bi CE over scale x {.5 .. 2} comes free in every S1 evaluation. Fund an
  own-group log_scale arm only if CE at the fitted scale beats the learned scale by .02 or more at the epoch-1 or
  epoch-2 evaluations.
Order: S1-A, then S1-P and S1-PF (the domain set first, as approved), then W2 and W8, MP, and then the architecture
pair. If invfast's per-arm cost lets two run per window, W2 and W8 can pair with S1-P/PF.

#### Grad clip: where the 2-31 norms live, and arm NC (lead inbox, grad clipping)
The trainer already logs the pre-clip norm per top-level module (tensorboard grad/{spec,mol,cross,log_scale},
every 100 steps). The table is guarded-w1-whole-source-v2: total norm, then each module's norm and its share of
the squared total.

| step | total | spec | mol | cross | log_scale |
|---|---|---|---|---|---|
| 100 | 5.2 | 1.7 (11%) | 4.9 (88%) | .5 (1%) | .04 |
| 200 | 8.6 | 3.2 (14%) | 4.9 (33%) | 6.2 (53%) | .12 |
| 400-500 | 31 | 28.6 (85%) | 11.5 (13%) | 3.7 (2%) | .6 |
| 600-700 | 18 | 15.9 (78%) | 8.0 (20%) | 2.3 (2%) | .6 |
| 1000 | 10.7 | 8.2 (59%) | 6.6 (38%) | 1.7 (2%) | .6 |
| 1900 | 4.1 | 2.8 (46%) | 2.9 (50%) | .7 (3%) | .4 |
| 3500 | 2.5 | 1.6 (42%) | 1.9 (56%) | .3 (1%) | .2 |
| 6700 | 2.2 | 1.2 (31%) | 1.8 (66%) | .4 (2%) | .00 |

- After step 3000, the total runs 1.87-3.05 (5th-95th percentile, max 3.18). There are no outlier batches at this
  sampling.
- log_scale is never above 1% of the squared norm. cross is at most 3%, apart from step 200, when it switches on.
- So clipping at 1.0 has two effects:
  - Late in training, it is a near-constant x.4 rescale. Muon/NorMuon and Adam are close to invariant to that, so
    the clip changes only how steps are weighted in the moment EMAs.
  - Early on, it damps a sustained spectrum-encoder surge, by up to 30x over steps 300-1000. That is mid-warmup
    (warmup is 2 epochs, about 1,900 steps), and the surge peaks around step 450.
  If clipping compensates for anything, it is that surge.
- Arm NC: S1-A's recipe with no clip (max_grad_norm = inf, still logging the norm), with S1-A as the control.
  - Cost: about 13 GPU-min.
  - Read: val_mix_mrr at selection and at final EMA, the epoch-1 and epoch-2 EMA evaluations, and the grad/spec
    trajectory over steps 200-1500.
  - Prediction: val_mix_mrr -.002 [-.012, +.006]. The early spectrum-encoder updates grow during the surge. Late
    in training there is no difference.
  - If NC costs more than .005, the next arm fixes the surge itself, not by keeping the clip. The candidates are a
    longer warmup for the spectrum-encoder groups or a cap on attention logits. That needs per-submodule spectrum
    norms (embedding, condition, each layer) logged in NC, at no GPU cost. If NC holds within .005, the clip goes,
    or moves to an outlier level of 5x the late median, about 12.
- NC approved (lead). The eps check, from the reference last.pt Adam state, found no live parameter whose
  sqrt(v) is comparable to eps (1e-8). The parameters near eps are cross.score.bias (sqrt(v) 7e-9) and
  cross.ln.bias (5e-10), both shift-invariant under the softmax, so their gradient is structurally null, plus
  unused embedding rows (adducts, domains, atom types) with v = 0. The prediction stays about 0. A global rescale
  that changes 25-40% per 100 steps moves Adam (beta2 .98, about a 50-step window) and NorMuon little even during
  the surge. If NC does cost something, the follow-up is the cause of the spectrum-only surge, located with the
  per-child norms (input embedding, the scale's rise in that window, or one layer), not another clip in a new form.

