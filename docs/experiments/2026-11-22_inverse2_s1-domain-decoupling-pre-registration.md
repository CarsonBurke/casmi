---
date: 2026-11-22
line: inverse2
arm: s1-domain-decoupling-pre-registration
status: planned
result: pre-registration only: S1-A / S1-P / S1-PF (stop-gradient prior head) / S1-PM arms; predicts S1-PF np113 +.10 [+.04,+.16], e180 -.07 [-.11,-.03], S1-PM np113 +.08; PM pools same-formula same-domain median timstof 28, qtof 1; revised by the red-team in s1-architecture-pair-pre-registration
topics: domain-token, inverse, training-recipe, shortcut-leakage
parent: 2026-11-21: inverse2, fix the inverse model and build its release fit (agent inverse2; brief `docs/briefs/2026-11-21/new-lines.md` "inverse2"; code `scripts/inverse2/`; scratch `data/tmp/inverse2_20261121/`)
---
### S1 domain decoupling, pre-registration (design for invfast's path; lead's revised fix plus a prior-factored arm)

Why removing the token is necessary but likely not sufficient. Other conditioning inputs identify Enveda acquisition
almost as well as the token does, and the np test spectra share that acquisition:
- CE: Enveda-180 uses 3 CE values {20, 40, 60} at 1.52 CEs per spectrum (every other library 1.0-1.05, 66-225
  distinct values); np-examples 8 values, 20-60, 1.63 per spectrum.
- Peak count: median 209 peaks (np-examples 141) against 6-66 elsewhere, so Enveda spectra fill the 128-token cap.
  Token count is visible to the encoder.
- The contrastive objective rewards any such cue. With rivals drawn as random same-formula isomers, the
  optimal logit is log p(m | x, a) / q(m), and that includes the population prior p(m | a) for whatever acquisition
  description a the model can read. Remove the token and the prior moves to CE and peak count.
Fix at the objective: factor the prior into a separate head that is trained and then dropped (stop-gradient
product of experts, the bias-only-model debiasing of NLP; logit adjustment is the fixed-offset special case). The
head is b(a, m) = <g(a), h(m)>, with h a small fingerprint MLP and g an MLP over every acquisition input the encoder
can read: precursor m/z, CE features, number of CEs, adduct, log peak count and the lowest relative intensity, with
condition dropout .2 to a learned null. Training adds stop-gradient b to both heads' logits (retrieval and cross)
and trains b on the same cross-entropy by itself. Then s converges to log p(m | x, a) - log p(m | a), the spectrum's
evidence given acquisition, with no population prior. Serve s. Deliver b_null(m) (the population-marginal prior)
and b_own(a, m) as separate columns for stage 2, which owns priors.

Arms (one run each on invfast's staged trainer, S1 recipe-binding, f844f216's steps, EMA-only selection at [5, 7],
guarded splits):
- S1-A, control: f844f216 recipe (domain and lib tokens, domain_dropout 0). Reproduction check: within +-.02 of
  f844f216 on np113 and e180.
- S1-P, physics only (lead's revised fix): domain and lib embeddings removed. Condition on precursor m/z, CE, n CE
  and adduct (adduct carries polarity). Resolution class and ppm are left out: every training spectrum is high-res,
  and ppm against a candidate isn't a spectrum-level quantity at serving.
- S1-PF: S1-P plus the prior head (serve s; b columns delivered). Step cost of the head: one 4,097 x 7,168 x 256
  GEMM forward and backward, under 3% of a 184 ms step (to be profiled on invfast's path before queueing).

Predictions (joint_mean, catalogued keys, as issued; deltas paired against S1-A served own; one-representative
bound and the NP-member stratum beside each):
- S1-P: np113 +.06 [+.01, +.11]; e180 -.04 [-.07, -.01]. Smaller than the qtof swap's +.161 because the shortcut
  partly moves to CE and peak count, and because the swap also imported an NP prior.
- S1-PF, s: np113 +.10 [+.04, +.16]; e180 -.07 [-.11, -.03] (e180's chemistry prior leaves); pub C2 0 +- .03.
- S1-PF, s + b_null: np113 +.09; e180 -.04.
- Through stage 2 (lab.py, inc recipe, f844f216 columns replaced): S1-PF np C2 +.02 [-.01, +.05], e180 C2 -.01
  [-.02, .00], pub 0 +- .01. Read against S1-A through the same harness, not against shortcut-inflated e180.
Invariance checks (registered; the score is what must be invariant):
- Within-precursor shuffle. Score each np113 and e180 query's candidates with a spectrum of another query of the
  same formula from the other population, then take the within-query z-shift of NP-member and e180-train rivals as
  in the table above. Predicted |e180-train rival shift|: S1-A about .5, S1-P about .25, S1-PF < .10.
- 76 same-truth bags, timsTOF spectra against QTOF spectra: the same rival-membership shift. Predicted S1-A -.5
  (token), S1-P -.2 (CE and peak count), S1-PF |shift| < .1.
- Source probe (lead). A logistic probe for Enveda-180 against everything else, on validation spectrum embeddings
  given the true structure's embedding, measured against a probe on the physics inputs alone. A probe on the raw
  embedding can't pass even for a prior-free score, because Enveda-180 chemistry differs and the embedding has to
  encode chemistry. Predicted gain over physics: S1-A large, S1-P small, S1-PF small. (PF removes the prior from the
  score, not information from the embedding.)
- e180 delta split by the truth's maximum Tanimoto to Enveda-180 training structures (generalisation against
  series proximity).
- Impossible as registered earlier: a non-Enveda timsTOF read (no such spectra exist in any allowed store).
Decision rule: ship the arm whose stage-2 read gains on np without an e180 C2 loss beyond the shortcut's share
(the S1-A minus S1-PF standalone gap on e180-train-like truths). If S1-P passes the shuffle check (|shift| < .1),
prefer it as the simpler model. A loss for S1-PF would close this objective implementation, not the
prior-factoring idea; first check whether b underfits (its own validation MRR) and whether s regains the prior
through cues that b lacks.
Cost: about 25 GPU-min per arm on invfast's measured path (184 ms replay x 7,182 steps, plus eval), plus about 10
GPU-min of matched reads (np 4, e180 6) per arm and served variant, so about 105 GPU-min for the three.

#### S1 amendment (lead, same day): S0 dropped, a prior-matched-negatives arm S1-PM, budget +90 GPU-min approved

- S0 is not run separately. S1-A answers recipe reproduction, and the release fit trains on all data anyway.
  Order: S1 domain set, then item 2, then the architecture pair (mass-RoPE and an attention-residuals or
  hyper-connections trunk arm as S1 arms on the winning recipe, at matched compute).
- S1-PM = S1-P plus prior-matched negatives. The prior term pays only because rivals are random isomers. Draw 7 of
  each spectrum's 15 same-formula decoys from training molecules of the same formula and the same acquisition
  population (the positive's domain class), falling back to random isomers where too few exist. With q(m) close to
  p(m | a), log p(m | a) earns nothing in the contrastive objective, so the shortcut's gradient is removed, not
  factored out. PF and PM attack the same term from two sides; the red-team decides whether PM can replace PF or the
  two combine.
- Pool sizes (`s1design/pm_pool.py`, guarded training molecules, same-formula same-domain others): timstof median 28
  (q25 8, q90 144; >= 15 for 64%, none for 4.9%); orbitrap median 2 (none 28%); qtof median 1 (none 39%). Among
  NP-database members: same-domain NP others median 1 (qtof none 43%). So PM matches Enveda-180's prior well (that
  prior is the one that hurts the np test spectra) and the NP-rich qtof/orbitrap priors only partly.
- Predictions, S1-PM vs S1-A (same reads as above): np113 +.08 [+.02, +.14]; e180 -.05 [-.09, -.01]. In the
  shuffle and rival-membership checks, e180-train rival |shift| < .15, but the NP-member rival shift stays at
  about half of S1-A's, because the qtof/orbitrap pools are thin.
- Cost about 25 GPU-min plus 10 of reads. The domain set is now about 140 GPU-min; the approved total with item 2 and
  the architecture pair is about 265.
- Stage-2 use of b_null / b_own: diagnostics only, unless they pass the ranker's popularity rule (no pub gain bought
  at bin-0 or obscure-NP cost).

