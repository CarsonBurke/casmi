---
date: 2026-11-22
line: inverse2
arm: s1-domain-decoupling-pre-registration
status: completed
result: S1-P (token-free) - S1-A, np113 +.118 [+.070,+.163], e517 -.002 [-.020,+.015] (final EMA +.105 / -.008, verdicts agree); S1-P own vs f844 served qtof np113 -.028 [-.084,+.030] with no e180 cost (qtof swap -.127); S1-A reproduces f844f216 (+.016 / +.002); PF closed at its fold gate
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


#### S1 read as it will run (inverse5, 2026-11-22 16:40, before S1-P trains)

`records find "token.free|decoupled.domain"`, `"S1-P|S1-APF"`, `"S1-P" "np113"` were run first. They found this record, the red-team's revised design and predictions in 2026-11-22_inverse2_s1-architecture-pair-pre-registration ("Revised predictions"), and invfast's fold-gate read (inbox/lead.md, 2026-11-22). Nothing else bears on it.

State:
- S1-PF and S1-APF are closed by their registered gate. b0/b1's out-of-fold MRR puts Enveda-180 lowest of all libraries (.144 / .140), so there is no Enveda-specific prior for PF to remove. 23014 was cancelled.
- S1-PM has no config or trainer change and is not queued.
- The token-free arm is S1-P alone: job 23088, snapshot b541074be1f3 (invfast-sel 69c18ccc, clean), config `data/tmp/invfast/s1-pf/s1-p.json` (condition "physics"; selection val_mix_mrr over every epoch, raw and EMA). Earlier submits 22975/23013/23040 were cancelled; 23032 hit a CUDA OOM under controlled-mode over-admission.
- S1-A's reproduction check against f844f216 was never read (`s1parity/` is empty). It is read here.

The read: `scripts/inverse2/s1read/{scopes,run}.py`, with the scorer of `s2ft/arm_read.py`.
- Each run's best.pt (the weights its selection kept) is scored.
- Rows: np113 (S2-ft's rows, bench's matched np C2 catalogue rows and truths, 271,600), scored under its own domain and under qtof. e517 (bench's matched e180 roster, catalogue rows and truths, 2,917,483 rows, 517 queries), scored under its own domain.
- RR is per query as issued (one slot per metric key). Intervals are 90% and 95%, by npchem cluster (np113) or by query (e517).
- f844f216's np113 must reproduce bench's (S2-ft's parity gate).
- A CPU self-test on synthetic scores checked the contrasts and the heavy-atom bands (14 / 39 / 60, as in item 1).
- Not in this job: the counterfactual interventions (a) CE swap and (b) peak truncation, and the 76 bags. They follow only if S1-P passes the standalone guard below.

Predictions in force (the revised ones; joint_mean, catalogue, as issued):
- S1-P - S1-A, both served own: np113 +.04 [-.02, +.10]; e517 -.03 [-.06, .00].
- New, before any read: S1-A - f844f216 (reproduction): np113 .00 +- .02, e517 .00 +- .015.
- New, before any read: S1-P own - S1-A served qtof, np113: -.10 [-.18, -.02]. The qtof swap's +.161 is mostly a population prior that a token-free model doesn't hold. So S1-P should not reach f844f216's qtof serving, which is what the board serves.
- New, before any read: by heavy-atom band, S1-P - S1-A gains most below 16 heavy atoms, as the token swap did.
- Gates (registered): e517 standalone -.06 or better, then the stage-2 read (lab.py) against S1-A. For the board, S1-P has to beat f844f216 served qtof at stage 2, not S1-A served own.

Cost and make-fast:
- 3 checkpoints x 3.19M rows plus 0.27M qtof rows is about 10.4M row-scores. At the scorer's rate measured in 23055 (f844f216, 1.09M rows plus 0.40M qtof in 240 s, about 6.2k/s), that is about 28 GPU-min.
- The bottleneck of the scorer itself has not been profiled. The job's first checkpoint will be: GPU utilisation, main-process CPU and worker CPU, against the GPU-bound ceiling.
- Two jobs. f844f216 and S1-A are scored now (the reproduction check, about 19 GPU-min). S1-P is scored after
  23088 finishes, as the same script with its scorings skipped on provenance, about 9 GPU-min plus the read.
- Red-team of the read (an independent agent, before any scoring), fixed before 23174 started (cancelled and resubmitted):
  - (1) S1-P could not be scored. A physics-conditioned encoder has no `domain_as`, and `score_joint`'s domains path redirects it. The scorer now encodes such a model once, as its own, with no qtof column. The qtof contrast is S1-P own against S1-A qtof, so nothing registered is lost.
  - (2) The two best.pt files are not selected alike: S1-A is EMA-only at epochs 5 and 7, S1-P is raw and EMA at every epoch. (3) The registered final-EMA verdict was missing. Both runs' last-step EMA (`ema-step6685.pt`) is now scored, the same procedure for both. `final_s1p_minus_s1a_own` and `verdicts_agree` are reported, and no arm ships if the two verdicts differ (S1 checkpoint-selection amendment).
  - (4) An e517 reproduction gate: f844f216's e517 must give bench's .7944 to within .005. The red-team measured .7944 / .2592 by feeding bench's scores through this read's labels.
  - Checked fine: row alignment, e517 rows equal to item 1's catalogue roster, the bands, the bootstrap clusters, best.pt already holding the EMA weights, invfast checkpoints loading identically under inverse-s2's src, and S2-ft's caller unchanged.
- Cost now: job 1 scores f844f216, S1-A and S1-A's final EMA, about 28 GPU-min. Job 2 scores S1-P's two checkpoints, about 18.

#### S1-P trained; the within-precursor shuffle replaced by the registered interventions (inverse5, 2026-11-22 18:00, before any S1-P score)

- S1-P, job 23088: 1,461 s, anon 5.1 GiB.
  - Best checkpoint: the EMA at step 5730, val_mix_mrr .7750.
  - Final EMA at step 6685: .7712.
  - S1-A's figures were .7838 (EMA at 4775) and .7811 (final EMA).
  - The internal validation includes Enveda timsTOF spectra, where the token used to pay, so this gap is not the verdict.
- The read is job 23232 at priority 3 (lead). It replaces 23185 and 23222, which never started. 23222's scorer would have stopped at S1-P on its shape assert; the scorer now builds one model per architecture. The read gates on f844f216 (np113 parity and e517 .7944) before scoring any other checkpoint.
- The within-precursor shuffle as first registered can't be read. Only 1 np113 query has an e517 query of the same formula (C18H27NO3). The red-team's revised checks (s1-architecture-pair, "Revised checks") already replaced it with counterfactual interventions on the same spectra, and the decision rule is written on those. They run here as `scripts/inverse2/s1read/intervene.py`, on S1-A and S1-P best.pt:
  - (a) ce30: every query spectrum's CE set replaced by a single 30 eV.
  - (b) top30: peaks cut to the 30 most intense after a 1% base-peak floor.
  - Read: the within-query z-shift z(intervened) - z(original) of joint_mean_own, rivals only, for NP-member (COCONUT or LOTUS), e180-train and bulk rivals and for the truths, per scope, with 90% intervals over queries. Also RR under each intervention against the original. Item 1's class definitions are used.
  - Not run: the reverse arm on public QTOF spectra (not in these scopes), and the 76 bags.
- Predictions in force (the revised record): |NP-member rival shift| under both interventions, S1-A .05-.15, S1-P .10-.25. New, before any read: under each intervention S1-P's NP-member rivals move up (the sign of the qtof token's +.206) and its e180-train rivals move down. Point predictions: S1-P NP-member +.15, e180-train -.30; S1-A +.08 and -.15.
- Cost: 4 scorings of 3.19M rows, about 35 GPU-min. Submitted after 23232 has written S1-A's and S1-P's original scores.
- Lead's framing, kept as the reading rule (before any read):
  - Intervention (a) also takes real CE information from the truths, so a drop in RR alone doesn't show a shortcut. What decides is a class's shift relative to its own query's truth. Per query, the NP-member (and e180-train, and bulk) rivals' mean shift minus the truth's shift, averaged over queries that have both, with a 90% interval over queries. It is reported as `{scope}:{class}_minus_truth`.
  - (a) and (b) are reported separately. If they move the NP-member rivals in opposite directions, CE set and peak density are separate routes, and the read says which one carries the prior.

#### S1-P result: the matched read (inverse5, 2026-11-22; job 23232, snapshot 1b053b179883, `data/tmp/inverse2_20261121/s1read/read/read.json`)

Gates first. f844f216 under this read: np113 .2584 against bench's .2592, with 5 queries differing (parity passes). e517 .7941 against .7944 (passes).

joint_mean, catalogue keys, as issued. Paired 90% intervals (95% in read.json), by npchem cluster (np113, 94 clusters) or by query (e517).

| checkpoint | np113 own | np113 qtof | e517 own |
|---|---|---|---|
| f844f216 | .2584 | .4194 | .7941 |
| S1-A best (EMA 4775) | .2740 | .4257 | .7959 |
| S1-A final EMA (6685) | .2957 | .4103 | .8077 |
| S1-P best (EMA 5730) | .3918 | - | .7935 |
| S1-P final EMA (6685) | .4007 | - | .7993 |

| contrast | np113 | e517 | prediction | outcome |
|---|---|---|---|---|
| S1-A - f844f216 (reproduction) | +.016 [-.026, +.061] | +.002 [-.018, +.021] | .00 +- .02 / .00 +- .015 | reproduces (np113 within, wide interval) |
| S1-P - S1-A, best | +.118 [+.070, +.163] | -.002 [-.020, +.015] | +.04 [-.02, +.10] / -.03 [-.06, .00] | np113 above the interval; e517 no loss |
| S1-P - S1-A, final EMA | +.105 [+.050, +.160] | -.008 [-.026, +.010] | (second verdict) | agrees on both |
| S1-P own - S1-A served qtof | -.034 [-.091, +.026] | - | -.10 [-.18, -.02] | miss: S1-P almost reaches the qtof swap |
| S1-P own - f844f216 served qtof (the board's serving) | -.028 [-.084, +.030]; final -.019 [-.071, +.034] | e517: f844 qtof costs -.127 (item 1); S1-P costs nothing | - | - |

- By heavy-atom band (np113, S1-P - S1-A): <16 +.169 [+.059, +.278] (n 14); 16-25 +.126 [+.057, +.185] (39); >25 +.101 [+.030, +.180] (60). The gain is in every band and largest for small molecules, as predicted.
- By channel (np113): inverse +.172 [+.127, +.218], cross +.085 [+.047, +.123]. On e517: inverse +.000, cross +.013 [-.004, +.030].
- Reading:
  - Removing the domain and library tokens recovers about 70% of the qtof swap's np113 gain: +.118 of the +.152 that S1-A gains under qtof.
  - It does this with no e180 loss, where the swap costs -.127.
  - So most of what the token did on np113 was a prior against np-like chemistry. Under the token, the timsTOF condition imported Enveda-180's chemistry prior.
  - A token-free model doesn't need it to hold e180, which it scores from the spectra as well as S1-A does.
  - The registered fear that the shortcut would move to CE and peak count is not visible in this read, because np113 shares Enveda's acquisition and gains anyway. The interventions (23248) test it directly.
- The prediction missed on the cautious side: +.118 against +.04 [-.02, +.10], and S1-P own came within .03 of the qtof swap (predicted -.10).
- Next, per the decision rule:
  - The interventions (23248, running).
  - Then the stage-2 read (lab.py), with S1-P's columns in place of f844f216's. It is read against S1-A and against f844f216 served qtof, the board's current serving, and it must hold e180 C2 at -.010 or better.
  - S1-P is the candidate to replace f844f216 as the served inverse. It doesn't depend on picking a domain token: it has none.
- Cost: 1,187 s wall for 5 scorings (about 4 min each, under the predicted 8.6). Anon 4.8 GiB, memory.peak 13.3 GiB.

#### The interventions, read (inverse5, 2026-11-22; job 23248, `data/tmp/inverse2_20261121/s1read/read/intervene.json`)

Within-query z-shift of joint_mean_own, z(intervened) - z(original), with 90% intervals over queries. A class's
shift minus its own query's truth shift is the reading rule (lead). Bulk minus truth is the within-query control:
it is what an intervention does to an arbitrary rival once the truth has lost information.

(a) ce30 (every CE set read as a single 30 eV):

| | S1-A np113 | S1-A e517 | S1-P np113 | S1-P e517 |
|---|---|---|---|---|
| RR change | -.001 [-.004, +.003] | -.002 [-.004, .000] | -.002 [-.014, +.010] | -.001 [-.004, +.002] |
| truth shift | -.001 | +.001 | +.001 | +.007 |
| NP-member rivals | -.005 [-.006, -.003] | -.005 [-.007, -.003] | -.003 [-.005, -.001] | -.001 [-.003, +.002] |
| e180-train rivals | +.005 [.000, +.014] | +.005 [+.004, +.006] | -.008 [-.016, +.003] | -.005 [-.006, -.004] |
| NP-member - truth | -.001 [-.003, .000] | -.004 [-.006, -.002] | -.004 [-.009, .000] | -.004 [-.007, .000] |
| e180-train - truth | +.013 [+.005, +.023] | +.003 [+.002, +.005] | -.028 [-.050, -.009] | -.015 [-.017, -.012] |

- Neither model reads the CE set as a shortcut: every shift is under .03, and RR doesn't move. The registered
  |NP-member shift| ranges (S1-A .05-.15, S1-P .10-.25) and the direction predictions (S1-P NP-member +.15,
  e180-train -.30) all miss: the shifts are 20-50 times smaller.
- The only resolved signs are in e180-train rivals. Under a non-Enveda CE set they drift slightly up for S1-A and
  slightly down for S1-P (relative to the truth: +.013 vs -.028 on np113). That is the direction a domain prior would
  take for S1-P, but its size is about 1/10 of what was registered.

(b) top30 (peaks under 1% of the base peak dropped, then the 30 most intense kept):

| | S1-A np113 | S1-A e517 | S1-P np113 | S1-P e517 |
|---|---|---|---|---|
| RR change | -.043 [-.078, -.010] | -.069 [-.087, -.051] | -.013 [-.042, +.017] | -.078 [-.097, -.058] |
| truth shift | -.181 [-.227, -.141] | -.692 [-.734, -.651] | -.111 [-.146, -.080] | -.673 [-.714, -.632] |
| NP-member rivals | -.044 [-.073, -.017] | +.031 [+.001, +.057] | -.001 [-.012, +.011] | +.145 [+.118, +.175] |
| e180-train rivals | +.133 [+.060, +.214] (17 q) | +.096 [+.085, +.107] | -.033 [-.100, +.032] (17 q) | -.036 [-.045, -.025] |
| bulk - truth (control) | +.185 | +.692 | +.108 | +.673 |
| NP-member - truth | +.172 [+.131, +.220] | +.788 [+.735, +.840] | +.135 [+.096, +.175] | +.867 [+.809, +.924] |
| e180-train - truth | +.668 [+.502, +.865] | +.764 [+.721, +.812] | +.305 [+.174, +.449] | +.625 [+.584, +.669] |

- Truncation removes real information: every truth falls, by -.67 to -.69 on e517, where the Enveda spectra fill
  the 128-peak cap. Relative to the truth, every class rises. So a class is read against bulk, in two weightings:
  - Raw: the row-weighted shift. z is standardised within the query and bulk is almost every row, so this is
    already relative to bulk (bulk's raw shift is .000 by construction).
  - Per query: the class's mean minus bulk's, both relative to the truth.
- Against bulk:

  | | S1-A raw | S1-A per query | S1-P raw | S1-P per query |
  |---|---|---|---|---|
  | e517 e180-train (493 q) | +.096 | +.07 | -.036 | -.05 |
  | e517 NP-member (342 q) | +.031 | +.10 | +.145 | +.19 |
  | np113 e180-train (17 q) | +.133 | +.48 | -.033 | +.20 |
  | np113 NP-member (106 q) | -.044 | -.01 | -.001 | +.03 |

  - np113's e180-train cell has 17 queries, and S1-P's sign there flips between weightings, so it is unresolved.
  - The e517 cells are resolved and agree across weightings.
- So the two routes separate.
  - Peak density (e517): when an Enveda spectrum is cut to look like a sparse public one, S1-A still pushes
    Enveda-180's training structures up (+.10 raw), while S1-P pushes them slightly down (-.04) and lifts NP-member
    rivals (+.15 raw, +.19 per query).
  - That is S1-P using peak density as an acquisition cue, in the direction the token used to run (a dense spectrum
    reads as Enveda chemistry, a sparse one as public NP chemistry). It is the shortcut route the S1 registration
    feared. It is of the order of the qtof token swap's NP-member shift (+.206), and it shows only under an
    intervention far outside the data.
  - S1-A's opposite sign on e180-train means its token still carries the Enveda prior when the density cue is
    removed.
- Against the registered rule ("S1-P is the simpler model to prefer if |NP-member shift| is under .10 under both"):
  - ce30 passes (.003, .001).
  - top30 fails on e517 (+.145 raw, +.19 over bulk). It passes on np113 (-.001).
  - The rule was written for raw shifts, before the truths were known to move by -.67. Read against bulk, the e517
    figure is +.19.
- Decision: the e517 top30 shift doesn't block S1-P.
  - The board's spectra are Enveda acquisitions, so they are dense, and the density cue reads them as it reads
    e180's and np113's.
  - np113 is exactly that case, Enveda-acquired NP chemistry, and S1-P gains +.118 there. So the cue doesn't impose
    the e180 prior on dense spectra the way the token did.
  - The shift stays recorded as S1-P's residual route. A peak-count dropout (train-time truncation) is the follow-up
    if the board shows an e180-like loss. It was not registered before this read.

#### Correction: what the board serves (inverse5, 2026-11-22, before the stage-2 read)

The reading above calls f844f216 served qtof "the board's serving". It isn't. v7 (`e-m1:mk@300`) serves W1's
v3_frag under each spectrum's own token: the v7 overlay's manifest names `runs/inverse/v3_frag/best.pt`, and
f844f216's config does not load in v7's frozen `InverseConfig`. The stage-2 read
(`2026-11-22_inverse2_s1-p-through-stage-2-pre-registration.md`) reads S1-P against v7's own v3_frag columns, and
against S1-A, f844f216 own, and f844f216 served qtof as arms.
