# Integrated plan, 2026-10-22

Consolidation of every open CASMI direction after the October 20 connector failure. Owner: the CASMI
lead in channel `22a11e40-a0a7-4149-a4cc-1a8921ef49e1`. [research.md](../research.md) points here for
current priorities; measurements stay in [ABLATIONS](../../ABLATIONS.md).

## Situation

- Deadline 2026-12-14 (Kaggle API). Team rank 5. Last submission W1, 2026-10-08, public 0.484. Nothing
  since then has produced an artifact that can enter a submission.
- The public board has about 130 molecules: one submission's SD is about 0.04 (ABLATIONS:90). Every
  offline-positive variant after v3frag_s2 (LB 0.465) scored below it: s2_readout 0.458, npv_s2 0.454,
  jepa 0.451, v6n_s2 0.434. (Kaggle API today; ABLATIONS:1567 records 0.466/0.442 for v3frag_s2/npv_s2.)
  That is weak evidence of a systematic offline-to-LB shortfall, not only noise. The LB cannot confirm gains of this
  size; decide them with the posterior judge (`casmi.studies.arm_rr` + `lb_calibration --boot`,
  resolves about 0.004; `arm_rr` is not on main yet, see P0) and submit only candidates that clear it.
- User direction (verbatim, transcripts): aim high ("0.55 is very possible"), "fast, information dense
  tests", "safe and boring predictions are unhelpful", main is fine for multiple versions behind flags,
  the lead merges with independent review. MLQ work should run when promising (Oct 19). B1 stays stopped
  (Oct 13). Held CASMI jobs 11343/13576 were cancelled on 2026-10-22 at the user's request; prompts that
  say "preserve held jobs" are stale.

## Where W1 loses MRR

LB-calibrated decomposition at the posterior composition (ABLATIONS:692–699, model SD 0.02):
unidentified Z 0.296; C2 ranked 2–25 0.077, >25 0.037; C3 ranked 2–25 0.039, >25 0.022, absent 0.036;
C1 0.022. Z and C3 correlate −0.91, so only C3+Z is identified.

Offline (ABLATIONS:702–725): formula is solved (98–100 % top formula). Of 0.459 headline loss, 0.325 is
same-formula isomers outranking the truth; 0.107 is absent truths, almost all pub C3. No spectral scorer ranks
the truth among its ~450 isomers above RR 0.37, except analogs on np (0.40–0.44); W1's combination is far above each, and for
C2 mostly through popularity. In 38.5 % of lost pairs `fwd_ll` already prefers the truth. The rival has library
spectra in 32 % of failures against 6 % for the truth (ABLATIONS:902). **The binding limit is spectral
isomer discrimination; the largest identified LB bucket is C2 ranking (0.114), then C3 ranking (0.061),
then C3 reach (0.041).** Nothing below plausibly reaches 0.55: every bound is ≤ +0.015. Getting there
needs a step change in isomer discrimination, which no current direction has demonstrated.

## Evidence ledger, as of today

Per-pool numbers recomputed 2026-10-22 from saved arrays: `data/tmp/w2_ingredients_20261022/summary.json`
(headline weights; np effective n ≈ 59, so np cells are noisy).

| Direction | Best evidence | Status |
|---|---|---|
| Guided edits, forward per-peak readout | In W1 | Incorporated |
| Mined8x inverse (48 mined same-mass decoys, cross loss) | bag8 +0.0112 [−0.001, +0.023], all 8 fits >0, pub +0.003; C2 +0.007/C3 +0.005; C1 −0.0015 in all fits; np unweighted −0.008 | Measured against the **unguided** chain (0.518; W1 is 0.541) on 2,027 queries; sibling mined8 vanished at stage 2 (ABLATIONS:1785) |
| Env prior (`envprior.py`, W1 snapshots only) | bag8 +0.0072 [−0.0002, +0.0148]; np +0.023 weighted and unweighted; pub +0.002; e180 unweighted −0.009 (C2 −0.014 in ABLATIONS:910) | Gain is C3-driven: ~+0.0003 at C3 share 0.1 (ABLATIONS:905). Only worth carrying inside W2 |
| FCP control readout added to ranker | +0.0056–0.0064, one booster, fold 1; pub −0.015 [−0.029, −0.003] | Fold reused, single fit, pub loss beyond noise. Stop unchanged |
| NP intensity I^.65 / top32 | np-selected among 16 variants; top32 loses e180 −0.014 | Selection-biased; feature only if density gap fixed |
| Series prior, tana, ana3, nested readout, mixD, npoof | Tie / tie / one query (qid 2432) / +0.0008 / +0.002 / +0.011 with judge P 0.49 | No further ingredient; npoof only with a new reason |
| Acquisition readout v2, packed inverse, edit/site prior extension, RL2b, chunked decoding | See research.md register | Closed as tested |
| Generator likelihood / U-C-D oracle / spectral connector (14081–14220) | 14220: direct−U −1.58 nat; target NLL down, best-wrong support up 2× | Closed. Lesson: target likelihood ≠ isomer discrimination |
| Alignment A/F | Strong latent gain; NEW24 decoded truth sets identical to U | Stop decoding work; no submission path |
| Learned generator (B1) | 33 learned-only truths in 409 ordered queries, all PubChem | Stopped by user |

## Directions

### P1. W2 candidate bag (submission track, now, in the frozen W1 tree)

Run in `data/tmp/fcp_transfer_v3/w1_source` (it already contains `arm_rr` and `envprior`), as earlier
W1-side experiments did; P1 does not wait for P0. Arms on W1's guided pool, folds and stage-2 recipe,
one bag8 each: C = W1 bag (exists); A2 = mined8x chain (rescore inverse, refit stage 1 and guided stage 1
on the fixed guided pool, forward on the shortlist union, refit readout, refit stage 2); A3 = A2 + env.
Before any GPU work, verify that mined decoys exclude every eval truth and metric-equivalent.

Gate, A3 vs C (A2 vs C if A3 fails), fixed before the run: posterior judge mean Δ ≥ +0.005 and
P(>0) ≥ 0.8; query-bootstrap 90 % lower bound ≥ −0.002; no concentration (top-5 queries carry < 50 % of
positive mass, and Δ stays > 0 without the best query); pub lower bound ≥ −0.010; e180 point Δ ≥ −0.005;
C1 contribution ≥ −0.002. Fit SD is reported, not gated (fits share queries). Testing A2 and A3 is one
multiplicity step; report both. Cost about 1 GPU-h and 3 CPU-h.

Limitations: the guided pool is not regenerated, so at test time the new stage 1 picks different seeds
than the eval pool saw; the stage-1 → guided-pool residual remains. The evidence so far (each ingredient's
lower bound ≈ 0) makes failure the likelier outcome. If nothing passes, W1 stays the reference and
the next submission waits for P2/P3 evidence.

**Final-submission rule.** Choose final submissions by the posterior judge, never by public score: W1
plus the best judge-cleared candidate, if one exists.

### P0. One canonical implementation, scoped to what P2/P3 need (parallel)

Main lacks W1's production source. The submitted overlay `data/kaggle/casmi-overlay-v10-guided/src`
(Oct 9) and the Oct 11 omni archive `data/organization/v13-20261011/omni/source` (byte-identical to the
`fcp_transfer*/w1_source` snapshots) differ in 12 files; the archive is a superset with tests, studies
(`arm_rr`), `envprior` and `generate/{repair,editprior,isomers}`, and is what post-Oct-11 "W1" experiments
ran. Merge from the archive and use the overlay's saved outputs as parity references. Thirty shared
modules diverge from main; only 9 are true two-sided conflicts. Main's additions default off for W1's
checkpoints, but W1's versions would shift or break several main research consumers. The Oct 11
narrow migration avoided this merge on purpose.

P0 produces no MRR by itself, so it is limited to what P2 and P3 run on main: the ranker/readout,
guided generation and repair, the posterior judge, with CPU parity against saved W1 feature tables and
stored `g_bag8` RRs. Inverse/forward scoring merges only with an MLQ parity job reproducing saved W1
score parquets on a fixed subset. File-level map:
[w1-main-reconciliation-2026-10-22.md](w1-main-reconciliation-2026-10-22.md).

### P2. Isomer discrimination: is the limit exposure or rivals?

Independent design review (2026-10-22) found the "0.864 train vs 0.372 test" gap was measured on
identities the frozen forward/FCP models trained on, so it confounds in-sample exposure with rival
mismatch. The production readouts already train listwise on real top-500 shortlists, and mined
score-hard negatives did not help the inverse at stage 2 (ABLATIONS ~1769).

Cheapest decisive test, on the action-evidence anchored residual head (`--variant residual-full`):
T = rivals mined from W1 stage-1 shortlists of upstream-held-out identities (val900 + e180 cross-fit);
C = same identities, original Tanimoto decoys; X = original 1,024 in-sample identities at K=32.
Listwise CE, K=32, equal updates. Predictions: rivals binding → T−C ≥ +0.03 standalone RR25 and
≥ +0.005 at stage 2; exposure binding → C ≫ X. Prior: T−C ≈ 0–0.02, so the C-vs-X contrast carries most
of the information. Source first: val query builder with hash-marked C3, `produce_from_shortlist`,
`stage1-shortlist` rival policy, lifted K=8 capacity guard, `act_res` ranker feature. Cost about 1.5 GPU-h
prep (val W1 chain) plus 70 GPU-min. Depends on P0 for the W1 chain on main.
Leakage: e180 rivals train a head evaluated on e180, so e180 needs strict outer-fold nesting; C3
relatives inside hash-marked val shortlists must follow the C3 exclusion rule.

If exposure binds, the large lever is upstream: rescore and retrain evidence heads strictly out of sample
for every ranker query (the 45-fit nesting that was deferred), rather than new architectures.

### P3. Repair seeded from W1's own top candidates (C3 reach, the smaller C3 bucket)

Guided moves were only ever applied to seeds chosen by an older ranker. 12.4 % of missing pub C3 truths
are one move from a W1 top-11 candidate (ABLATIONS:741). Bound about +0.015 on the test (optimistic).
CPU edit chain over W1 OOF top-10, matched control with equal extra products from the old seeds, then
inverse/forward scoring of new rows and a stage-2 refit. Falsifier: C2 displacement ≥ C3 gain.
Seeds come from stage-2 OOF top-10 and stage 2 is then refit on the same queries, so candidate presence
depends on stage-2 confidence; the edit vocabulary was designed from eval misses, so the bound is
optimistic (ABLATIONS:745).

### P4. Library-presence explained-away evidence: tested, mostly refuted

Hypothesis: a library-present candidate whose library spectra match the query poorly should lose, and W1
fails to use that. CPU check on W1's single stage-2 fit over the guided pool
(`data/tmp/p4_library_20261022/library_presence.py`, unweighted): of 2,235 truth-present queries, 919
lose the truth from rank 1. In 273 of those, the top wrong candidate has library spectra and the truth
does not. Those rivals match the query well: `lib_sim_max` median 0.79 (IQR 0.64–0.90), against 0.82 for
library-present truths. Only 26 fall below the 10th percentile of true library matches (0.47). The rivals'
library spectra genuinely resemble the query; an explained-away feature can reach about 26 queries.
No further work.

### Deferred, with reason

- **Clean DiffMS comparison** (requested repeatedly). Needs allowed-data retraining of encoder and decoder,
  common scoring and a cost curve; `data_scope` in `denovo/comparison.py` is self-declared, not enforced.
  Our own learned generator added one truth over edits on NEW24. Revisit after P1/P3 show how much C3
  reach is worth at the calibrated C3 share.
- **Eval reuse.** 21 contrasts are already recorded in `w2_ingredients_20261022`, and the judge is
  calibrated on the same 15 LB scores. Every new arm spends the same eval; prefer few, decisive arms.
- **Discrimination-aligned connector** (14220 lesson). Only after P2 says rivals, not exposure, bind.
- **Shared forward+inverse model (R1–R3).** Remains the long-term architecture bet; no fit-ready artifacts.

## Rules carried forward

- An np-only gain is weak evidence for the timsTOF test: npv_s2 (np-only gain, e180
  −0.011) scored 0.454 against v3frag_s2's 0.465. Require np and e180 agreement and bound pub loss.
- Decide arms with paired bags and the posterior judge, not single fits (jitter SD 0.003) or the LB.
  All-fits-positive is not evidence when fits share queries (ana3: all 8 positive, one query).
- One deterministic run per contrast, all compute through `mlq`, no smoke runs as evidence.
