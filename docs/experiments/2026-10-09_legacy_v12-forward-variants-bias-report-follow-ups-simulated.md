---
date: 2026-10-09
line: legacy
arm: v12-forward-variants-bias-report-follow-ups-simulated
status: completed
result: W1 (LB 0.484) stays best: forward variants, simulated np, np-release fwd (judge -.000), mixD (+.002), transductive analogs, E1 entsim all tie or lose; same-formula winners cost .325 of .337; posterior C3 .136, Z .296
topics: forward-model, np-chemistry, dev-panels, shortcut-leakage
moved_from: ABLATIONS.md line 326 at b2b89c7b
---
### v12: forward variants, bias-report follow-ups, simulated natural products (2026-10-09)

Plan and preregistration: `docs/history/v12-plan.md`. Logs and scripts: `data/tmp/v12/`. Code: `.worktrees/omni`.

**Forward variants on W1's guided shortlist** (`data/tmp/v12/fwd/feval.sh`: per-peak dump of the
`shortlist_v3_frag_nosid_f` rows, then the OOF readout). Each cell is the out-of-fold weighted MRR inside the
scored shortlist:

| checkpoint | val_ll (best) | `fwd_ll` np | `fwd_ll` pub | readout np | readout pub |
|---|---|---|---|---|---|
| fwd-v2 (production) | ≈ −1.37 | 0.245 | 0.329 | 0.321 | 0.369 |
| F1a: fwd-v2 recipe, `model.dropout=0.1` (`runs/forward/v12_f1a`, 12260/12274) | **−1.3429** | 0.193 | 0.320 | 0.249 | 0.341 |
| `v2_libdrop`: `lib_dropout=0.1` (12261) | – | 0.229 | 0.291 | **0.363** | 0.315 |
| sched16: fwd-v2 recipe, `epochs=16` (cosine fully decayed at 4.75k steps; `runs/forward/v12_sched16`, 12354) | −1.3950 | 0.220 | 0.327 | 0.309 | 0.349 |

- F1a has the best likelihood of any forward run and is worse on every ranking number, by −0.072 on the np
  readout. Dropout smooths the item distribution, which raises the likelihood of held-out peaks but blunts the
  contrast between isomers. Validation likelihood does not select forward checkpoints for ranking. Rejected.
- libdrop conditions the test library as the trained "unknown" slot instead of an untrained embedding. The np
  readout rises by +0.042, but pub falls by −0.054 and both likelihoods fall. Not adopted on this evidence.
  The earlier scoring remap (`--lib-as enveda-np-examples=enveda-180`, 2026-10-04) was also a tie.
- sched16 tests whether fwd-v2 was under-annealed: the 30-epoch cosine was always culled at about half the
  learning-rate peak. Annealing fully at the convergence point loses on both counts: likelihood (−1.395 vs about
  −1.37, best at step 3256) and ranking (readout np −0.012, pub −0.020). The extra high-learning-rate steps of the
  long schedule do useful work. Prediction failed; rejected. Forward schedules stay at 30 epochs with autocull.

**Class-mix sweep** (`casmi.studies.mix_sweep`, reference W1 `eval_v2g/ranked_v3frag_g_s2`). The grid covers C1
0.05–0.35, C3 0.10–0.60, non-NP share 0/0.22/0.45 and obscurity 0/0.5/1, with paired query bootstraps within
(pool, class) cells:
- Unguided bag8 vs W1: about +0.015 at C3 = 0.10 (not significant). It is −0.018 to −0.045 at C3 ≥ 0.39, which is
  significant from C3 ≈ 0.39–0.5. W1 is the robust choice unless C3 is very small.
- g_bag8 vs W1: −0.001 everywhere, a tie.
- env_bag8 vs W1: −0.003 at C3 = 0.10 (not significant), and +0.006 to +0.014 at C3 0.39–0.60 (significant at
  C3 ≥ 0.5).

**Metric parity.** `casmi.chem.metric_key` now removes stereochemistry before tautomer canonicalisation, as the
official metric does. The key cache is renamed `metric_keys_nostereo`; 15.4M stereo-free rows were carried over.
This is in omni only. W1's kernel still deduplicates its answers with the old key. Effect on W1's eval top 25
(`data/tmp/v12/parity/dedupe.py`): 159 of 107,317 top-40 SMILES change key. The official key would merge two of
W1's answers in 9 of 2,749 queries (11 slots). A wasted slot costs only if the truth sits below it. Negligible: it goes
into the next overlay, but it does not justify a submission.

**Production audit (2026-10-10).** W1 (`casmi-overlay-v10-guided`, LB 0.484) is the best submission and the latest.
Its code differs from omni only by research additions its boosters do not read (new score names, `fwd-sim`, the forward
match scores off by default, the in-training eval refactor) and by this key. Every candidate since W1 is a tie or
worse: E1/E2 forward scores, the analog kernel (`ana3`, carried by one query), the nested readout, the env-prior novel
bag, sim pretraining, libdrop, F1a, sched16, and the electron shift (no compensation needed). W1 holds what the
evidence supports.

**Duplicate acquisitions across labels** (`casmi.studies.dup_audit`, 12275). The audit pairs every eval query
spectrum with training-usable high-resolution spectra of *other* structures that share its mode and precursor
(±0.01 Da) and have entropy similarity ≥ 0.95. From 3.23M candidate pairs:
- No same-key hits: no structure-level leak survives the mirror exclusion.
- The np pool has no hits at all.
- Same-formula near-duplicates (median Morgan Tanimoto about 0.7) appear in pub C1 7/136, C2 28/779 and
  C3 12/585 queries, and in e180 about 3 %. Other-formula hits are under 1 %.
- These are isomers that share the spectrum: glycoside positions, lipid chains and positional aromatics. A few
  pairs at sim 1.0 are probably the same acquisition under another label.
- At test the library holds the same kind of misleading isomer evidence, so this is a property of the task, not
  an eval leak. The headline effect is bounded by about 3 % of pub queries. No change.

**Electron-mass calibration.** The released Enveda data reads high in positive mode. Median precursor error,
positive minus negative: +0.47 mDa for enveda-180 and +0.51 mDa for enveda-np-examples. That matches
discussion 743395 (positive calibrants used the neutral Na mass). The organisers corrected the hidden test on
2026-10-07, so test positive spectra now sit about one electron mass below everything we train on. The
forward-model probe (12280, v2 rescored on the shifted store from 12279) was cancelled before it started and never ran.
- **Stage-2 probe (2026-10-10, `data/tmp/v12/electron/probe.py`, CPU).** W1's production boosters score each eval
  query out of fold. The reproduction is exact (0.541477). Rescoring with the positive queries' `query_mass` moved by
  −ELECTRON (what the signed `ppm` feature sees on the corrected test) gives −0.0009 [−0.0024, +0.0002] for np only and
  −0.0004 [−0.0028, +0.0022] for np + pub + e180. Negligible. Truth errors are −1.1 to −2.2 ppm at the median, with
  the positive mode about 0.6 ppm lower, far inside the 10 ppm retrieval window. Isomers share the mass, and formula
  ranking does not hinge on a 1 ppm offset. No test-time compensation. The forward model matches peaks at 30 ppm and
  was not re-probed.

**Simulated natural products for the inverse model** (preregistered in `docs/history/v12-plan.md`).
`casmi.forward.simulate` uses fwd-v2, conditioned as `enveda-180`, with (adduct, CE) drawn from
`enveda-np-examples`. It writes 3 spectra (median 22 peaks) for each of 282k COCONUT/LOTUS structures of mass
150–1200 that have a decoy formula and are neither trained corpus nor validation structures. That takes about
2 minutes on the GPU (12281). The simulated spectra score 0.49 mean entropy similarity to real validation
spectra (`--real`, 12277), against about 0.75 between real enveda-180 spectra of the same compound.
- **Runs.** Control `v12_inv_ctl` (12284/12287) uses the v3_frag recipe with `e180_share` 0.3. The treatment
  draws simulated structures with the freed e180 budget (`sim_share` 0.44), with equal steps (7,182) and lib
  `fwd-sim`, which is exempt from lib dropout.
- **Leak found after the run.** The first treatment (`v12_inv_sim_c3leak`, 12285) also simulated the eval
  queries' C3 truths: 653 keys. The eval removes C3 truths from every database, so on the test nothing would
  simulate them. `select_structures` now drops every C3 query key (sim v2, 12316–12318).
- **In-training readout at step 7182** (raw weights, spectra as their own library):

| | np_mrr | pub_mrr | val_mrr | val_hard_mrr |
|---|---|---|---|---|
| control | 0.158 | 0.301 | 0.741 | 0.652 |
| treatment, C3 leak | 0.154 | 0.343 | 0.764 | 0.672 |

- **By class, spectra conditioned as test spectra** (`data/tmp/v12/inv/cls`, last.pt, 90 % paired query
  bootstrap), treatment minus control:

| | C1 (truth never simulated) | C2 (truth simulated) | C3 (truth leaked) |
|---|---|---|---|
| np | +0.077 [+0.006, +0.162], n 16 | **−0.082 [−0.155, −0.010]**, n 46 | +0.056 [−0.016, +0.136], n 33 |
| pub | +0.062 [+0.005, +0.122], n 71 | **+0.046 [+0.012, +0.082]**, n 235 | +0.014 [−0.039, +0.068], n 94 |

- **Reading.** The pub gain is general: it shows up in C1, whose truths were never simulated. It is not the
  leak, which moved C3 by an insignificant amount. On the np pool the treatment fails the preregistered gate
  (np_mrr ≥ +0.02). np C2 loses even though its truths have simulated spectra. One candidate mechanism is that
  the truths' same-formula database decoys also got simulated spectra, so the model learns simulation-shaped
  evidence for them, which competes with real timsTOF spectra. Another is that at 0.49 similarity the
  simulations teach the forward model's own timsTOF errors. With n 46 the np C2 cell is borderline.
- **C3-clean treatment** (`v12_inv_sim2`, sim v2, 12316–12318, 12323). In-training at step 7182: np_mrr 0.169
  (control 0.158, +0.011), pub_mrr 0.330 (+0.029), val_mrr 0.768 (+0.027), val_hard_mrr 0.679 (+0.027). By
  class, test conditioning, against control:

| | C1 | C2 | C3 |
|---|---|---|---|
| np | +0.015 [−0.020, +0.048] | −0.051 [−0.125, +0.021] | **+0.091 [+0.010, +0.184]** |
| pub | **+0.083 [+0.026, +0.146]** | +0.031 [−0.004, +0.067] | +0.008 [−0.043, +0.059] |

- **Verdict: fails the preregistered gate** (np_mrr +0.011 < +0.02). With the leak removed, np C3 gains
  genuinely: these truths were never simulated, so the effect is the regime, not the answer. np C2 still leans
  negative. The inverse model passes about 5–10 % of a gain through to stage 2 (fold release: +0.27 inverse,
  +0.017 stage 2), so the expected stage-2 effect is about +0.001 to +0.003, not worth the 1.5 GPU-hour
  full-chain rescore. Closed. Simulation would need sim-pretraining followed by real-only fine-tuning, gated
  on np C2, and a forward model whose timsTOF fidelity is better than 0.49.
- **In-training query eval, now about 3 s.** `JointScorer` (`casmi.inverse.score`) prepares everything that
  does not depend on the weights once: cross peaks, annotations and blocks, collated once and replayed from
  disk (`casmi.evalcache.Replay`). Its tower and cross-head calls are compiled once with static shapes.
  `QueryEval` (`casmi.inverse.train`) keeps a scorer per list. On np + pub (50k candidates, 256 MiB molecule
  cache): preparation 3.4 s, first call 13.7 s (compile and collate), later calls 3.3–4.6 s, where each
  per-epoch eval used to take about 3 minutes. Replays reproduce the first call exactly. Against the old
  eager path, the mean |diff| is 6e-3 on scores of scale 10–35 (bf16 blocking). Evals are back to every epoch.
- Operational notes: the first control OOMed in its first in-training eval (12278; fixed with a 256 MiB molecule
  cache there). The first treatment hit a NameError from that fix (12283). Both runs evaluated only at the end
  (`eval_every_epochs` 7) to save the then 3 minutes per eval; with `JointScorer`, evals run every epoch.

**Nested readout → stage 2** (bias report item 1; `casmi.studies.nested_audit`, 12263–12273,
`data/tmp/v12/nested/`). Each outer fold's training queries get readout features from readouts that never saw
that fold. A fold-g query's readout trains on the folds outside {f, g}. Stage 2 is W1's recipe through the
unchanged `fit_oof`.

| arm | headline (obscurity 1, default mix) | difference |
|---|---|---|
| production `ranked_v3frag_g_s2` | 0.5415 | |
| standard, recomputed | 0.5410 | −0.0004 [−0.0039, +0.0030] vs production |
| nested | 0.5418 | +0.0008 [−0.0037, +0.0051] vs standard |

- The standard arm reproduces production: the same readout fold sizes, `a` values and OOF MRR, with features
  equal to within 1.8e-4 (GPU `index_add_`).
- Over the mix_sweep grid, nested is never significantly worse. It leads slightly at obscurity 0 (+0.006);
  removing a leak cannot raise the score, so that lead is fit variance.
- **The readout's stacking leak does not inflate the headline.**
- Not nested, and remaining residuals: stage-1 OOF → guided references → pool; the shortlist; query weights
  computed over all folds; and design selection on the eval.

**Track A: np release in the forward model; the offline gain does not transfer** (`data/tmp/v12/fwdnp/`,
`data/tmp/v12/transfer/`). Five fold models `v2_npf{0..4}` were trained (np folds other than k released, boost
20, culled at 5.8–7.0k steps). Each np query is scored by the model that held it out, and pub by `v2_npf0`.
Within-shortlist OOF weighted MRR:

| | fwd-v2 | np release |
|---|---|---|
| np readout (248) | 0.321 | **0.426** |
| np `fwd_ll` | 0.245 | 0.299 |
| pub readout (1339) | 0.369 | 0.346 |
| pub `fwd_ll` | 0.329 | 0.315 |

- **The np gain is analog transfer.** Unweighted readout gain by the truth's nearest released np structure
  (Morgan Tanimoto): < 0.4 +0.013 (114), 0.4–0.6 +0.032, 0.6–0.8 +0.078, ≥ 0.8 +0.126 (26).
- **Retracted (2026-10-10): the "test" rows below are the visible placeholder test,** i.e. 400 enveda-180
  training structures (`kaggle/kernel/casmi_submit.py` `is_placeholder`; `docs/DESIGN.md`), not the hidden test.
  The eval's own e180 queries give 0.415. The hidden test's analog density is unknown and cannot be measured
  locally (`data/tmp/v12/shift/report.txt`). If the hidden test and the np examples are a random split of one
  Enveda collection, np leave-one-out (nearest-neighbour Tanimoto median 0.437) is the right stand-in and the
  np-fold eval (0.432) is not optimistic. Kept for the record: per molecule, the max entropy similarity of its spectra to np-example
  spectra (fragments below precursor − 1.6, 0.01 Da):

  | | median | ≥ 0.5 | ≥ 0.7 |
  |---|---|---|---|
  | held-out np query → other folds (200) | 0.589 | 69 % | 30 % |
  | test molecule → all 250 np examples | 0.380 | 21 % | 3 % |
  | test molecule → other test molecules | 0.489 | 47 % | 10 % |

- (Void with the above.) Reweighted to the placeholder's distribution of that similarity, the np readout gain is −0.008 [−0.050, +0.036]
  (unweighted +0.042; ESS 111). The `fwd_ll` gain is +0.012 [−0.038, +0.063]. Queries with no close analog
  (similarity < 0.3, n 20) lose −0.115.
- ~~This explains the np-release record.~~ Unsupported (placeholder). `npv_s2` gained +0.017 offline and scored
  0.442 against 0.466 on the leaderboard; that drop stands, its cause is unknown.
- **Stage 2** (W1's bag recipe with the np-release forward evidence; 8 jittered fits paired with W1's bag; the
  control refit of W1's fit 0 with today's code reproduces 0.5415 exactly).
  - Headline at the old mix: 0.5518 against W1's 0.5406 (+0.011). Single-fit sd 0.0038.
  - The gain is all C3: at obscurity 1 and non-NP share 0.22 it is −0.012 at C3 0.10, +0.009 at C3 0.39 and
    +0.024 at C3 0.60.
  - **Posterior judge: −0.000 [−0.017, +0.016], P > 0 0.49.** That fails the +0.008 bar even before the
    transfer correction, which only lowers it. **Closed.**
- ~~Rule: judge np-trained interventions on np queries reweighted to the test's analog distribution.~~ Withdrawn
  with the placeholder finding; arms are judged by the unweighted posterior judge.

**Track D: stage 2 trained on the refit composition** (`data/tmp/v12/fwdnp/`, RUN=mixD, judge 12353). W1's bag
with `--class-mix C1=0.2 C2=0.61 C3=0.19 --non-np-share 0.28`; the control refit of W1's fit 0 reproduced 0.5415
exactly. Headline at the old mix 0.524 (8-fit mean; W1 0.541). Posterior judge vs W1's bag: +0.002 [−0.013,
+0.015], P > 0 0.60. Predicted +0.005 to +0.010, adopt at ≥ +0.008: not adopted. The training mix moves score
between C2 and C3 at close to an even rate under the posterior.

**Track C': transductive analogs** (`casmi.transductive`, `data/tmp/v12/tana/`, 12360–12365). Each query's
other same-fold queries, pseudo-labelled by W1's OOF top 1 (softmax p1 at T 0.7; non-NP labels for 22 %), act as
an analog library (entropy similarity as in `test_internal_maxsim`); five `tana_*` features join W1's stage 2.
Pairs where B's library analogs hold A's truth were excluded (553), else B's pseudo-label could have seen A's
truth. Leak checks clean; pseudo-label precision tracks confidence (0.13 at p1 ≤ 0.2 to 0.83 above 0.8).
- Headline 0.5402 vs 0.5406, −0.0004 [−0.0048, +0.0035]. Posterior judge −0.001 [−0.005, +0.002], P > 0 0.25.
  Reweighted to the placeholder's analog similarity (void, see Track A): np +0.003 [−0.007, +0.012] (ESS 60), pub −0.000. Not adopted.
- Mechanism: the most spectrally similar other query is rarely a structural analog even with true labels (mean
  truth-truth Tanimoto 0.13–0.19; ≥ 0.6 in 0–7 % of pairs; pub at similarity > 0.7 the exception, 64 queries).
  (The "test internal similarity" that motivated it was the placeholder's, i.e. e180's.)
- Side finding: by design (`casmi.analogs.main`, leave-one-out) other eval queries' C2/C3 truths stay in the eval
  analog library (2,780 analog hits on withheld-class molecules), so W1's `ana_*` features see the eval's
  congener series. Whether that is optimistic depends on the hidden test's analog density, which is unknown.

**Track B E0: in-sample readout ceiling** (`data/tmp/v12/fwd/e0.py`, 12342). The listwise readout fit and scored
in sample on fwd-v2's frozen per-peak densities: hidden 32 / 20 epochs gives readout np 0.335, pub 0.369; hidden
256 / 60 epochs np 0.327, pub 0.370 (OOF 0.321 / 0.369). Even memorising, the readout cannot rank better: the
densities hold no more ranking information. Track B (a readout or ranking head over the same forward
features) is closed; any forward gain has to change the densities themselves.

**Track B E1: predicted-but-unobserved ions, a scoring rule over fwd-v2's item distribution** (`--match` in
`casmi.forward.score`, `ForwardModel.match_scores`; `data/tmp/v12/halluc/`, 12496–12517). E0's readout saw only the
densities at observed peaks; this reads what it never saw, the item mass placed where no kept peak is. Per
candidate, the mean over its spectra of `fwd_matched` (the item distribution's mass within tolerance of a kept
peak) and `fwd_entsim` (entropy similarity of the observed peak weights and the predicted spectrum, each item split
equally over the peaks it reaches, each unreached item a peak of its own). No training; the rescore reproduces
`fwd_ll` (p99 |Δ| 0.033).
- Isomer-set RR@25 (np/pub, truth shortlisted): `fwd_entsim` beats `fwd_ll` in every class and roughly matches the
  readout (np C1 0.42 vs readout 0.39 and fwd_ll 0.26; pub C3 0.34 vs 0.37 and 0.32). `fwd_matched` alone is weak
  (0.10–0.20) but the least redundant (within-isomer-set correlation with `fwd_ll` 0.59; entsim 0.74, readout
  0.875). Where W1 and `fwd_ll` both prefer a wrong isomer (449 truths), `fwd_matched` prefers the truth in 17–49 %
  by class, the readout in 0–17 %.
- Stage 2 (W1's bag plus both features, 8 jittered fits): `fwd_entsim_gap` and `_pct` become the first and third
  features by gain (31 % of gain together), displacing `fwd_ll`'s. Headline 0.5394 vs 0.5406, −0.0012 [−0.0075,
  +0.0046]. **Posterior judge +0.000 [−0.005, +0.005], P > 0 0.52. Not adopted.**
- Reading: stage 2 reorganises around the entropy similarity but gains nothing. What fwd-v2 says about isomers
  is the same whether read as likelihood, per-peak readout or a spectrum-level similarity with the unobserved
  ions; and E0 had already shown the per-peak readout cannot be improved on. The limit is the item distribution
  itself. Scoring rules over fwd-v2 are closed; a forward gain needs a model that ranks isomers better
  (Q3 items 2 and 4 in `docs/papers/README.md`).
- **Revised reading (same day): not "the same information".** Single fits paired (W1 fit 0 against the arm's fit
  0, both un-jittered; `data/tmp/v12/halluc/churn/`): the features change top 1 in 3–20 % of queries per cell,
  against 0–5 % between two jitter draws. First places 41 won / 31 lost (noise 14 / 12); summed RR +35.6 / −26.9
  (noise +11.1 / −11.9). The evidence changes decisions; stage 2 cannot tell when to trust it. By kept peaks per
  spectrum, helped/hurt is 56/69, 44/52, 52/55 and **77/37** (quartile medians 10, 31, 70, 128 peaks): it helps
  on rich spectra. Hypothesis: there `fwd_ll` (unbounded per peak) is dragged down by many small peaks the
  model cannot explain, which the bounded entropy similarity shrugs off. Stage 2 has no feature describing the
  spectrum, so it cannot condition on this.

**Plan E2: when to trust which forward score, then build it into the model** (2026-10-09).
1. Mechanism (running: `decomp.py` on a rescore with per-peak predicted mass; a subagent on the per-peak
   densities). Separate the unobserved-ion penalty from robustness to unexplained observed peaks: entropy
   similarity with unobserved ions removed, cross-entropy at several floors, and `fwd_ll` bounded per peak.
2. Stage-2 context (CPU, about 1 h): per-query features of the spectrum (kept peaks per spectrum, number of
   spectra, entropy of the peak weights, top-peak share). Arms: W1 + context, and W1 + context + match
   features (+ the best bounded variant from step 1), 8 fits each, posterior judge against W1. Adopt at
   ≥ +0.008.
3. ~~If robustness is the mechanism, replace the per-spectrum noise gate with a per-peak noise probability.~~
   Step 1's subagent (`data/tmp/v12/halluc/agent/`, isomer sets of 1,587 np/pub queries) answers most of it,
   and not as expected:
   - `fwd_ll` bounded per peak, sum T max(D, c) (D: density against uniform), climbs from 0.281 to 0.322 at
     c = +3 to +4 and falls past that (c +8: 0.174). That equals entropy similarity (0.318; difference +0.004
     [−0.008, +0.015]). Floors at the noise level (c −4, −2) change nothing: fwd-v2's gate already floors
     there (median noise share 24 %). The useful floor sits near the median reached density (+3.3), so the
     gain comes from ignoring weakly reached peaks, not from unexplained noise peaks.
   - Where entropy similarity is right and `fwd_ll` wrong (4,714 pairs), the truth puts more of its mass on
     observed peaks (matched +0.065, higher in 88 %) but reaches about 5.5 fewer faint observed peaks; 90 % of
     its `fwd_ll` deficit is peaks only the isomer reaches. The single worst peak does not predict it (AUC
     0.48). The likelihood rewards a candidate that spreads mass thinly over many peaks (forward KL is
     mass-covering); entropy similarity also charges for the spread (U).
   - Every scoring rule over fwd-v2's predictions lands at 0.32–0.34 (bounded 0.322, entsim 0.318, bounded +
     matched 0.329, readout 0.339). The readout reads sigmoid(D), which saturates like a high floor, so it
     already holds this robustness: likely why stage 2 gained nothing. c and λ were tuned on these queries.
   Model consequence: the hedging is what maximum likelihood on true pairs does under uncertainty, so a
   per-peak noise model would not remove it. Removing it needs training that sees wrong candidates, scored by a
   rule that charges for mass on unobserved ions. rank_comb's rank loss (2026-10-04) used `spec_ll`, the
   mass-covering score itself; the next forward run should rank with a two-sided score (an entropy-similarity
   or bounded-likelihood term) against same-formula shortlist isomers, keeping the likelihood as anchor.
4. The value-of-forward simulation (`sim/`, queued) sizes step 3: the headline gain per unit of isomer RR.

**E2 results (2026-10-10).**
- Step 2, stage-2 context (`data/tmp/v12/ctx/`, 8 fits each, posterior judge against W1's bag):
  - `ctx` (W1 + `spec_peaks`, `spec_n`, `spec_entropy`, `spec_top`): +0.000 [−0.002, +0.003], P > 0 0.58.
  - `full` (context + `fwd_matched`, `fwd_entsim`, `fwd_ll_b3` = sum T max(D, 3)): +0.001 [−0.004, +0.005],
    P > 0 0.59.
  - Not adopted. The rich-spectrum pattern (77 helped / 37 hurt) is not something stage 2 can learn to use
    from the spectrum's description.
- Step 4, value of a better forward score (`data/tmp/v12/halluc/sim/`): `fwd_entsim` with every truth row
  raised by delta within-isomer-set SDs; stage 2's un-jittered fit 0 (single-fit sd 0.0014; the match arm's fit 0
  is the reference, 0.5418). Isomer RR@25 is the unweighted mean over the six np/pub cells.

  | delta | isomer RR of the score | headline | vs reference |
  |---|---|---|---|
  | 0 | 0.325 | 0.5418 | – |
  | 0.01 | 0.344 | 0.5393 | −0.003 |
  | 0.02 | 0.362 | 0.5451 | +0.003 |
  | 0.04 | 0.395 | 0.5466 | +0.005 |
  | 0.08 | 0.468 | 0.5680 | +0.026 |
  | 0.5 | ≈ 0.79 | 0.7098 | +0.168 |
  | 2 | ≈ 0.96 | 0.8200 | +0.278 |

  - The exchange rate is convex. +0.07 isomer RR buys about +0.005, inside two single-fit SDs. The first clear
    gain needs about +0.14 (0.32 → 0.47) for +0.026.
  - The shift is independent of every other feature, so this is a best case per unit of RR. rank_comb's forward
    head gained +0.03–0.04 isomer MRR and stage 2 gave +0.005 (2026-10-04): what the curve predicts. Its
    "failure to transfer" was the expected size, not a puzzle.
  - Consequence: forward training is worth GPU time only with a credible path to about +0.15 isomer RR (from
    0.32 to about 0.47). Gains of a few hundredths, the size
    every scoring-rule and ranking-loss variant so far has produced, will not show on the headline.

**Plan E3: next steps re-ranked against the posterior loss budget (2026-10-10).** Forward scoring rules are closed
(E1, E2), and forward architecture is another session's line (fragment-conditioned pooling). The budget below puts
0.175 LB points in shortlisted-but-outranked C2/C3 truths and 0.041 in absent or cut C3. Z (0.296) is not
identified apart from C3. Ordered by budget times a credible gain per unit of compute:
1. **Analog evidence as an isomer discriminator** (C2/C3 outranked, CPU only). `ana_wmean` is the best single
   spectral component among isomers on np (0.40–0.44) but weak on pub (0.28), and its kernel (Morgan r2 bits,
   sim^4 mean over 25 analogs) was never tuned for within-formula contrast. Step 1 measures isomer RR over
   kernels × aggregations, including per-analog standardisation over the isomers
   (`data/tmp/v12/anakernel/kernel.py`). Gate: a mean gain of at least +0.10 over `ana_wmean` goes to a stage-2
   refit judged by the posterior judge. A smaller gain closes the kernel question. If it passes, step 2 is a
   learned analog scorer: a pairwise model over (candidate, analog, spectral similarity), trained on training
   queries and fitted out of fold.
   **Result, step 1 (2026-10-10; `kernel.log`, `oracle.log`): fails the gate, item closed.** Isomer RR@25 over
   1,587 np/pub queries, 8 kernels × 8 aggregations:

   | score | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 | mean |
   |---|---|---|---|---|---|---|---|
   | `ana_wmean` (Morgan r2 bits, sim^4) | 0.617 | 0.440 | 0.402 | 0.552 | 0.289 | 0.275 | 0.429 |
   | best: Morgan r3 counts, sim^4 | 0.761 | 0.458 | 0.396 | 0.578 | 0.272 | 0.289 | 0.459 |
   | oracle: best single analog, chosen knowing the truth | 0.906 | 0.617 | 0.570 | 0.705 | 0.435 | 0.468 | – |
   | mean single analog | 0.091 | 0.104 | 0.094 | 0.093 | 0.069 | 0.070 | – |

   - The best kernel's +0.030 comes from np C1. On C2/C3 it moves −0.017 to +0.018. Atom-pair, torsion, feature-
     Morgan, RDKit paths, max and best-analog aggregations are all worse. Standardising each analog over the isomers
     is the worst (0.11–0.39): it up-weights analogs that are equally close to every isomer, which is noise.
   - The ceiling is the library, not the kernel. On C2/C3, an oracle that picks the best analog after seeing the
     truth adds only +0.16–0.18. That is an upper bound inflated by taking a maximum over 25 noisy ranks. A learned
     "which analog to trust" scorer would recover a fraction of it, short of the +0.15 that E2 step 4 needs. Truths
     whose nearest analog has Tanimoto < 0.4 (29 % of C2/C3) get RR 0.04 from analogs: there is no relative to
     transfer from.
   - **Stage 2 anyway (compute-neutral, so it was tested despite the gate; `data/tmp/v12/ctx`, arms `ana3`/`ana3m`).**
     `ana3`: W1's stage 2 with the r3-count analog features (`anakernel/ana3.py`) replacing `analogs_k`.
     `ana3m`: the same, plus `fwd_matched`/`fwd_entsim`. 8 jittered fits each:

     | arm | fits (min–max) | bag | vs W1 bag (validation) | posterior judge, with query noise |
     |---|---|---|---|---|
     | W1 | ≈ 0.5404 mean, fit 0 0.5415 | 0.5406 | – | – |
     | ana3 | 0.5434–0.5504 | 0.5508 | +0.010 [−0.002, +0.024], p 0.90 | +0.003 [−0.003, +0.011], P 0.78 |
     | ana3m | 0.5409–0.5493 | 0.5418 | +0.001 [−0.007, +0.009] | −0.001 [−0.007, +0.005], P 0.38 |

     - **ana3's gain is one query.** Weighted per-query contributions: qid 2432 (np C3, weight 0.0115) moves from
       rank 4 to rank 1 and gives +0.0086 of the +0.0102. The top 5 queries give 98 %. Without 2432 the gain is
       +0.0016. Unweighted, ana3 loses on np C2 (−0.018, 6 up / 10 down) and np C3 (−0.007, 13 / 15). All 8 fits
       beating W1's does not help: they share the queries, so the same heavily weighted query flips in each.
     - ana3m's bag (0.5418) sits below its own mean fit (≈ 0.5450). Averaging raw lambdarank scores lets one fit's
       scale dominate (the bag fell 0.0052 when fit 3 entered). W1's bag does not show this, but it is a reason to
       read single fits as well as the bag.
     - **Verdict: a tie.** Not adopted on its own. It could ride along in a submission that changes stage 2 for
       another reason, as a coin flip with a positive lean, not as a gain.
2. **Moves from W1's own top candidates** (C3 absent). Guided generation seeds from an older ranker's candidates.
   Repair reach bounds moves from W1's top 10 at about +0.015. CPU chain; the cost is kernel time.
   **Demoted after a check (2026-10-10, no run).** For mass-preserving moves, guided generation already seeds from
   the stage-1 top 5: the move window is the query's own mass window, and each database reference is its own most
   similar seed (Tanimoto 1). The 17 absent pub C3 truths at edit distance 1 (`data/tmp/v12/reach/report_extra.txt`)
   are mostly synthetic positional isomers, such as chloro, amino and ring-position moves, outside the NP move
   vocabulary. So the +0.015 ceiling is almost all pub C3, a class that an NP-focused test barely holds. The one
   real gap is moves of generated references, which are not in the database window. That is a two-step chain,
   inside the same small ceiling. Not pursued.
3. **Forward model:** only for a credible step change of about +0.15 isomer RR (E2 step 4), not for variants.

**Test-vs-eval shift and a posterior loss budget** (`data/tmp/v12/shift/report.txt`). No local test exists (see the
Track A retraction), so np stood in for the test's source. Cross-fitted np-vs-pub classifiers reach AUC 0.64
(neutral features) to 0.92 (with popularity, W1 confidence, spectral shape); the top separators are truth
popularity and the instrument. Reweighting pub to look like np does not fit the LB better: log evidence 39.2
unweighted, 39.3–39.9 neutral, 36.5–38.0 with popularity or confidence; rank correlation over the pipeline
systems 0.81 vs 0.76–0.81. Every variant keeps the same residuals (W1 about 0.025 under its LB, npv_s2 about
0.025 over). No reweighting adopted.

W1's loss in LB points at the posterior-mean composition (obscurity-1 components; W1 0.453 there):

| Z | C2 rank 2–25 | C2 > 25 in shortlist | C2 cut/absent | C3 absent | C3 cut | C3 rank 2–25 | C3 > 25 | C1 | U |
|---|---|---|---|---|---|---|---|---|---|
| 0.296 | 0.077 | 0.037 | 0.004 | 0.036 | 0.005 | 0.039 | 0.022 | 0.022 | 0.009 |

Z and C3 have posterior correlation −0.91, so their split is not identified; Z is "found by no tested system",
not a ceiling. `lb_calibration`'s `query_weights` pools cell shares across pools: at obscurity 1 its C2
component is 95.6 % pub (C3 63 %), not half and half.

**W1's errors: formula is solved, isomers are not** (`casmi.studies.loss_budget errors`, `data/tmp/v12/budget/errors.log`;
headline weights, W1 0.5406). The truth's formula is the shortlist's top formula for 99 % (C1), 98 % (C2) and
100 % (C3) of shortlisted truths; within its formula the truth's RR is 0.85 / 0.71 / 0.36 among a median of
about 450 isomers. Of the 0.459 headline loss, 0.107 is absent truths (pub C3 0.102) and 0.016 cut; of the 0.337
lost to outranked truths, 0.325 goes to same-formula winners. Removing same-formula competitors above the truth
would gain +0.285 (C2 +0.107, C3 +0.155); removing more popular ones only +0.079 (C2 +0.020). The largest winner
band is structurally unlike the truth (Tanimoto < 0.4: 412 queries, loss 0.164, 90 % of their RR lost), so many
losses are not near-isomer subtleties.

**Which evidence separates the truth from its isomers?** (`data/tmp/v12/budget/evidence.py`, W1's guided shortlist,
np + pub, unweighted). The truth's RR@25 among its same-formula shortlist rows, per component alone vs W1:

| | W1 | joint_mean | inv_mean | fwd_ll | fwd_readout | ana_wmean | literature |
|---|---|---|---|---|---|---|---|
| np C2 (113) | 0.831 | 0.155 | 0.072 | 0.215 | 0.284 | 0.440 | 0.847 |
| pub C2 (769) | 0.765 | 0.260 | 0.195 | 0.283 | 0.330 | 0.289 | 0.391 |
| np C3 (95) | 0.459 | 0.094 | 0.071 | 0.191 | 0.295 | 0.402 | – |
| pub C3 (434) | 0.428 | 0.266 | 0.197 | 0.318 | 0.374 | 0.275 | – |

- No spectral model alone ranks the truth well among its isomers (RR 0.07–0.37 against about 450 isomers); W1's
  combination is far above every component, and for C2 most of it is popularity (literature alone 0.39–0.85).
  C3 has no popularity and sits at 0.43–0.46, barely above the best single spectral score (readout 0.30–0.37,
  analogs 0.40 on np).
- Where W1 ranks a same-formula isomer above the truth (728 queries; best-scored truth row vs top wrong row), each
  component alone prefers the truth in 27–50 % of them, and at least one spectral component does in 74–86 %:
  the components disagree, and no single one is reliably right. The winner is a database structure in 87–95 %.
- Reading: the binding limit is spectral isomer discrimination itself (single-model isomer RR about 0.2–0.37),
  not stage 2's combination (E0 and the stage-2 ties) or formula (solved). Gains need either a better or a more
  independent spectral scorer, or for C3, the truth generated at all (pub C3 23 % absent).

**Relabel audit** (`data/tmp/v12/relabel/audit.py`). `is_true` recomputed on the whole guided eval pool with today's
metric key: 8 rows disagree, all newly true, in 2 queries (pub C2 767 and 1711, whose truth rows date from the
pre-stereo-free key); no truth lost and no C3 truth newly present. Negligible (0.1 % of pub C2); labels kept.

**Repair reach: how close are the truths we never generate?** (`casmi.studies.repair_reach`, `data/tmp/v12/reach/`).
Against W1's top 20 non-truth candidates (Morgan r2 Tanimoto; shortest path in the `EDITS` vocabulary, meeting in
the middle; RDKit MCS change counts). Only pub C3 has a real missing share: 23.4 % (137 of 585; np C3 1 %, pub C2
1.2 %, others 0).
- Missing pub C3: the formula is right on the top-1 candidate 90 % of the time; median Tanimoto 0.43 to the top 1
  and 0.64 to the nearest of the top 20. Edit-vocabulary distance 1 for 12.4 % (all moves, from a top-11
  candidate, median rank 3), 2 for 6.6 %, 3–4 for 4.4 %. MCS distance ≤ 4 atom/bond changes for 42 %; two thirds of
  those need operations outside the vocabulary (halogen moves, rewiring an attachment, ring-position isomers, sugar
  ring forms).
- Lost C3 (generated, ranked > 25; n = 92) are closer still (edit distance ≤ 2 for 63 %), so ranking, not
  generation, is the larger C3 loss.
- Upper bounds on the test (unreachable share 0.30 × eval reach × 0.41, pub C3's MRR when present): moves from W1's
  top 10 ≈ +0.015, vocabulary up to 2 edits ≈ +0.023, generic 1–2 mapped edits ≤ +0.05. Eval's missing truths are
  database structures with close relatives held out; the test's unreachable share also holds truly novel ones, so
  these are optimistic.
- Guided generation already applies the moves, but only to database seeds chosen by an older ranker, never to W1's
  own top candidates.
- **Broad isomerisation probe (2026-10-09, recorded 2026-10-22).** `data/tmp/v12/repair/probe.py`:
  `casmi.generate.isomers` (one `move:any`, `rewire:ring`, `shift:CC`, `move:oxo` or formula-neutral `EDITS` move,
  any span) on each of the top 10 of the same top-20 lists; hit = a product with the truth's key. Unweighted counts:
  - **62 of 138 absent C3 truths (45 %)**, against 12.4 % at `EDITS` distance 1. Its "2 of 8 absent C2" are qids
    767 and 1711, whose truths are in the pool under today's metric key (the relabel audit above); the truly absent
    C2 score 0 of 6. The hit seed is rank 1 for 38, rank 2–5 for 19, rank 6–10 for 7 (all 64 hits). By operation:
    `move:any` 41, `rewire:ring` 10, `EDITS` moves 12 (methyl 8), `shift:CC` 1.
  - **Cost.** Products per absent-C3 query: mean 2,972, median 1,449. The full np/pub round
    (`studies.repair_gate round`, `data/tmp/v12/repair/round.log`) wrote 5 of 7 parts (queries 0–1249 of 1,749)
    and stopped. It added about 770–920k new (query, key) per 250 queries, about 3,100 per query; nothing was scored.
  - **Read with care.** `isomers.py` was designed from these same eval misses (its docstring cites
    `repair_reach`), so 45 % is in-sample reach. The demotion's argument still applies: 137 of the 138 absent C3 are pub,
    a class an NP-focused test barely holds (whether these hits are synthetic positional isomers is not checked).
    Each hit sits among about 3,000 new same-formula rivals, while isomer discrimination is the binding limit, and
    C2 displacement is unmeasured.
  - **Reach against truth-free caps** (`data/tmp/p3_repair_20261022/`, `reach_cap.py`, `REPORT.md`; the 5 route parts
    cover 1,250 of 1,749 seeded np/pub queries, 0.73 of headline weight, 85 of 137 absent pub C3; no e180). With
    headline weights (`query_weights`), the reached absent truths carry 0.027 of headline mass for the full k10 round
    (34/85 pub C3, 3,255 products per query), 0.027 for the first 1,000 products per query in seed-rank order, 0.024
    for the first 250, and 0.018 for the top-1 seed alone (300 per query). That mass is the gain if every reached
    truth ranked 1. Times pub C3's MRR when present (0.32–0.41), scaled to all queries: about +0.012–0.015 headline
    (inferred), the earlier bound, not more. The grid was fixed before truth was read. Picking a cap from it is eval
    selection.
  - P3 (integrated plan) is the test, with the count-matched old-seed control before any GPU scoring.

**Same-formula losses: representation or intensity?** (`casmi.studies.isomer_peaks`, `data/tmp/v12/isomer/`). The
analysis covers W1's lost same-formula pairs (truth T vs winner R, 719 np + pub) and won pairs as a control
(838). Each peak is classed by whether fwd-v2's own items (`item_table`/`match_peaks`, same tolerance) can
reach it from T, from R, or from both. The matcher reproduces the model's reach on 100 % of peaks.

| | lost | won |
|---|---|---|
| weighted mass explained by both with identical ion formulas | 69.7 % | 76.2 % |
| T-only / R-only mass | 0.7 % / 1.4 % | 0.6 % / 0.7 % |
| neither | 26.9 % | 21.1 % |
| pairs with < 5 % non-identical mass | 80 % | 86 % |
| `fwd_ll` prefers T | 38.5 % | 61.1 % |

- **Isomers share formula-level support in wins and losses alike.** The forward model separates them through
  densities on shared peaks, and losses are a density failure there. Drivers of the losses: shared-peak density
  38 %, the noise gate 13 %, minor R-only H-shift peaks 10 %. In 38.5 % the forward model already prefers the
  truth, and stage 2's other evidence overrides it.
- **Consequences.**
  - Richer formula-level ion chemistry (`docs/shared-actions-plan.md` P2) would rarely add discriminating
    support; the untested part is structure-specific ions in the unexplained 21–27 % of mass.
  - The lever is how structure maps to intensity in the test regime (Track A's mechanism), plus calibration of
    H-shift items and the noise gate.

**LB calibration refit with W0 and W1** (`casmi.studies.lb_calibration`, 14 LB scores including pnov 0.074 and
g_bag8 0.484; `data/tmp/v12/judge_check.log`). Posterior mean (5/50/95 %):

| C1 | C1n | C2 | C2n | U | C3 | Z | obscurity |
|---|---|---|---|---|---|---|---|
| 0.131 (0/0.15/0.25) | 0.009 | 0.275 (0.10/0.25/0.45) | 0.098 | 0.055 | **0.136 (0.05/0.15/0.25)** | **0.296 (0.15/0.30/0.40)** | 0.89 |

- Generation-reachable C3 is about a third of the 0.39 the headline assumes. About 30 % of the test is
  unreachable by any of our systems (Z). Over reachable mass the mix is about C1 0.20, C2 family 0.61, C3 0.19,
  and the non-member share is about 0.28 (headline 0.22).
- The fit is not perfect. npv_s2 scored 0.442 on the LB, yet the posterior predicts it +0.010 over W1
  (0.484). The `--model-sd` 0.02 absorbs differences of that size, so posterior predictions below about
  ±0.01 are within model error.

**Posterior judge** (`casmi.studies.arm_rr`, `lb_calibration --boot`, `data/tmp/v12/judge.sh`). Any ranked
table becomes per-query expected RRs (`<arm>` and `<arm>_clr`). Its predicted hidden score and its
paired difference to a reference are then averaged over the posterior. With `--boot`, every draw also
resamples the eval queries within (pool, class) cells, shared across systems. Checks:
- W1's bag reproduces the stored `g_bag8` RRs exactly.
- W1's single fit vs its bag: +0.000 [−0.002, +0.002].
- env-prior novel bag vs W1: +0.002 [−0.003, +0.006], P > 0 0.71.

Paired effects of about 0.004 resolve. This judge decides Tracks A and D (`docs/history/v12-plan.md`).

