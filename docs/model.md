# The model of the problem (living)

Read this first. It is the project's single model of what the hidden board is, where its points are lost, what
mechanisms are settled, what is closed and what is open. It replaces re-deriving those from 580 records.

## 0. How to use and update this file

- **Edit in place.** When a finding lands, change the claim where it lives, date it (`2026-MM-DD`), cite the
  record, and strike or rewrite the old claim with `superseded YYYY-MM-DD by <record>`. Do not append a new section
  that contradicts an old one. Keep the old number in the supersession note so the history stays auditable.
- **Every claim carries a tag and a source.**
  - **(M) measured**: a number read from a record, a probe or a file whose method is stated there.
  - **(R) relayed**: stated in a handoff, brief or inbox note (`data/tmp/handoff_20261121/...`) but not (yet) in a
    record under `docs/experiments/`, or a record quoting another line's read without the artifact.
  - **(I) interpretation**: an inference from (M)/(R) claims. Treat it as a hypothesis with the stated support.
- **Citation shorthand.** `x:STEM` means `docs/experiments/<STEM>.md`. Other paths are repo-relative.
  `HO/` means `data/tmp/handoff_20261121/`. `A2/` means `data/tmp/astra2/`. `BUDGET` means
  `data/tmp/budget_20261121/BUDGET.md`. `AUDIT` means `data/tmp/shortcut_audit/REPORT.md`. `LOST25` means
  `data/tmp/lead_20261121/lost25/REPORT.md`.
- **Search.** `.venv/bin/python -m casmi.records find TERM... [--topic TAG]` indexes this file (it matches
  `docs/*.md` in `NOTES`, `src/casmi/lab/records.py:65`). Headings use the record topic words (domain-token,
  spectrum-density, catalogue-prior, popularity, shortcut-leakage, dev-panels, decision-layer-2q, ranker-gbdt,
  neural-ranker, generation, omni, np-chemistry, inverse, library-matching, formula, metric-key, c3-absent-truth,
  board-probes, kaggle-serving, compute-infra) so `find` and `grep` land on the right subsection.
- **Vocabulary.** Metric: MRR@25 on the stereo-free, tautomer-canonical InChIKey first block (`metric_key`).
  Classes: **C1** truth has its own reference spectrum in our libraries; **C2** truth is in the catalogue without a
  reference; **C3** truth is absent from the catalogue. Eval C3 is a *simulated deletion* of the truth's catalogue
  rows (`src/casmi/core/eval/candidates.py:236`). Populations: **np** (enveda-np-examples, 250 queries), **pub**
  (public libraries), **e180** (Enveda-180). `boardw` / `board14w` are the dev weightings that pick releases
  (x:2026-11-21_ranker_selection-among-guard-passers-on-boardw-amendment). `+2q` is late fusion of the c2 writer's
  likelihood q at weight 2. Releases: `.510` = W1 + c2 weight 2 + c2 writer inserts (58583159); `S2o-nbL` = v5
  bundle; `e-m1:mk@300` = the current release candidate (LightGBM stage 2, mean-1 weights, 300 rounds, metric-key
  self-match fix).
- Written 2026-11-22 from the index of 580 records and the documents listed in each section. Where two sources
  disagree and neither is clearly better, both are shown and the disagreement is listed in
  [Unresolved contradictions](#unresolved-contradictions-between-sources).

### 0.1 Board history (public LB)

Competition `enveda-CASMI26-molecule-id-mass-spectra`; public board is 133 molecules (BUDGET). Scores are from the
Kaggle CLI (`kaggle competitions submissions`, read 2026-11-22 23:30 UTC); offline and predicted numbers are from
the submission description or the cited record. All (M) unless marked.

| date | submission | release / probe | offline (dev) | registered prediction | public |
|---|---|---|---|---|---|
| 10-02 | 56762350 | prior only | | | .121 |
| 10-02 | 56778564 | v2 inverse 7ep | .545 | | .322 |
| 10-02 | 56781016 | v2 baseline | .518 | | .320 |
| 10-02 | 56781841 | NP-first + popularity | .213 | | .173 |
| 10-02 | 56783125 | k_np22 | .422 | | .351 |
| 10-03 | 56784267 | e7fix-k | .392 | | .355 |
| 10-03 | 56784280 | NP members last (probe) | | | .010 |
| 10-03 | 56789049 | joint_x2_hn | | calibrated .370 | .381 |
| 10-04 | 56816780 | v3frag_s2 | .5164 | calibrated .420 | .465 |
| 10-04 | 56828469 | jepa | .5041 | | .451 |
| 10-05 | 56848339 | s2_readout | .5217 | | .458 |
| 10-07 | 56897735 | v3frag_npv_s2 | | | .454 (Kaggle listed .442 on 10-07 and .454 by 11-09: a rescore; x:2026-10-07_legacy_operational-run-and-submission-audit) |
| 10-08 | 56924226 | v6n | | | blank score; description: "failed on the hidden rerun (likely placeholder check)" |
| 10-08 | 56964234 | v6n resubmit | +.0052 vs base (A2/EVAL.md) | | .434 |
| 10-08 | 56972319 | **W1 guided** | .5415 | .467 | **.484** |
| 10-08 | 56972386 | W0 novel-first (probe) | | .135 [.03,.26] | .074 |
| 11-08 | 58121517 | P6 | +.0353 vs base | | .408 |
| 11-09 | 58151191 | A3 | +.0183 vs base | ~.49 | .455 |
| 11-09 | 58154022 | unbound (no model binding, A2/releases.md) | | | .455 |
| 11-09 | 58169834 | | | | ERROR |
| 11-10 | 58180352 | known-first (probe on W1) | | .469 [.455,.485] | .474 |
| 11-10 | 58180353 | PubChem-only last (probe) | | .38 | .426 |
| 11-11 | 58221689 | unbound (A2/releases.md) | | | .432 |
| 11-12 | 58262076 | P-A: W1 top-1 only (probe) | | .39-.41 | .417 |
| 11-12 | 58262078 | P-B: W1 ranks 26-50 (probe) | | .004-.009 | .012 |
| 11-18 | 58492694 | **W1 + c2 fusion** (+2q) | +.0365 judge | | **.498** |
| 11-18 | 58526901 | tail probe | | ~.010 | .018 |
| 11-19 | 58583159 | **W1 + c2 + writer inserts = ".510"** | inserts +.006 | +.017 [+.003,+.05] vs .498; transport .515 [.501,.548] | **.510** |
| 11-21 | 58641629 | rows_not_pubchem (probe) | | eval-like .12-.17; a .1-.2 → .035-.07 | .063 |
| 11-21 | 58645536 | np_head (probe) | | .40 [.32,.48] | .390 |
| 11-21 | 58690149 | floor probe (.5% min-intensity mask) | | .097 [.028,.189] at no added floor | .003 |
| 11-22 | 58699964 | rows_library (probe) | | .148/.171/.199 for hidden C1 .16/.20/.25 | .157 |
| 11-22 | (Kaggle run) | v5 = S2o-nbL | +.0239 (posterior mix) | .516 [.49,.55] | failed on Kaggle (torch 2.10 lacks `recompile_limit`, ~10,600 s; x:2026-11-22_kaggle_v5-s-failure-on-kaggle-the-restaged-bundle-and-a-pre) |
| 11-22 | (Kaggle run) | v6 | | | ERROR after ~69 min, `KeyError g_bond` (R, HO/lead-notes-for-successors.md) |
| 11-22 | 58747217 | e-m1:mk@300 release, casmi-w1-writer v7 (T4 3.91 h) | +.03744 vs e-inc (A2/EVAL.md:52); +.037 [+.022,+.055] own recipe (R, HO/lead-notes) | .52 [.50,.54] (R, HO/lead-notes); the .518 (.503-.535) in x:2026-11-21_ranker_the-release-rung-for-e-m1-read is for the stack *without* mk (boardw +.0317); submitted with .518 [.503,.535] | failed the scoring rerun: unhandled error on the hidden set, no score (fix and stress suite: x:2026-11-22_kaggle_the-e-m1-mk-300-release-on-the-lean-path-and-its) |
| 11-22 | 58756070 | probe B: v7 with inverse and omni served as qtof (casmi-arm-tok-qtof-full v1, T4 3.6 h; top-1 differs from v7 on 39/400) | omni-forced qtof +.021 [+.004,+.039] board mix (23080) | B − v7 +.006 [−.004,+.016] (lead), +.008 [−.008,+.022] (kaggle) | failed the scoring rerun with v7's error (the writer's recompile limit; same code), no score |
| 11-22 | (Kaggle run) | probe C: v7 with omni npft all-r8 ema_1500 (casmi-arm-omni-npft) | enveda-s1 +.028 ± .016 | C − v7 +.006 [−.002,+.012] | v1 failed on omni's config validation (~2 T4-h, kernel deleted); fix (a), a patched-init copy, passed parity and its e2e receipt (ee5642bd); pushed as casmi-arm-omni-npft2 v1, then cancelled (kernel deleted after about 1.5 T4-h) once v7 failed its rerun (x:2026-11-22_kaggle_the-e-m1-mk-300-release-on-the-lean-path-and-its) |

**The best public score is .510 (58583159). There is no .518 on the board** (M, Kaggle CLI 2026-11-22). .518 is the
ranker's forecast for e-m1@300 without mk. `HO/LEAD-STATE.md` says "Public board .518"; that line is wrong.

The rows_library .157 read (58699964) is recorded in x:2026-11-20_kaggle_board-probes-for-the-hidden-population-cpu-only.

### 0.2 Offline versus board: how much offline overpredicts

- **Raw dev MRR overpredicts the board by .04-.22.** (M, table above) v2 .518 → .320, inverse .545 → .322,
  e7fix-k .392 → .355, NP-first .213 → .173, v3frag .5164 → .465, jepa .5041 → .451, s2_readout .5217 → .458,
  W1 .5415 → .484. Board/offline ratios run .59-.91: ~.6 for the 10-02 v2 runs, .88-.90 from v3frag (10-04)
  through W1.
- **Offline deltas transfer at a fraction, sometimes with the wrong sign.** (M, A2/EVAL.md) 5 of 8 near-W1
  releases had the right sign. P6 +.0353 offline → −.076 public; A3 +.0183 → −.029; v6n +.0052 → −.031; inserts
  boardw +.0014 / uniform +.0558 → public +.012; c2 fusion +.0365 judge → +.026 board in judge units
  (`docs/macro-bets-2026-11-20.md`). boardw RMS error .037. 25 of 36 comparisons sit below the
  minimum detectable effect (median boardw MDE .0204).
- **Transfer slope (board delta per offline delta) depends on the weighting and on whether probes are included.**
  (M, A2/EVAL.md) uniform .408 ± .287; boardw .121 ± .611 on near-W1 releases; boardw over all 13 releases
  .783 ± .244; 26 points incl. probes .680 ± .131. The often-quoted ".23" slope uses uniform dev plus probes
  (.234 ± .156). Adding the probes to boardw near-W1 gives −.762 ± .625. Most wide-range sign agreement "comes from
  comparing a deliberately weak probe or older system with a selected strong reference" (A2/EVAL.md:29). So for a
  near-W1 release the applicable slope is the near-W1 one (.121 ± .611), which says the board delta of a +.03 dev
  gain is essentially unknown (I).
- **Transport forecasts overpredicted every time.** (M, x:2026-11-20_legacy_transport-forecasts-for-public-insertion-58583159-completed)
  .510 vs central .515 [.501,.548]; below the Enveda-like (.591-.692) and public-like (.516-.577) intervals, inside
  NP-like and series-absent intervals; "all 51 earlier weights overpredicted".
- **Registered point predictions are roughly unbiased but noisy (about ±.03-.05).** (M arithmetic on the table
  above; I for the pattern) actual minus prediction: October calibrated joint_x2 +.011, v3frag +.045; W1 +.017,
  known-first +.005, pconly +.046, P-A +.017, P-B +.006, tail +.008, .510 −.005, A3 −.035, np_head −.010,
  rows_library −.014 (vs the C1 .20 point), rows_not_pubchem −.08 (vs eval-like) or +.01 (vs a-adjusted), W0 −.061,
  floor −.094. Probes split five above, five below; the probes that assumed eval-like populations (W0,
  rows_not_pubchem eval-like, floor) came in low.
- **Selection optimism** of picking the best of several dev arms: +.00294 (e-m1 rungs) and +.00321 (21 candidates);
  e-m1:mk@300 won only 33.4% of family resamples (M, A2/EVAL.md:52). Small next to the transfer error.
- **Implication (I).** For e-m1:mk@300 the dev gain net of optimism is ~+.034. At the boardw all-13 slope (.78) that
  is ~.537; at k .23-.5 (the ranker's chain) ~.518-.527; at the near-W1 slope (.12 ± .61) anything in roughly
  .49-.56. Do not quote any of these as a board score.

---

## 1. Board-gap model: where 1 − .510 goes

The board is .510, so .490 is lost. (The brief said 1 − .518; .518 is unscored.) Three decompositions exist. They
use the same probes but different priors; their disagreements are mostly about the absent share a and the C1 share.

### 1.1 Decomposition A: the loss budget by class (BUDGET, 2026-11-21) — best supported

(M for the fit outputs; the fit is a model, so shares are (I) with stated intervals.) Monte Carlo over class
parameters constrained by the board identity; one red team fixed nine issues (BUDGET §0 preamble).

| class | share | RR now (.510) | credit now | loss now (share × (1 − RR)) | plausible ceiling | headroom |
|---|---|---|---|---|---|---|
| C1 own reference | .22 [.12,.31] | .76 [.63,.89] | .16 | ~.053 | .93 | .032 [.007,.072] |
| C2 total | .55 [.38,.69] | .53 [.41,.72] | .29 | ~.26 | | **.084 [.037,.14]** |
| ↳ C2 listed in 25 | .35 [.24,.46] | .83 [.79,.87] | .29 | ~.060 | .90 | .023 [.004,.047] |
| ↳ C2 lost past 25 | .20 [.05,.31] | 0 | 0 | ~.20 | .33 [.19,.47] (unmeasured, bracketed) | .058 [.015,.11] |
| absent, reached | .11 [.05,.18] | .43 [.33,.53] | .048 | ~.063 | .80 | .039 [.017,.078] |
| absent, not reached | .06 [.01,.20] | 0 | 0 | ~.06 | .18 | .009 [.001,.037] |
| formula/adduct/input failure | .04 [.02,.06] | .10 | .003 | ~.036 | .40 | .010 [.003,.023] |
| total | | | ≈ .51 | ≈ .47 | | .19 [.14,.24] |

- The shares are medians of separate marginals and sum to .98, not 1, which is why the loss column totals ~.47
  rather than .49 (I).
- Absent share overall a = .19 [.09,.34]. Hard-zero mass (truth scores ~0) .34 [.27,.40].
- Probability each class holds the largest headroom: C2 .71, absent-reached .16, C1 .10, absent-not-reached .04
  (C2 .44-.82 across variants) (M, BUDGET §0).
- **The board deficit is truths lost outright, not demoted.** (M) P-A/W1 top-1/MRR ratio .862 (.417/.484) vs the
  refit's out-of-sample .869; an H1-shaped deficit would give ~.78, 2-3.5 SD away (BUDGET §0 conclusion 2).
- **C1 share rests on one anchor**, the October public library-only notebook (.151). Without it C1 = 0 [0,.19];
  with it .23 [.10,.34] (BUDGET §0.3, §2 refit table).
- Reachable board with these ceilings ≈ .70 [.65,.75]. .9 needs ceilings beyond anything measured (BUDGET §0.5).
- **Update 2026-11-22 (M):** rows_library scored .157. Registered map: .148 at C1 .16, .171 at .20, .199 at .25
  (with libonly .151). Interpolated hidden C1 ≈ .18 (I); probe SD .02-.03, so C1 in roughly .13-.22. The refit
  predicted .18 [.08,.27]; eval-like mixes .04-.12. The map assumes the libonly anchor holds (BUDGET:271-273), so it
  is **not an independent C1 anchor**; it does rule out the "anchor too high" case, which needed a reading of .12
  or below (BUDGET:274), and argues against the eval-like (low-C1) mixes.

### 1.2 Decomposition B: the hidden-population posterior (kaggle, 2026-11-21)

(M) x:2026-11-21_kaggle_the-np-head-read-and-the-hidden-population-s-joint, after np_head .390 and rows_not_pubchem
.063.
- e180-like share e = .14 [.078,.228]. So the board is mostly NP/pub-like, not Enveda-180-like.
- Absent share a: untied .273 [.122,.469] with RR_a .240 and present RR_p .615; tied a .202 [.128,.302] with
  RR_a .319, RR_p .558.
- Absent credit ≈ .063 (= .510 − .447; equal to the rows_not_pubchem score only by coincidence); present credit
  ≈ .447. Present-truth RR on the board .56-.62 vs eval .78-.89 (25-35%
  harder). Absent headroom .14-.21 — this is a − (absent credit), the absent mass not yet credited, i.e. a full-recovery
  ceiling, not BUDGET's share × (ceiling − now) (record lines 43, 58).

### 1.3 Decomposition C: the macro equations (docs/macro-2026-11-20.md)

(M for inputs, I for the fork)
- Two equations: a·k_a ≈ .1-.2 (from the W1 → .510 step, +.026 board, offline +.094 C3) and (1 − a)·P ≈ .44-.48.
- Known-first A1: gross a·RR_a ≈ .026 (.002-.05), giving a = .077 (eval C3) to .097 (C3 Tanimoto <.7), or ~.35
  if present ranking is eval-like (x:2026-11-20_legacy_macro-a1-known-first-simulated-like-for-like).
- Small-a branch: a .1-.2 with C2 ~.6 at RR ~.5. Large-a branch: a .35-.4.
- Native judge on .510 (macro §): C1 .859, C2 .709, C3 .345, all .591; perfect issued order .823; roster .911.
- H1 (154 catalogue-present CASMI 2022 standards, Orbitrap, half negative mode, C2-like): RR@25 .370 [.307,.432]
  (x:2026-11-20_legacy_exact-510-replay-on-catalogue-present-casmi-2022-h1) vs eval C2 .709 (native judge,
  docs/macro-2026-11-20.md:487) or .811 (BUDGET §1; A2/EVAL.md:36). Loss table: pool absent 0, stage-1 cut .058,
  in pool but not issued (ranks 26-500) .227, ranks 2-25 .345 (docs/macro-2026-11-20.md:163); 35 of 44 lost truths
  sit in the top 500. H1 is a lower bracket for cross-lab present ranking, not a board estimate (BUDGET §1).

### 1.4 Decomposition by population (e180-like / NP / pub-like)

- e180-like share .14 [.078,.228] (M, 1.2). PubChem-only present share .09 (.05-.14) from pconly-last .426 (M,
  BUDGET §1). Visible test molecules are Enveda-180 copies (R, BUDGET §1 "hidden RESULT"); the hidden set's
  acquisition is Bruker timsTOF, 1-16 scans (median 3), neutral mass 157-1,159, base peak ≥ 1,000 counts, peaks
  above precursor + 2 Da removed (R, A2/NOTEBOOKS.md, host spec).
- NP members: np_head (answers only where .510's head is COCONUT/LOTUS) .390 against .40 predicted for NP/pub-like
  and ≤ .02 Enveda-like (M, Kaggle description). NP members last .010 and np_prior .173 bound NP members at .30-.68
  of the board (M, BUDGET §1).
- Popular non-members ≤ .05 (prior-only .121) (M, BUDGET §1).
- The board keeps weak peaks (floor probe .003: almost no board query has every scan's weakest peak ≥ .5% of base)
  (M, Kaggle; R for the reading "dense like Enveda", HO/lead-notes-for-successors.md:86). .003 is below the
  registered interval at phi_floor 0 (.097 [.028,.189]), so the probe's model was wrong in kind, not just in level
  (I): the map assumed the W1-pub fraction of sparse queries; the board has almost none.
- **Interpretation (I):** the board is NP/pub-like chemistry acquired like Enveda (dense timsTOF). That is the
  combination our training data never contains (every training timsTOF spectrum is e180; section 2.1).

### 1.5 Which decomposition to believe

- **A (BUDGET) is the best supported** (I): it fits all 24 board scores with model error, reports intervals and
  robustness, and its two cross-checks since then (np_head .390 vs .40, rows_library .157 vs .18) landed inside its
  intervals. Its weakest number is C2-lost-past-25 recoverability (unmeasured; it drives the C2 headroom .05-.12).
- **B's absent share (.20-.27) is higher than A's (.19) but overlaps;** both exclude the macro large-a branch's
  point (.35-.4) at their centres but not at their tails.
- **Superseded:** the old "non-database share .43" in the ideas notepad (`docs/history/ideas-notepad-2026-11-23.md`) and "non-database share .3" are not supported:
  96% of e180 truths are PubChem-only rows in the 90.8M store and only 7 of 2,750 truths lack a formula group
  (M, x:2026-11-11_legacy_truth-membership-in-the-90-8m-store-by-source).
- **Dev versus cross-lab on where present truths are lost.** Compare like with like: the stage-1 cut loses ~0 on
  dev (LOST25) and .058 on H1; ranks 26-500 cost .035 on dev pub/C2 (LOST25:6-8) and .227 on H1. BUDGET puts .20 of
  the board in "C2 lost past 25". Dev's whole C2 deficit (~.17) is smaller than the dev-board gap (LOST25:23), so the
  board's loss is mostly in what dev does not reproduce: cross-lab misranking inside the pool (I).

---

## 2. Settled mechanisms

Each subsection: claim, evidence, implications. "Settled" means do not reopen without new evidence; it does not
mean every number is final.

### 2.1 Domain token shortcut (domain-token, instrument-shift, shortcut-leakage)

**Claim.** The inverse's instrument/domain token is a peak-independent Enveda-180 chemistry prior, not instrument
physics. omni m1 also reads the token, but its newest record calls that miscalibration (below). Relabelling at serve time picks which population to favour; it is not a fix.

**Evidence.**
- Every training timsTOF spectrum (776,699, 47% of training) is Enveda-180; no non-e180 timsTOF spectrum was seen;
  domain embedding rows barely moved from init (norms ~sqrt(384), near-orthogonal), so "unknown" is not neutral
  (R, HO/lead-notes-for-successors.md, inverse item-1 red team in `data/tmp/inverse2_20261121/redteam/`).
- With the timstof token kept, swapping in QTOF spectra: +.012 [−.025,+.054]. The qtof token: np113 +.161
  [+.101,+.226], e180 −.127 [−.153,−.101]; unknown minus own on e180 −.039 (R, HO/inverse2.md:28-35, commit
  7050ba2c on the inverse2 branch). About +.06 on np113 is qtof-specific; the rest is "not timstof" (R, lead-notes).
- kaggle 22716: dev np queries are timsTOF; inv_mean under qtof vs own timstof +.138 [+.107,+.169] (.065 → .203);
  forcing pub to timstof −.082; e180 under qtof −.115 (R, HO/inbox/inverse.md:115; also AUDIT item 3 [cited]). The
  pre-registration is x:2026-11-22_kaggle_which-domain-token-the-served-inverse-should-read; **no read is on main**.
- **Inverse: the np gain is a structure prior** (M, x:2026-11-22_inverse2_inverse5-is-the-inverse-s-np-qtof-minus-own-gain-a-structure).
  One common shift u_other (no np input) recovers 1.00 [.93,1.08] of np's qtof-minus-timstof RR gain (22968); u is an
  Enveda-180 chemistry-likeness axis (truth AUC np .75, e180 .19); token-free board pricing +.15 RR@25 vs native
  timstof; per-query routing +.003 [−.005,+.010], dropped. This settles AUDIT item 3's "cause unsettled" for the
  inverse.
- The timstof token raises e180-like structures by +0.75 SD on np candidates (amide, aromatic up; stereocentres
  down) and generalises rather than memorises (R, lead-notes red-team summary).
- **2026-11-22: the token-free inverse S1-P** (condition "physics": no domain or library embedding; precursor m/z,
  adduct and CE only) against its tokened twin S1-A, same data and recipe (M,
  x:2026-11-22_inverse2_s1-domain-decoupling-pre-registration):
  - np113 +.118 [+.070,+.163]; e517 (e180) −.002 [−.020,+.015]. The final-EMA verdict agrees.
  - That is about 70% of the qtof swap's np113 gain, with none of its e180 cost (qtof −.127).
  - On the dev shortlist, inv_mean alone, S1-P minus the served v3_frag: np +.083 [+.055,+.111], e180 −.008, pub
    −.012 (M, x:2026-11-22_inverse2_s1-p-through-stage-2-pre-registration).
  - **Residual route: peak density.** Under a CE swap to 30 eV neither model moves (all shifts < .03). Under peak
    truncation (top 30 peaks, 1% floor) on e517, S1-P lifts NP-member rivals by +.15 raw z (+.19 against bulk) and
    lowers e180-train rivals by −.04. S1-A, whose token still carries the Enveda prior, lifts e180-train by +.10.
    So S1-P reads peak density as an acquisition cue, at the scale of the token swap's NP-member shift. Any
    successor (the next bag model, a peak-count dropout arm) should be checked against this top30 intervention
    (`scripts/inverse2/s1read/intervene.py`).
  - **Correction (2026-11-22):** v7 serves W1's v3_frag under the own token, not f844f216 (the v7 overlay manifest;
    f844f216's config doesn't load in v7's frozen InverseConfig).
- omni m1: domain swap np C2+C3 top-1 diff-in-diff +.039 [−.005,+.087], pub qtof −.029; m1 learned a timsTOF label
  reading that kin2 lacks (M, x:2026-11-21_omni-scale_m1-audit-is-the-np-loss-carried-by-the-instrument).
  **Superseded 2026-11-22** by the paired re-check
  (x:2026-11-22_omni-scale_step-0-which-of-the-domain-token-s-routes-carries): np DiD +.058 [+.010,+.101]; m1 holds
  e180 under the relabel (−.005), so for omni the timsTOF label is *miscalibration*, not an e180 chemistry prior
  (token dropout withdrawn in that record's reconciliation section).
- 2026-11-22: omni carries no candidate-level e180 chemistry prior on any channel measured. The e180-member gap of
  the per-candidate shift is, in SD units: the token (m1 np −.031, e180 +.023; kin2 −.028, +.038), the raw peak count
  (≤ .007) and the CE list (+.036, +.028). All are under the registered .15 bar, with R² ≤ .012, against the
  inverse's +.75. So the physics-keyed retrain is stopped (M,
  x:2026-11-22_omni-scale_physics-keyed-omni-retrain-no-domain-token). omni's NP R is spectrum-grounded, not a
  structure prior (M, x:2026-11-22_omni-scale_what-omni-s-readout-r-reads-on-np-spectrum-swap-and-structure-only).
- AUDIT item: token on 178,443 of 178,483 timsTOF lists says "e180 owner" (M, AUDIT).
- npchem recond read (22946): omni np-example known render −.150 ± .024, render-qtof −.138, qtof −.002; e180 C2
  qtof −.011, render −.084. qtof is not a lever for omni; the render route is closed for omni
  (R, HO/inbox/npchem.md, `data/tmp/npchem_20261121/recond_read.json`; not yet a record).

**Implications.**
- The fix is in training: remove the domain/library token; condition only on measured physics (resolution or ppm,
  CE, adduct, polarity, precursor m/z); test invariance with a linear source probe and a within-precursor shuffle
  (R, HO/lead-notes "REVISED domain fix", supersedes "own e180 label / domain dropout").
- **But physical inputs can also identify the library** (R, docs/golden-path.md:126-130): CE alone classifies e180
  at AUC .973, and a ~1e-4 vs ~7e-3 floor is an "is Enveda" flag. "Physical inputs can't stop a score that wants the
  library's prior from finding the library. Only the objective can." The invariance probe is therefore the real
  test, not the choice of inputs (I).
- An acquisition × NP-chemistry interaction is unidentified until timsTOF NP spectra enter training, so
  enveda-np-examples is the primary transfer panel and **must enter the final refit with dev guards lifted**
  (R, docs/golden-path.md:131-135; HO/lead-notes:103).
- **No conditioning input in any line may encode dataset, library or source identity** (R, HO/LEAD-STATE.md).
  MoE routing likewise (shelved).
- Expect np up and e180 down after the fix; judge e180 against an honest reference, not the shortcut-inflated one.
  **2026-11-22:** measured: np up, and e180 held, not down (S1-P above). The physical inputs did not hand the prior
  back through CE. Peak density carries part of it (I, from the top30 intervention).
- The token served on the board is worth roughly .10-.16 on NP spectra and .13 on e180 (R, lead-notes). Which way
  the board leans is a high-leverage unknown (section 4).

### 2.2 Spectrum density (spectrum-density)

**Claim.** Enveda spectra are dense, public spectra sparse; the board is dense.

**Evidence.**
- Enveda median 210 peaks at a 1e-4 floor; public median 20 at 7e-3 (R, HO/lead-notes:86).
- Floor probe .003 (M, Kaggle 58690149; see 1.4).
- No train/serve floor mismatch; corpus e180 has .90 of peaks below 1% of base; all readers share `_clean_peaks`
  (M, x:2026-11-20_legacy_floor-check-is-there-a-relative-intensity-floor-mismatch).
- Degrading query spectra on W1: floor .5/1/2% costs −.008/−.023/−.037 for omni and kin2 alike; cap 64 peaks free
  (M, x:2026-11-20_omni2_what-weaker-query-spectra-cost-omni-and-kin2-gpu). omni-p512 (512 vs 128 peaks) +.0002 on
  W1 (M, x:2026-11-20_omni2_omni-p512-against-omni-kin2-512-against-128-peaks-gpu).
- Spectrum quality is not chemistry-neutral: explained_share below .6 is .048 of the least NP-like quintile vs
  .266 of the most; a .6 filter would drop ~27% of NP-like (M,
  x:2026-11-21_omni-scale_spectrum-quality-is-not-chemistry-neutral-on-m1-s).
- omni cannot rank isomers on 2-7 peak spectra (M, x:2026-11-21_omni2_scores-within-1e-5-rank-as-a-tie-in-every-evaluation).
- 2026-11-22: what the models ingest. omni (`FWD_V2_PACKING` max_peaks 128), f844f216 and S1-P (`spectrum_peaks`
  128) each read a spectrum's top 128 peaks by intensity with no floor; the inverse cross head reads the top 64. On
  W1, .43 of spectra exceed 128 peaks (.65 of the inseparable bags'), and the caps cut .68 of the weak peaks (< 1% of
  base) by count at 128 and .86 at 64 (W1 inseparable .71 / .89, ceiling np .68 / .87). The peaks past the cap carry
  nothing measurable for isomer discrimination: a fragment learner capped at 128 is no worse (+.046 on W1 ≥ .6). The
  weak peaks inside the cap do carry it: the inverse with all peaks beats strong only (the top 5) by +.056
  [+.004, +.109] on W1 ≥ .6 (M, x:2026-11-22_omnirow_isomer-discriminator).

**Implications (I).** Density is confounded with source: dense = Enveda = e180 chemistry in training. Augmenting
by flooring spectra does not address the board (which is dense); the board needs dense spectra of NP/pub chemistry,
which only Enveda's own np examples provide. Do not filter training by spectrum quality without checking NP
coverage.

### 2.3 Catalogue prior on C3 (catalogue-prior, c3-absent-truth)

**Claim.** The catalogue prior is negative on C3 truths; a class oracle gains little.

**Evidence.** e-m1's gain over omni (+.186 boardw) is mostly catalogue, then forward; catalogue Shapley on C3 is
np −.082, pub −.080; a class oracle adds +.0125 boardw (M,
x:2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence). Structure-only prior without popularity is at
chance NP-vs-NP once matched (AUC .48-.56) (M, x:2026-11-19_legacy_toy-prior). NP C2 .891 (S2o-lm +2q): PRIOR +.160
and c2 +.034 are the discounted .19-.22; clean channels give ~.70 (M,
x:2026-11-21_omni-full_how-much-of-np-c2-s-89-to-believe-nested-channel-2).

**Implications.** Catalogue features help C1/C2 and hurt absent truths; any regime gate must know the class, and
the oracle says knowing it is worth ~.0125 at most on dev (I: board value is bounded similarly).

### 2.4 Popularity (popularity)

**Claim.** Popularity and catalogue membership are strong on members and useless or harmful on obscure truths; many
"spectral" gains are popularity in disguise.

**Evidence.**
- NP-series dev (1,488): popularity .397, NP-first .455, strict inverse .508 (M,
  x:2026-11-21_legacy_prior2-m1-selection-and-complementarity-on-the-series-panels). Bench v3 NP C2: NP-first .848,
  PubChem popularity .836, strict inverse .259 known / .089 all rows (M,
  x:2026-11-21_legacy_matched-bench-v3-np-scope-added-at-the-lead-s-request).
- Guided routes in C2 act as a popularity feature (gap ×4 least to most popular; ~0 ranking value in pub C2 bin 0)
  (M, x:2026-11-21_ranker_the-guided-route-gap-by-truth-popularity-diagnosis).
- Mean-1 weights lift the unweighted dev mix (the record's "board" column, a dev mix, not the public board) +.051
  but boardw (obscurity-weighted) only +.019, and e180 C2 −.037 (M,
  x:2026-11-21_ranker_folds-rounds-and-the-weights-scale-results-and).
- C2 rank-1 blocker shares the formula 95% of the time but is more cited only 37% (M, docs/macro-bets-2026-11-20.md).
- Board: NP-members-first beats popularity by +.052 public (M, A2/TRANSFER.md); a refit prior would add about +.005
  [−.015,+.025] (I, the analyst's estimate, A2/TRANSFER.md:3).
- Prior shift via EM: −.008 to −.015 (M, docs/golden-path.md); EM prior closed (docs/macro-bets-2026-11-20.md).

**Implications.** Report the obscure/bin-0 stratum for every read; no popularity feature is promoted; treat a gain
concentrated on popular truths as a likely non-transferring shortcut (R, HO/lead-notes "Popularity direction",
softened to "guidance not gates" by the lead note at the end of that file).

### 2.5 Label-dependent list construction (shortcut-leakage; the shortcut audit)

**Claim.** Several pipeline steps construct the candidate list or features using the truth's identity or its
source, so dev reads are inflated in ways the board does not reward.

**Evidence (M, AUDIT, 9 ranked items).**
AUDIT mixes items it computed [c], cited [cited] and estimated [s], and was not red-teamed as a whole (AUDIT:4-8);
tags below follow its labels.
1. Provenance: np/C2 provenance-only AUC .909, catalogue .912, spectral .595, e-m1 .932.
2. C3 deletes only the truth; np/C3 reach 98%, 92% via guided generation seeded by deletion survivors.
3. The domain token (2.1); token on 178,443 of 178,483 timsTOF lists says e180 owner [c]; damage numbers [cited].
4. Pooled stage-2 trees: pool recoverable from list means, AUC e180 .973, pub .924, np .861 [c]. The damage read
   (pub/C2 −.051 tq-rep) is **withdrawn** (cross-commit half-swap) and damage is pending (AUDIT:37-39;
   HO/lead-notes:156: the CUDA token reads' withdrawal leaves item 4 without evidence of damage).
5. Inverse candidate origin: corpus vs catalogue AUC .893; e180 vs other .933 [c].
6. Writer pack: eval truths appended to c2's prior, pack membership AUC .92-.94 on C1/C2 [c]; AUDIT counts 2,453,
   the gen record counts 1,599 (see contradictions). The gen record
   (`docs/experiments/2026-11-22_gen_c2-dev-truth-exposure-and-the-rc-2q-read.md`, M): dev
   truths in c2's training lift the RC+2q dev read by .047 boardw over a clean writer, **but the board-matched gap is
   −.0004** and RC minus e-inc@600 does not move (+.037 served, +.031 [+.001,+.066] masked, R HO/lead-notes). This
   largely defuses item 6 for the release.
7. Dev library mask: 86/136 pub/C1 queries have a rival reference from their own collection; lib_sim_max AUC flat
   (.869 vs .874), RR .606 vs .712; damage ≤ ~.02 on the board [cited] (AUDIT:55-62).
8. Library of the spectrum, in the inverse: same_lib AUC .871 [c]; forced to unknown at serve, so a train/serve
   mismatch, not a board shortcut.
9. omni m1 generated vs mined origin: AUC .93 [c].
The label-blind tool sits on branch `shortcut-audit`, unmerged (M, AUDIT).

**Implications.** Every release read must be repeated label-blind (masked writer pack, own-collection mask) before
it is trusted; the e-m1 gain survives masking but with a lower bound near zero (+.001).

### 2.6 Dev-panel inflation and C3 reach (dev-panels, eval-protocol)

**Claim.** Dev C3 is easier than board absent truths, because simulated deletion leaves the truth's series
neighbours in the catalogue and in training.

**Evidence.**
- C3 split deletes truth-matching rows, so all 382 simulated C3 crossing edges came from catalogue identities
  (M interpretation in record, x:2026-11-20_legacy_catalogue-deletion-and-known-first-probe-scope).
- v3 dev C3 union reach: e180 .912, pub .862, np .979 (M, x:2026-11-20_writer_absent-truth-system-reach-ceiling-independent);
  these are familiar-series numbers (81-99% have training series members); series-absent novel direct@512 .18
  (NP .08) (R, BUDGET §1 citing the writer worktree).
- Eval C3 RR by nearest-library similarity: pub ≥ .85 → .47, < .5 → .13 (M, docs/macro-2026-11-20.md).
- Insertion gain comes only from pool-absent truths: e180 C3 353/464 absent, 268 rescued; np-ex 1/97 (M,
  x:2026-11-19_legacy_challenge-c3-transport-how-many-missing-answers-can-each).
- Guided-route value on C3 is not sibling leakage (no-sibling np C3 +.04 to +.10) (M,
  x:2026-11-21_ranker_is-the-c3-route-value-leakage-sibling-split-on-c3), but it sits where the truth has 4+ routes
  (+.163/+.168) and is negative with 1 route on pub (−.042) (M,
  x:2026-11-21_ranker_the-guided-gain-under-the-lead-s-three-checks-rdkit).
- np effective sample size: obscurity-weighted np/C2 ESS 21 of 113, pub/C2 99 of 779 (M,
  x:2026-11-21_ranker_stage-1-s-score-as-a-stage-2-feature-audit-ess-pre); np ESS ~21 (M, docs/golden-path.md).
- A sealed set would need ~570 families for MDE .020, 1,012 for .015, 2,275 for .010 (I, inferred in
  A2/adaptive.md:9).

**Implications.** C3 dev gains overstate board gains; read C3 by route count and nearest-library similarity; np
reads have an ESS near 21, so np deltas under ~.03 are unreadable from one fit.

### 2.7 Within-formula order is capped by q (decision-layer-2q)

**Claim.** Inside a formula, the c2 writer's likelihood q is the ceiling on ordering; features built from q do not
beat late fusion at weight 2.

**Evidence.**
- Cross-fitted omni + w·q (w 3.23-3.35): RR .539 vs omni .347, q .466, stage 2 .553 (M,
  x:2026-11-20_omni2_out-of-sample-omni-c2-fusion-cross-fitted-over-formula).
- c2_q inside the ranker: C3 np +.066, pub +.036, but pub C1 −.038, np C2 −.029; board mix −.010 [−.021,+.001];
  ship rule fails (M, x:2026-11-21_omni-full_s2o-nbl-c2q-c2-s-q-inside-the-ranker-results).
- Conditioned c2_q fusion null: every fold picks the served weights (2,2,2) (M,
  x:2026-11-21_omni-full_conditioned-c2-q-at-lm-llr-s-natural-scale-results).
- c2_q prefers library rivals (+.73 SD offset on pub C2; gap concentrated at rival Tanimoto ≥ .6); +2q helps least
  against library rivals (+.05) (M, x:2026-11-21_omni-full_c2-s-q-and-familiarity-on-base-failed-queries).
- Verifier: formula-only margin favours the truth by 4.50 nats, but spectrum conditioning moves 10.01 nats toward
  the wrong write; self-preference itself −.085 (M, docs/macro-bets-2026-11-20.md:41-42).
- "q as features doesn't pass; two follow-up fits at the board's class mix are running (23152)" (R, HO/LEAD-STATE.md).

**Implications.** The +2q layer stays as is. Improving within-formula order needs a better likelihood (cleaner
evidence), not a smarter combiner.

### 2.8 Fusion and the 2q layer (decision-layer-2q)

**Claim.** The decision layer above stage 2 is exhausted: +2q is the only fusion that ships; regime gates,
write gates, hedges and EM priors fail held out.

**Evidence.**
- W1 + c2 fusion: board .498 vs W1 .484 (M, Kaggle).
- Regime-aware decision layer under the absent-share posterior (mean .281): S2o-lm +.001 [−.004,+.006]; stage2_q
  +.006 [+.001,+.011]; at board weights +.003-.004 with CIs including 0 (M,
  x:2026-11-21_omni-full_regime-aware-decision-layer-under-kaggle-s; closed in
  x:2026-11-20_omni-full_regime-aware-decision-layer-closed).
- Write gate: +.0107 with formula folds but −.0080 [−.0121,−.0035] with the panel held out (M,
  x:2026-11-20_legacy_write-gate-one-distribution-over-catalogue-rows-writes-and).
- Cluster-hedge rerank null (−.00038) (M, x:2026-11-20_legacy_cached-ranking-tests-from-independent-ideation).
- Transductive adjustment −.0004 [−.0048,+.0035]; prior_shift EM −.008 to −.015 (M, docs/golden-path.md).
- Query novelty classifier AUC ~.815, nest mixture +.0078 (SE .0056), below +.013 bar (M,
  x:2026-10-08_legacy_v10-w6-query-novelty-classifier-exploratory-results-and).

**Implications.** A decision layer comes last and only on `poe.py`'s structured form, if the ranker's
evidence-only bound leaves room (R, HO/lead-notes ranking).

### 2.9 Ranker capacity (ranker-gbdt, neural-ranker)

**Claim.** Stage 2 is not capacity-bound; it is sample-bound. LightGBM wins over a neural set ranker.

**Evidence.**
- Set ranker n-m1@40 vs e-m1@800: boardw −.048 [−.072,−.028], pub/C1 −.091; train RR 1.000, ESS ~350 lists (M,
  x:2026-11-21_ranker_the-set-ranker-s-first-read-read). Attention vs row control −.024 [−.042,−.009] (M,
  x:2026-11-21_ranker_set-ranker-attention-against-its-row-control-the).
- Evidence features out of fold np .742 vs in-sample .982; the limit is sample size; neural stage 2 shelved (M,
  x:2026-11-21_ranker_why-lightgbm-wins-by-feature-family-the-evidence).
- Query weights summed to ~1 shrank leaves (lambda_l2 effectively ~1500); mean-1 weights +.051 board (obscurity
  +.019) (M, x:2026-11-21_ranker_how-the-stage-2-ranker-is-trained-and-selected-design,
  x:2026-11-21_ranker_folds-rounds-and-the-weights-scale-results-and).
- e-m1 release rung: boardw +.0317 [+.018,+.048] at @300 (guard pass), flat to 1000; @800 fails pub/C1 −.0154;
  np/C3 +.190, pub/C3 +.111 (M, x:2026-11-21_ranker_the-release-rung-for-e-m1-read).
- Seed SD at 600 rounds: np/C2 .0126, np·member .0089, pub/C2 .0021, e180/C2 .0027 (M,
  x:2026-11-21_ranker_fit-to-fit-noise-of-the-incumbent-result-and-the-fix). CUDA LightGBM is not deterministic:
  rerun chaos boardw +.009 [−.002,+.024], so single-run g-* deltas under ~.01 boardw (.03 on C1) are unreadable (M,
  x:2026-11-21_ranker_the-one-fold-at-a-time-cuda-fit-and-cuda-s-run-to-run). CUDA lambdarank ignored weights
  until patched (M, x:2026-11-21_ranker_the-cuda-learner-at-mean-1-the-m1-gain-without-guided).
- Selection protocol: guard fails a candidate if e180 C2 < −.010 or any population < −.015 vs inc@600 (M,
  x:2026-11-21_ranker_the-concrete-guard-amendment); boardw picks among guard passers, board14w never decides; e180
  blind by default, at most 3 shortlisted candidates read on e180 (M,
  x:2026-11-21_ranker_keeping-e180-held-out-amendment).

**Implications.** Spend effort on evidence inputs, not ranker architecture. g-* (CUDA) reads need a same-commit
reference (R, HO/lead-notes; omni-full CUDA token reads withdrawn as a cross-commit artefact).

### 2.10 Generation, writer and edit reach (generation, editsearch-guided, c3-absent-truth)

**Claim.** Generation reaches familiar-series absent truths on dev but adds ~.002 board through recall; its value
is as guided routes inside the ranker on C3, and series-absent truths are mostly unreached.

**Evidence.**
- Recall line closed: catalogue recall cost-only; generated reach ~.002 board; edit rows dilute bare A0 (M,
  x:2026-11-21_recall_closing-entry-the-recall-line-ends). Edit products dilute spectral scores (np A0@500 .95 among
  catalogue rows vs .70 all rows) but the ranker undoes it to ≤ .025 at @25 (M,
  x:2026-11-21_recall_amendment-edit-products-dilute-a-spectral-embedding-score-a).
- Dropping unguided move edits' own rows changes RR by ≤ +.0009 in every stratum; edits are rivals at stage 2;
  dropping saves ~10-19 min T4 (M, x:2026-11-22_kaggle_what-the-np-seeded-move-edits-add-to-s2o-nbl-s).
- Guided routes: dropping costs np·non −.113 [−.163,−.063], pub·non −.051, e180 C2 −.013 at mean 1 (M,
  x:2026-11-21_ranker_guided-route-drop-at-strong-fit-result-held-out-setup); route count is the signal (M,
  x:2026-11-21_ranker_route-evidence-without-the-count-read).
- Writer T1: inter .93 pub / .95 np vs lookup .85/.86, but at Tanimoto ≥ .7 writer .77 vs lookup .64 (M,
  x:2026-11-20_legacy_rethink-frame-label-audit-dedupe-salts-depositors-rank-shape; docs/golden-path.md).
- slot_fill on S2o-nbL +.0098 [+.0055,+.0142]; independent placement +.043 (folds), +.006 (panel held out);
  crossover reach .279 vs direct .180 (M, x:2026-11-20_writer_absent-truth-system-reach-ceiling-independent).
- Wave-one edit search on 96 far C3 misses reaches 10 truths at 16 keys, 15 at 128 (M,
  x:2026-11-20_legacy_d27-original-wave-one-exact-reach-on-the-96-far-c3-dev).
- gen line: right bet, badly scoped; crossover 9/171 NP keys; F0 fixed-background +.0151 NP is a ceiling that
  excludes F0's new wrong products, not a measured gain (A2/GEN.md:6); D25 net −.001092; the w0 diffusion writer's
  original −26.9 nats was voided for an element-layout bug, repaired read −22.0 decode / −21.7 ELBO median, reach
  0/65 (M, A2/GEN.md:71); released DiffMS 0/26 top-10 on W1-absent pub truths (M,
  x:2026-10-25_legacy_october26-novelty-through-inverse-killed-at-stage-2-diffms).
- Never-listed .32 splits: DB-present but cut ~.015; absent unreached ≤ .30, of which edit/assembly-reachable
  ~.13-.21 and novel ~.09-.17 (M toy, x:2026-11-19_legacy_toy-unlisted-what-the-never-listed-32-is-made-of).
- The gen c2 exposure (2.5 item 6) and the EMA positional-load bug (fixed 981c2ac5/9c254e33; damaged no shipped
  bundle) (R, HO/LEAD-STATE.md; git log).

**Implications.** Absent truths are a mid-sized lever: BUDGET headroom .039 + .009 (share × (ceiling − now)),
behind C2 (.084); the posterior's .14-.21 is the full-recovery ceiling. The working generator reaches
familiar-series truths only. A generator for series-absent NP truths
(formula-constrained) is open (section 4).

### 2.11 Forward models and omni on NP chemistry (omni, np-chemistry, forward-model)

**Claim.** Forward models (omni, fwd-v2, kin2) share an NP gap: they work on synthetic/e180 chemistry and add ~0
on NP once the prior is accounted for.

**Evidence.**
- omni-kin2 RR synthetic .694 vs NP-like .402; failure Jaccard .62-.71 across models (M,
  x:2026-11-21_omni-full_cross-model-np-losses-the-held-row-guard-and).
- On NP, forward/omni/analogues add +.001 over INV+FORM (M, nested-channel-2); fwd/omni add +.192 on np C2 once the
  guided prior route (GUID) is removed, +.001 with it: GUID is the prior route (M,
  x:2026-11-21_omni-full_what-fwd-omni-add-on-np-and-n1-against-the-clean-2).
- Oracle NP-synthetic identifiability gap .092 [.054,.135] vs omni .097: about half of omni's gap is the data's
  identifiability, not the model (M, x:2026-11-21_omni-full_identifiability-bound-red-team-corrections-and).
- Unknown rivals cost every spectral score .24-.26 on known truths (omni-kin2 .442 → .680 known) (M,
  x:2026-11-21_omni2_unknown-rows-dilute-omni-on-w1-as-much-as-every-other).
- m1 vs omni-kin2: np/C3 top-1 −.063 [−.126,−.011], pub/C2 +.031 (split, not a win) (M,
  x:2026-11-21_omni-scale_m1-s1-and-w1-strict-read-by-stratum-gpu-cpu).
- omni's training lists hold ~10% COCONUT/LOTUS negatives vs ~34% served; NP members under-weighted ~3x per
  spectrum (R, HO/lead-notes, npchem ABLATIONS b9322d89).
- npchem in-sample omni NP RR .87 vs synthetic .975; form caps ~.1 of the ~.3 drop (R, HO/lead-notes).
- "The NP failure is not mainly acquisition": omni's NP shared-reach intensity AUC is ~.50 on QTOF public NP spectra
  too; it is chemistry, data quality and kinetics form (R, docs/golden-path.md:137-138). This pulls against reading
  1.4's "NP chemistry acquired like Enveda" as an acquisition problem: the token is a shortcut (2.1), but removing it
  will not by itself close omni's NP gap (I).

- 2026-11-22: on NP spectra omni's physics term barely ranks and R decides. The within-query SD of ll over
  candidates is .57 on W1 np against 1.94 on e180, and ll alone ranks the truth first on 30% of np500's far misses.
  The flatness follows the molecule population: on W1 at matched peak count and base-peak floor, e180 reads 1.2-2.6
  and np .46-.68 in every cell. It holds in every public library (.84-2.1× at matched peak count), so it is not a
  preprocessing fault. np500's far misses are its public-library population (47% against 7% for e180-held
  timsTOF). Small-molecule misses (heavy atoms ≤ 22, 81% miss) are skeletal same-formula isomers (same Murcko
  framework .00, Tanimoto .15) that R ranks wrongly with confidence (d_r_cell −2.25, d_ll −.07) (M, x:2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from).
- 2026-11-22: ≤ 3-cut fragments explain the truth and its top rival equally (truth − rival +.00 to +.04 in every
  peak, floor and library bin; identifiable-unused .02-.09). The truth's ≤ 3-cut-unexplained intensity is no more
  formula-consistent than chance at 10 ppm (+.05 W1 np, −.02 np500). At 3 ppm (exploratory) it is +.26, about 10% of
  a miss's intensity (M, x:2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from).

- 2026-11-22: on W1's "inseparable" near-isomer pairs (entropy margin ≤ .10, 76 after dropping inverse-trained
  truths) no reference-free read beats omni's .618. A fragment-explanation LightGBM reads .574, the zero-shot inverse
  .618 (paired vs omni .000 [−.145, +.145]), and their fixed sum .684 [.579, .789] (+.066 [−.079, +.211]). The
  margin is shown neither a bound nor an artifact at these pair counts. On the 12 inseparable pairs at Tanimoto ≥ .8,
  omni wins .25 and the inverse .75 (reported, not decided) (M, x:2026-11-22_omnirow_isomer-discriminator).

**Implications.** NP evidence must come from in-regime training (dense NP spectra, served-composition negatives),
not from more forward capacity. The npft line's stop rule is +.02 (R, HO/inbox/npchem.md).

### 2.12 The inverse (inverse)

**Claim.** The inverse is the strongest single evidence channel on e180 and weak on clean NP; its NP score is
largely the token and the prior.

**Evidence.**
- Enveda-series: prior .006 vs inverse .838 (M, x:2026-11-21_legacy_prior2-m1-selection-and-complementarity-on-the-series-panels).
- Strict inverse on bench v3 NP C2: .259 known / .089 all rows (M, matched-bench-v3 record); clean inverse reads np
  C2 .13-.16, not .51 (M, what-fwd-omni-add-on-np-...-2).
- NP C2 build-up: inverse + formula .672, fwd/omni +.001, analogue +.024, prior +.160 (R, HO/astra-frame.md;
  agrees with nested-channel-2 (M)).
- J inverse channel inside omni −.0005 [−.007,+.006] (M, x:2026-11-20_omni2_omni-over-kin2-j-s-read-and-the-enveda-block-under-the).
- Inverse ensembles and novelty-through-inverse are closed (M, docs/macro-bets-2026-11-20.md;
  x:2026-10-25_legacy_october26-novelty-through-inverse-killed-at-stage-2-diffms).
- Stage-2 failures follow truth novelty through the inverse: dropping novelty costs AUC −.098 (M,
  x:2026-10-25_legacy_october25-stage-2-failures-follow-truth-novelty-through-the).
- Checkpoint selection on `scale*cos + 1.0*cross` drifts with log_scale; last.pt beats best.pt by +.012 on the bi
  channel (R, HO/inbox/inverse.md:10).

- 2026-11-22: f844f216 does not fuse a bag. Its whole-bag score (`casmi.inverse.score`, joint_mean) is the mean of
  its single-spectrum scores (largest gap .028, r = 1.000 over 307 multi-spectrum bags), and on W1's near isomers
  every pair wins identically either way. High-CE spectra alone lose .040 [.012, .075] against the bag; low-CE alone
  hold it (+.005). (I) A bag model should learn per-spectrum weights rather than average (M, x:2026-11-22_omnirow_isomer-discriminator).
- 2026-11-22: spectrum information (right − permuted spectra, `casmi.eval.spectrum_info`) on 500 novel np-series NPs,
  db isomer pool: omni kin2 2.92 nats median, f844f216 1.30 (paired −1.1). The inverse's rank skill there is mostly
  chemistry prior (M, x:2026-11-22_omnirow_verifier-information).

**Implications.** inverse5's token-free retrain is the main NP-evidence bet on the inverse side (section 4).

### 2.13 Library matching (library-matching; C1)

**Claim.** C1 is ~.17-.22 of the board at RR ~.76; reference reading is a mid-sized, conditional lever.

**Evidence.**
- C1 share: BUDGET .22 [.12,.31] (libonly anchor); rows_library .157 → C1 ≈ .17 (I from M) (1.1).
- Our lib_sim_max gives .123 offline (pub C1 .60, np C1 .91); libmatch: pub C1 lib .614, rules .724, GBM_ref
  .68-.70, stage 2 .768, release .794, perfect issued order .98; np-series C1 rules .80-.82, GBM_ref .86 (R,
  BUDGET §1 citing libmatch DESIGN/ABLATIONS).
- Library-only probe .151 (M, October public notebook; docs/macro-bets-2026-11-20.md).
- ref_lr beside LIB: pub C3 +.008, pub non-member +.010, but np C2 −.014 [−.029,−.001], not released (M,
  x:2026-11-21_omni-full_s2o-nbl-refit-the-metric-key-self-match-fix-and-2). qlib fails pub/C1 −.010 (M,
  x:2026-11-21_ranker_rdkit-np-likeness-and-a-c1-query-level-feature-read).
- Withholding a candidate's own structure from analogue features: np C2 +.039, np C1 −.042; S2o-nbL (LIB kept) np
  C1 .000, mix +.0047 (M, x:2026-11-21_omni-full_c2-aware-analogue-read-results).
- Self-analog precondition: every visible molecule's own reference is among its analogs at sim 1.0 (strict top for
  394 of 400), which S2o-nbL withholds (M, x:2026-11-21_kaggle_the-s2o-nbl-bundle-on-kaggle-and-the-self-analog).
- RIKEN and MS-DIAL hold processed copies of MoNA/GNPS records: about half of best same-compound pairs; remove them
  with libmatch's `_subset_copy` (R, HO/lead-notes, npchem ABLATIONS 0ebc6cbc).
- np-ex molecules appear in 3-9 other libraries; 98.8% are in the catalogue (M, docs/macro-bets-2026-11-20.md).

**Implications.** C1 cross-collection matching (calibrated, copy-free) is a ranked lever (+.016-.022 expected,
BUDGET §0 table); rows_library now supports the C1 share it depends on.

### 2.14 Formula and adduct (formula, adduct)

**Claim.** Formula/adduct failures are a small, mostly closed loss.

**Evidence.** Share .04 at RR .10 (BUDGET). Wrong W1 formula .020; formula hedging ≤ .020 closed (M,
docs/macro-bets-2026-11-20.md). 72 of 2,000 np-series truths sit outside their served roster's mass window
(10-20 ppm precursors; 2-decimal library precursors), capping np served recall at .964 (M,
x:2026-11-20_recall_tool-separable-a0-over-full-rosters; x:2026-11-21_recall_amendment-c3-reach-traced-on-w1-s-pipeline-roster-v2-s-edits).
RIKEN precursor rounding affects 4,212 scans (R, A2/NOTEBOOKS.md). Formula agrees with the rival 98.3% of the time
for C2 truths issued at ranks 2-25 (M, x:2026-11-20_legacy_which-structures-outrank-a-c2-truth-issued-at-ranks-2-25).

**Implications.** Not a lever beyond ~+.003-.006 (BUDGET rank 5); keep formula as a hard filter.

### 2.15 Metric key (metric-key)

**Claim.** Our `metric_key` matches the scorer; tie handling and keys are not a source of loss.

**Evidence.** 8 of 13,745 answer keys split, 0 of 1,929 truth hits lost (M,
x:2026-11-22_kaggle_metric-key-against-the-scorer-s-key-on-s2o-nbl-s). 0/2,750 RR changed by tie handling, 139 of
189,612 key differences (M, A2/metric.md). Scores within 1e-5 tie; moves ≤ 1.1e-4 (M,
x:2026-11-21_omni2_scores-within-1e-5-rank-as-a-tie-in-every-evaluation). Multi-drawing bags canonicalise to one
key under both: best-of-drawings is correct (M, x:2026-11-21_omni-full_np-multi-drawing-bags-the-scorer-credits-any;
supersedes the "multi-truth confound" in x:2026-11-21_omni-full_the-np-multi-truth-split-is-multi-drawing).
Self-match fix neutral (M, ...self-match-fix-and-2). Duplicate wrong guesses consume slots; 26 guesses raise the
score slightly (M, A2/metric.md).

Top-25 key parity on *new* writers is unverified (A2/EVAL.md:76).

**Implications.** Deduplicate by metric key before cutting to 25 (a free, small gain if any duplicates remain).
Re-check key parity whenever a new generator writes candidates.

### 2.16 Known versus novel gating (c3-absent-truth, decision-layer-2q)

**Claim.** Ordering known candidates first or novel first, or gating on query novelty, does not beat the
integrated ranker.

**Evidence.** known-first .474 vs W1 .484 (−.010, inside noise); W1's net mass on generated truths ~.01 (M,
x:2026-11-10_legacy_result-known-first-probe-on-w1-scored-474). W0 novel-first .074 (M,
x:2026-10-09_legacy_v10-w0-leaderboard-probe-outcome). Known-first simulated change registered −.035..0, actual
−.113 (M, macro-a1 record). Gross C3 writer credit .02154 minus displacement .01154 = net +.010 (M,
x:2026-11-20_legacy_d20-net-known-first-calibration-and-writer-displacement). Novelty classifier (2.8). Edit/site
frequency prior +.003, rejected (M, x:2026-10-09_legacy_v10-candidate-edit-site-database-frequency-prior-four-pair).

**Implications.** Generated candidates must earn their rank on evidence; any gate trades C3 gains for C1/C2
displacement at about 2:1.

---

## 3. Closed ideas

| idea | what was tried (record) | result | why it failed | what would reopen it |
|---|---|---|---|---|
| Serve a different domain token | 22716, inverse2 7050ba2c (R) | np +.14-.16, e180 −.12 | shortcut: picks a population (2.1) | a board read showing the hidden set is NP-like enough that qtof wins net (section 4) |
| Render route for omni | npchem recond 22946 (R) | render −.150 np known | omni needs the dense weak peaks | a renderer that preserves weak peaks |
| Neural set ranker | x:2026-11-21_ranker_the-set-ranker-s-first-read-read | −.048 boardw | memorises lists (ESS ~350) | 10x more lists, or list augmentation that holds out of fold (pre-reg n-aug, no read) |
| c2_q as ranker features | ...s2o-nbl-c2q-c2-s-q-inside-the-ranker-results | −.010 board mix | trades C3 for C1/C2 | 23152 at board class mix (R, running) |
| Conditioned c2_q fusion | ...conditioned-c2-q-at-lm-llr-s-natural-scale-results | null | served weights optimal | none |
| Regime-aware decision layer | ...regime-aware-decision-layer-under-kaggle-s; -closed | +.001 to +.006, CIs incl 0 | signal (class not identifiable from inputs) | a class signal with AUC well above .815 |
| Write gate | x:2026-11-20_legacy_write-gate-one-distribution-over-catalogue-rows-writes-and | −.0080 panel held out | membership hurts across labs | none |
| EM prior / prior shift | docs/golden-path.md; macro-bets | −.008 to −.015 | objective: shifts toward shortcut | none |
| Transductive / test-set networking | golden-path; macro-bets; ideas/query-networks.md | −.0004; no seeds | signal: no seeds in the test set | none |
| Inverse ensembles | macro-bets | not better | redundant errors | a decorrelated (token-free) member |
| Novelty through inverse | x:2026-10-25_legacy_october26-novelty-through-inverse-killed-at-stage-2-diffms | −.0097 | signal | none |
| DiffMS / GeMS / DreaMS | same; macro-bets | 0/26 top-10 | reach | a formula-constrained generator with measured reach |
| w0 absorbing-diffusion writer | A2/GEN.md | −26.9 nats, reach 0/65 | implementation, not refuted (lead) | gen line's redesign |
| Joint scoring of hidden queries | x:2026-11-21_legacy_m3-realistic-joint-scoring-on-bench-v3-np-c2 | −.010 over inverse+prior stack | prior already holds it | none |
| Larger judge | macro-bets:172 | forecast +.012 (not a result) | small expected value | none |
| Formula hedging | macro-bets | ≤ .020 ceiling | small | none |
| Stage-1 cut changes / full pool (conditionally closed) | LOST25; macro-bets | +0 np, +.0013 pub on dev | cut loses ~0 on dev; BUDGET still ranks full-roster scoring in lever 1 for cross-lab conditions | evidence that board C2 truths are cut by stage 1 (H1 cut .058) |
| GNPS-ext, copying board top | macro-bets | | licence/ethics, no signal | none |
| Catalogue recall work | x:2026-11-21_recall_closing-entry-the-recall-line-ends; x:2026-11-21_recall_amendment-b0-and-the-catalogue-ranking-arms-withdrawn | cost-only | A0@1k already .997/.954 | none |
| Edit rows at serve | x:2026-11-22_kaggle_what-the-np-seeded-move-edits-add-to-s2o-nbl-s | ≤ +.0009 | rivals only | none (drop to save T4 time) |
| Detection-floor augmentation | omni-scale pack records; p512 | W1 +.0002 | board is dense, not floored | evidence of a floored hidden subset |
| Spectrum-quality filter | x:2026-11-21_omni-scale_spectrum-quality-is-not-chemistry-neutral-on-m1-s | would drop 27% of NP-like | confounded with chemistry | none |
| Plant prior (narrow) | x:2026-11-21_legacy_prior2-fixed-librival-handoff | 3 plant-only wins vs 10 popularity | no support | none |
| Cluster-hedge rerank | x:2026-11-20_legacy_cached-ranking-tests-from-independent-ideation | null | | none |
| Edit/site frequency prior | x:2026-10-09_legacy_v10-candidate-edit-site-database-frequency-prior-four-pair | +.003 | C1/C2 down | none |
| Query novelty classifier gate | x:2026-10-08_legacy_v10-w6-query-novelty-classifier-exploratory-results-and | +.0078 | below bar | |
| qlib (weak-match C1 feature) | x:2026-11-21_ranker_rdkit-np-likeness-and-a-c1-query-level-feature-read | pub/C1 −.010 | | |
| Mixed board numbers as deciding reads | x:2026-11-21_ranker_reads-by-stratum-no-mixed-number-amendment | retired | hides stratum trade-offs | none |
| MoE / LatentMoE | HO/lead-notes | shelved | data-limited; routing risks source identity | an audit clearing the m1 trade-off as non-shortcut |
| Forward-basis change for omni's NP misses (rearrangement / subformula-lattice channel; Neon's DIRECTIONS §2 rank 3), closed 2026-11-22 | x:2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from (steps 1-2) | identifiable-unused .02-.09; lattice excess +.05 at 10 ppm | signal: truth and rival have the same ≤ 3-cut evidence and the residual is near chance on the lattice | a structure-conditioned channel that ranks same-formula skeletons, at ≥ 3 ppm data, with an excess ≥ .50 |
| Label-free physics self-calibration on the hidden batch (DIRECTIONS §2 rank 4), closed 2026-11-22 | x:2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from (rank 4 section) | the batch marginal-ll objective is blind to the one np calibration gain (dM +.025 / −.005 while RR +.016-.028) | objective: the np gain runs through R while ll moves against it | a self-calibration objective on R's evidence, not ll |
| Refit omni's timstof calibration rows (closed pending board probe B, 2026-11-22) | x:2026-11-22_omni-scale_qtof-gain-split-acquisition-rows-not-mass-sigma | qtof's np gain is in the acquisition rows (.92), not the mass sigma (.30) | data: 121 of 125 training NP timsTOF bags are W1 np molecules, so without W1 there is nothing NP to fit; upside over all → qtof ≈ .004 board | a labelled NP timsTOF set outside W1, and probe B showing a board gain |
| Golden-path "spectra support ~.9" | docs/golden-path.md | retracted | (docs/macro-2026-11-20.md §6) | |

Also closed by the macro rejected-alternatives table (docs/macro-2026-11-20.md §5) and N0/N1 (physics coverage
residual −.000822, x:2026-11-20_legacy_physics-n0-floor-stress-price-and-residual-handoff).

---

## 4. Open questions, ranked by board leverage

Ranking follows BUDGET §0 (expected gain) and the lead's ranking (HO/lead-notes, "binding limit ... is evidence
transfer"). Owners and jobs are (R) from handoff files as of 2026-11-22.

1. **Does the e-m1:mk@300 release candidate transfer?** Expected .51-.535 (0.1-0.2 above). Owner kaggle; T4 commit
   pushed 08:51 UTC 11-22 (R, HO/lead-notes). Blocker: v6 `KeyError g_bond`; 22943 OOM from CSRCache Pool(20)
   workers (`cache.py:499,530`), fix in servefast 5e02714d (R). Cheapest decisive read: one submission.
2. **In-regime NP evidence (npchem npft, inverse5 token-free retrain).** The board is NP/pub-like and dense; no
   model has trained on that combination. npchem: stage 2 f1/f2 trained, f3/f4/all/control queued 22982-22985,
   scoring 22992/22993, stop rule +.02 (R, HO/inbox/npchem.md). inverse2/inverse5: reads 22968, 22971 pending;
   decision S (token-free retrain) vs C on registered thresholds (R, HO/inbox/inverse5.md). Cheapest read: the
   registered np and e180 arms together, against an honest e180 reference.
3. **Which token wins on the board?** Worth ~.10-.16 on NP spectra (R). Pre-registered
   (x:2026-11-22_kaggle_which-domain-token-the-served-inverse-should-read), no read. Cheapest decisive read: the
   inverse-only timstof/qtof board pair (two submissions) or a board probe restricted to NP-head rows (R, lead-notes).
4. **Where do the board's lost C2 truths sit?** C2-lost-past-25 is .05-.31 of the board and drives C2 headroom
   .05-.12 (BUDGET §0.1). Dev says the cut loses ~0 (LOST25); H1 says cut + not issued .285. Cheapest read:
   recoverability on hidden-like guard-clean enveda-series and np-series C2 panels (BUDGET §7.1).
5. **C1 cross-collection library matching.** rows_library .157 is consistent with C1 ≈ .18 under the libonly
   anchor and rules out the low-anchor case (1.1). Expected +.016-.022
   (BUDGET). Owner: libmatch / omni-full ref_lr handed to ranker (x:2026-11-21_omni-full_ref-lr-handed-to-ranker-as-a-release-train,
   no read). Cheapest read: ref_lr_nm through the release harness, copy-removed.
6. **Generation for series-absent truths.** Absent headroom .048 (BUDGET) up to a .14-.21 full-recovery ceiling
   (posterior), but reach for series-absent NP is
   .08-.2 (R, BUDGET §1). Owner gen. Cheapest read: reach@K on series-absent NP truths before any ranker work.
7. **Is m1's np/C3 −.063 a shortcut?** (M, m1 strict read). Owner omni-scale; candidate cause: served/training
   negative composition 34% vs 10% (R). Cheapest read: m1 domain-swap diff-in-diff at higher n.
8. **q-as-features at the board's class mix** (23152, R). Low expected value given 2.7.
9. **Label-blind re-read of the release** (AUDIT tool on branch `shortcut-audit`, unmerged). Cheapest: merge and run
   on e-m1.

---

## 5. Niche load-bearing facts

### 5.1 Licensing and data policy
- No NIST or NIST-derived private spectra, no proprietary/closed vendor libraries. Allowed: PubChem, COCONUT, LOTUS,
  ChEBI, LIPID MAPS, MassSpecGym (and models like GLACIER/ICEBERG/DreaMS), Enveda-180, GNPS-NIST14-MATCHES, open
  non-commercial datasets (NPAtlas, HMDB per the Oct 17 host clarification), competition data (M, AGENTS.md:45-46).
- No allowed non-Enveda timsTOF data exists (R, HO/LEAD-STATE.md).
- The host's spec for hidden spectra (timsTOF, 1-16 scans, neutral mass 157-1,159, base peak ≥ 1,000, peaks above
  precursor + 2 Da removed) (R, A2/NOTEBOOKS.md). The C3 weight .39 (`CLASS_MIX`, `src/casmi/core/data/splits.py:55`) is a
  notebook guess (R, A2/NOTEBOOKS.md).

### 5.2 Kaggle serving and runtime
- T4 GPU, 9 h limit (R, docs/history/crosshead-design-2026-11-21.md:280). v5 bundle ran 2.84 h on T4 before crashing (R,
  docs/golden-path.md, advisor_neon REPORT:57); v5 failed after ~10,600 s on torch 2.10 lacking
  `recompile_limit`; an import-closure pre-flight now exists (M, v5 failure record).
- Frozen .510 replay: 462 wall-s, 890 CPU-s, 7.2 GiB anon for 40 queries (M,
  x:2026-11-20_pipefast_frozen-510-execution-baseline).
- own_keys tautomer-keying 150 s at 400 queries after spreading over workers (M,
  x:2026-11-21_kaggle_own-keys-spreads-its-keys-over-every-worker-cpu-only).
- omni128 fp16 gate "miss" was a stale bf16 reference; fp32 = fp16 = .7854 (M,
  x:2026-11-21_kaggle_the-omni128-fp16-gate-miss-is-a-stale-bf16-reference).
- Releases .432 (58221689) and .455 (58154022) have no model binding (M, A2/releases.md). Bind every submission to a
  commit and bundle hash.
- The user handed all approvals, Kaggle submissions included, to the lead (R, HO/lead-notes).

### 5.3 Evaluation gotchas
- Eval C3 is simulated deletion (src/casmi/core/eval/candidates.py:236): series neighbours remain (2.6).
- np has ESS ~21; read np deltas with seed bags (2.6, 2.9).
- CUDA LightGBM is nondeterministic and once ignored weights (2.9).
- Fit-to-fit "noise" was a guard dropping 2,557 rows, not noise (M,
  x:2026-11-21_ranker_fit-to-fit-noise-diagnosis-and-pre-registration).
- Adding e180 at pool weight 1 halves pub C2's class share (.421 → .224) (M,
  x:2026-11-21_ranker_red-team-of-the-e180-in-training-harness-findings-and).
- Single-peak records carry no structural information; report as their own stratum (R, HO/lead-notes).
- Raw fragment coverage favours fragment-rich isomers; compare against a size-matched null (R, HO/lead-notes;
  x:2026-11-21_ranker_fragment-coverage-against-a-size-matched-null-pre).
- Running a worktree script with `python -I` silently imports main's casmi through the venv's editable .pth; check
  `casmi.__file__` (R, HO/lead-notes). pytest uses `pythonpath = ["src"]` (R).
- Domain embeddings near init: "unknown" is not a neutral token (2.1).

### 5.4 Infrastructure
- mlq `--memory` is a hard cap; declare ~1.3x peak (R, HO/lead-notes). cpujob runs through mlq (git log 9b8c0d96).
- Desktop suspend 02:14-10:45 stopped running jobs (R, HO/lead-notes).
- CSRCache Pool(20) workers OOM (22943) (R).
- The RDKit cache is 953 GB (molstore_k3 751 GB); rebuilding molstore records from the drawn-graph store is ~40x
  faster per record (R, HO/lead-notes).
- crosshead's step pack duplicated 3.5x over epochs (104 GB); store distinct rows plus a per-step index (R).
- Grad clip 1.0 fires every step in omni (pre-clip median 2.29 kin2, 4.34 m1) (M,
  x:2026-11-21_omni-scale_what-the-grad-clip-clips-zero-gpu-audit-and-the).
- omni selects no checkpoint: the last step is read and served. 2026-11-22: in 16 ladder runs, on the fast
  queries, the last read sat at or above the best earlier read in 11. In the other 5 it was within 1.7 SE below,
  the most −.015 ± .009 on a culled control. So intermediate reads serve the autocull alone. Fast reads are now
  made only with the cull (.25 and .5 epoch), and the S2/memo/probe pass (107–277 s of the last read) is opt-in
  (`kg_reads`) (M, x:2026-11-22_omnirow_best-of-epoch).

---

## Unresolved contradictions between sources

1. **Board score .518 vs .510.** HO/LEAD-STATE.md "Public board .518" vs Kaggle (best .510). Resolved in favour of
   Kaggle; LEAD-STATE should be corrected.
2. **v3frag_npv_s2: .454 (Kaggle) vs .442 (x:2026-10-06_legacy_one-model-and-the-np-release-through-stage-2,
   x:2026-10-07_legacy_operational-run-and-submission-audit).** Probably a Kaggle rescoring: the same records give
   v3frag_s2 .466 where Kaggle now shows .465 (operational-audit record line 13). **Settled 2026-11-22:** Kaggle's own listing read .442 on 10-07 (data/tmp/v6n/submissions_latest.json) and .454 by 11-09 (data/tmp/lb_history_20261109.csv), so the board was rescored; .454 is current, and both records carry the correction.
3. **e-m1 gain and forecast.** Mostly resolved: +.0317 boardw and the .518 forecast are for e-m1@300 *without* mk
   (release-rung record line 30); e-m1:mk@300 is +.03744 (A2/EVAL.md:52) / +.037 own recipe (HO/lead-notes);
   +.031 [+.001,+.066] is the masked-writer read. Still open: no record gives a board forecast for the mk candidate.
4. **Transfer slope: .23 (uniform + probes) vs ~.7 (judge units) vs boardw .12 ± .61 / .78 ± .24 (A2/EVAL.md).**
   Different units and populations; no single slope is supported.
5. **Absent share a: .19 [.09,.34] (BUDGET) vs .20-.27 (posterior) vs .1-.2 or .35-.4 (macro fork) vs .077-.097
   (A1).** Overlapping; the fork is not resolved.
6. **Where present truths are lost.** Cut: ~0 on dev (LOST25) vs .058 on H1. Ranks 26-500: .035 on dev pub/C2 vs
   .227 on H1. Board: .20 "C2 lost past 25" (BUDGET, inferred). Unmeasured on hidden-like panels.
7. **Token reads not on main.** The +.161/−.127 (inverse2 7050ba2c) and +.138 (22716, "ABLATIONS 2026-11-22
   domain-token read") numbers are cited by handoffs; on main the only docs/experiments entry is a pre-registration
   saying "no read found". The inverse5 and omni-scale step-0 records exist only on the unmerged `inverse2` and
   `omni-scale` worktrees, and the gen exposure record only on `gen`. Merge them before citing as settled.
8. **Floor probe .003 vs prediction .097 [.028,.189].** Below the interval; the probe's model of sparse queries on
   the board is wrong.
9. **"Spectra support ~.9"** retracted in docs/macro-2026-11-20.md §6, still stated in HO/lead-handoff-plan4.md.
10. **omni-full CUDA token reads** withdrawn (cross-commit artefact) but may still be quoted elsewhere.
11. **Token fix: removal vs dropout.** The lead's REVISED fix removes the domain token and forbids e180 labels or
   dropout (HO/lead-notes:35-36); omni-scale's step-0 record chooses token dropout plus a density-fitted floor for m2
   and calls m1's token effect miscalibration, not a chemistry prior. The inverse record calls its effect a structure
   prior. Unresolved whether omni and the inverse have different mechanisms or one line is wrong.
   **Resolved for omni 2026-11-22:** omni-scale withdrew dropout. At the candidate level, omni's token has no e180
   chemistry axis (gap ≤ .04 SD against the inverse's +.75; 0a and 0b in
   x:2026-11-22_omni-scale_physics-keyed-omni-retrain-no-domain-token), and its qtof change in R is spectrum-specific,
   not a common shift (x:2026-11-22_omni-scale_what-omni-s-readout-r-reads-on-np-spectrum-swap-and-structure-only).
   The two models have different mechanisms; neither line is wrong.
12. **Writer pack size: 2,453 eval truths (AUDIT item 6) vs 1,599 dev C1/C2 truths (gen record line 18,
   HO/lead-notes).** Possibly different scopes (eval vs dev C1/C2). Unresolved.
13. **Physics-only conditioning (HO/lead-notes REVISED fix) vs "physical inputs can't stop a score finding the
   library" (docs/golden-path.md:126-130).** Both can hold if the fix is judged by the invariance probe; the lead
   notes do not say so.
