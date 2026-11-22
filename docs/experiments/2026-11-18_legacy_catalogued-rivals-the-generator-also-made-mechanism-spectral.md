---
date: 2026-11-18
line: legacy
arm: catalogued-rivals-the-generator-also-made-mechanism-spectral
status: legacy
result: made+db rivals: spectral evidence is tied in .70-.82 of loss, overruled evidence worth <= .004; learned pass +.0086 [+.003, +.015] twin-free, fails unweighted and on non-NP twin; not served
topics: ranker-gbdt, popularity, shortcut-leakage
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 14073 at b2b89c7b
---
### Catalogued rivals the generator also made: mechanism, spectral evidence, and a learned within-formula pass (2026-11-18, agent rival-ranker; CPU only)

Source: `data/tmp/aligned_20261116/agents/rival-ranker/` (`q1_shap.log`, `q1_loo.log`, `q2_bands.log`,
`rerank4.log`-`rerank8.log`, `srcfit/evaluate.log`, `judge.log`, `d6/`; predictions in `predictions.md`). Subject:
the made+db rivals (catalogued natural products W1's NP-seeded generator also made). Removing them from above the
truth is worth +.101 at the forensic mixture, where the fused order (W1 + 2 z writer c2 canon, within formula)
scores .532. Folds are W1's own, every read is paired against the fused order with a 90% query bootstrap, and C1
is in training. Branch `rival-ranker` (`casmi.aligned.rerank`, not merged, not served).

Q1, why W1 puts them above the truth (TreeSHAP of the production boosters, rival minus truth, mean per query):

| cell | queries | prior-side | spectral-side | top features |
|---|---|---|---|---|
| np/pub C2 | 260 | -.246 (favours the truth) | +.930 (fwd +.65, ana +.23, inv +.15) | fwd_readout_pct +.34, fwd_readout +.17 |
| np/pub C3 | 349 | +1.02 (literature +.55, NP-likeness +.58) | +.016 | np_likeness +.50, log_pc_synonyms +.24 |

- Spectral-side favours the truth in only 9% of C2 queries. Routes add +.09, membership +.06 (C3).
- Hypothesis "route support plus NP membership regardless of the spectrum": refuted. In C2 the rivals win on W1's
  own spectral features. In C3 they win on annotations the simulated deletion strips from the truth.
- W1-recipe refits without one feature group each (mixture vs the base refit .500): no_routes -.006, no_member
  -.000, no_gen -.013, no_lit -.026, no_prior -.039. The made+db gain stays .088-.096 in every arm except no
  generator and no prior together (.047).

Q2, what the spectra say about each winning rival. Bands use writer_pmi, fwd_ll and fwd_readout margins (z within
formula). "Clear" means all three agree in sign and their mean is beyond T. RR at stake is the mixture gain from
removing that band's winners:

| band | winners, np/pub C2 / C3 (T .25) | RR at stake, T .25 (obscurity-weighted) | RR at stake, T .5 |
|---|---|---|---|
| clearly for the truth (overruled evidence) | 91 / 362 | +.0040 (+.0038) | +.0015 |
| tie, or the scorers disagree | 857 / 1341 | +.0700 (+.0584) | +.0822 |
| clearly for the rival | 505 / 262 | +.0045 (+.0032) | +.0021 |
| cross-formula | 69 / 130 | +.0045 | +.0045 |

- The tie band holds .70-.82 of the loss. Overruled spectral evidence is worth at most .004.
- In np/pub C2 ties, popularity is a coin flip: the rival is more cited in 43% of pairs, the truth in 54%.
- The truth is the most-cited row of its fused top 50 in .416 of C2 queries unweighted, but in .193
  obscurity-weighted. A popularity tie-break that looks right locally is half as reliable under the hidden-set
  prior; in C3 (simulated deletion) it always picks the rival.

Q3, a cross-fitted lambdarank pass over each group's best 50 rows. The group's fused values are re-dealt in the
model's order. Training uses the forensic cells, obscurity weights rescaled to mean 1, and C1 at .05:

- **Weight scale matters.** With raw per-row weights (~4e-4), `lambda_l2` and `min_sum_hessian` shrank every arm
  to the fused order (all arms within +-.002 except an in_library arm). The numbers below rescale to mean 1.
- **With the simulations in**, every arm gains on simulated C3 and loses pub C1/C2:
  - all features: +.046 mixture, but pub C1 -.026;
  - catalogue annotations only: +.032;
  - explicit in_library: +.058, but pub C1 -.087 (the library-membership artefact);
  - all features with C3 weight .10: +.040 [+.034, +.045], every C1/C2 cell within .01.
- **The C3 gain scales with surviving congeners.** By the truth's nearest NP-catalogue neighbour: +.016 at
  <= .7 (n 188), +.086 at .7-.8, +.140 at .8-.9, +.162 above .9.
- **The C2 gain sits on the cleared twin**: +.135 there, +.004 on the main score.
- **Simulation-free test.** Exclude the 495 C3 queries whose truth has a neighbour above .7 from training and
  reading; no cleared twin; main score:

| arm | mixture [90%] | obscurity-weighted [90%] | kept C3 (n 188) | C1/C2 cells |
|---|---|---|---|---|
| all features (incl. donor count) | +.0086 [+.003, +.015] | +.026 [+.014, +.039] | -.028 | no loss > .01 |
| spectral + annotations | +.0063 | +.023 | -.034 | no loss > .01 |
| the same, servable (no writer prior/pmi) | +.0045 | +.022 | -.035 | no loss > .01 |
| `casmi.aligned.rerank fit` (branch) | +.0038 [-.002, +.009] | +.017 [+.008, +.027] | -.034 | no loss > .01 |
| the same, with the cleared twin (.78/.22) | -.0090 [-.014, -.004] | +.008 [.000, +.017] | | |

- The C2 gain is real on the main score and holds in every truth-popularity quartile (np/pub C2 +.019 to +.047).
- It is paid for on novel-like C3 (-.03) and on the non-NP twin (a model trained without the twin loses there).
- judge.py strata, branch pass minus fused: K8 +.005 [+.001, +.010], Kc +.011 [+.002, +.022]. The LB sampling SD
  of the paired delta over 133 molecules is .013.
- Verdict against the pre-registered line (under +.015 obscurity-matched, or a C1/C2 cell losing over .01):
  - passes narrowly only on the obscurity-weighted, twin-free reading;
  - fails unweighted;
  - fails once the non-NP stratum is read;
  - selection over about 20 configurations on one evaluation set.
  - Not served and no LB probe proposed: a probe cannot separate the predicted +.005-.011 from zero.
- **Donor count** (assembly-oracle's frequency, self and C3 truth excluded): at most +.013 with C3 gains that
  scale with congeners, and pub C1/C2 losses over .01 in every configuration.
  - Its fingerprint exclusion is over-broad: groups of up to 5,317 donors share one Morgan bit vector.

D6, is the local W1 table the served system?

- **Feature code: yes.** The production boosters on the stage-2 features rebuilt by this worktree's
  `casmi.rank.features` reproduce `data/eval_v2g/ranked_v3frag_g_s2` up to a constant 13.6234 on 2,748 of 2,749
  queries; the row order is identical. The served overlay's own source (`data/kaggle/casmi-overlay-v10-guided/src`)
  computes bit-identical features on the same inputs (score difference 0.0).
- **qid 773 (mol 78926, pub C3), the one exception.** Its truth is a deuterated diacylglycerol (glycerol-d5
  1,3-dipentadecanoate). The ranked tables (Oct 7-8) were written before `pool.parquet` was rewritten on Nov 12
  with the isotope fix to truth matching ("Known defect: isotope-labelled truths", 2026-11-10), so they mark no
  truth there.
  - Its inputs changed since (lift spread 2.16 on that query alone; is_true itself enters no feature).
  - Reads that take the label from the current pool give it RR 1/8; `lb_forensics_20261109/rr.parquet` gives 0
    for every system. Effect on any mixture: about 5e-5.
- **Inputs: not verified.** The Kaggle rehearsal (`data/tmp/kaggle_dry`, overlay v10-guided, Oct 8) shares 236
  molecules with the evaluation.
  - Its top 25 differ from the local served order: Jaccard .46-.61, Kendall tau .51-.63 on shared rows.
  - Its truth top-1 is higher in every class (C3 .85 vs .23), because the rehearsal's library and candidate DB hold
    the molecules' own training spectra and the undeleted C3 truths. So it cannot separate an input difference
    from those.
  - A clean test needs the kernel's upstream scorers run on the evaluation's queries with the evaluation library
    (a GPU job; not run).
  - Every local W1 and fusion number is the offline evaluation's W1, the same code and boosters as served, on
    offline-computed upstream scores.

Measured: all tables. Inferred: that simulated-C3 and cleared-twin gains transfer poorly (lb-forensics §3 gives C3
an LB coefficient of about .1), and that tie-band RR needs new spectral evidence rather than a reordering. Not
verified: fwd_v2 and inv_v3_frag training sets; a W1 stage-2 refit with routes normalised within formula (only the
pass approximates it); serving the pass.

