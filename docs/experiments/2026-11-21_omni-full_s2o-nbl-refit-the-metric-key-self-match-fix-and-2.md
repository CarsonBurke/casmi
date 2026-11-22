---
date: 2026-11-21
line: omni-full
arm: s2o-nbl-refit-the-metric-key-self-match-fix-and-2
status: completed
result: metric-key self-match fix is neutral (every stratum within +-.01, 32 changed C1 truths unchanged); ref_lr beside LIB: pub C3 +.008 [+.002,+.014], pub non-member +.010, but np C2 -.014 [-.029,-.001] so not for release
topics: metric-key, library-matching, neural-ranker
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 27395 at b2b89c7b
---
### 2026-11-21 · omni-full: S2o-nbL refit, the metric-key self-match fix and the LR feature · results

**Result: the self-match fix is neutral everywhere, including the queries it changed. LR beside LIB gains on pub C3 and pub truth non-members and loses on np C2 and np truth members, so it fails the release bar.** (`mkread.py` → `mkread/report.json`; pre-registration a4d45cb.)
- **Provisional (lead, 2026-11-21).** The incumbent recipe's sum-1 query weights put the effective L2 at about 1,500, which shrinks every leaf. That can understate a new column, or overstate one that duplicates what the model already has.
  - Both deltas are re-read under ranker's recipe winner before either arm ships.
- **Regime.** Bench v3 dev, OOF formula folds, +2q, incumbent recipe (lab `inc` parity 2.4e-7). Ranker's weight-scale change is not in.
  - R0 is best-of-spellings (primary). R1 is one random drawing per key (bound).
  - Paired, query-cluster bootstrap, 95%.
- **Host.** Fits 1,039 and 1,108 CPU-s, 5.0 GiB peak. Read 23 CPU-s, 0.95 GiB. No GPU.

| stratum (n) | reference R0 | fix: mk − ref, R0 | LR: mk-lr − mk, R0 | LR, R1 bound |
|---|---|---|---|---|
| np C1 (40) | .958 | −.002 [−.006, .000] | −.001 [−.004, .000] | +.005 [−.001, .013] |
| np C2 (113) | .898 | +.009 [−.002, .024] | **−.014 [−.029, −.001]** | −.004 [−.015, .003] |
| np C3 (97) | .574 | −.001 [−.017, .017] | −.006 [−.025, .008] | −.001 [−.016, .011] |
| e180 C2 (536) | .886 | −.002 [−.005, .001] | +.003 [.000, .007] | +.004 [.000, .009] |
| e180 C3 (464) | .194 | −.001 [−.003, .000] | .000 [−.003, .003] | .000 [−.003, .003] |
| pub C1 (136) | .762 | +.001 [−.006, .010] | −.003 [−.018, .009] | +.001 [−.011, .013] |
| pub C2 (779) | .776 | .000 [−.005, .005] | −.001 [−.006, .004] | −.002 [−.007, .004] |
| pub C3 (585) | .416 | −.002 [−.007, .003] | **+.008 [.002, .014]** | +.007 [.001, .013] |
| np truth NP-db member (153) | .914 | +.006 [−.002, .017] | **−.011 [−.022, −.001]** | −.002 [−.010, .004] |
| np truth NP-db non-member (95) | .586 | −.001 [−.018, .017] | −.006 [−.026, .008] | −.001 [−.016, .011] |
| e180 truth non-member (628) | .900 | −.002 [−.005, .001] | +.003 [−.001, .007] | +.004 [−.001, .008] |
| pub truth NP-db member (902) | .780 | .000 [−.004, .004] | −.001 [−.006, .004] | −.001 [−.006, .004] |
| pub truth NP-db non-member (438) | .561 | −.003 [−.009, .004] | **+.010 [.003, .018]** | +.010 [.002, .018] |
| changed queries, np (45) / pub (95) | .767 / .593 | −.001 / −.007 | −.015 / +.008 | +.003 / +.007 |
| changed truth, np (18) / pub (14) | 1.000 / .779 | .000 / +.001 | .000 / −.001 | +.006 / +.003 |

- **Fix, first prediction holds.** Every stratum is within ±.01 and every interval reaches 0.
- **Fix, second prediction fails.** The 32 queries whose truth lost its self-match did not fall: np stays at 1.000, pub moves +.0005.
  - Diagnosis: these are C1 truths, and LIB already ranks them first from their own references. The inflated anb was redundant, so withdrawing it costs nothing.
  - The changed queries as a whole move about 0. The larger shifts elsewhere (np C2 +.009, np member +.006) are on queries the fix did not touch.
  - So they measure the refit's own perturbation: about ±.01 on strata of about 100 queries. Every delta in this table should be read against that scale.
- **Fix, decision.** It costs nothing and makes a shipped ranker train on the same withholding that serving (17e8d11, plus d1242f5's caller-given keys) applies. Ship S2o-nbL-mk only together with kaggle's port of both commits.
  - Without the port, the plain S2o-nbL bundle stays self-consistent (ik14 both sides).
  - Reshipping plain S2o-nbL from current src would mismatch training and serving.
- **LR, predictions mostly fail.**
  - Within ±.01 fails on np C2 (−.014), np member (−.011) and pub non-member (+.010), all with intervals excluding 0 on R0.
  - pub C2 ≤ 0 holds (−.001).
  - C1 ≥ −.003 holds on np (−.001) and fails narrowly on pub (−.0034).
- **LR, the gains hold on the bound; the losses do not.**
  - The pub C3 and non-member gains survive the canonical bound (+.007, +.010; intervals exclude 0).
  - The np losses shrink to −.004 and −.002 there, spanning 0, so they partly ride on which spelling of a key the ranker picks.
- **LR, mechanism.**
  - Gains: C3 truths are unmeasured, so ref_lr is null for them. A library rival whose own references do not match the query gets a negative LR and drops.
  - Losses: NP C2's library rivals get LR > 1 often, as librival found (17 of 19 on its fixed NP C2 rivals), and rise over the truth.
  - So LR is a rival-demotion signal that LIB's similarities do not fully carry, and on NP it misfires.
- **LR, release bar** (new-lines.md, release train): no stratum gain is large, and np C2 loses .014, more than .005. **Not for release.**
  - A version that keeps the C3 demotion without the NP C2 promotion would need LR's denominator conditioned on NP-like rivals. That is librival's closed hard-denominator question (6b2722f), so I don't reopen it here.

