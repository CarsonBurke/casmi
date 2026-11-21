# State of knowledge after 2026-11-20 (integrator, for the lead and all agents)

Sources: every branch's ABLATIONS entries for 2026-11-20 (bench, judge, omni2, omni-scale, omni-full, pairwise,
writer, gpufast, kaggle, libmatch; roster is merged into main), RESULT/NOTES files under `data/tmp/*_20261120/`,
`docs/history/*2026-11-20*`, and the two critiques (`docs/briefs/2026-11-20/macro-1.md`,
`data/tmp/critic_20261120/critique.md`). Numbers come from the measurement file wherever one exists. **[prose]**
means only an ABLATIONS or brief sentence backs the number, with no stored output. **[unrecorded]** means a
measurement file exists but no ABLATIONS entry cites it yet. Paths are relative to the repo root; `wt/<x>` means
`.worktrees/<x>`. CI levels follow the source and are marked: omni W1 reports and panelreads store 90%; bench's
manifest, omni-full's `read.json` (paired bootstrap, `readout.py` L312) and dc2's reports store 95%; kaggle reports
± 1 SE.

Read scope labels this way:
- **dev** = bench v3 / internal eval, 2,750 queries.
  - On dev, inverse, F and c2 never saw C2/C3 query spectra, and the stage boosters are W1's out-of-fold models.
  - Dev is still selection-biased: the np/pub catalogue and NP shortcut, and c2's prior was trained on structures
    covering 1,423 dev keys.
  - fwd-v2 trained on 146 C1 truths.
- **Enveda block** = enveda-series panel bags 0-127.
- **leaky** = the component's weights trained on the panel's own spectra (W1 stages, F, c2, inverse on the held
  series panels; c2 trained on all 2,000 truths of each panel).

## 0. The five things that matter most

1. **No clean incumbent has been read on a held panel yet.**
   - Clean side: omni2's kin2 and omni-kin2 on the 128-bag Enveda block.
   - Leaky side: every stage-1, stage-2, F and q number on a held panel.
   - bench's clean inverse finished training (selection MRR .7779). Its panel read, the W1 refit, F and c2 have not
     run.
   - Every "architecture X vs stage 2" verdict on a held panel is therefore open.
2. **The leak cannot yet be separated from stage 2's lift, and part of it already sits in stage 1.**

   | Row set | Stage 1 | Stage 2 | Lift in RR | Share of stage-1 error removed |
   |---|---|---|---|---|
   | dev e180 C2 (top-500 rows, 536 queries) | .744 | .840 | +.096 | 37% |
   | Enveda block, truth formula (128 queries) | .882 | .967 | +.085 | 72% |

   - The lift is equal in RR points but about twice as large as a share of error removed. That fits leaky F and q
     carrying memorised signal.
   - Rows, cut and n differ, and any leak shared by both stages cancels in the lift.
   - Stage 1 equals omni-kin2 on dev e180 C2 (.744 each). On the block, stage 1 - omni-kin2 is +.084 [.029, .139],
     so stage 1 alone carries about .08 of the apparent leak.
   - Neither "the lift is memorisation" nor "it is not" is supported.
3. **Forward and c2 evidence are strongly complementary, but the trees add something on top.**
   - On dev e180 C2, omni alone .744 and q alone are each far below omni+2q at .830. Stage 2 reads .840 and stage2_q
     .865.
   - The like-for-like comparison (both fusions contain q) leaves omni+2q -.035 short of stage2_q. Overall it is .537
     vs .608.
   - It is not shown on np/pub, where prior and catalogue features dominate: omni alone reads .28 on np/pub C2.
4. **The hidden population is unmeasured.**
   - Every acquisition fact once attributed to the hidden set describes the local rehearsal file (Enveda-180
     records).
   - The absent share a, the C1 share and the prior strength are unidentified.
   - Board transfer k is unidentified: .23 +- .16 near-incumbent vs .72 +- .10 over all arms.
   - One probe, `rows_not_pubchem`, is submitted and unscored.
5. **Several shared "facts" in common.md and the critiques are mis-scoped.** Details in section 2. Three to stop
   repeating:
   - "c2 AUC .989 vs .827" is PMI AUC.
   - "omni wins every C3 row set" is true only when fused with q.
   - "judge R2 .39" is a registered prediction, not a measurement.

## 1. Established (with scope and evidence)

### 1.1 Measurement regime and leakage
| Claim | Number | Scope | Evidence |
|---|---|---|---|
| Leaky pipeline on the Enveda block | all-formula: stage 1 .865, stage 2 .956, fused/issued .961; truth-formula: F .921, q .897; stage 2 keeps 99/100 correct stage-1 heads | 128 bags; archived W1/F/c2 trained on the panel; analogue and library refs masked (253,499 rows) | `data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/compare/complete.json` |
| Stage 2 - stage 1 and fused - stage 2 on the same block, **all-formula** | +.091 [95% .054, .131]; +.005 [95% -.012, .025] | same block; obscurity-weighted versions rest on cluster ESS 2.5 (uninformative); the 253,499 masked-row count is from bench ABLATIONS L20272 | `data/bench/enveda-series/incumbent-pilot-v1/manifest.json` |
| Clean kin2 against leaky components, Enveda block, truth formula | kin2 .782; stage 1 .882, F .921, q .897, stage 2 .967; stage 2 - kin2 +.185 [.132, .240]; F - kin2 +.138 [.084, .197] | n=128; kin2 trained under series guard v2 | `data/e2s/omni/enveda-s1/panelread_kin2.json` (macro-1 cites this as transcript-only; it is file-backed) |
| Clean omni-kin2 on the block | .798; - kin2 +.016 [-.026, .057] (n.s.); omni-inv .818 (+.020 [.003, .038] over omni-kin2), noJ .820 (+.022 [.006, .041]). J vs noJ ties, so something else in the omni-inv recipe helps; it also helps on W1 pub C1 | same | `data/e2s/omni/enveda-s1/panelread_omni-kin2_kin2_omni-inv-kin2_omni-inv-kin2-noJ.json` [unrecorded] |
| c2's PMI is memorised on panel truths | PMI AUC .989 in-sample (kgroups training members) vs .827 on held-out eval truth-formula lists; q .992 vs .960; prior alone .848 | omni2 read | `wt/omni2/ABLATIONS.md` ~L21077 [prose] |
| c2 PMI alone, Enveda served-row pilot vs dev | .96 vs .11 | 128 bags; c2 trained on 100% of panel truths | main `ABLATIONS.md` dc2 entry (L21045+) and `data/tmp/dc2_20261120/panel/` |
| Series guard v3 | vetoes 173,278 fit scans (9.30%); max nearest similarity after the veto <.70; cluster n_eff 77.8 (Enveda) / 804.9 (NP); MDE .079-.095 (Enveda) and .025-.030 (NP) at paired SD .25-.30 | | `data/bench/series-guard/weights-v3/report.json` [via bench prose] |
| Clean inverse refit done | completed 6,727/6,727 steps, best selection MRR .7779 (step of the best not stored), 631 GPU-s; HELD_EXCLUDE plus whole-source v2 guard | bench's own selection set (2,544 spectra), **not a panel RR**; no archived value on the same set for comparison | `data/tmp/bench_20261120/refit/whole-source-v2/inverse-ema-leases/complete.json` [unrecorded] |
| Clean inverse is trained with gpufast's final-query shortcut | training only (not bit-exact: first-step gradient delta 6.28% vs 0.106% repeat); scoring uses the reference kernels | | `wt/gpufast/ABLATIONS.md`, commit db1c131 |

**Other incumbents:**
- W1 donor base built (17.5M draws, 1,369 bags); rankers not fitted.
- Guarded F staged, no lease.
- Clean c2 deferred (88-114 GPU-min, "no clean ancestor").

### 1.2 Hidden set and board
| Claim | Number | Scope | Evidence |
|---|---|---|---|
| The local `test.parquet` is the visible rehearsal | 1,213/1,213 scans bit-for-bit match Enveda-180 training records | the timsTOF, eV, ~79% [M+H]+, ~230 peaks facts describe the rehearsal, not the private set | `data/tmp/hidden_20261120/RESULT.md` |
| Rehearsal writes are in-sample | 398/400 rehearsal bags are `scan` (library copies the served c2 trained on); truth among the writes in 376/400 | | `wt/roster/docs/data.md` L176-214 (roster has no ABLATIONS entry) |
| Board transfer, near-incumbent family | k = .23 +- .16 (GLS with full arm covariance, chi2/dof 1.9; chi2/dof 6.33 at k=1) | 10 arms, exposed archived incumbents | `data/tmp/kaggle_20261120/power/{result.json,transfer_fit.csv}` |
| Board transfer, all 23 arms | k about .72 +- .10, chi2/dof about 5 | | same; omitted by macro-1 and the critique |
| Per-source k | near family: pub -.113 +- .449, np -.139 +- .346, e180 .110 +- .088 (pub and np unidentified). All-arms family: pub .718 +- .109, np .521 +- .127 (chi2/dof 17). These are board-mix weightings of one fit, not separate per-source fits | | same file (prose dropped the SEs) |
| Board power | one-sided alpha .05, power .8, needs 6 touched molecules at rho 1, 16 at .6, 66 at .3; none suffice at .15 | | kaggle ABLATIONS |
| Board fixes gross a·RR_a | about .026 (.002-.05), "transported, not identified" | macro A1 | main `ABLATIONS.md` L16030 |
| C1 share of hidden-public | .23-.25 at every Z; about .16 if hidden C1 read like np C1 | critic's GLS mixture: chi2 50 on 24 arms (poor fit); all of the C1 mass sits in pub/C1, anchored by the old libonly probe (.151) | `data/tmp/critic_20261120/mixture_fit.log` |
| Polarity on dev e180 C2 | negative-only .797 (50) vs positive-only .860 (349); -.039 after scan matching | | `data/tmp/hidden_20261120/RESULT.md` |

### 1.3 Components on dev (bench v3, 2,750 queries; stage 2's top-500 rows; formula folds)
**RETRACTED (omni-full, 11839a4): the A1 column and the A1-vs-stage2_q numbers below are contaminated.** c2's PMI and prior came from a reread keyed per (query, drawing) that skipped drawings, so PMI was missing on 24% of truth rows vs 5% of rivals (np C2 63% vs 8%) and its absence marked the truth. Now joined per metric key; every arm with PMI or c2's prior is refitting. S2, S2e, A2 and A2e have no PMI/prior and stand. Do not cite A1 until the refit lands.

Source: `data/tmp/omnifull_20261120/readout/omni-kin2/read.json` [unrecorded]. CIs there are 95%. Roster `all`.
The `predicted` roster agrees within .005, except np C1 (n=40), where it is about .025 lower.

| cell (n) | stage 1 | stage 2 | stage2_q | omni-kin2 | omni+2q | S2 refit | S2e (e180 in fit) | A1 readout |
|---|---|---|---|---|---|---|---|---|
| all (2750) | .516 | .572 | .608 | .345 | .537 | .576 | .567 | .605 |
| e180 C2 (536) | .744 | .840 | .865 | .744 | .830 | .831 | **.876** | .838 |
| e180 C3 (464) | .128 | .165 | .180 | .181 | .201 | .164 | .157 | .187 |
| np C1 (40) | .893 | .920 | .923 | .297 | .630 | .944 | .919 | .895 |
| np C2 (113) | .809 | .822 | .881 | .276 | .699 | .827 | .830 | .824 |
| np C3 (97) | .359 | .450 | .545 | .265 | .633 | .472 | .369 | **.705** |
| pub C1 (136) | .763 | .768 | .796 | .240 | .534 | .771 | .780 | .693 |
| pub C2 (779) | .715 | .748 | .768 | .286 | .568 | .749 | .740 | .733 |
| pub C3 (585) | .236 | .319 | .390 | .243 | .443 | .339 | .288 | .455 |

**A1 vs stage2_q:**
- Overall -.003 [-.011, .006]. e180 C2 -.027 [-.045, -.010].
- np C3 +.159 [.094, .224]; pub C3 +.065 [.039, .089]; e180 C3 +.007 [-.005, .021].
- pub C1 -.102; np C2 -.057; pub C2 -.035.

A1's inputs:
- Included: omni channels, c2 PMI, prior and q, the PRIOR, LIB and FORM families.
- Not included: the inverse model.

Arms E, E+P, A2-A6, A1-c2p, A1e and A1x, and the interaction-constrained arms (A1-omni×{form,pmi,prior,lib},
A1-pmi×prior), have fitted scores (`.npy`, 17:58-19:02), but `read.json` (17:57) has not been regenerated. Reading
them is a cheap CPU step. The constrained arms test directly whether tree interactions carry stage 2's edge.

### 1.4 Matching, readouts and forward models (W1 same-formula rows, dev)
| Claim | Number | Evidence |
|---|---|---|
| omni (donor-centred matching) over its own emission reference kin | omni-full2 - kin +.046 [.035, .057], n=2,215; positive in every cell except pub/C1 (+.003 n.s.) | `data/e2s/omni/w1/report_omni-full2_kin.json` |
| Same under the series guard | omni-kin2 - kin2 +.042 [.031, .053]; e180 C2/C3 +.065, np/pub +.036 | `data/e2s/omni/w1/report_kin2_omni-kin2_same_formula.json` [unrecorded] |
| omni vs fwd_readout | omni-full2 -.0195 [-.032, -.007] same-formula; omni-kin2 -.032 [-.045, -.020]; ties only on e180 C2/C3 (+.001). Forensics also quotes -.008 [-.018, .002] "unweighted". No file backs that, and it equals kin2 - kin (-.00797 [-.0180, .0019]) to four digits, so it is probably a copy error | same files; forensics L150 |
| fwd_readout - fwd_ll | +.062 (+.046 to +.066 across views). The readout is a listwise MLP fitted 5-fold OOF **on eval labels**, so it had more fitting freedom than omni | `data/tmp/forensics_20261120/RESULT.md` L149, L189 |
| kin ≈ fwd_ll | -.004 [-.015, .007]; kin2 - kin -.008 [-.018, .002] | W1 report files |
| The inverse channel J in omni adds nothing | omni-inv - omni-kin2 -.001 [-.007, .006]; registered prediction was +.015 | `data/e2s/omni/w1/report_omni-kin2_omni-inv-kin2_omni-inv-kin2-noJ_same_formula.json` [unrecorded] |
| F vs c2 with the same prior and fitting freedom | raw F - c2 np +.006 +- .028, pub +.034 +- .015, e180 -.036 +- .018 (1 SE); PMI alone .106/.129/.568; fwd_readout's edge (+.037/+.065/+.042) is not equal freedom | forensics §3.2 |
| Catalogue prior alone (C2 truth-formula) | np .866, pub .453, e180 .023 | forensics L212 (common.md's "pub .472" is anatomy's c2 q, not the prior) |
| Clean omni+q fusion, cross-fitted | omni + w·q (w 3.2-3.4) e180 C2 .817, all .539; interaction or sd-gated weights add nothing | omni2 fusion table [prose; `data/tmp/omni2_20261120/fusion_cf.py`, no stored output] |

### 1.5 c2, prior and the writer
| Claim | Number | Scope | Evidence |
|---|---|---|---|
| No c2 continuation beats served at release | served .6605, mle .6571, listwise .6586 (report2); raw .6584 (report3) | dev | `data/tmp/dc2_20261120/report{2,3}/report.json` (95%) |
| Donor-bank PMI helps only the c2 trained for it | Served c2: donor-bank PMI vs formula-only PMI **-.0385 [-.045, -.032]**. Listwise c2: **+.0279 [.021, .035]**. Listwise vs served bank PMI +.052 [.046, .058] (training objective, not centring alone). Served bank serving in fusion -.0015 [-.0029, .0000]. Causes measured: donors resembling the truth subtract its evidence (up to a third of the deficit) and donor noise | dev; PMI + b = q, so every two-term order is q + c×b, and a better PMI cannot surface where the prior is rewarded | main `ABLATIONS.md` L21245-21262, L21406 |
| c2 carries a large structure preference, F almost none | native minus unrelated-donor margin: c2 q +9.21 [6.78, 11.45] nats; F +.40 [-.13, 1.06] | | main `ABLATIONS.md` L13188 |
| c2's best prior weight on np | about 3× built-in (+.093 +- .029) | dev | same region [prose] |
| c2 2×2 interaction vs row accuracy | interaction .93 [.90, .97] vs row .80 (pub, 170/97/156 pairs); np .95 vs .81; near isomers (Tanimoto >= .7, 26 pairs) .77 | selected measured pairs, mostly lipids and glycosides; 162/218 pairs below Tanimoto .5 | `docs/history/rethink-2026-11-20.md` §8 T1 |
| The 2×2 assay saturates for every scorer | c2, PMI, fwd_readout and W1 each recover 71/75 joint assignments | it does not separate scorers | main `ABLATIONS.md` L11896, L20856 |
| Writer reach of c2's 512 writes at W1's formula | .894 / .662 / .784 (e180/pub/np C3); @25 .849/.614/.773; union with roster .907/.851/.979 | v3 C3 = simulated deletion; 0/1,146 exact truths in c2's pack, but half-core series members in training for e180 99.4%, np 86.6%, pub 81.4% | `data/tmp/writer_20261120/reach_v3/summary.json`; writer ABLATIONS |
| Series-absent reach | pub with 0 series members: .32 @512 (.05 @1). novel_z under hold-out: direct .180, within two edits .203; BRICS-fragment recombination ceiling about .55 | | `data/tmp/writer_20261120/reach_novel/` |
| Placement | hybrid `indep`, panel held out: +.0085 [.0042, .0127], e180 C3 +.048; uniform slot shift 0 is optimal on every panel | | `data/tmp/writer_20261120/place/` |
| Gate | `nomem` LOPO +.0016 [-.0022, .0054]; `full` LOPO -.0080; EM label-shift estimates .79 absent vs .37 true across labs | incumbent's insert rule in-sample, so biased toward release | `data/tmp/gate_20261120/RESULT.md` |

### 1.6 Library, pairwise, other reads
- **libmatch, dev.** Served-panel references are withheld.
  - `lib_sim_max` reads pub C1 .614 and np C1 .912, against release .794 and .923.
  - Of 136 pub C1 queries: 16 have only copies of the query (in effect C2), 23 have only references the incumbent
    filters out, 20 lose to a rival's reference, 77 win.
  - Hand rules lift pub .614 to .710 (cross-mode variant) and .724 (all three rules, DESIGN.md L160), and np .912 to
    .941. Reference-only ceiling without the 16 copy-only queries: .88.
  - Learned calibration control (GBM over reference features):
    - pub C1 .683/.703; np-series C1 .864 vs rule .816.
    - On 4 scans × 4 drawn references the rule scores .613, so no lift.
    - Fused on the class mix +.004, but pub C1 falls (.739 vs .768).
    - On served lists it puts the null above every referenced rival in 92.1% (np-series) and 99.8% (enveda-series)
      of lists. The effect on panel RR is unread.
  - The learned reader has no result: epoch 0 is partial, and the full run awaits approval.
  - Evidence: `data/tmp/libmatch_20261120/DESIGN.md`, `data/libmatch/control/v1/read/`.
- **Pairwise witness, guard-clean.**
  - W vs unary +.0044 [-.0069, .0159] on 1,491 Tanimoto >= .7 pairs. This excludes the predicted +.03.
  - Roster RR differences all span 0.
  - Evidence: `wt/pairwise/docs/history/pairwise-2026-11-20/RESULT.md`.
- **Anatomy (dev, leaky stage 2, TreeSHAP).**
  - Prior "needed" for the truth-at-#1 call: np C2 .308, pub C2 .278, e180 C2 .062.
  - Counterfactual refit without PRIOR: pub C2 -.172, np C2 -.172, pub C3 **+.072**.
  - In pub C2 losses, READ+REF favours the truth over every rival above it in .060. It favours the truth per pair in
    about 24% of pairs, and in those the rival was more popular 88% of the time.
  - In e180 C2 losses, READ alone favours the truth in .429, and analogues mislead (REF -.34 to -.47 on analogue
    >= .8).
  - Evidence: `data/tmp/anatomy_20261120/RESULT.md`.
- **Stage-2 forward dependence.**
  - Forward-tie intervention: historical .788 to .698; H1 .385 to .256.
  - noFWD refit costs -.023 to -.060 on e180, pub C2, pub C3 and np C3.
  - Evidence: main `ABLATIONS.md` H1 entries (L18406-18414, L20864); anatomy.
- **Closed today as implemented:**
  - Occam penalties: -.362; direct stage 2 -.0001.
  - Decode max-formula: -.0018; LOPO -.021.
  - Transport (np): structure-only control .902 beats all spectral arms.
  - Floor mismatch: false. Corpus e180 has .90 of peaks below 1% of base.
  - Copies inflate pub C1 by .011.
  - Evidence: main `ABLATIONS.md` L20769; `data/tmp/{decode,transport,floor,mirror}_20261120/`.

## 2. Refuted or corrected today

| Claim | Correction | Why |
|---|---|---|
| The hidden test is timsTOF 20/40/60 eV, ~79% [M+H]+, ~230 peaks | These describe the rehearsal file (Enveda-180 records). The private set's acquisition and chemistry are unknown. | Bit-for-bit scan match (`hidden_20261120`). This also undercuts the stated reason H1 was retired (it "does not match the hidden test"). common.md still asserts the hidden profile in its H1 section. |
| omni lost to fwd_readout (.292 vs .308) | Wrong reference. omni +.046 over kin. | fwd_readout = fwd_ll + readout fitted on eval labels (+.062). |
| omni ≈ fwd_readout (common.md) | Holds on e180 only. Overall -.0195 [-.032, -.007]; guard-clean -.032. | Same files. fwd_readout's extra freedom is not controlled. |
| "omni wins on every C3 row set" (lead, common.md) | Standalone omni loses np C3 (.265 vs stage2_q .545) and pub C3 (.243 vs .390), and ties e180 C3. omni+2q or A1 wins every C3 cell. | read.json |
| The inverse channel adds about +.015 to omni | -.001 | W1 report [unrecorded] |
| Board transfer k ≈ .35-.38 | .23 +- .16 (near family). The old fit assumed independent errors, but deltas share the reference's 133 draws (mean error correlation .29 to .59). | kaggle |
| A `top1` probe pins the absent share a | It reads about a + z, and its SD is about .013-.014 conditional. Dropped; only `rows_not_pubchem` went ahead. | kaggle red team |
| The c2 2×2 gap (.93 vs .80) is "the cost of not donor-centring" (critique) | Background-mean centring does not recover it (row_A falls .81 to .61). Only subtracting c2's own prior helps (two-row .83 pub vs raw .80). | rethink T1 |
| "c2 AUC .989 in-sample vs .827 held out" (common.md, critique) | That is **PMI** AUC (q is .992 vs .960), from omni2, not dc2. | `wt/omni2/ABLATIONS.md` |
| "Lower NLL never improved ranking" | Four cases plus F library conditioning (+.17 nats, RR -.044). Forensics' own status line is narrower: an NLL objective can improve without ranking better. | forensics §5.3 |
| ".61 against a .98 ceiling" for C1 (common.md, critique) | .978 is a perfect order of the *issued* list. The reference-only ceiling is .88 (after removing 16 copy-only queries). Release is .794. | libmatch, mirror, anatomy |
| macro-1: "true-novelty reach unmeasured" | Measured later the same day: series-absent .18 direct, recombination ceiling .55. | writer |
| dc2: offset is a nuisance; serve donor-centred | Withdrawn. The offset is signal on dev, and donor-bank serving loses -.0015. | dc2 |
| Writer: e180 recombines building blocks | Replaced by the half-core series count (e180 99.4% have series members in training). | writer f089ae0 |
| Rethink: "scorers barely read spectrum"; writer .63 to .06 offset-free | Revised by T1; centring withdrawn. | rethink |
| macro: a ≈ .33 or less; relatives and reference-simulator centres | Withdrawn or rejected; relatives fused equal placebo +-.01. | macro entries |
| Judge R2 .52 [.45, .60] | Re-registered before training at .39 [.30, .50]. **Not measured yet.** `runs/judge/v2_base_f0/r2/` is empty. | judge |
| bench `incumbent_compare.py` conditional reads | Joined answers' qid to input qid (10/128 truths matched). bench's numeric-join fix maps through `molecule_id`. B1 above comes after the fix. | omni2 report; bench |

## 3. Contradictions and what would resolve each

1. **Size of the memorisation gap.**
   - The claims: ".14-.18" (macro-1), from clean kin2 .782 vs leaky F .921 and leaky stage 2 .967.
   - Problem: kin2 is a weaker architecture even without any leak. On dev, kin ≈ fwd_ll, which is .062 below
     fwd_readout. There is no dev kin2 number on e180 C2.
   - Additive difference-in-differences: (.967 - .798) - (.840 - .744) = .073 for stage 2 against omni-kin2. The
     single-stage version, stage 1 against omni-kin2 (tied at .744 on dev), gives +.084 on the block.
   - Both are probably underestimates: stage 2 sits at a .967 ceiling, and on an error-ratio scale the gap is
     larger.
   - Both are unreliable:
     - Dev is all-formula top-500; the block is truth-formula.
     - The block's stage-1 shortlist cut is leaky.
     - 71% of panel spectra are truncated at 128 peaks.
     - n=128.
   - Plausible range: about .07 to .18. Not identified.
   - **Resolve:** bench's clean inverse, F and W1 refit read on the same block, then on the NP series.
2. **Is stage 2's lift memorisation?**
   - Equal RR lift (+.096 dev e180 C2, +.085 block) is uninformative. As a share of stage-1 error removed it is 37%
     vs 72%.
   - bench's earlier finding: rank-matched internal queries predicted +.13 vs +.017 on H1 (judge doc citing bench),
     on an acquisition-shifted panel.
   - **Resolve:** the clean W1 refit on the series panels; S2 vs S2e on the panel.
3. **omni vs fwd_readout.**
   - Three numbers are in circulation: -.008 (unweighted), -.0195 (same-formula) and -.032 (guard-clean). common.md
     says "≈".
   - fwd_readout was fitted on eval labels; omni-kin2 on "seen" queries is -.113 vs fwd_readout, against -.026 on
     untrained queries (`report_omni-kin2_{seen,untrained}_same_formula.json`).
   - **Resolve:** forensics' proposed read. Fit fwd_readout's OOF recipe on omni's outputs and compare on identical
     scored rows, excluding the 146 seen C1 truths.
4. **omni's gain on the panel.** +.042 on W1 rows vs +.016 n.s. on the Enveda block. **Resolve:** NP-series read
   (n_eff 805), and the full-peak (512) arm already queued.
5. **Board transfer k.**
   - The estimates: .23 +- .16 (near family), .72 +- .10 (all arms), macro .5-.7, and rethink's single paired
     difference (CI about [-.2, .6]).
   - Reweightings attribute all of +.014 to either C2 or C3.
   - "Per-source instability" (macro-1, critique) is not shown: pub and np SEs are .35-.45.
   - **Resolve:** nothing offline. Planned subset probes with large rho.
6. **C1 share and the value of library matching.**
   - The estimates: .23-.25 (mixture fit, poor chi2, old libonly lists) vs about .16 (np-like C1).
   - The ".98 ceiling" is mislabelled; the reference-only ceiling is .88.
   - **Resolve:** the `rows_library` probe (eval-like prediction .04-.12; the critic's share implies .20-.23).
7. **Absent share a.**
   - "Absent truths are a smaller lever" (common.md, macro working branch a ≈ .1-.2) vs macro-1 "a ≈ .3-.4"
     (underived, from notebooks). The A1 equation gives a·RR_a ≈ .026.
   - **Resolve:** `rows_not_pubchem` (submitted, 58641629). Pre-registered eval-like .12-.17; a ≈ .1-.2 implies
     .035-.07.
8. **Does c2 prefer its own writes over catalogue truths?**
   - Yes (common.md).
   - No (writer): self-preference does not dominate (`indep` - `indep_noc2` +.014/+.024). The loss comes from the
     member/hypothesis offset misplacing across labs (e180 C2 -.098 when e180 is held out).
   - **Resolve:** gate/placement on a fresh lab (`data/bench/fresh/v1`) with an OOF insert rule.
9. **pmi vs raw c2.** T1 and the 75-pair read favour pmi (61 vs 52 placements). Astra's panels (D0) favour raw c2 on
   every near and mid cell. **Resolve:** read both on a clean panel with a clean c2; the current c2 has seen every
   panel truth.
10. **Donor-centring helps (omni) but not as served for c2 (dc2).**
    - Not necessarily a contradiction. Centring helps where the model was trained centred: omni does +.046, and
      listwise c2's bank PMI does +.028. Applied post hoc to the served c2's PMI it hurts (-.0385). In fusion, a
      centred PMI also competes with a prior that dev rewards.
    - The deciding row set is one where the prior is uninformative: the Enveda panel, prior alone about .006. There,
      c2 is leaky.
    - **Resolve:** clean c2, or dc2's PMI on clean held panels.
11. **Internal eval "not spectral leakage" (common.md) vs fwd-v2 trained on 146 C1 truths (forensics).** C1 cells of
    dev are mildly leaky for F-containing scores. Exclude those truths in any F or readout comparison.
12. **Judge row counts.** "48 rows per member" (critique) vs §2.8 "about 50 per bag" vs logs at 77-87 rows. The order
    of magnitude against about 5,400 served holds.
13. **Minor:**
    - libmatch provenance 10/24 (ABLATIONS) vs 11/24 (DESIGN.md).
    - Writer reach .667/.794 (eval_lists `written`) vs .662/.784 (reach_v3).
    - Anatomy cannot reproduce common.md's np prior .854: it gets .800 (prior_gap) or .867 (refit); forensics gets
      .866.

## 4. Open questions, ranked by how much the answer would change the final system

1. **Clean incumbents on the held panels** (bench: inverse read staging; W1, F, c2 pending).
   - This decides whether the evidence trunk is a new model (judge or omni lineage) or the stack. It also decides
     whether any dev or panel comparison so far is informative.
   - If clean stage 2 stays near .90 on the Enveda block, the stack reads spectra well and the hidden deficit is
     population (prior or selection), so calibration becomes the lever.
   - If clean stage 2 falls toward kin2 or omni, the scorer is the lever.
2. **The hidden population: a, C1 share, prior strength.**
   - This sets how the budget splits between generation (writer and gate), library reading (libmatch) and present-truth
     ranking, and the prior's weight.
   - `rows_not_pubchem` is pending. The NP-head, `rows_library` and protonated probes are designed or built but not
     submitted.
3. **What stage 2's lift is made of.**
   - Candidates: forward and inverse complementarity, tree interactions, selection learning via the prior, or e180 in
     training (S2e .876 vs S2 .831 on e180 C2).
   - omni-full's E vs E+P vs A1 arms and the interaction-constrained arms answer this on dev. They are fitted and
     only need reading.
   - If E plus a separate prior ties A1, the end-state design (evidence model + small prior) is supported. If it
     doesn't, the interaction carries signal a factored design loses.
4. **Does training on served rosters close the train/serve gap?**
   - Judge R1 epoch 2 is .697 on pack lists. R2 on fold-0 internal C2 is unmeasured; the epoch-3 dev read
     (`wt/judge/runs/judge/v2_base_f0/dev_epoch2.parquet`, 18:54) is unrecorded.
   - omni-scale phase 2 (whole-pool mined lists) has not run: crashed draw, dtype fixes committed.
   - Roster v2's edit routes and an OOF writer are not built.
5. **Clean c2.** Is c2's value (q in stage2_q, inserts, PMI) present without exposure? PMI reads .96 leaky vs .11 on
   dev. This decides whether c2 stays a scorer or becomes only a proposer. Deferred at 88-114 GPU-min.
6. **Do donor-centred matching and a learned readout add?** Proposed in forensics, unrun.
7. **Ceiling on real rosters.**
   - The .92/.987 reference ceilings were measured with 2-35 rivals. Real rosters have about 300-5,400.
   - Cross-collection references lose a third of near pairs.
   - Near isomers are 22% of blockers; pairwise found no differential signal (+.004).
8. **C1 reading.** Learned cross-collection reader vs rules (.710 pub, .88 reference-only ceiling). Its weight depends
   on question 2.
9. **Series-absent generation.** BRICS recombination enumeration toward the .55 fragment ceiling. Its weight depends
   on a.
10. **Peaks.** Does omni at 512 peaks (queued 22419/22420) gain where every graft was null? Prediction: only for a
    model trained to censor at the lower floor.

## 5. Mechanisms: best current explanation and where it is untested

**Donor-centred matching (omni +.046 over kin; +.042 guard-clean)**
- Explanation: subtracting the mean score of the same candidate under other bags of the formula group removes
  per-structure offsets. The loss then rewards only spectrum-specific fit, so the model learns what distinguishes
  isomers rather than which structures are typical.
- Tested: the whole package against the same emission, on identical rows, both pre-guard and guard-clean.
- dc2 adds a consistent data point: centring pays only in a model trained with it.
  - Listwise c2's donor-bank PMI: +.028.
  - The served c2's bank PMI applied post hoc: -.0385, partly because donors that resemble the truth subtract its
    evidence.
  - So the gain is plausibly the training signal (gradient only along spectrum-specific contrasts), not the
    subtraction at serving.
- Untested:
  - Offset cancellation as *the* cause. The R-centring check (main L13242) never ran.
  - Whether it adds to a learned readout.
  - Why it shrinks to +.016 n.s. on the Enveda block.
- Scope: alone it has no prior, so it reads .28 on np/pub C2 against .74 on e180 C2. It is an evidence term, not a
  ranker.

**Learned readouts (fwd_readout +.062 over fwd_ll; A1 ties stage2_q overall)**
- Explanation: a discriminative listwise readout re-weights per-peak evidence toward what separates candidates;
  likelihood weights all peaks for mass coverage. This matches "every measured gain came from a discriminative
  stage".
- Untested: the mechanism itself.
- Confounded:
  - fwd_readout was fitted on eval labels, out of fold.
  - Its gap to omni grows on "seen" queries (-.113 vs -.026), which suggests part of its edge is exposure.
- The pub C1 loss of A1 (-.102) points to C1 depending on inverse or analogue inputs that A1 lacks. Unverified.

**c2's prior (structure offset)**
- Explanation: q = PMI + a learned structure prior. The prior encodes what library molecules look like, and that is
  what the panels select for. Evidence:
  - c2's donor margin is +9.2 nats vs F's +.4.
  - The catalogue prior alone reads .87 on np, .45 on pub and .02 on e180.
  - Removing any share of the prior loses on dev.
  - The best np weight is about 3× built-in.
  - noPRIOR helps pub C3 (+.072), consistent with the prior hurting where truths are unfamiliar.
- Memorisation is shown for PMI (AUC .989 vs .827; .96 vs .11). For the prior it is plausible: it was trained on
  structures covering 1,423 dev keys, and A1-c2p is unread.
- Untested: the prior's correct weight on any hidden-like population, and how much of q's value survives a clean c2.

**Stage 2's lift over stage 1** (dev all +.056; e180 C2 +.096, e180 C3 +.037, pub C3 +.083, np C3 +.091, pub C2
+.033, np C2 +.013, np C1 +.027 (n=40), pub C1 +.005)
- Best explanation: stage 2 adds the forward channel, which is complementary to the inverse and catalogue channels
  stage 1 reads. Evidence:
  - The noFWD refit costs .023-.060.
  - The forward-tie intervention collapses stage 2 on both dev and H1.
  - On e180 C2, stage 1 (inverse + catalogue), fwd_readout (forward) and omni (forward) all sit at about .744 (forensics
    prose L155: .743/.744/.741), but forward + c2 (omni+2q) reaches .830.
  - The lift is concentrated where the prior is weak (e180 C2, C3), not where catalogue features already decide (np C2,
    C1).
- Open alternatives:
  - The trees' interactions. stage2_q beats omni+2q by .035 on e180 C2. SHAP's largest off-diagonal there is
    OMNI×C2Q .333, which is descriptive only.
  - Training-population effects: S2e .876 vs S2 .831, with e180 in the fit.
  - Leakage: unseparated on the panels (section 3 items 1-2). It cannot explain the dev lift, where the stage inputs
    did not see C2/C3 query spectra.
- Untested: E vs E+P vs A1 and the interaction-constrained arms (fitted, unread); clean W1 on panels.

**Library similarity (lib_sim_max pub C1 .614 vs np .912)**
- Explanation: the loss is reach and calibration, not the similarity itself.
  - Of 136 pub C1 queries, 16 have only copies of the query, 23 have only references the incumbent filters out,
    and 20 lose to a rival's reference (often from the query's own collection, adduct-mismatched or sparse).
  - Hand rules recover .614 to .710.
  - Near analogues mislead on e180, and relatives add nothing fused.
- Untested:
  - A learned cross-collection reader (epoch 0 partial).
  - Whether hidden C1 resemble pub C1 or np C1. That decides whether C1 is .16 or .25 of the board.
  - The effect on panel RR of the GBM placing the null above referenced rivals (92-99.8% of served lists).

## 6. Claims I could not trace to a measurement
- fwd_readout .744 on dev e180 C2 (common.md): forensics prose (RESULT.md L155) only. The nearest stored table is
  judge design §4's .745 (`wt/judge/docs/judge-design-2026-11-20.md` L570).
- omni .741 / stage 2 .838 / stage2_q .861 / omni+c2 .817 and .539 (omni2 fusion table): scripts exist in
  `data/tmp/omni2_20261120/` but no outputs are stored. read.json gives close equivalents with omni-kin2.
- PMI AUC .989/.827 and c2's 3× np prior weight: ABLATIONS prose only.
- Series guard v3 figures: cited from `weights-v3/report.json` via prose; I did not open the report.
- macro-1's process claims (29% of lease-minutes failed, lead bash counts): transcript only.
- "Public notebooks put the C3 share near .39" (macro-1): marked underived at the source.

## RETRACTED: "a clean panel proxy matches the board" (lead, 2026-11-21; refuted the same day, see the end of this section)

Bench mixed the clean inverse's standalone RR@25 at the posterior's population weights (e180-like .14, NP-like .86):
.554 (.534-.584 across e = .08-.23), or .557 with in-window NP dev. The board's implied present-truth RR for .510's whole
stack is .56 [.48, .63] (tied) or .62 [.48, .81] (untied).

So the clean inverse alone, on guard-clean panels, matches what .510's full stack achieves on present truths on the
board. That fits omni-full's leakage bound: on NP, the stack's gain over the inverse comes from the prior and c2, which
aren't guard-clean.

This is a working hypothesis, not a measurement: the two numbers come from different systems and different scopes.
If it holds, the guard-clean NP+Enveda panel at these weights is the development target, and only gains measured with
guard-clean channels there should be expected to transfer.

The test: bench's clean full stack (guarded F, then guard-clean c2 and rankers) on the same panel. If the clean stack
reads well above about .56 there, either the board deficit has another cause or the hypothesis is wrong.

Caveat on the proxy (same day): on bench v3 eval np C2 (113 queries, out of fold), omni-full reads W1's inverse
channels at about .16 RR@25 standalone. Inverse plus the explicit prior reads .83, and the full stack .89. The "GUID"
term turned out to be the prior route, not a leak. Bench's .51 is a different model (the clean refit), a different
panel (np-series dev) and a different candidate set (the full truth-formula catalogue). Until the two are reconciled
on one scope, the proxy hypothesis above is unconfirmed. Also on NP: with GUID removed, fwd/omni add +.19, so the
spectral lever exists there but is masked by what the prior already credits.

Refuted (same day). Bench scored its clean refit inverse (f844f216, EMA 4805) on omni-full's exact scope: the same 113
strict bench-v3 C2 NP bags, the same pool, stereo-free tautomer-canonical keys, expected ties. Job 22532; data in
data/tmp/bench_20261120/refit/whole-source-v2/matched-inverse/np/result.json.

| Score (joint mean) | Catalogued keys | All keys |
|---|---|---|
| inv_v3 (W1's inverse) | .324 | .152 |
| refit f844f216 | .259 | .089 |
| refit - inv_v3, paired | -.065 [-.112, -.021] | -.063 [-.103, -.027] |

The XE-mean readout gives the same direction with intervals touching zero. So bench's .508 on np-series dev is a panel
effect: np-series is much easier than bench v3 np, and the refit is no better than inv_v3, worse on the joint mean.
On a matched NP scope the clean inverse alone reads about .26-.32 over catalogued keys and .09-.15 over all keys, far
below the board's implied present-truth RR of about .56. The .554 match was a coincidence of an easy panel, and
np-series dev numbers do not stand for the board's NP. What closes the gap on the board is still unknown: the prior,
c2 and the rankers are the candidates (inverse plus the explicit prior reads .83 out of fold, full stack .89, neither
guard-clean). Why np-series is easier (catalogue width, formula overlap, family selection) is open; bench's
formula-overlap stratum shows median catalogue widths of 992 against 39.
