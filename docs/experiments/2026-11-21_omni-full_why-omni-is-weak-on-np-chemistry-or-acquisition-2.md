---
date: 2026-11-21
line: omni-full
arm: why-omni-is-weak-on-np-chemistry-or-acquisition-2
status: legacy
result: omni weak on NP is chemistry not acquisition: e180 at np's acquisition .751 vs np .276; within-pub instrument/CE moves <.10; NN coverage closes <1/4; nn_e180 is largely NP-likeness
topics: omni, np-chemistry, instrument-shift
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26450 at b2b89c7b
---
### 2026-11-21 · omni-full: why omni is weak on NP, chemistry or acquisition · results

Regime: strict HELD_EXCLUDE, bench v3 dev, npspec's population (C2 np 113, pub 769, e180 517), omni_total untrained. Intervals are 95% query bootstraps. Script `data/tmp/omnifull_20261120/omnidom.py`, outputs `omnidom/{queries.parquet, report.json}`, log `omnidom.log`. Exploratory follow-ups: `omnidom_rival.py` and `omnidom_nne.py`, each with its log.

**R1, within pub** (C2):
- By instrument: orbitrap .33 [.29, .37] (421 queries), qtof .24 [.20, .28] (342).
- By library: GNPS .34, Pluskal .32, Spectraverse .32, MassBank .27, MoNA .25, RIKEN .14 [.09, .19].
- By max CE, registered bins: unknown .314 (469), ≤ 25 eV .241 (62), > 25 .251 (238). The script also split > 25 into 25-50 .30 and > 50 .18 [.12, .25], not registered.
- By majority adduct: [M+H]+ .30, other .26.

**R2, np against e180 at matched acquisition:**
- e180 reweighted to np's CE bin × ion mode: .751 [.692, .808].
- Jointly with peak tercile: .736 [.666, .801], covering 97% of np's weight.
- np reads .276.

**R3, nearest training neighbour** (Morgan r2/2048 Tanimoto of the truth to omni's 262k training members), medians:

| pool | to any member | to e180-flagged members | to other members |
|---|---|---|---|
| np | .70 | .26 | .70 |
| pub | .72 | .29 | .72 |
| e180 | .64 | .64 | .46 |

- Omni's RR by NN tercile (pooled edges .61 / .754):
  - np: .41 / .32 / .14, falling;
  - pub: .28 / .31 / .28;
  - e180: .74 / .79 / .78.
- e180 reweighted to np's NN terciles: .769, so the gap does not close.

**Against the registration:**
- R1: instrument within .10 (.09, hit). CE on the registered bins spreads .073 (hit). I had first scored it a miss on the unregistered > 50 bin, which is also pub's most NP-like (median NP-likeness 1.51); within NP-likeness strata its deficit shrinks to about .01-.08 (red team). Libraries spread .20 (RIKEN .14 against GNPS .34), a miss. No library above .45 (hit).
- R2: e180 at np's acquisition .74-.75, at least .70, and the gap at least .40 (hit, on point estimates; the joint read's lower bound is .666).
- R3: np's NN median is *above* e180's (.70 against .64), not .15 below (miss). The within-pool top-bottom difference of at least +.15 misses in all three pools (e180 +.04, pub .00, np -.27). Reweighting closes nothing (miss).
- Reading rule: R1's library split is at least .15 on RIKEN, which the rule reads as public acquisition being a second factor on pub. The cause is not established: RIKEN is NP-heavy (median NP-likeness 1.45 against GNPS's 0.18), though part of its gap survives within NP-likeness strata (for example .18 against .43 in the middle one). R3 closes less than a quarter. By the rule: NP chemistry is hard for omni beyond nearest-neighbour coverage, or np-examples differs in protocol.

**Exploratory, after seeing R3 (not registered):**
- Omni's winning rival is rarely its own training molecule. On failures it is a training member in 3% (np C2), 4% (pub C2) and 7% (e180 C2) of cases, 2.4-3.7 times the base rates (1.2%, 1.2%, 3.1%). That is some pull toward training molecules, far weaker than c2_q's toward library molecules.
- What tracks omni is similarity to the *e180-flagged* training members, not to the rest:
  - pub C2 by nn_e180 (≤ .35 / .35-.5 / .5-.65 / > .65): .21 (542) / .45 (181) / .56 [.43, .68] (41) / .52 (5).
  - pub by nn_other: .29 / .29 / .31 / .27, flat.
  - np by nn_e180: .25 (90) / .34 (21) / .75 (2).
  - Within e180, 516 of 517 truths have nn_e180 above .35, and omni is flat (.76-.78).
  - pub reweighted to e180's nn_e180 distribution reads .535, but 46% of that weight rests on 5 queries.
- **Red-team correction: nn_e180 is largely NP-likeness.** The e180 family is synthetic screening chemistry: its truths' median RDKit NP-likeness is −1.49, against pub's 0.76 and np's 1.51. Within pub C2, high-nn_e180 truths look like it (more aromatic rings and nitrogens, lower fsp3). My check (`omnidom_npl.py`, log `omnidom_npl.log`; OLS of omni RR, 1,000 query bootstraps):
  - pub C2: nn_e180 alone +1.11 [+.86, +1.38]; NP-likeness alone −.107 [−.124, −.090]; both together nn_e180 +.38 [+.01, +.78] and NP-likeness −.085 [−.111, −.060]. The red team, with library, instrument and peak controls and robust intervals, gets nn_e180 +.38 ± .41, which includes 0.
  - pub C2 within NP-likeness terciles, nn_e180 ≤ .35 against > .35: .34 (67) against .48 (189); .27 (224) against .46 (33); .13 (251) against .07 (5).
  - np C2: neither term is clear (nn_e180 alone +.73 [−.01, +1.46]; with both, both intervals span 0). The most NP-like np tercile has no truth with nn_e180 above .35.
  - So in pub, NP-likeness predicts omni even without an e180 neighbour (.34 → .13), and an e180 neighbour helps among the less NP-like (+.14, +.20). Among NP-like truths there are almost no e180 neighbours (5 of 256), so these data cannot separate "no e180-family neighbour" from "NP chemistry is hard for omni". fwd_ll rises with nn_e180 too (.21 → .43 → .53), but fwd-v2 trains on the same molecules, so that does not decide it either.

**Reading** (revised after the red team).
- Acquisition is not what makes omni weak on NP:
  - np is measured by the same lab on the same instrument as e180, and e180 held to np's acquisition mix stays at .74-.75.
  - Inside pub, instrument and CE (registered bins) move omni by under .10. RIKEN's .20 deficit is partly NP chemistry and partly something that survives a chemistry control.
- Close neighbours alone are not it either. np and pub truths have closer training neighbours than e180's, among the 86k non-e180 members (some of pub's closeness is fingerprint saturation on lipids). Omni is flat in nn_other.
- What the data do show is that omni reads well on synthetic, N-rich aromatic chemistry like its e180 family and poorly on NP-like chemistry. nn_e180 and NP-likeness are collinear in pub, and nn_e180 adds at most a little once NP-likeness is in.
- The registered outcome stands as the conclusion: R3 closes under a quarter, so **NP chemistry is hard for omni beyond nearest-neighbour coverage**, or np-examples differs in protocol in a way the metadata does not show. My earlier exploratory reading, "coverage by the e180 family, so the lever is NP training chemistry measured richly", is withdrawn as a conclusion. It survives only as one hypothesis among:
  - (a) training composition: the 67% e180-flagged members are synthetic, and the NP-like members are sparser public spectra. Whether they "dominate the loss" depends on the loss unit: flagged members average 4.6 spectra each (806k in total), unflagged 12.7 (about 1.09M), so they dominate per molecule, not per spectrum;
  - (b) NP fragmentation being intrinsically harder for omni's architecture (glycosides, fused ring systems, few diagnostic losses);
  - (c) for np specifically, multi-drawing truths (corrected below: "multi-truth" was several drawings of one metric-key truth) and protocol.
- For the lead's either/or the answer is still not acquisition modelling. Between (a) and (b) these data do not choose.
- Tests that would separate them:
  - Omni's fit on held kgroups members, crossed by e180 flag and NP-likeness. (a) predicts that unflagged NP-like members fit as well as flagged synthetic ones at matched spectra per molecule; (b) predicts NP-like members fit worse whatever their flag.
  - R3 with fragmentation-relevant similarity (ring system or scaffold) instead of Morgan, which also removes the lipid saturation.
  - np reads split by the truth's drawing count (corrected below; the split is mostly the metric's best-drawing rule).
- Board relevance: np (Enveda's NP examples on timsTOF) is the closest pool to an NP-like hidden board. Omni's .28 there is the number to move. The bottleneck is NP chemistry, not acquisition; whether training data or the model is the fix is open.

**Host cost.** CPU only, all under 2 GB: omnidom wall 34 s, 51 CPU-s, 1.64 GB (262k fingerprints, 1,559 truths); the rival check 4 CPU-s, 0.9 GB; the npspec catalogue-scope scan streamed lazily, 49 CPU-s, 6.4 GB; the NP-likeness check 4 CPU-s, 0.74 GB. GPU: none.

