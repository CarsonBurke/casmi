---
date: 2026-11-21
line: omni-full
arm: c2-s-q-and-familiarity-on-base-failed-queries
status: completed
result: c2_q prefers library rivals, not training-exposed ones: pub C2 offset +.73 SD, library_unexposed +.86 vs exposed +.85; gap concentrated at rival Tanimoto >= .6 (+.35); +2q helps least vs library rivals (+.05)
topics: decision-layer-2q, library-matching, shortcut-leakage
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26326 at b2b89c7b
---
### 2026-11-21 · omni-full: c2's q and familiarity on base-failed queries · results

Regime: strict HELD_EXCLUDE, bench v3 dev, stage 2's shortlist. Base: S2o-nbL out of fold, without + 2q. Failed means base RR < 1.
- Population: truth on the shortlist (pub C2 769, 239 failed; np C2 113, 21 failed; e180 C2 517, 65 failed).
- Rival = base's top non-truth key. Intervals are 95% query bootstraps. Every channel orients higher = truth.
- Script `data/tmp/omnifull_20261120/c2fam.py` (v2 after red team), outputs `c2fam/{queries.parquet, report.json}`, log `c2fam.log`; v1's report kept as `report_v1.json`.
- Rival kinds:
  - exposed: a c2 training molecule;
  - library_unexposed: has a library reference but c2 never trained on it, added in v2 after red team;
  - catalogued: in a catalogue, no library reference;
  - generated.

**Who prefers the rival over the truth, pub C2:**

| rival kind (failed n / solved n) | c2_q, failed | c2_q, solved | omni_total, failed | ΔRR from + 2q, failed | base RR, failed |
|---|---|---|---|---|---|
| exposed (57 / 69) | .61 [.49, .74] | .43 | .74 | +.050 [-.005, +.105] | .31 |
| library_unexposed (6 / 8) | .83 [.50, 1.00] | .38 | .83 | +.05 | .33 |
| catalogued (143 / 239) | .45 | .20 | .71 | +.118 [+.081, +.157] | .29 |
| generated (33 / 214) | .18 | .07 | 1.00 | +.185 [+.084, +.292] | .22 |

Gaps in c2_q's preference (pub C2):

| contrast | failed | solved | failed, rival Tanimoto ≥ .6 / < .6 |
|---|---|---|---|
| exposed - all unexposed (registered) | **+.20 [+.06, +.34]** | +.29 [+.18, +.41] | +.36 / +.06 |
| exposed - catalogued | +.17 [+.02, +.32] | +.23 [+.11, +.36] | +.34 / .00 |
| library (any) - catalogued | +.19 [+.04, +.32] | +.23 [+.10, +.35] | +.35 / +.02 |
| exposed - library_unexposed | -.22 [-.47, +.15] | +.06 [-.29, +.41] | |

- omni's gap on the registered contrast: failed -.03 [-.16, +.09], solved -.12.
- np C2, registered contrast: c2_q +.42 [+.05, +.80] on 8 exposed rivals, omni -.30. Solved: c2_q +.36, omni -.34.
- e180 C2: failed -.06 [-.39, +.29] on 9 exposed rivals, uninformative. Solved +.22 [+.10, +.37].

**M3, matched rows** (both the rival and the truth carry c2_pmi/c2_prior, i.e. the predicted formula's rows; c2_q re-read on the same rows), pub C2, registered contrast:
- failed: c2_q +.19, c2_pmi +.09 (ratio .49), c2_prior +.15 [+.00, +.30];
- solved: c2_q +.31, c2_pmi +.19 (.61), c2_prior +.24.

**M4: c2_q's per-row offset, within-query SD.** Rows: every C2 non-truth key with a Tanimoto from `c2tables/v1/eval`. Query-cluster bootstrap with 200 draws.

| spec | pub | np | e180 |
|---|---|---|---|
| registered: z omni, z fwd_ll, z Tanimoto + exposed | **+.73 [+.68, +.78]** | +.64 [+.53, +.77] | +.24 [+.21, +.26] |
| kinds, reference generated: exposed | +.85 [+.79, +.90] | +.73 [+.61, +.87] | +.36 [+.33, +.39] |
| same: library_unexposed | **+.86 [+.68, 1.00]** (195 rows) | +.46 [-.06, +.86] (31) | +.47 [+.34, +.60] (109) |
| same: catalogued, no library | +.31 | +.27 | +.23 |
| library rows only: exposed vs library_unexposed | **-.00 [-.14, +.18]** | +.26 [-.12, +.69] | -.10 [-.25, +.05] |
| kinds + library × raw Tanimoto: the interaction | +.87 [+.74, 1.02] | +.93 | -.19 |

- Tanimoto coverage is not random: 73% of exposed, 56% of catalogued and 42% of library_unexposed pub rows carry one. The registered Morgan fallback for the rest was not built.

**The selection behind the earlier 92%** (pub C2; c2_q's preference for a library rival / for other rivals):

| rival chosen by | failure by | library rival | other |
|---|---|---|---|
| base | base | .64 (63) | .40 (176) |
| base | + 2q | .78 | .53 |
| + 2q | base | .80 | .54 |
| + 2q | + 2q | .90 (82) | .71 (149) |

**Against the registration:**
- M1, pub C2 failed:
  - exposed .61, below .85-.95 (miss);
  - unexposed .41, below .60-.75 (miss);
  - gap +.20, at least +.15 (hit).
  - np gap +.42, at least +.15 (hit, on 8 rivals). e180 -.06, at most +.10 (hit on the point, uninformative on 9 rivals).
- M1 control: the solved gap is at least +.10 on all three pools (hit).
- M2:
  - omni within ±.05 on pub (-.03, hit), not on np (-.30, miss, 8 rivals).
  - Excess at least +.10: pub +.23, np +.72 (hit). np's excess is mostly omni leaning away.
- M3: c2_pmi at least half of c2_q's gap: failed .49 (miss, just), solved .61 (hit). The prior half carries as much.
- M4 on the registered spec: pub +.73 and np +.64, inside +.3 to +.8, and e180 +.24, smaller. A hit on all three. v1 of this entry scored M4 on an unregistered spec (with a catalogued term, raw Tanimoto) and called it a miss; withdrawn.
- M5: unexposed ≥ +.05 (hit). Exposed +.050 against ≤ +.02 (miss on the point, interval covers it). The order is not resolved: exposed and catalogued intervals overlap, and generated-rival failures sit lower (base RR .22 against .29-.31), so they have more room.
- Reading rule: excess ≥ +.10 and offset ≥ +.3, so the preference is real and c2-specific. **But its registered interpretation, familiarity from training exposure, is wrong.**

**Reading (corrected after red team).**
- c2_q prefers *library* molecules, not the molecules it trained on.
  - Library molecules c2 never saw get the same offset as its training molecules: pub +.86 against +.85, e180 +.47 against +.36.
  - Within library rows, training exposure adds nothing: pub -.00 [-.14, +.18].
  - So it is not memorised spectra. It is something library compounds share: a structure type (commercially available, well-characterised standards) that c2's prior and conditional read both favour. c2_prior carries the gap without any spectrum.
  - That is a hypothesis. The library-vs-catalogue difference has not been decomposed into structural features.
- The preference is concentrated in near analogues. On pub failed, the library-vs-catalogue gap is +.35 where the rival's Tanimoto to the truth is ≥ .6, and about 0 below. M4's library × Tanimoto interaction is +.87 on pub and +.93 on np.
  - So c2 does not prefer library molecules in general. It prefers a library molecule over a close unmeasured relative, which is exactly the C2 case: the truth an unmeasured catalogue neighbour of a measured compound.
  - On e180 the interaction is -.19.
- The 92% of the S2o-nb read came from two selections, not one. The rival was chosen by the + 2q score, which contains c2_q, and failure was read after + 2q. Each alone takes .64 to about .80. Measured on the base, c2_q prefers a library rival in 64% of pub C2 failures, against 40% for other rivals.
- + 2q rescues generated- and catalogued-rival failures (+.19, +.12) and helps least against library rivals (+.05). The ordering is not resolved.
- Design consequence, which changes v1's:
  - The preference is library-ness, and bench C1 truths are library molecules (unexposed, since the pack holds out query keys). A library-aware treatment of c2_q is therefore *not* a bench artifact. Its C1 cost is measurable on bench, as with the analogue self-match.
  - This is the analogue self-match's shape again: evidence that is right for C1 (truth measured) and wrong for C2 (rival measured), entering through + 2q outside the ranker, where nothing can condition it on the candidate being a library row near the truth.
  - The natural first design reads c2_q inside the ranker with in_library and the Tanimoto-free proxies it already has (S2o-nbL + C2Q, against S2o-nbL + 2q), judged on np/pub C2 and C1 under the board mix. The regime gate's identifiability wall applies, so the C1 cost is the number to watch.
  - Not run, per the lead.

**Host cost.** CPU only. v2: wall 30 s, 47 CPU-s, peak RSS 1.45 GB, read 0.58 GB. v1: wall 10 s, 20 CPU-s, 1.43 GB. GPU: none.

