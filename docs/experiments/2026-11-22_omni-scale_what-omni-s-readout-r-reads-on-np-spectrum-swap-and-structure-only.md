---
date: 2026-11-22
line: omni-scale
arm: what-omni-s-readout-r-reads-on-np-spectrum-swap-and-structure-only
status: completed
result: omni-kin2's R on NP is spectrum-grounded, not a candidate-constant structure prior (not a second inverse in the lead's sense). Under a same-formula foreign spectrum its candidate order carries over about as much as ll's (ρ .33 against .39, corrected) and a truth falls from its own .95-.99 percentile to .44-.56; fingerprints predict about none of R (R² ≤ .04). On NP, R moves with the same edge evidence as ll (ρ .73), and the qtof calibration moves it by .51 of its SD toward the truth, spectrum-specifically. Truth and rival explain the same peaks (Jaccard .83-.95, against .36-.47 by chance), so there is no peak-set lever
topics: omni, np-chemistry, domain-token, instrument-shift, forward-model
parent: 2026-11-22_omni-scale_np-far-scaffold-misses-and-where-omni-s-np-ranking-comes-from.md
code: none (CPU scripts in scratch); R's inputs per src/casmi/omni/readout.py
runs: kin2 (runs/omni/ladder/omni-kin2/ema_2822.pt, fp16) scores on disk: the W1 forced-timstof (native) and forced-qtof tables (mlq 23206), np500 (verifier table)
scratch: data/tmp/omniscale_20261121/rprobe/{prediction.md, probe.py, p2.py, p3b.py, *.parquet}
---

## 2026-11-22: what-omni-s-readout-r-reads-on-np-spectrum-swap-and-structure-only (omni-scale)

**Question (lead, 9811aac6).** What does R read that separates NP truths on hits: the candidate's chemistry (a
structure prior), the acquisition channel, or the spectrum's peak explanation? If it is mostly chemistry, omni on NP
is a second inverse, and NP effort belongs in inverse2's bag model.

**Prior records (`records find "structure prior"`).**
- `2026-11-22_inverse2_inverse5-is-the-inverse-s-np-qtof-minus-own-gain-a-structure.md`: the inverse's np gain
  from qtof over timstof is a structure prior. One common shift recovers 1.00 of it.
- `2026-11-19_legacy_toy-prior.md`: a structure-only prior is at chance NP-vs-NP once matched.
- The parent record: on NP, ll is flat and R decides.

**How the cut is made.**
- R sees a candidate only through its edges: S's row state (the chemistry embedding of a fragment row), Q's q_p (the
  peak), and the edge scalars (log share, dmz, ppm, gate). The domain enters only Q's calibration heads, so it reaches
  R only through dmz and log share.
- A true input ablation needs model reruns on the GPU. This record is the CPU decomposition from scores already on
  disk.
- **P1, natural spectrum swap.** Candidate pools are formula-matched, so W1 queries with the same formula and
  different truths share candidates. That makes a model-free test: any structure prior, whatever its
  representation, keeps its candidate order under a foreign spectrum.
- **P2, structure-only model.** A ridge regression from Morgan-2 bits to the within-query-centred R, cross-validated
  by formula.
- **P3, acquisition channel.** The forced qtof minus forced timstof change in R.
- **P4, spectrum explanation.** The within-query correlation of R with ll.

**Prediction.** Registered before the read in `rprobe/prediction.md`, with its rule.

### Results (kin2, W1; 90% intervals; P1 bootstraps over formula clusters)
| read | np | e180 | pub |
|---|---|---|---|
| P1 ρ(R under A, R under B), shared candidates, unordered pairs | .25 [.12, .34] (60 pairs, 34 formulas) | .51 [.47, .58] (61) | .23 [.19, .31] (191) |
| P1 ρ(ll under A, ll under B), control | .42 [.26, .68] | .27 [.15, .40] | .28 [.16, .38] |
| P1 A's truth: R percentile under B's spectrum, hits | .49 [.22, .57] (8) | .15 [.13, .36] (9) | .33 [.28, .46] (46) |
| … under its own spectrum, hits | .94 | 1.00 | 1.00 |
| P1 the same, misses: foreign / own | .47 / .93 (56) | .15 / 1.00 (2) | .42 / .95 (219) |
| P2 structure-only within-query R² of R (ll) | .04 (−.01) | .00 (.10) | .02 (−.02) |
| P2 per-query ρ(R, structure-only R̂) | .13 | .05 | .13 |
| P2 truth's structure-only percentile on hits; share in the top 5% | .78; .15 (47) | .53; .03 (413) | .62; .06 (249) |
| P3 SD of the qtof − timstof change in R, over SD(R) (ll's in brackets) | .51 (.14) | .23 (.10) | .69 (.24) |
| P3 ρ(R timstof, R qtof) | .957 | .976 | .954 |
| P4 within-query ρ(R, ll) | .73 [.70, .76] | .22 [.19, .25] | .64 [.62, .66] |

**Calls against the predictions.**
- P1 np:
  - ρ(R) was predicted at .55 and read .25: falsified low.
  - ρ(ll) was predicted at .30 and read .42: held.
  - The hits' foreign percentile was predicted at .80 and read .49 (n 8): falsified low.
- P1 e180:
  - ρ(R) held at .51.
  - The foreign percentile was predicted at .65 and read .15: falsified low.
- P2:
  - R's R² was predicted at .30 on np and read .04: falsified low.
  - The hits' top-5% share was predicted at .55 and read .15: falsified low.
- P3:
  - np was predicted at .25 [.15, .40] and read .51: falsified high.
  - e180 held at .23.
- P4:
  - np was predicted at .25 and read .73: falsified high.
  - e180 held at .22.
- **The rule's spectrum-grounded branch is met.** It requires np ρ(R) ≤ ρ(ll) + .10 (.25 ≤ .52) and a foreign
  percentile ≤ .70 (.49).

### Exploratory (after the registered read, `p3b.py`): is the qtof change in R a common structure shift?
- The qtof − timstof change in R, centred within each query, was regressed on the mean change for the same candidate
  in other queries (leave-one-query-out).
  - It explains R² .07 on np, .00 on e180 and .05 on pub.
  - Coverage is thin: only 16% of np cells have the candidate in another list.
- The truth's centred change is +1.06 on np, −1.38 on e180 and +1.25 on pub.
- So the qtof calibration lifts the truth's R on NP spectra and lowers it on e180, as in the inverse. But it isn't
  one candidate-constant axis: unlike inverse5's u, it depends on the spectrum. That fits the calibration-route
  finding: under timstof calibration, the truth's own edges on NP spectra (dmz, log share) look worse.

### Reading
- **R on NP is spectrum-grounded.** It is not a chemistry prior, so omni on NP is not a second inverse.
  - Under a foreign same-formula spectrum, R's candidate order carries over less than ll's does.
  - A hit's truth drops to about the median of the list.
  - Fingerprints predict almost none of R. A mild tilt remains: the truth's structure-only percentile on hits is
    .78, but only 15% of truths are in the top 5%.
- **On NP, R amplifies the evidence ll uses.**
  - R tracks ll within query (ρ .73), with about twice ll's spread (1.26 against .57).
  - It is about three times as sensitive to the acquisition calibration (.51 of its SD against ll's .14).
  - R weighs the same peak explanations more sharply, and its NP accuracy is bounded by the same evidence. That
    matches the parent record: the truth and rival have equal ≤ 3-cut evidence, and the residual is near chance.
- **On e180, R carries more candidate-constant order** (.51 against ll's .27) and correlates weakly with ll (.22).
  The order that carries over doesn't favour the truth (foreign percentile .15). This is where a structure component
  in R lives, and it isn't on NP.
- **Consequence for NP effort.**
  - omni's NP ceiling is evidence-limited, not prior-limited. Making R more or less chemistry-aware won't move NP.
  - The levers that act on omni's NP evidence are calibration (P3 is where R moves) and in-regime NP training data.
    That second lever is model.md §2.11's implication.
  - This doesn't show that the inverse's bag model is where NP effort belongs. It shows that omni's NP signal isn't
    the inverse's kind.

**Caveats.**
- np hits that share a formula with another W1 query are few (8 in P1), so P1's hit percentile is wide. The misses
  (56) and P2 (47 hits) agree with it.
- Morgan bits are a weak structure model. P1 is the representation-free test.
- The GPU input ablation (S's row states shuffled within a query, q_p shuffled, edge scalars zeroed) would split R's
  spectrum dependence into peak identity and explanation quality. It is not needed for the lead's question and is
  not run.

## 2026-11-22 · addition (lead 49a780c6): do truth and rival explain the same peaks?
Registered in `rprobe/prediction.md` before the read; script `rprobe/peaks.py`. The scorer and peaks are step 1's.
Shares are of a spectrum's sqrt intensity, explained meaning by any ≤ 3-cut fragment, averaged over each query's
spectra; medians are shown with 90% intervals.

| set | n | both | truth only | rival only | neither | Jaccard (chance) | cut count differs on shared |
|---|---|---|---|---|---|---|---|
| np500 heavy ≤ 22, misses | 28 | .45 | .031 [.000, .073] | .033 [.023, .078] | .38 | .83 [.58, .88] (.36) | .43 [.33, .60] |
| np500 heavy ≤ 22, hits | 7 | .63 | .016 | .016 | .28 | .89 (.51) | .26 |
| W1 np, misses | 171 | .61 | .000 | .006 | .32 | .95 [.94, .96] (.47) | .05 |
| W1 np, hits | 45 | .68 | .000 | .000 | .28 | .99 (.55) | .005 |

- **Calls.**
  - Jaccard was predicted at .70 [.55, .85] and read .83: held.
  - Truth-only .031 and rival-only .033 held.
  - Cut count differing on shared peaks, predicted .40, read .43: held.
  - The rule's same-peaks branch is met (exclusive about .06, Jaccard ≥ .70).
- **Overlap is far above chance.** Two skeletons with Tanimoto .15 explain nearly the same peaks: Jaccard .83 against
  .36 by chance. With the same formula at ≤ 22 heavy atoms, the ≤ 3-cut fragments of any skeleton land on the same
  subformula masses. At 10 ppm, mass doesn't say which bonds broke.
- **The exclusive tail carries no truth signal.** 39% of the small misses have an exclusive share ≥ .15, but within
  them truth-only exceeds rival-only on only 45% (median net −.02). On W1 np it is 25% (median net −.13).
- **What remains is cut depth.** On 43% of the small misses' shared intensity the truth and rival need different
  minimum cuts. It is 5% on W1 np. That is the only peak-level difference left, and it is what ll's cut-dependent
  emission already prices.
- **No peak-set lever.** ll's aggregation discards little: the peak sets are the same, and their differences don't
  favour the truth.

## 2026-11-22 · correction after an independent review of the scripts
- **P1's pool label was order-dependent (p2.py:33).** The unordered dedup kept whichever direction survived, and
  many pairs cross pools.
  - Counting every pair with an np member: 95 pairs, ρ(R) .33 against ρ(ll) .39 (median difference −.03), replacing
    .25 against .42.
  - The rule's branch (ρ(R) ≤ ρ(ll) + .10) still holds, with a smaller margin.
- **Queries with several truth rows weren't handled.** 47% of np queries have more than one truth row (isomer
  families, up to 17).
  - `own` kept an arbitrary truth, and p2.py:78 kept the best truth. The second inflates the structure-only
    percentile, which is conservative for this claim.
  - Matched per (A, truth, B), excluding B's own truths, the reviewer's re-read on np gives:
    - hits: own .99 against foreign .56 (8 queries);
    - misses: own .95 against foreign .44 (56 queries).
  - The direction is unchanged.
- **Checked and fine:** no pair shares a truth; one row per cell; r_cell has almost no ties; about 253 shared
  candidates per pair, not tails. P2 with within-query-centred X trained on np only, at α 3, 30 and 300, gives R²
  −.08 to +.02.
- **The claim, tightened.**
  - P1 and P2 rule out a candidate-constant structure prior in R on NP, of the kind inverse5's u is for the inverse,
    and they rule out R ranking NP by chemistry independent of the spectrum. That is the lead's question.
  - They don't rule out a chemistry-plausibility judgement of *which fragments explain these peaks*. That is
    spectrum-conditioned by construction, since R sees candidates only through edges.
  - "Not a second inverse" holds in the lead's sense (structure prior, not spectrum), not in the sense of
    p(structure | spectrum).
- **P4 is not independent evidence.** R and ll are built from the same edges, so a candidate with more explained
  peaks raises both. "R amplifies ll" should read "R and ll move with the same edge evidence on NP".

## 2026-11-22 · addition (lead 734d0ef4): omni's mass tolerance, and the peak overlap at 3 and 5 ppm
**omni's matching** (code and the kin2 checkpoint):
- Edges are admitted within 30 ppm or 0.003 Da, whichever is wider, for every instrument in training and serving
  (`casmi.forward.data.MATCH_PPM`/`MATCH_ABS`, used by `forward.kinetics` and `omni.lattice`).
- Each edge is then scored by a learned per-domain Gaussian on its mass error, sigma = sqrt((s_ppm·m·1e-6)² + s_abs²)
  (`forward/kinetics.py:633`). kin2's learned values (`ema_2822.pt`):

| domain | s_ppm | s_abs (Da) | sigma at m/z 200 | offset, + / − mode (ppm) |
|---|---|---|---|---|
| timstof | 2.01 | .00073 | ≈ 4.2 ppm | +.32 / +3.35 |
| qtof | 9.78 | .00049 | ≈ 10 ppm | −2.02 / −.39 |
| orbitrap | 1.74 | .00025 | ≈ 2.3 ppm | −2.84 / −.50 |
| itft | 1.88 | .00028 | ≈ 2.4 ppm | −.35 / +.10 |

- So omni already reads mass accuracy, per instrument, through dmz (the −dmz²/2 term and R's edge scalars).
  The 10 ppm used in steps 1 and 2 and the peak overlap was coarser than omni's timstof model, not finer.
- **Step 2's lattice excess can't separate the truth from its rival at any tolerance.** The two share a formula, so
  they share the subformula lattice. Only skeleton-specific ≤ 3-cut fragments can separate them.

**Peak overlap on W1 np at 3 ppm / .0007 Da and 5 ppm / .001 Da** (registered; `rprobe/peaks_tol.py`; medians with
90% intervals):

| tolerance | set | n | both | Jaccard | exclusive | net (truth-only − rival-only), median; mean | net > 0, among those with any exclusive |
|---|---|---|---|---|---|---|---|
| 3 ppm | misses | 171 | .23 | .97 [.95, 1.00] | .009 | .000; −.009 | .42 (92) |
| 3 ppm | hits | 45 | .33 | 1.00 | .000 | .000; +.006 | .53 (19) |
| 5 ppm | misses | 171 | .35 | .96 [.94, .98] | .015 | .000; −.012 | .45 (103) |
| 5 ppm | hits | 45 | .45 | 1.00 | .000 | .000; +.004 | .50 (20) |
| 10 ppm | misses | 171 | .61 | .95 [.94, .96] | .029 | .000; −.017 | .44 (118) |

- **Calls.**
  - Jaccard at 3 ppm was predicted at .85 [.75, .92] and read .97: falsified high, so the sets converge further.
  - The exclusive share, predicted .04, read .009: low.
  - The net, predicted .000, read .000: held.
  - The rule's lever branch (net ≥ +.03, net > 0 on ≥ .60) is not met.
- **Tightening drops chance matches from both sets equally.** The shared share falls from .61 to .23 and the
  exclusive share from .029 to .009. The peaks the truth explains alone don't survive tightening any better than
  the rival's do.
- **Per-instrument tolerance is not a lever on W1 np.** omni already models tolerance per instrument, and tighter
  matching doesn't separate the truth from the rival.
