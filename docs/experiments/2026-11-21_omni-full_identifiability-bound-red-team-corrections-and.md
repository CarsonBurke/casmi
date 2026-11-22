---
date: 2026-11-21
line: omni-full
arm: identifiability-bound-red-team-corrections-and
status: completed
result: corrected oracle bound: oracle NP-synthetic gap .092 [.054,.135] vs omni .097, about half of omni's gap (ratio .48-.59 on informative pairs); unrelated-loss NP excess +.090 [.017,.162], shared by 3 models; lib_lr fusion board -.034
topics: omni, np-chemistry, library-matching, decision-layer-2q
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26977 at b2b89c7b
---
### 2026-11-21 · omni-full: identifiability bound, red-team corrections, and npchem's evidence decomposition · pre-registration

**First-pass results (ca9171a's design; not yet the reading).** ebound and cfrag ran: `data/tmp/omnifull_20261120/{ebound,cfrag,cfrag_chk}.py`, about 90 CPU-s in total.
- Oracle B NP-like pair confusion .112 against synthetic .013. omni's beat rate on the same pairs is .085 against .003.
- Member gaps: oracle B +.059, omni +.113.
- cfrag gap +.205 (syn .30, NP .094).

A red team found no join or index bug, but the reading does not stand as computed:
- 77% of the oracle's NP confusion comes from sparse queries whose truth reference matches at ≤ .3, 14 of them zero-against-zero ties scored as full confusion. With ties counted half the NP/synthetic ratio is about 4-5×, not 8×.
- 65% of omni's NP-like pair losses (20 of 31) are on pairs the oracle never confuses. The concentration ratio's member-clustered interval is [0.8, 4.8].
- The registered gap ratio moves with aggregation and deduplication: .47 to .72 against the .52 reported. Near-duplicate cross-library references (similarity > .99, mirrored records) reach 43% of NP-like queries and 32% of synthetic ones.
- Generic Murcko scaffolds keep sugar rings, so the typing put glycoside regio-isomers under "different scaffold".
- cfrag's NP-like weakness is unexplained spectrum. Its explained share is .37 for NP-like against .57 for synthetic, its NP-like losses are to unrelated rivals while omni's are to close ones, and its Jaccard with omni (.61) is at the independence value (.59). cfrag is no evidence for identifiability.
- cfrag skipped 33 NP-like queries that had only Na, NH4 or formate adducts.

**Corrected bound** (`ebound2.py`; the population, oracle definition and reading rule of ca9171a are unchanged).
- Ties count half in every comparison.
- References with similarity > .99 to x are dropped for every candidate: mirrored records of x itself, or of another molecule's spectrum.
- The primary aggregation pools per member: a candidate's score is its mean over the member's queries of its best reference's similarity. This puts the oracle on omni's footing, since omni's u pools the member's spectra. The per-query mean is reported beside it.
- omni's comparator uses B's own rival coverage.
- Intervals come from member-clustered bootstraps.
- New reads: the share of omni's NP-like pair losses on pairs the oracle never confuses, and the reverse share.
- **Retyping**, after stripping glycosyl units (pyranose and furanose rings with their exocyclic OH and CH2OH; the glycosidic O stays on the aglycone) and ester acyl groups:
  - sugar position: same aglycone, same sugar multiset;
  - acyl position: same core, same acyl multiset;
  - aglycone isomer: both glycosides with the same sugars and different aglycones;
  - regio: maximum-common-substructure coverage ≥ .85 of heavy atoms on the stripped cores;
  - same stripped generic scaffold;
  - different scaffold.

**npchem's decomposition: where the separating evidence lives.** This informs npchem's model design.
- For each pair (truth, rival) and each query x (variant B, deduplicated, [M+H]+ and [M-H]- only), each peak of x is classed by the two candidates' ≤ 3-cut fragment spaces, with ion formula = fragment formula + h H, h in -2..+2:
  - shared: both reach the peak through an identical (fragment formula, h);
  - H-shift: both reach the ion, but only through different (fragment formula, h), e.g. radical against even-electron aglycone;
  - distinct formula: only one candidate's fragments reach the peak;
  - unexplained: neither does.
- Reads per type × chemistry:
  - each class's share of x's sqrt intensity;
  - the oracle's pair separation (P(truth reference beats rival reference), ties half) with x and every reference restricted to the m/z windows of one class's peaks, against all peaks.
- Predictions:
  - Sugar-position pairs: distinct-formula share < .10. Separation mostly in shared intensity ratios and H-shift items, with H-shift separation per unit intensity the highest of any class.
  - Different-scaffold pairs: most separation in distinct-formula peaks.
  - NP-like pairs: unexplained share above .40, against synthetic's below .30. Unexplained peaks still separate NP-like pairs better than chance, which is evidence beyond ≤ 3-cut fragments (rearrangements).
- **Corrected-bound predictions:**
  - Oracle B pooled NP/synthetic pair-confusion ratio 3-6×.
  - The gap ratio (oracle B / omni) within .45-.75, which straddles the rule's mixed and identifiability bands, so the reading is reported as a range.
  - At least half of omni's NP-like pair losses are on pairs the oracle separates (model-side headroom).

**Price.** CPU, a few minutes, under 4 GB, agents.slice, niceness 0.

**Results: corrected bound and npchem's decomposition** (`ebound2.py`, registered 0a93fb5). Regime: S2 and memo kgroups members outside e180, strict HELD_EXCLUDE; omni-kin2's u read 2822. Variant B (other-library references) is primary: 117 NP-like and 173 synthetic members, 334 and 601 pairs. Variant A: 181 and 765 members. Host: 70 CPU-s and 1.75 GiB peak per run, six runs with the fixes below; no GPU.

A red team (independent subagent) checked the first run. Three fixes went in before these numbers, and two reads were added post hoc:
- **Fix:** sugar multisets were keyed by unit atom count, which depends on linkage (hesperidin {9,10} against neohesperidin {10,10}). They are now keyed by ring size, ring and exocyclic carbons, and every O bonded to them.
- **Fix:** the decomposition's > .99 filter now uses x's full spectrum, as the oracle does, not its top 50 peaks.
- **Fix:** `remove()` set boundary-atom H counts after index-shifting deletions. It now sets them before.
- **Post-hoc read:** informative pairs only. The truth's best reference must reach .1 or .3 similarity on some query. 39 NP-like pairs whose truth never reaches .1 carry 19 of the 32.5 NP-like confusion units, mostly 0 against 0 ties.
- **Post-hoc read:** peak controls of the same size, drawn at random from all of x's peaks or from the other classes only.

**Corrected-bound predictions, scored.** Each cell gives the point estimate with its member-clustered 95% interval.

| Read | B, all pairs (registered) | B, truth ≥ .1 | B, truth ≥ .3 | A, all pairs |
|---|---|---|---|---|
| NP / synthetic pair confusion | .097 / .012 (8.4×) | .045 / .003 | .039 / .003 | .045 / .002 (26×) |
| Confusion units, NP / synthetic | 32.5 / 7 | 13.5 / 2 | 11.5 / 2 | 23 / 5 |
| Gap, oracle | .092 [.054, .135] | .050 [.020, .082] | .042 [.014, .071] | .054 [.031, .079] |
| Gap, omni (same pairs) | .097 [.062, .134] | .084 [.045, .126] | .086 [.048, .127] | .105 [.074, .140] |
| Gap ratio | .95 [.50, 1.65] | .59 [.26, 1.09] | .48 [.18, .91] | .52 [.30, .82] |
| Share of omni's NP losses on oracle-separated pairs | .69 [.50, .88] | .71 [.50, .93] | .71 [.50, .92] | .84 [.71, .94] |
| Share of oracle NP confusions omni gets right | .75 [.56, .91] | .56 [.29, .86] | .48 [.20, .83] | .65 [.41, .85] |

- **Confusion ratio 3-6×: miss, high.** It is 8.4× in B and 26× in A. Synthetic confusion is 2 to 7 units, so no ratio is stable: on informative pairs, B's bootstrap upper bound is unbounded. Read it as "NP-like confusion is an order of magnitude above synthetic", not as a number.
- **Gap ratio .45-.75: miss as registered (.95). Inside the band once zero-evidence pairs go (.59, .48).** Variant A sits at .52 and then .42. The registered .95 is inflated by pairs where neither candidate has a usable reference, and the oracle scores those as coin flips. All intervals are wide (117 NP-like members). The reading stays a range: about half of omni's NP-like gap matches the measured-reference oracle's.
- **Model-side headroom ≥ half: holds.** Omni's NP-like pair losses on pairs the oracle separates are .69-.71 in B and .84 in A, and that holds on informative pairs.
- Omni gets right about half of the oracle's informative NP-like confusions (.48-.56). So the two fail on largely different pairs. The oracle is not a pairwise upper bound, and the gap ratio compares magnitudes, not an irreducible share.

**Rival types (B pairs, after the typing fix).**

| Type | NP-like pairs (share) | Oracle confusion | omni beat rate |
|---|---|---|---|
| Different scaffold | 213 (.64) | .073 | .080 |
| Aglycone isomer | 37 (.11) | .176 | .081 |
| Regio (stripped-core MCS ≥ .85) | 38 (.11) | .066 | .079 |
| Same stripped scaffold | 35 (.10) | .143 | .000 |
| Acyl position | 8 (.02) | .375 | .250 |
| Sugar position | 3 (.01) | .000 | .333 |

- Synthetic pairs: 97% different scaffold, at oracle .010 and omni .002.
- The remaining same-aglycone pairs typed regio are C- against O-glycosides, pyranose against furanose pentoses, and 2'-C- against 2'-O-methyl nucleosides.
- The oracle has trouble with acyl-position, aglycone-isomer and same-scaffold pairs. Omni is not worse there.
- Most of omni's NP-like losses come from the different-scaffold majority, where omni (.080) and the oracle (.073) lose at the same rate on largely different pairs.

**npchem's decomposition.** B, [M+H]+ and [M-H]-, 710 NP-like and 1,648 synthetic (pair, query) rows. Peak classes are by the two candidates' ≤ 3-cut fragment spaces.

| | Shared | H-shift | Distinct formula | Unexplained | All peaks |
|---|---|---|---|---|---|
| NP-like, sqrt-intensity share | .42 | .12 | .17 | .29 | |
| Synthetic, sqrt-intensity share | .29 | .15 | .42 | .14 | |
| NP-like, separation | .77 | .78 | .82 | .81 | .84 |
| Synthetic, separation | .85 | .84 | .92 | .83 | .93 |
| NP-like, minus random peaks of the same size | -.04 [-.09, .01] | -.03 [-.07, .02] | +.04 [.00, .09] | +.03 [-.02, .08] | |
| NP-like, minus other-class peaks of the same size | -.03 [-.06, .00] | -.01 [-.06, .03] | -.02 [-.06, .02] | +.02 [-.02, .05] | |
| Synthetic, minus random peaks of the same size | -.03 [-.06, .01] | -.01 [-.03, .02] | +.04 [.01, .07] | -.02 [-.06, .03] | |

- **Sugar position (distinct share < .10, H-shift strongest): untestable.** There are 3 pairs and 7 rows in B coverage. The distinct share is .11 and H-shift separates worst (.25 on 7 rows).
- **Different scaffold, most separation in distinct formulas: synthetic only.** Synthetic distinct-formula peaks beat random peaks by .04 [.01, .07]. NP-like different-scaffold pairs show no class above random (each within ±.02).
- **NP-like unexplained > .40, synthetic < .30: miss for NP-like (.29), holds for synthetic (.14).** Unexplained peaks separate NP-like pairs far above chance (.81). They do no better than random peaks, though, so this is no evidence for rearrangement chemistry specifically.
- **Diagnosis.** The measured-reference oracle's evidence is spread across the spectrum. Any subset of x's peaks of a given size separates about as well as any fragment class, so a replicate reference matches x everywhere. The ≤ 3-cut fragment classes do not localise where identity lives:
  - shared-route peaks, the same-formula intensity ratios (42% of NP-like intensity), are slightly the least informative per peak;
  - H-shift items are no better than random;
  - distinct-formula and unexplained peaks are a few points better.
- **Limits.** Separation is near ceiling (.84 on a 0 / .5 / 1 scale), so the test only rules out class advantages above about .05-.09. It measures information present in measured references, not what a de novo predictor can extract.
- **For npchem's design.** This gives no case for a dedicated H-shift channel. A model that scores formula presence alone would discard the 42% of NP-like intensity on shared routes, which separates about as well per peak as the rest. The aglycone-isomer localisation seen before the fixes (21 members, distinct peaks in a quarter of rows, no interval) does not stand.

**Pre-registration: whose unrelated-structure losses are they, and are the records sound** (`uaudit.py`; the lead's ask after xmodel dbfdb77; CPU, plus inv_v3's S1 scoring, mlq job 22573). Regime: S1 non-e180, NP-like (NP-likeness > 1, 237 queries) and synthetic (< -0.5, 115), the "all" rivals (slice + generated), u alone, as xmodel.
- **Unrelated loss.** A query has an unrelated loss under model m if a rival at Morgan Tanimoto ≤ .2 to the truth scores strictly above it. Models: omni-kin2, kin2, fwd-v2, inv_v3 (joint_mean of `runs/inverse/v3_frag/best.pt`; S1's 882 queries are its validation molecules, excluded from its training) and cfrag (model-free, [M+H]+ and [M-H]- queries only).
  - xmodel gives 19-25% of NP-like truths with an unrelated loss under each of the first three, against 10-12% of synthetic.
- **Shared or specific.**
  - For each pair of models: the observed overlap of their NP-like unrelated-loss query sets, against independence, as lift = P(both) / (P(a) P(b)).
  - Query classes: shared (every one of omni-kin2, kin2, fwd-v2; and separately all four with inv_v3), omni-only, other, none.
  - omni-kin2 and kin2 share a training lineage, so their overlap says less than the overlap with fwd-v2 (a forward model) or inv_v3 (an inverse model).
- **Record audit** of each query's own spectra (the spectra every model reads):
  - adduct label;
  - its charge sign against the record's ion mode;
  - precursor m/z against the truth formula under the labelled adduct (ppm), and whether another common adduct fits within 5 ppm when the labelled one misses by more than 10 ppm (a mislabel);
  - library;
  - peak count;
  - the share of sqrt intensity below the precursor that subformulas of the truth formula explain (`casmi.aligned.annotate`, 20 ppm), weak for large formulas, so compared within chemistry;
  - whether the precursor peak is present.
- A query is **faulty** if any of its own spectra has a mode mismatch, a precursor error over 10 ppm, or a better-fitting other adduct. Faulty rates are compared across the NP-like classes (shared, omni-only, none) and synthetic, with bootstrap intervals.
- **Rival concentration.** Whether the same unrelated rivals beat several truths, and whether those rivals are library structures.

**Predictions.**
- P1. The NP-like unrelated-loss sets overlap above independence for every model pair (lift > 1.5), including fwd-v2 against omni-kin2. inv_v3 overlaps less than the omni/kin2 pair does.
- P2. Record faults are at least 2× as common in NP-like shared-loss queries as in NP-like no-loss queries, but explain under a third of shared losses.
- P3. No library holds over half of the shared-loss NP-like queries unless it holds over half of all NP-like queries.
- P4. omni-only unrelated losses are not enriched for faults (ratio < 1.5 against no-loss).

**Reading.**
- Losses that are shared and fault-enriched point to a data problem, which would also corrupt training.
- Losses that are shared and not fault-enriched point to records that are sound but hard: spectrum quality or chemistry no model has learnt.
- omni-only losses that are not fault-enriched point to omni's calibration across chemistries.

**Results: unrelated-loss audit, three models** (`uaudit.py`, registered b86d466; inv_v3 follows when mlq job 22573 runs). Regime: S1 non-e180, 237 NP-like and 115 synthetic queries, slice + generated rivals, u alone. Host: 20 CPU-s, 1.9 GiB, plus post-hoc reads (`uaudit2.py`, `uaudit_rivals.py`) of under a CPU-minute each.

| Unrelated-loss rate | omni-kin2 | kin2 | fwd-v2 | cfrag |
|---|---|---|---|---|
| NP-like | .186 | .249 | .241 | .564 |
| Synthetic | .096 | .113 | .122 | .389 |

- **P1 holds: the losses are shared.**
  - NP-like loss-set lift over independence is 3.1 [2.6, 3.9] for omni-kin2/kin2, 3.2 [2.7, 4.1] for omni-kin2/fwd-v2 and 3.3 [2.7, 4.1] for kin2/fwd-v2. Against cfrag it is 1.5.
  - Of omni-kin2's 44 NP-like unrelated losses, 30 are shared with both kin2 and fwd-v2, 8 with one of them, and 6 are omni-kin2's alone.
  - No unrelated rival beats more than one truth. None has a measured spectrum in the corpus, and omni-kin2 almost never loses to generated rivals (1 of 210 NP-like cells).
- **P2 fails in its first half: records are not at fault.**
  - Across all 352 queries' own spectra there is no adduct whose charge sign contradicts the record's ion mode, and no other common adduct fitting a precursor that the labelled adduct misses by more than 10 ppm.
  - Precursor errors over 10 ppm are the only flag: 6.7% of NP-like shared-loss queries against 4.3% of no-loss ones, ratio 1.5 [0, 5.4]. Faults explain at most 2 of the 30 shared losses.
- **P3 holds.** No library holds half the shared losses. RIKEN is over-represented: 12 of 30 shared losses (40%) against 24.5% of NP-like queries. Its NP-like spectra are sparse (median 12 peaks) and poorly explained (.68).
- **P4 is untestable.** There are 6 omni-only queries, of which 1 is faulty.
- **Spectrum quality is a chemistry-independent factor** (post hoc). The share of sqrt intensity below the precursor that subformulas of the truth formula explain predicts unrelated losses:
  - AUC is .66 [.56, .76] (NP-like) and .82 [.62, .96] (synthetic) for omni-kin2, and .62 and .68 for fwd-v2.
  - Below .6 explained, 43-45% of NP-like and 27% of synthetic queries lose under each model.
  - NP-like queries have no more such spectra than synthetic ones (20% against 23%).
- **Size is a second chemistry-independent factor** (post hoc). Truths with ≤ 20 heavy atoms lose 36-64% of the time in both chemistries. NP-like truths are not smaller: median 28 heavy atoms against 25.
- **The NP-like excess survives both** (post hoc). NP-like minus synthetic unrelated-loss rate:

| Read | omni-kin2 | kin2 | fwd-v2 |
|---|---|---|---|
| All queries | +.090 [.017, .162] | +.136 | +.119 |
| ≥ .75 explained, no RIKEN | +.103 [.043, .163] | +.130 | +.093 |
| Size-matched (heavy-atom bins, NP-like weights) | +.135 [.07, .20] | +.19 [.13, .27] | +.18 [.12, .25] |

  The NP-like excess sits at 16-25 heavy atoms: NP-like 21-25 loses .23-.33 against synthetic .04.
- **Reading.**
  - NP-like truths lose to unrelated structures under clean, correctly labelled spectra, across a contrastive, a kinetic and a forward model. That is neither a public-record fault, which would also corrupt training, nor omni-kin2's calibration.
  - It is shared model ignorance of mid-size NP-like chemistry against same-formula rivals that are themselves mostly NP-like (68% of rivals beating all three are NP-like, against 52% of non-beating ones).
  - Separately, low-quality spectra (unexplained intensity: contamination or co-isolation) and small molecules cost every model in both chemistries. Those same spectra are in training, so a training-side quality weight is a chemistry-neutral lever worth testing.

**Pre-registration: librival's lib_lr as an additive fusion term on S2o-nbL** (`lrfuse.py`; librival's frozen table `data/tmp/librival_20261121/continuous/evidence/bench_lr.parquet`, sha256 970229bc…, LR fitted on training opportunities only). cq-llr gated q's weight and was null. Its diagnosis was that 73-99% of library rivals above the truth are already above on raw s, so no reweighting of q can move them. An additive term can.
- Fusion: z(s) + 2 z(q) + w · L within each (query, formula) group, reordered as served. L is the row's lib_lr by (qid, corpus metric key), and 0 (no evidence) where the table has no row.
- Arms:
  - w = 1, the LR's natural scale, unfitted (primary);
  - w cross-fitted over the readout's 5 formula folds from {0, .25, .5, 1, 2} on the class-mix objective, np and pub only, as cq.
- Regime: strict HELD_EXCLUDE, bench v3 dev, OOF S2o-nbL (guarded fit, 95d7a99). Paired stratified bootstrap against S2o-nbL + 2q.
- **Predictions.**
  - C2 gains on np and pub of +.01 to +.03 (librival's covered-rival oracle is +.040 / .037).
  - C1 ≥ -.005, since library truths carry large LRs (53% above 10).
  - Board mix > 0, with an interval above zero.
  - e180 within ±.005 (few library rows).

**Results: lib_lr as an additive fusion term** (`lrfuse.py`, registered d952b89). Regime: strict HELD_EXCLUDE, bench v3 dev, OOF guarded S2o-nbL, paired stratified bootstrap against S2o-nbL + 2q. lib_lr covers 10,596 scored rows. Host: 60 CPU-s, 1 GiB.

| Δ against S2o-nbL + 2q | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 | e180 | Board mix |
|---|---|---|---|---|---|---|---|---|
| w = 1 (registered primary) | -.071 [-.129, -.021] | -.076 [-.110, -.044] | -.035 | +.003 | -.015 [-.024, -.008] | -.004 | ≤ .001 | -.034 [-.046, -.023] |
| w = .5 | -.004 | -.040 | -.020 | +.006 | -.012 | -.006 | ≤ .001 | -.015 |
| w = 2 | -.113 | -.102 | -.043 | -.010 | -.024 | -.005 | ≤ .002 | -.049 |
| Offset c for unsupported, cross-fitted (post hoc) | -.017 [-.050, .000] | +.019 [.003, .038] | +.007 | -.047 [-.075, -.022] | +.013 [.008, .018] | +.004 | 0 | +.001 [-.005, +.008] |

- The registered cross-fit chose w = 0 in all five folds, so it is the served fusion.
- In the post-hoc offset arm, (w, c) = (.25, 3) was chosen in every fold.
- **Every prediction fails at the registered fill**: C2 -.076 (np) and -.015 (pub) against +.01 to +.03; C1 -.071 (np) against ≥ -.005; board -.034.
- **Diagnosis: 0 is not neutral for an unsupported row.**
  - C2 and C3 truths are by definition outside the library, so they never carry lib_lr and take the fill.
  - Among np C2 library rivals, 33% have lib_lr > 0 and 14% above ln 10 (pub C2: 12% and 0.5%). librival's held-out test had 2% of rivals above ln 10. Same-formula measured isomers resemble the query, so their LR runs high exactly where the truth is absent, and the additive term promotes them over it.
  - Where both are supported (C1), lib_lr puts the truth above every supported rival in 77% (np) and 71% (pub) of queries. Within the library the LR ranks well. The failure is the comparison across support.
- **The post-hoc offset** (unsupported rows at c = 3, i.e. supported rows are demoted unless their LR exceeds e^3) turns C2 positive. It costs C1 as much, leaving the board flat.
  - This is the library-rival veto trade-off in a milder form (librival's frozen veto: C2 +.018 / +.029, C1 -.50 / -.27).
  - A linear term in lib_lr cannot both demote moderate-LR library rivals and keep high-LR library truths, so the response has to be nonlinear and conditioned on the candidate's support. That is the matched ranker refit librival is running, not a fusion term.

**Pre-registration: c2_q's fusion weight under librival's matched LR ranker** (`lrq.py`; librival 7dd6beb, `data/tmp/librival_20261121/continuous/{lr,lib}/oof.npy`, row-aligned raw OOF scores of the matched guarded rankers with and without the LR feature). librival's read is at fixed + 2q, where LR's raw np C2 gain (+.004) flips to -.012. + 2q was tuned for rankers without LR, and part of what q carried (library evidence) may now be inside the ranker.
- For each ranker: z(s) + w z(q), w in {0, .5, 1, 1.5, 2, 3}, cross-fitted over the readout's 5 formula folds on the class-mix objective (np/pub), as cq.
- Reads, each with a paired stratified bootstrap:
  - LR at its fitted w against LIB at its fitted w (primary);
  - LR against LIB at w = 2 (librival's read);
  - each against strict S2o-nbL + 2q.
- Regime: strict HELD_EXCLUDE, bench v3 dev, OOF.
- **Predictions.**
  - LR's fitted w is below LIB's in at least 3 of 5 folds.
  - At fitted weights, LR minus LIB np C2 is at least -.004 (closing most of the -.012), with C1 at least -.005 and the board at least 0.

**Results: c2_q's weight under the matched LR ranker** (`lrq.py`, registered 5f31719). Regime: strict HELD_EXCLUDE, bench v3 dev, OOF, paired stratified bootstrap. Host: 61 CPU-s, 0.9 GiB.

Fitted q weights by fold:

| Ranker | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Best in-sample objective |
|---|---|---|---|---|---|---|
| LR | 1.5 | 1 | 1 | 1 | 1.5 | .7641 at w = 1 |
| LIB | 1.5 | 2 | 1.5 | 2 | 1.5 | .7668 at w = 1.5 |
| Strict S2o-nbL | 2 | 2 | 1.5 | 2 | 2 | .7605 at w = 2 |

| Δ | np C1 | np C2 | np C3 | pub C1 | pub C2 | pub C3 | Board mix |
|---|---|---|---|---|---|---|---|
| LR - LIB, both at + 2q (reproduces librival) | +.001 | -.012 [-.038, +.009] | -.014 | +.011 | -.004 | +.002 | -.0035 [-.010, +.002] |
| LR - LIB, both at fitted w (primary) | +.012 [-.003, +.038] | -.006 [-.028, +.014] | -.011 | +.004 | -.002 | -.012 [-.021, -.002] | -.0021 [-.009, +.005] |
| LIB fitted - strict S2o-nbL + 2q | -.004 | +.013 | -.005 | +.004 | +.003 | -.003 | +.0033 [-.002, +.009] |
| LR fitted - strict S2o-nbL + 2q | +.007 | +.008 | -.016 | +.008 | +.001 | -.014 [-.024, -.005] | +.0012 [-.005, +.008] |

- **First prediction holds.** LR takes a lower q weight than LIB in 3 of 5 folds and ties in 2. Part of what q carried is now inside the ranker.
- **Second prediction fails.** Refitting q halves the np C2 flip (-.012 to -.006), but the result misses the registered -.004 bar. The board stays below LIB (-.002, interval across 0), and pub C3 turns significantly negative (-.012).
- LIB at its own fitted weight beats LR's best in-sample (.7668 against .7641). No q weight makes the LR feature pay on the board, so the LR channel has no case at the ranker or fusion level on this bench.
- The limit is the one librival names: lib_lr > ln 10 for 10 of 19 supported NP C2 reference rivals against 18 of 32 NP C1 truths. On NP the LR does not separate library rivals from library truths.

**Pre-registration: does any S2o-nbL feature carry drawing count?** (`dleak.py`; the lead's ask after a91e5d5). Regime: strict S2o-nbL's 184 features (`readout/omni-kin2/S2o-nbL.json`), bench v3 dev, np and pub, every listed row.
- n_draw is a row's number of listed drawings of its (query, metric key). Each feature is z-scored within the query.
- **Serve path, checked before computing.** `submit.py` retrieves with the same `build_candidates` (one row per standard ik14 from the structure DB plus library structures), scores every row and keeps each metric key's best row (`dedupe_tautomers`). That is bench's best-of-drawings rule. Pools carry no labels: `label_truth` runs after retrieval. So a truth's extra spellings are retrieved on the board as on dev, and best-of-k itself is not train/serve skew. What could still be skew: a feature whose dependence on n_draw is learnt on dev, where truth keys have more drawings, but whose test-time distribution differs.
- Reads:
  - (a) Among rival rows, each feature's mean z at n_draw ≥ 2 minus at n_draw = 1. This isolates drawing count from truth status.
  - (b) Each feature's truth-minus-rival gap in multi-drawing truth bags against single-drawing bags (the lead's read).
  - (c) For multi-drawing keys, whether each feature is constant across a key's drawings (a key-level feature) or varies (per-drawing).
  - (d) The same reads for the ranker's OOF score.
- **Predictions.**
  - No feature counts rows per key. Every feature is per row, or an aggregate over the query or formula that is identical for truth and rival rows of a query, so |(a)| < .1 z for every feature except the per-row database-presence and popularity features (pc_*, in_*). Those can differ because a key with more drawings is a better-catalogued structure.
  - The ranker's (a) is under .1 z.

**Result: no S2o-nbL feature reads drawing count; the truth's extra drawings are uncatalogued tautomers from guided generation, and best-of-drawings over them is what serving does** (`dleak.py`, `dleak2.py` → `dleak/{features.parquet, canonical.json}`; origin reads `dleak3.py`–`dleak5.py`; pre-registration 0f27427). Regime as registered: strict S2o-nbL, bench v3 dev, np and pub listed rows, OOF. Host: about 4 CPU-min total, peak 10.2 GiB (the full feature table); no GPU.
- **Which features count drawings?** None by construction. Every feature is per row, or a query- or formula-level aggregate. The formula aggregates (formula_isomers, formula_share, formula_literature, formula_np, formula_library) count rows, so a key's extra drawings inflate its formula's count. They are the only path by which drawing count can enter.
- **First prediction fails.** Among rival rows, n_draw ≥ 2 minus n_draw = 1 exceeds .1 z for 94 of 167 non-pc/in features on np and 96 on pub. Diagnosis: the contrast compares populations, not counts. Multi-drawing rival keys are guided products (86% of their rows) in larger formulas, and each key's non-best drawings sit below their formula's best. So the 44–47 gap/fgap features, 10–11 pct features and the guided/generated flags move mechanically, and the formula counts move by +.23. The registered contrast could not separate "reads n_draw" from "is a guided tautomer". The reads below can.
- **Second prediction holds.** The ranker's own rival contrast is +.009 z (np) and −.031 z (pub).
- **The lead's read (truth-minus-rival gap, multi-drawing bags against single).** If the ranker had learnt "more drawings means truth", the gaps would be larger in multi-drawing bags. They are smaller for every large-gap feature, and for the ranker: 3.42 against 4.66 z on np, 3.45 against 5.22 on pub. For the formula counts the gap is the same in both bag types (np formula_isomers .281 against .291).
- **Canonical-drawing re-read** (one label-blind random listed drawing per query × key, seed 0; 1,315,576 of 1,371,319 rows). The guarded fold boosters reproduce the stored OOF exactly (max abs error 0 on 748,550 rows). R1 scores the canonical rows with full-table features. R2 recomputes the features on the canonical-only table. Both use the served 2q fusion. Deltas are paired with stratified 95% intervals.
  - **R2 − R1, i.e. what features computed over several drawings carry:**
    - board −.0012 [−.0065, .0043];
    - np: C1 +.012 [−.001, .038], C2 −.0003 [−.017, .017], C3 −.002;
    - pub: C1 −.011 [−.022, −.003], C2 −.003 [−.007, −.0005], C3 −.003.
    - Feature recomputation is a small pub-only path, not attributed to a specific feature. It cannot explain the 2.65 against 1.07 drawing imbalance mattering to the board.
  - **R1 − R0, i.e. best-of-drawings:** board −.142 [−.169, −.114]; np C1 −.309, np C2 −.298; pub C1/C2 −.06. This is large, and it is not a feature effect.
- **Where the truth's drawings come from.**
  - All drawings of a key share one formula and have distinct ik14: they are tautomers (the metric key merges them).
  - In multi-drawing keys, 84% of truth rows and 86% of rival rows are guided products. Truth keys are multi-drawing far more often: np C1/C2 .55/.53 and pub .24/.15, against .03–.04 for rival keys. Given a generated row, the rates are .52–.55 for truth keys against .035 for rivals.
  - Spectrum-guided generation converges on the truth by several routes and emits its tautomers.
  - Within a truth key, the best drawing beats the others by a median 4.2 (np) / 3.4 (pub) score units; within rival keys the margin is .23 / .19. The best truth drawing differs from its siblings by log_pc_literature +5.2 sd, guided_routes +4.9, log_pc_patents +3.8 and organism counts +3.3–3.5. Rivals show +.3–.4 on the same features.
  - So the truth's best drawing is its catalogued, generator-converged ik14, and its siblings are uncatalogued tautomers. Removing the catalogued one is what costs R1 its .14.
- **Serving.** `submit.py` runs the same generation. The shipped `casmi-overlay-s2o-nbl` declares `ranker_guided`, so the guided pass runs at serve. `dedupe_tautomers` keeps each metric key's best row, as bench does, because the grader merges tautomers. Two things are not checked here: that the serve-time generator reproduces dev's route and tautomer distributions row for row (the earlier P6 kernel parity is the evidence), and that dev's guided seeding uses out-of-fold Stage-1 scores (taken from the guided-fix entry above).
- **Verdict.** No train/serve skew from drawing count was found. The ranker does not reward a key for having more drawings. Truth keys have more drawings because the label-free guided generator also converges on them at serve, and their catalogued drawing is what the ranker scores. The generator-derived per-row route counts (n_routes, guided_routes) are legitimate only as long as serving runs the guided pass, which the S2o-nbL overlay does.

**Pre-registration: are pub's unrelated top rivals label noise or scorer losses?** (`pubnoise.py`; lead's ask after npchem's pooling report: np C2 has 11/113 queries with an unrelated top rival, pub 97/769 at RR .055). Regime: bench v3 dev pub (C2 primary; C1 and C3 reported), queries whose truth is among the rows. Scorer: strict S2o-nbL + 2q as bench scores it; omni_total's top rival is reported beside it to match npchem's count. The top rival is the best-scored non-truth metric key. Unrelated: Morgan r2/2048 Tanimoto to the truth ≤ .2. Related control: Tanimoto ≥ .5. Truth-won control: RR = 1.
- Evidence per query (the query's own scans; same ion mode only; entropy similarity, 0.01 Da, peaks below precursor − 1.6):
  - E1: best similarity of the query to other store spectra of the truth's molecule, excluding the query's scans. Split into other-library and same-library replicates.
  - E2: best similarity to store spectra of the top rival's molecule, if the rival is a corpus molecule.
  - E3: record soundness. The truth formula's subformula-explained intensity share (`casmi.inverse.annotate`), and precursor ppm against the truth formula and the record's adduct.
- Classes:
  - rival-noise: E2 ≥ .7 and E2 ≥ E1 + .2.
  - record-noise: the truth has replicates and E1 is below the truth-won control's 10th percentile, or E3's explained share is below that control's 10th percentile.
  - corroborated scorer loss: E1 ≥ the truth-won control's median.
  - undetermined: no same-mode replicate of the truth and no rival reference.
- Label noise is estimated as the excess over controls: the unrelated set's rival-noise + record-noise rate minus the truth-won control's rate (which is about .10 by construction plus the rival-noise rate), with a bootstrap interval. The related-rival losses are read the same way.
- Also read: the rival-minus-truth gap in log_pc_literature and in the prior's within-query percentile, for unrelated against related losses. This tests whether unrelated wins are prior-driven.
- **Predictions.**
  - Label noise is a minority of the unrelated pub losses: the excess is ≤ .30 of the set.
  - Of the unrelated losses whose truth has a same-mode replicate, at least half are corroborated scorer losses.
  - Unrelated winners carry more literature than related winners (median log_pc_literature gap larger by at least .5). These are prior-driven scorer losses, not records.
  - My count of unrelated top rivals on pub C2 will land within ±25% of npchem's 97 for omni_total, and the count will differ under S2o-nbL.

**Result: pub's unrelated top-rival losses are about a third record noise and about two-fifths corroborated scorer losses; npchem's "pub-records effect" holds only in part** (`pubnoise.py` → `pubnoise/{queries.parquet, report.json}`, `pubnoise.log`; pre-registration fa928e1). Regime as registered: bench v3 dev pub, truth among the rows. Thresholds come from the truth-won control over all pub classes: E1 p10 .64, median .96, explained p10 .57. Host: about 30 CPU-s, peak 1.9 GiB; no GPU. A first run counted missing rival references (NaN) as matches, because polars orders NaN above every number. Every number below is from the fixed run.
- **Counts (fourth prediction holds).** omni_total's top rival is unrelated on 97 of 769 pub C2 queries, npchem's count exactly; 95 of them are losses, at RR .035. Under strict S2o-nbL + 2q the count is 78; 50 are losses, at RR .144. C1: 23 / 10 of 136; C3: 48 / 28 of 435.
- **Label-noise excess (first prediction fails on the point estimate).** The registered rival-noise + record-noise rate minus the truth-won control's, pub C2:
  - omni_total: .363 [.25, .48];
  - S2o-nbL: .322 [.18, .46];
  - related-rival losses: .035 / .037, both intervals across 0.
  - Post hoc, flagging only those not corroborated by any replicate: .243 [.13, .35] (omni_total) and .174 [.05, .31] (S2o-nbL).
  - No unrelated loss is rival-noise. 2–3% of unrelated rivals are corpus molecules, and none matches the query better than the truth's replicates.
- **What the excess is.** A record-level fit, not a swapped structure:
  - The truth formula explains less than the control's p10 on 40% (omni_total) / 47% (S2o-nbL) of unrelated losses, against 7.5–10.5% of won queries.
  - Precursor error above 10 ppm against the truth formula: 19% / 14%, against 1.5% / 5.8%.
  - Truth and rival share the formula, so neither number can show a wrong structure. They show spectra whose formula or adduct assignment is doubtful.
- **Corroborated scorer losses (second prediction holds).** 43% (omni_total) / 44% (S2o-nbL) of unrelated losses have a replicate of the truth molecule at or above the control's median similarity. That matches won queries (38–39%).
  - Given any same-mode replicate, the rate is .57 / .60.
  - Corroborated by another library's replicate (≥ .988): 18%, against 19–24% of won queries.
  - These labels are as well corroborated as the labels of queries the scorer gets right. Their losses are the scorer's.
- **Third prediction fails, in the opposite direction.** Unrelated winners carry less literature than the truth: median log_pc_literature gap −1.8 (omni_total) / −1.0 (S2o-nbL), against −1.8 / 0 for related losses. Unrelated wins are not prior-driven.
- **Size.** Fixing all 50 S2o-nbL unrelated losses would add at most .056 to pub C2 RR. The record-noise excess accounts for roughly .01–.018 of that.
- **Verdict.** The unrelated half of omni's pub losses is enriched for doubtful records: about a quarter to a third excess noise, from formula fit and precursor error. About two-fifths have labels corroborated as often as won queries, so those are true scorer losses that literature does not explain. On np C2, npchem's 11 of 113 are too few to read this way.

**Addendum: the drawing-count and pub-noise reads by stratum, without a board number** (common.md d119b47; `dleak2.py` rerun → `dleak/canonical_strata.json`, `pubnoise_npdb.py`). The board numbers in the two entries above (−.0012, −.142, ".056 of pub C2") are superseded by these strata. Host: about 2 CPU-min, peak 2.2 GiB.
- **Canonical-drawing re-read**, paired with 95% intervals. Best-of-spellings (R0) is primary; one representative per key (R1) is the bound.

  | stratum | n | R2 − R1 (features over drawings) | R1 − R0 (best-of-spellings) |
  |---|---|---|---|
  | np, truth NP-db member | 153 | +.003 [−.011, .017] | −.301 [−.371, −.230] |
  | np, non-member | 95 | −.002 [−.017, .014] | −.092 [−.150, −.040] |
  | Enveda-180 (all non-members) | 628 | +.0002 [−.0007, .0011] | +.0004 [.000, .001] |
  | pub, NP-db member | 902 | −.0047 [−.0079, −.0017] | −.061 [−.077, −.044] |
  | pub, non-member | 438 | −.004 [−.011, .003] | −.044 [−.062, −.026] |

  - By class, R2 − R1: np C1/C2/C3 +.012 / −.0003 / −.002; e180 C2/C3 −.0001 / +.0004; pub C1/C2/C3 −.011 [−.022, −.003] / −.003 [−.007, −.0005] / −.003.
  - Recomputing features on one drawing per key moves nothing on np or e180. It costs pub NP-db members .005 and pub C1 .011. That is a small, real pub path through the formula-level counts, and it runs in the direction of a feature that sees the truth's extra drawings.
  - The best-of-spellings dependence is concentrated in np NP-db members (−.30). e180 has none, because its keys carry one drawing.
- **Pub unrelated-rival read by truth NP-db membership.** 768 of the 769 pub C2 queries have an NP-db member truth, so every one of the 97 (omni_total) and 78 (S2o-nbL) unrelated top rivals sits in the member stratum. With C2-only control thresholds, the noise excess is .39 [.27, .51] (omni_total) and .32 [.17, .46] (S2o-nbL); corroborated shares are .43 / .44. The non-member pub stratum cannot be read at C2 (n = 1).

**Pre-registration: is S1's NP unrelated-loss excess the generated-row provenance effect?** (`uaudit3.py`; the lead's ask after a63aecf). Regime as a63aecf: S1 non-e180, 237 NP-like and 115 synthetic queries, u alone, unrelated = Tanimoto ≤ .2, for omni-kin2, kin2 and fwd-v2. Rival sets: all (slice + generated, as registered), slice only (retrieved database structures), generated only.
- Reads per rival set:
  - the unrelated-loss rate;
  - the NP-like minus synthetic excess: all queries; clean (≥ .75 explained, no RIKEN); size-matched (truth heavy-atom bins ≤15, 16-20, 21-25, 26-30, 31-40, >40, synthetic rates reweighted to NP-like bin shares).
  - All reads are reimplemented in one script, and the all-rivals row is recomputed by the same code.
  - NP-likeness (RDKit NP_Score) of beating unrelated rivals against the non-beating unrelated rivals of the same queries: a within-query paired difference, NP-like queries, slice rivals.
- **Predictions.**
  - a63aecf found omni-kin2 almost never loses to generated rivals (1 of 210 NP-like cells). So the excess survives on slice-only rivals: for each model and read, the slice-only excess is within .03 of the all-rivals excess, and its interval excludes 0 for the clean and size-matched reads.
  - Generated-only unrelated-loss rates are below .03 for every model and chemistry.
  - Beating slice rivals are more NP-like than their queries' non-beating unrelated slice rivals by at least .3 NP_Score (paired), with an interval excluding 0.

**Result: the NP unrelated-loss excess is on database rivals, not generated rows; the beating rivals are barely more NP-like than their queries' other unrelated rivals** (`uaudit3.py` → `uaudit/split.json`; pre-registration 329835d). Regime as registered: S1 non-e180, 237 NP-like / 115 synthetic queries, u alone. Host: 20 CPU-s, 1.9 GiB; no GPU. By chemistry stratum. S1 has no bench pool split, and its truths are all corpus molecules, so the NP-member stratum does not apply.

| NP − synthetic excess | all rivals | slice (database) only | generated only |
|---|---|---|---|
| omni-kin2, all queries | +.090 [.017, .162] | +.086 [.013, .159] | −.004 [−.026, .013] |
| omni-kin2, clean (≥ .75 explained, no RIKEN) | +.127 [.070, .193] | +.127 [.070, .193] | .000 |
| omni-kin2, size-matched | +.135 [.076, .200] | +.131 [.071, .198] | +.002 [−.008, .013] |
| kin2, all / clean / size-matched | +.136 / +.129 / +.190 | +.132 / +.129 / +.186 | −.005 / +.009 / −.001 |
| fwd-v2, all / clean / size-matched | +.119 / +.105 / +.176 | +.115 / +.096 [.009, .181] / +.172 | −.001 / +.018 / +.007 |

- **First prediction holds.** Every slice-only excess is within .01 of the all-rivals one. The clean and size-matched intervals exclude 0 for all three models.
  - The clean row reimplemented here reads +.127 for omni-kin2, against a63aecf's inline +.103, because the definitions differ slightly. Both columns use this script's definition.
- **Second prediction holds.** Generated-only unrelated-loss rates are .004 / .009 (omni-kin2, NP / syn), .013 / .017 (kin2) and .017 / .017 (fwd-v2).
  - The excess is not the provenance effect of spectral scores burying truths under generated rows. Those generated rows are not unrelated to the truth: they are its edits.
- **Third prediction fails.** Beating slice rivals are more NP-like than the same queries' non-beating unrelated slice rivals, but by little:
  - omni-kin2: +.10 [−.07, .26] NP_Score over 43 queries;
  - kin2: +.16 [.01, .31] over 58;
  - fwd-v2: +.15 [.01, .29] over 56.
  - Beaters average 1.3-1.4, against 1.2-1.3 for non-beaters and 2.0 for the truths (beater − truth −.69 to −.73).
  - So the winners are ordinary database NP-like structures of the query's formula, chosen almost at random by NP-likeness. Every model ranks them above a more NP-like truth.
- **Reading.** The S1 excess is missing NP chemistry against retrieved same-formula database structures, the kind of rival the stage-2 pools hold. It is not the generated-row problem. npchem's 11 of 113 on bench v3 np measures something different: the top rival of the fused stage-2 ranker, which reads priors and library evidence. S1 reads u alone over every rival.

