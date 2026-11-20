# Toy models: testing mechanisms to domain-100%

Adopted 2026-11-19 (user directive: "Toy models which fully test how well some ideas work which we then
incorporate ... towards domain-100% accuracy, which we can leverage for total 100% accuracy").

## Why
Full-pipeline ablations measure how much a fused feature moves a ranker on a proxy. The np-ex proxy is popularity-biased
and contaminated for c2, and LB transfer differs by class mix. That kind of delta cannot say whether a mechanism *can* solve
the problem, and a small delta does not tell a weak mechanism from a strong mechanism that is starved, mis-trained or diluted.
A toy fixes the slice and the conditions, then trains the mechanism fully. It asks three things:
- Does the mechanism reach the slice's observability ceiling?
- If not, where does it break, and which missing ingredient explains the break?
- How does it degrade as the slice widens?

## Definition
A toy states:
1. **Domain D.** A set of truths that share a property, e.g. an NPClassifier class, a scaffold family, or synthetic world W(k).
2. **Task.**
   - L1: rank the truth among every same-formula structure of a stated rival set.
   - L2: write a truth that no listed set contains.
3. **Ceiling.** The fraction of D whose truth is spectrally distinguishable from its rivals at replicate noise (L0). A
   mechanism at the ceiling is done in D; the residue is observability, not modelling.
4. **Mechanism and baseline.** The mechanism is the design under test. The baseline is the current component (c2, F, W1)
   evaluated standalone on the same slice.
5. **Pass line and prediction,** written before the run, with the compute estimate and its analytic minimum (AGENTS.md).
6. **Widening axis.** class → superclass → pathway → all NPs → hidden-like acquisition. The break points name the next
   missing mechanism.

## Rules
- Splits hold out series (scaffold or near-neighbour, as in the novel_z protocol), never random spectra. Report
  popularity-matched results too: hidden truths are far less popular than np-ex's.
- "Fully test" means training to convergence, with a data-scaling curve (1/8, 1/4, 1/2, 1×). A curve that is still
  rising says data; a flat curve below the ceiling says mechanism.
- Small and fast: minutes per run, read stores (`docs/data.md`) and never re-derive, GPU in slices under 15 min.
- Each toy gets an ABLATIONS.md entry: protocol, prediction, result, and the break analysis.
- **Incorporation.** A mechanism that reaches near the ceiling in-domain and widens without collapse becomes a part
  of the one model (`docs/one.md`), not a fused feature. A mechanism that fails at the ceiling in its best domain is
  closed for that role.

## Red-team corrections (2026-11-19, adopted)
- **Domains come from structure, not lookups.** NPClassifier labels exist for 337k of 91M DB rows
  (`data/db/structures.parquet` np_* columns), for 86% of np-ex truths, and for 1.3% of novel_z truths. Use computed
  scaffold or substructure keys, which exist for rivals and novel truths too.
- **The ceiling is a pair.** At an np-ex truth's formula there are a median of 901 DB rivals, 6 of them with spectra.
  State the separability among rivals that have spectra together with the share of rival mass that has none.
- **Weighting.** np-ex truths have a median of 167 library spectra each and are far more popular than hidden truths.
  Report popularity-matched results; the hidden class mix is unknown.
- **Decision value.** Each toy names the design decision it changes and reports within ~3 days. The never-listed
  composition (toy-unlisted) is first priority, because no other toy measures the .32 term's make-up.
- **T-C uses an F-world** (F as the exact simulator and verifier), so it tests whether search or the writer fails when
  verification is perfect. A simple rule world that a transformer learns trivially proves nothing.
- **T-D mines transforms within series** (cross-class), reports reach@N, set size and MRR-after-prior together, and
  complements the assembly oracle.

## Domain labels (scratch, 2026-11-19)
`data/tmp/toys_20261119/npclass_ik14.parquet`: 479,944 IK14 → NPClassifier pathway/superclass/class (LOTUS first,
then COCONUT). It labels 19,458 of 274,194 corpus structures. The largest classes by corpus structures and spectra
are simple coumarins 828 / 16.0k, flavones 434 / 24.5k, flavonols 404 / 26.6k, oleanane triterpenoids 401 / 16.7k,
isoflavones 200 / 13.4k and iridoids 164 / 9.9k. It duplicates the DB's np_* columns; do not promote it.

## Toys (2026-11-19)
| id | question | owner |
|---|---|---|
| T-A | Observability map: per class, the replicate-noise ceiling for telling a truth from its same-formula rivals, and the hidden-like weight in unobservable classes | agent toy-observe |
| T-B | Discrimination to the ceiling in one rich class (flavonoids): which scorer design reaches it, where c2/F stop | agent toy-discriminate |
| T-C | F-world: with F as exact simulator and verifier, do the writer, ranker and search reach the world's identifiability ceiling? Separates search failure from scorer failure | agent toy-synth |
| T-D | In-domain writing: does a class grammar's complete enumeration turn never-listed into listed, and can a scorer rank that larger set | agent toy-grammar |
| T-U | Never-listed composition: in DB but cut / reachable / novel, on a low-popularity series-held-out panel; ranking vs popularity | agent toy-unlisted |
| T-P | Popularity-free structure prior among spectrally confusable near isomers (follows T-A) | agent toy-prior |
| T-X | Astra 6.2's own toys (round 1 closed: graph-question decoding and relational scorers; REPORT.md) | cagents astra-toys |

Results and status: ABLATIONS.md entries named `toy-*`.

- T-A (2026-11-19): over full DB windows, spectra alone cap expected RR at .61-.79. The limit is near isomers without
  spectra. c2 loses .30 and F .54 to rivals a spectrum can separate, so both a separable-rival spectral term and a
  popularity-free prior are open; T-P tests the prior.
- T-U (2026-11-19): never-listed .32 = (a) in DB but cut ~.015 (upper .05-.07) + (b) absent but edit-reachable
  .13-.21 + (c) novel .09-.17. c2's served gain is 0 at hidden-like popularity. Assembly beyond one exchange is worth
  .01-.02 even with the true pieces (ABLATIONS `assembly`), so it is not built.
- Synthesis: the largest addressable block is holder-anchored writing. Its yield is holder recall from the spectrum ×
  rank among the holder's edits, and that rank is limited by near-isomer confusability, so the prior (T-P) decides it.
  T-U continues on holder retrieval.
- Correction (2026-11-20, Astra challenge): the T-A full-window cap (.61-.79) is an out-of-calibration
  extrapolation (dependence alone spans .61-.87), and "c2 loses .30 to separable rivals" counts losses against a
  one-sided oracle. With the comparator's null policy fixed (missing scores rank below a finite truth; c2 .669 ->
  .707, F .348), the one-sided figure is .263 and replacing c2 on all rivals gives -.054 / +.024
  (independence / frailty; `astra/challenge_observe/nulls.json`). Both are removed from decisions: the ceiling and
  the C2 headroom are unmeasured, and near-isomer work stays open.
- Correction (2026-11-20, Astra): the writing figures (assembly .030 on M4 beyond, holders .005-.02) are what
  today's mechanisms achieve, not limits. Assembly's .030 includes the structure-only site prior, while the true
  pieces are held on .186 (canonical) / .330 (any cut). The .49 holder rank is specific to its verifier. The
  spectrum-conditioned attachment test is reopened.
  Further (Astra 3d067bc1): "beyond one exchange" there means not literally exchanged, while the oracle counts
  removed/added/exchanged and holders counts moved too, so these M4 "beyond" figures overlap routes already
  credited. Pending a joined remeasurement, they are not a bound in either direction.
- Correction (2026-11-20, Astra): T-C's "exact verifier" is not the simulator's Bayes rule. The simulator draws
  one centroid per ion mass, while the verifier raises its density to the ion multiplicity, and top-128 censoring
  is a further mismatch. .917 is a forced-insertion score, not a ceiling, and the reach-vs-fidelity ordering is
  under re-test.
- Correction (2026-11-20, Astra, `astra/challenge_prior/rival_summary.tsv`): "c2's q is anti-novel" holds against
  DB rivals only. On the same clean-z queries q's AUC is .386 vs DB, .277 vs near non-catalogue DB, .553 vs the
  writer's own emissions and .694 on the 123 truths it emits naturally. There q+PMI gives RR .146 vs .067 for PMI;
  on 562 force-inserted misses it gives .008 vs .052. A source-conditioned prior readout is the test, and lists are
  evaluated as materialised, with no truth injection.
- Holders (2026-11-19, ABLATIONS `toy-holders`): the inverse model finds a one-exchange holder at hit@1 .12 and @10 .34
  (hidden-like weight); recovered ≈ .005-.02 MRR, ≤ .05 even with perfect recall. Parked. With assembly (.01-.02)
  and two-donor writing (3/685), no writing mechanism is worth more than ~.02 today. Priority returns to the
  listed sets: the separable-rival spectral loss (T-B) and the near-isomer prior (T-P).

- T-P (2026-11-19): no structure prior separates catalogue NP from catalogue NP once truth selection is matched
  (.48-.56); that residue is .03-.09 RR. Against non-catalogue rivals, exact catalogue-neighbour support is the best
  prior (AUC .84-.91, ceiling M .741 -> .861), beating a learned contrast and c2's q. It inverts below ~.5 similarity
  to the catalogue (novel_z: .28-.41; q .31), so the prior readout should be catalogue support gated by distance.
- T-X consensus (2026-11-20, Astra, `astra/challenge_consensus/result.json`): on 547 clean-z truths the writer never
  draws in 512 samples, a consensus of typed-bond-count predicates over its first 32 guesses beats guess 1 on bond F1
  by .040 [.029, .051]. Ranking the inserted truth among up to 32 catalogue rivals by mean agreement moves RR .529 ->
  .604, but against the nearest isomer the gain is .015 [-.019, .049]. NP-only F1 gain is .013 [-.007, .034], and
  matched spectrum swaps have only 8 NP queries. So the writer's samples carry structure information that no single
  complete proposal holds. The cheap use is site/edit ranking on existing misses; it does not yet justify training a
  new NP writer.
  Follow-up (Astra, same dir): the simplest use fails. With the first graph fixed, repairing its bond inventory from
  the query's own other 31 samples gains only +.006 F1 [-.021, .034] over a matched placebo (another query's 31,
  matched on formula/library/adduct/domain/bag size). Only 3 of 547 misses have an exact rooted one-bond crossover
  from the first graph (.002 representation RR@25), 18 with any two sources, 53 under a looser bond-inventory
  oracle. Hard crossover is deprioritised. Sample consensus survives only as a feature that selects valid edits.
- Writer outputs on natural lists (2026-11-20, Astra, `astra/challenge_writer/writer.json`). On all 688 clean-z
  queries, the actual writes plus the full same-formula DB were scored with no truth injection:
  - writer order: RR@25 .031;
  - f0 ranking the writes: .080; f0 on the union with the DB: .079 and f0 + .1 x conditional writer score: .085
    (key overlaps resolved per competition identity: 693 of 143,313 written keys overlap DB negatives, 33 aliases
    on 16 queries; the figures are unchanged to four decimals: .0791 / .0849, NP .0358 / .0425; all 124 hits are
    absent from the ordinary same-formula DB; `astra/challenge_writer/KEYMAP.md`);
  - on 171 NP-like rows: .028 / .036 / .043.

  So ranking the current writer's output is recoverable, and F should rank writes. f0 has warm-up exposure, and
  no DB here contains the truth, so this does not measure displacement of C1/C2 answers; judge that on mixed natural
  lists. The historical kill of q in F measured inserted-answer lists (.374 -> .225). On actual outputs, q helps
  slightly (.079 -> .085). Subtracting q on misses fails (-.234).
  Scope (Astra correction): the writer received the true formula, and only its top 256 of 512 draws were saved;
  that cut removes 15,326 of 159,372 distinct valid structures on 267 queries, though no logged correct rank exceeded
  256. So .079/.085 are for the saved writes plus every same-formula DB rival under the true formula. They do not
  cover formula inference or rescoring every draw.
- T-A scan dependence (2026-11-20, Astra 3d067bc1). Each rival's error rate was kept fixed and its outcomes
  randomly recombined across replicate scans:
  - Intact scans gain .010 RR [.005, .015] on 310 hard e180 cells and .016 [.012, .019] on 874 Pluskal cells. So
    within observed replicate cells, scan dependence is modest, and the arbitrary-dependence end of T-A's .40-.93
    span overstates it.
  - Persistence is rival-specific: after a loss, the next scan loses to the same rival .42/.43 of the time, against
    .18/.22 for a matched different rival.
  - On np-ex bags with reference support, actual reference RR is .882 against .956 predicted by e180 transfer.

  Transport to rivals without spectra remains the larger unknown. A pilot should acquire exact difficult molecular
  pairs across conditions.
- T-B outer (2026-11-20, frozen config, folds 1-4, 1,247 held-out views; ABLATIONS `toy-discriminate`):
  - fragment-explanation RR .405 (top-1 .241; far .605, mid .640, near .777), against a prediction of .38-.44 and a
    fold-0 development score of .429;
  - same clean eval queries: np-ex frag .455 / c2 .644 (n=25), pub frag .328 / c2 .479 (n=9), after Astra fixed
    the missing-score tie (was c2 .610 / .407); frag vs c2 on np: 5 gains, 14 losses, net -.189 [-.338, -.022];
  - by the pre-registered rule (within .05 of c2), frag is a feature, not the reader;
  - membership trap withdrawn: matched within views, fitted truths sit at the 88.8th rival percentile and unseen
    truths at the 88.0th; generic DB rivals at the 49.8th;
  - failures per token support: identical ~30%, small difference ~33%, clear difference ~37%; the evidence the
    model ignored favours the truth in ~12%.
