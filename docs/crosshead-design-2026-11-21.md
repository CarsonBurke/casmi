# Crosshead: a peak x atom cross readout over omni's explanations (design, 2026-11-21, agent `crosshead`)

Brief: the lead's crosshead brief (archscout REPORT.md §3 rank 3). Status: designed, red-teamed (§8: three blocking
items, fixed here), implemented and CPU-tested (`casmi.omni.crosshead`, tests/test_omni_crosshead.py); no GPU spent.
Branch `crosshead` (main 493efc3 + omni-scale 2c58325 merged, for kmine's lists and the 128-peak reads).

## 1. What the head is for, and what the panels can show

The target is present truths the stack ranks wrongly: the board's "C2 retrieved, ranked past 25" bucket
(.058 [.015, .11], BUDGET.md) and, on local panels, the rank-2-5 failures. Measured on bench v3 dev under S2o-nbL
(raw, no 2q; `data/tmp/ranker_20261121` rows, metric keys, best drawing):

| cell | n | RR | rank 1 | 2-5 | 6-25 | >25 | not in rows |
|---|---|---|---|---|---|---|---|
| np C2 | 113 | .872 | 90 | 20 | 0 | 3 | 0 |
| pub C2 | 779 | .765 | 527 | 162 | 50 | 30 | 10 |
| e180 C2 | 536 | .882 | 452 | 46 | 14 | 5 | 19 |
| np C3 | 97 | .474 | 29 | 40 | 15 | 11 | 2 |
| pub C3 | 585 | .340 | 126 | 175 | 76 | 58 | 150 |

So bench v3 np C2 has almost no ">25" truths (it is prior-inflated: the prior alone reads .85 there). Its headroom
is rank-2-5 reordering on 20 queries. The scout's mechanism (truths past 25) is measurable mainly on pub C2 and on
C3. Predictions below are registered per cell for that reason.

Evidence that the information is in the spectra: references reach .92; shared-peak intensity orderings side with
the truth .807 [.650, .927] (11 public targets); omni's fragment coverage alone doesn't separate NP truths (.65
against .86 on e180). On NP C2 failures under the stack, fwd_readout and omni_total side with the rival .75 of the
time (omni-full anatomy 871f633), so a head that only re-weights omni's evidence the way R does cannot fix them.
npchem's emission diagnostic (mlq 22597, read in data/tmp/npchem_20261121/emission/c2.read.log, bench v3 dev C2,
omni-kin2) answers the question this design hinged on. It gives truth-against-rival AUCs per query, with 90% query
bootstrap intervals, on 113 np queries:
- stored total .448 [.38, .51] and ll .541 [.49, .59];
- M1, the cosine of predicted mass against observed peak weights: .502 [.45, .55];
- M2, the Spearman of predicted against observed intensity on reached peaks: .511 [.46, .56];
- M3, the predicted mass landing on no peak: .542.

On pub, M2 has no value; M1 reads .633 and ll .669. On e180, M2 reads .893.

So on NP, omni's predicted intensities carry no ordering between truth and rival (M2 near .5). A head that only
re-weights omni's evidence the way R does has nothing to re-weight. The head has to carry its own intensity
correction, from structure reached through the explanations, which is why it reads atoms (§2). This is also the
case in which the head's chance is weakest if the needed information is not in S's atom states either. The
standalone np read (§4.1) tests that directly.

## 2. How it differs from what exists

| | omni R (incumbent readout, omni-kin2) | judge v2 | crosshead |
|---|---|---|---|
| evidence | omni's (row, peak) edges | own fragment enumeration and forward head | omni's edges |
| peak interactions | none (per-peak MLP, attention pool) | edges of one (structure, scan) attend each other | all peaks of the bag attend each other, mass-difference rotary, cross-CE |
| structure | formula-row state (detached) | cut-bond embeddings, radius-4 MPNN | atom states (S's graph transformer, detached), reached only through a peak's explanations |
| atoms updated by the spectrum | no | no | yes: atoms read the peaks their fragments explain, peaks read the atoms back |
| depth | one pass | 3-layer pair transformer, no recycling | one block recycled 3 times |
| lists | kgroups, ~60 rows, 91% bare | formula pools, 48 rows | kmine lists_r0: half omni-kin2-mined hard rows, half uniform with log q |
| objective | donor-centred matching | donor-centred matching | donor-centred matching (unchanged), gauge pin |
| measured | NP-series .700 (kin2) | NP-series .650, ahead on far truths (+.059 at Tanimoto < .4) | — |

What is taken from judge: the rotary m/z phase (a logit can be any function of a peak pair's mass difference) and
the rule that a candidate enters only through its explanations. What is not duplicated: judge's own forward model
and fragment table. Judge reads far truths better and omni near ones (common.md 4046253); the crosshead sits on
omni's evidence, so it should inherit the near-series channel. Judge stays a separate fusion component.

The one earlier head on omni's trunk, J (omni-inv-kin2, a global inverse channel on S's molecule state and Q),
added −.0005 [−.007, +.006] on W1. J is not grounded in peaks. That failure is part of why this head reaches the
structure only through explained peaks.

## 3. The model

The crosshead replaces omni's R (`OmniConfig.readout_cross`, `casmi.omni.crosshead.CrossReadout`). Everything it
reads comes from the frozen omni-kin2 forward (S, Q, E; `runs/omni/ladder/omni-kin2/ema_2822.pt`). The score keeps
its form: s(i, c) = sum_x rho_x log p(x | c) + X(i, c), with X in R's place, so every omni read path (W1 tables,
panels, the channels parquet's r_cell, the trainer's S1/S2/memo reads) carries it without new plumbing.

**Tokens.**
- **Peak tokens, per cell** (member i x candidate c): every instance peak of the cell, which means every spectrum of
  the member at omni's 128 strongest peaks each. The initial state is R's peak state, unchanged
  (`Readout.peak_states`, now shared by R and X):
  - Q's candidate-free q_p;
  - the peak's scalars (explained, L_p, edge count, gate terms, log weight);
  - the responsibility-weighted edge message m_p (row state, q_p, log share, dmz, ppm, gate, isotope and column).
  - No acquisition embedding of its own. Q's trunk already reads collision energy, adduct and precursor; a separate
    CE embedding would give X a library proxy that the control lacks (red-team B3), so it was dropped.
  - The instrument-token shortcut (inverse2, 2026-11-21: inverse's timsTOF token learned "an Enveda-180-like
    analyte", not instrument physics) does not carry over to X as built. omni reads the domain (instrument class)
    only on the calibration path: the per-domain offsets of Q's slot heads and E's (domain, mode) mass offsets. It
    never reads it in Q's trunk (`casmi.omni.query`, "Labels"). The domain can therefore reach X's inputs only
    through the mass-calibrated edge scalars: L_p, dmz and ppm. It cannot reach q_p or any learned embedding.
    The control C reads the same inputs, so the domain is no confound in X − C. One residue remains: a frozen
    core's domain offsets fitted on a confounded training mix would shift both X and C alike.
- **Atom tokens, per cell:** c's heavy atoms. The initial state is S's molecule-encoder states
  (`StructureOut.atom`, a new optional field filled only when the cross readout runs), detached, LayerNorm + linear.
- **Attribution**, per (peak, atom) of a cell, from the edges alone (`formula_atoms`, `peak_atoms`):
  - A(p, j) = sum_e pi_e in(u_e, j): in(u, j) is the share of formula row u's fragment slots whose atom mask holds
    atom j, weighted by the peak's responsibilities pi_e (R's within-peak posterior);
  - B(p, j) = sum_e pi_e cut(u_e, j): the same for atoms at an endpoint of one of the fragment's cut bonds.
  - An edge reaches formula rows, a formula row reaches its fragments' atom masks (`frag_lo`, `frag_hi`,
    `frag_cut_bonds`), and nothing else links a peak to an atom.

**Block** (pre-LN, QK RMS-norm, ReLU² FFNs, zero-initialised residual outputs; width 128, 4 heads of 32, the
width flex attention takes without padding), recycled 3 times with shared weights:
1. **Peak self-attention within the cell.** All of the member's spectra together (cross-CE), in groups of 16
   spectra where a query has more (np-roster queries reach 128 spectra; training members have at most 4, W1
   queries at most 7). Mass-rotary on 3 heads with Q's rotary tables and periods (5 mDa to 2000 Da); the 4th head is
   content-only.
2. **Peak <- atom attention.** Restricted to atoms with A + B > 0. Per-head bias a_h log(A + ε) + b_h log(B + ε),
   ε = 1e-3, slopes starting at 1. Unexplained peaks receive nothing.
3. **Atom <- peak attention.** Each atom reads the explained peaks attributed to it, with the transposed mask and
   its own slopes. The next round's peaks read the updated atoms back, so explanations that share bonds corroborate
   each other.

**Readout.** R's pool (`Readout.pool`, shared): a softmax over the cell's peaks per head of W y_p + slope_h log w_p,
pooled values, an MLP and a zero-initialised scalar, in fp32.

**Layout.** Packed varlen with static shapes, as Q does it. The instance peaks are sorted by cell (dead ones last,
each its own run), and every live cell's atoms are laid out in cell order in members x atoms slots (a unit's
columns' atoms once per member). On CUDA, flex attention runs under `run_block_mask` masks, and the attribution is
read inside the score function from per-peak tables (P x 256, bf16), so no (peak, atom) pairs are materialised.
Learned slopes use fragset's BIAS_COPIES trick against atomic contention. On CPU it uses dense masked attention
(tests only).

**Properties, each a unit test** (tests/test_omni_crosshead.py, 12 tests, CPU; the flex-against-dense test runs on
CUDA through mlq):
- the attribution matches a slot-by-slot reading of the fragments and cut bonds;
- X starts at 0, and its block trains;
- dead cells read 0 and live ones are nonzero once moved;
- a cell's logit reads only its own edges;
- **no structure-only path:** two cells of one member with no edges score equal, and noise on their atoms and row
  states changes neither;
- an atom that none of a peak's explanations reach can't move the cell; one they reach does;
- non-finite states on global or padding tokens reach no output;
- `load_omni` and `freeze_core` load every part but R, and leave S, E and Q's trunk with no gradient and in no set.

The topological guarantee is not an informational one (red-team should-fix 1). S's atom states and the row
states each carry the whole molecule, so a single explained peak exposes molecule-level features. As for R, the
protection is donor centring plus the gauge pin, and it is measured (§4.5), not assumed.

**Training (the one arm and its control).** Through `casmi.omni.train` with new switches: `--init-omni`
(`load_omni`: every part but R from omni-kin2's EMA, R fresh), `--freeze-core` (S, E and Q's trunk get no gradient,
no optimiser and no EMA; their activations are not kept), `--no-likelihood` (the NLL reaches only the core),
`--readout-cross`.
- **Core frozen.** X and Q's q_p projection train, as R does with readout_grad off. The ll term is omni-kin2's own,
  so X learns what ll leaves wrong (a residual), and its column at the ranker is information on top of
  omni-kin2's existing channels.
- **Lists.** `data/e2s/kmine/lists_r0` (groups `data/e2s/kmine`, edges edges_m1b over edges_m1, omni-m1's recipe):
  18,418 formula groups. Each list is:
  - the group's members (truths);
  - about 27 hard rows mined by omni-kin2's margin over the members' own truths;
  - about 27 uniform pool rows at log-weight log(N_rest / m).

  The rows are drawn from roster v1's served pool under HELD_EXCLUDE (51) plus the banned evaluation keys. The CE
  is an importance-sampled estimate of the CE over the whole same-formula pool. Served c2 writes are excluded.
- **Objective.** Omni's donor-centred matching, unchanged:
  - the candidate direction on s(i, c) − mean over j != i of s(j, c), with q_logw added after centring;
  - the query direction;
  - the gauge pin on X's member-mean (auto-sized, gauge_share .01, the same in C).

  Units are one dataset class each (e180 or not).
- **Guards.** `--exclude series-guard-v2,wfsr-tuebingen-v2`: the head's training also drops the WFSR/Tübingen part
  of CLEAN_SERIES (1,651 of 262,318 members, 6,686 of 1.90M member spectra, 6 list rows). The core keeps omni-kin2's
  series-guard-v2, the incumbent's regime. The Enveda external panel is embargoed by key and formula. Bench v3 dev
  truths, their shortlist keys and S2 truths are banned in kmine. The red-team measured no dev mol_id, truth key,
  shortlist key or spectrum row among kmine's members or lists.
- **Budget.** 3 unit epochs, WSD schedule (decay .2), NorMuon on hidden matrices, AdamW on the rest, EMA, compiled
  bf16 autocast with fp32 normalisers and pool. Reads only at the end (the last read is full: S1 own and donor, S2,
  memo). The checkpoint is the final EMA, not selected by a read.
- **Control C.** The same run with omni's own R (fresh init) at X's width (128, 4 heads) in X's place: same lists,
  steps, schedule, gauge and frozen core. This is the same-information reference: +X − +C isolates the block.

## 4. Reads (strict regime as above; omni reads at fp16, never bf16)

1. **Standalone, the primary diagnostic** (most power: paired over every dev query). `casmi.omni.evaluate report`,
   W1 same-formula rows: X, C and omni-kin2 per pool and class, known-only and all rows, with paired 90% bootstrap
   intervals on X − C and X − omni-kin2.
2. **In-sample against held-out** (red-team B2). This comes from the trainer's final full read for X and C, and
   kin2's own reads.jsonl for kin2:
   - S1 (held out, own and donor), S2 (1,000 groups) and memo (training members read in-sample);
   - X's gain over kin2 on memo against on S1, as a ratio.

   omni-kin2 itself reads non-e180 truths at RR .790 in-sample against .525 on S1, so the residual X learns is a
   residual on in-sample evidence.
3. **Integration.** The column goes to omni-full's integration fit in the release-train format: one parquet keyed
   (qid u32, ik14) over S2o-nbL's 1,371,319 shortlist rows, coverage asserted, numeric columns:
   - x_total (ll + X);
   - x_r (X alone);
   - f_hat and x_minus_f (below);
   - c_total and c_r (the control);
   - x_perm (X permuted within each query: the refit's noise floor).

   The read I ask of the fit, by stratum:
   - family folds, under both the incumbent recipe (S2o-nbL, fam@600) and the current best (fam-m1@1000);
   - scope all and known, raw and +2q;
   - family-cluster bootstrap intervals;
   - arms base, +x_total, +c_total, +f_hat, +x_minus_f, +x_perm.

   I can run the same arms in the ranker lab (`scripts/ranker/lab.py`, new LAB dir) if omni-full's queue is long.
4. **Swapped-spectrum control: a same-formula donor bank** (red-team B1, replacing the dev-donor swap). The dev-donor
   swap had a same-formula donor for only 7/113 np C2 queries, and its mixed-library swaps destroy a library x
   structure term instead of exposing it.
   - **Donors.** For every dev query: training members (kmine, the head's training set) with the truth's formula,
     matched first on library, then domain, then adduct. The donor's truth key must not be on the query's
     shortlist. K = 2.
   - **Coverage.** 87% of np C2, 76% of pub C2 and 96% of e180 C2 truth formulas have a donor.
   - **Read.** A swap table per W1 table (queries replaced by (query, donor) pairs with the donor's spectra, rows
     repeated), counted and read like W1.
   - **Columns.** f̂(c) = the mean over donors of X(donor, c) is the part of X that does not depend on the query's
     spectrum. It enters the fit alone (+f_hat) and removed (+x_minus_f). Rows without a donor get NaN.
5. **Structure levers and exposure** (red-team should-fix 1, 2, 5; notes):
   - from the run: gauge, gauge_spread, and raw_top1 against centred top1;
   - X's variance over queries for a fixed candidate against its variance over candidates for a fixed query;
   - within-query Spearman with fragment count, heavy-atom count and NP-likeness (the np pool separately);
   - f̂'s AUC for truth against negative, generated against catalogue, and training member against not;
   - X's within-query percentile for training-member rivals against other rivals, beside ll and kin2's R;
   - X on served-c2-written rows against unwritten rows, and C3 cells with and without writes;
   - X's spread within a key's drawings against omni_total's;
   - gains by nearest-training-member Tanimoto band (< .4, .4-.7, ≥ .7);
   - the np-roster panel read (2,000 queries; guard-clean for the core).

## 5. Registered predictions (before any GPU)

**The scout's, as given:** at the ranker, np C2 +.02 [0, +.04] with one extra column; e180 unchanged.

**Mine**, for the +x_total arm against S2o-nbL in omni-full's integration fit, raw, best-of-spellings, all rows,
means with 80% ranges:

| read | prediction |
|---|---|
| np C2 | +.008 [−.010, +.030] (20 queries at ranks 2-5 carry all of it; the cell cannot show "past 25") |
| pub C2 | +.006 [−.003, +.015]; the >25 count falls by 2 [0, 6] of 30 |
| e180 C2 | +.003 [−.005, +.010] |
| np C3 / pub C3 | +.010 [−.010, +.030] / +.005 [−.005, +.015] |
| board mix | +.005 [−.003, +.013] |
| +x_total minus +c_total | +.003 [−.003, +.010] on the board mix; half or more of +X's gain is architecture |
| +f_hat (query-independent part) | within ±.003 of base on the board mix and pooled np+pub C2 |
| +x_minus_f against +x_total | keeps ≥ two thirds of +x_total's gain |
| +x_perm | within ±.002 of base on every cell |
| standalone same-formula RR (W1), X − omni-kin2 | +.03 [−.01, +.07]; X − C +.015 [−.01, +.04] |
| memo/S1 ratio of X's gain over kin2 | 2 [1, 4]: the residual is learned partly on in-sample evidence |
| X structure checks | variance over queries > variance over candidates; within-query fragment-count Spearman within ±.1 |

P(the kill fires) ≈ .5. Below the scout's point: component gains have reached the ranker at .15-.25 of their
standalone size, and on np C2 omni's channels add +.001 over the inverse inside the ranker.

**Kill criteria** (the brief's, made interval-based per red-team B1):
- **No gain:** +x_total's family-bootstrap 90% interval on the board mix and on pooled np+pub C2 both have
  upper ends under +.005 relative to base; or the point gains are both under +.005 and neither interval excludes 0.
- **Spectrum-free gain:** +f_hat's lower 90% end exceeds 0 on the board mix or pooled np+pub C2, or
  +x_minus_f loses more than half of +x_total's gain (the kill is "a gain that survives the swapped-spectrum
  control").
- **Noise:** +x_perm's interval excludes 0 (the refit is overfitting a column; every arm is then suspect).
- Per-cell numbers are reported but do not decide the kill on their own; cells under about 120 queries are too
  noisy for point thresholds.

A kill ends this arm with a diagnosis (§7), not a verdict on the idea.

## 6. Prices

- **Training (GPU, mlq).**
  - omni-m1 on the same lists runs at 84 ms a step once its records come from a step pack (loader_wait .006); read
    record by record from the 106 GB store (60 GB RAM), it was loader-bound and was killed GPU-idle. The head's
    run therefore reads a step pack too. With the core frozen, S, E and Q's trunk run forward only, and the head is
    added. The predicted step is 110 ms [75, 180] for X and 70 ms [55, 100] for C.
  - 3 unit epochs is about 8.5k steps: X about 16 min [11, 26], C about 10 min, plus compiles (about 3 min each)
    and the final full read (about 4 min each). Checkpoints every ≤ 5 min.
  - Peak memory is 14 GB [9, 24]. The frozen core keeps no activations.
- **Step pack (CPU, disk).** One pack serves X and C (same plan). m1's one-epoch pack is 37 GB and gathered in
  690 s, so 3 epochs is about 110 GB of disk and about 35 min of IO-bound CPU. It is deleted after the runs.
- **Edge counts.** count_scope plan: 3 epochs and the WFSR exclusion draw instances edges_m1b lacks, so a `prepare`
  over edges_m1b counts them (GPU, about 3 min; data/tmp/crosshead_20261121/edges.npz).
- **Reads (GPU).**
  - W1 tables (w1, w1-rest, w1-fix): {X, C} at fp16, about 2 min each plus compiles: about 15 min.
  - Donor-bank swap tables: one per W1 table, about 2 x the queries; X only: about 10 min.
  - np-roster panel: X and C, about 5 min.
- **Total GPU:** about 80 min [60, 115], under the 2 GPU-h pre-approval. A diagnosed rerun needs a new approval.
- **CPU.** The swap tables are a CPU rebuild of queries.parquet (spectrum lists remapped) plus edge counts on the
  new pairs. The delivery parquet is a join onto cands_omni-kin2.parquet. Under .3 CPU-h. The integration fit is
  omni-full's.
- **T4 serving.** The head runs on the same cells omni already scores for S2o (about 500 rows per query, 400
  queries, 200k rows). On the 5090, omni-kin2 reads about 50k cells/s, so 4 s of device time. The head is predicted
  at 1-2x omni's forward. Scaling by the kaggle line's 3.2-5.6x T4 factor (equal utilisation, unmeasured on T4) gives
  +15-45 s of T4 device time, plus about 2 min of cold compile. That is under 1% of the 9 h limit. Measured head
  throughput on the 5090 replaces this estimate at the first read.

## 7. What a null would mean, and the next arms

- **+X ≈ +C > 0.** Harder lists are the lever, not the architecture. Next: unfreeze the core (m1-style joint
  training with X).
- **X − omni-kin2 standalone > 0 but no ranker gain.** The ranker already holds the information through other
  channels (inverse, analogue). Read X's gain conditioned on the analogue channel's preference: the NP failures where
  ana_max sides with a library rival.
- **No standalone gain.** Check whether X's attention uses the atom path at all (ablate path 2/3 at read). Check
  npchem's M2: if omni's shares carry no ordering on NP, the head needs its own intensity target (a pairwise-order
  auxiliary on truth cells, judge's .1-weight loss) or an unfrozen S.
- **Spectrum-free gain (f_hat carries it).** A structure route through q_p x atoms or the atom states' molecule-level
  content; inspect X by fragment count and NP-likeness, and f̂'s training-member AUC, before changing the loss.
- **Gain concentrated on memo (ratio well above 2).** X learned a residual on in-sample core evidence. Next arm: a
  cross-fitted core (two omni-kin2 halves by family, each head trained on the other half's members).

Release (if it passes): the core and head refit on all allowed data (common.md 6c77cb7), jointly with omni-scale's
next omni, and the column then goes through stage 2's refit and kaggle's packaging.

## 8. Red-team record (independent reviewer, before any GPU)

Verdict: passes once three blocking items are fixed. All three are fixed above.
- **B1, swap control and noise.** The dev-donor swap covered 7/113 np C2 queries and mixed libraries, and point
  thresholds per cell were inside the refit's noise. Replaced by the same-formula training-member donor bank (§4.4),
  the f_hat / x_minus_f arms, the permutation arm, and interval-based kills (§5).
- **B2, in-sample residual.** The frozen core reads its own training members far better than held-out ones (non-e180
  .790 against .525), so X trains on optimistic evidence. Added the S1/S2/memo read and ratio (§4.2), a diagnosis
  branch, and the cross-fitted core as the next arm (§7).
- **B3, CE embedding.** A separate acquisition embedding was a library proxy absent from the control. Dropped; q_p
  already reads CE.
- **Should-fix, all taken:** gauge diagnostics and an identical gauge config in C; exposure of training-member
  rivals; family folds under both recipes, scope known; the NP-series panel; Tanimoto bands; served-c2 writes; X's
  spread within a key; the paired standalone X − C read as the primary diagnostic.
