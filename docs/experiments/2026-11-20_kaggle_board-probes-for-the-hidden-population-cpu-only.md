---
date: 2026-11-20
line: kaggle
arm: board-probes-for-the-hidden-population-cpu-only
status: legacy
result: rows_not_pubchem on .510 read .063 (eval-like .12-.17): absent credit about half eval's; rows_library read .157 (58699964; map .148/.171/.199 at C1 .16/.20/.25) -> hidden C1 ~.18 [~.13,.22], conditional on the October libonly .151 anchor; top1 probe dropped (reads a+z, not a)
topics: board-probes, c3-absent-truth, kaggle-serving
moved_from: ABLATIONS.md line 23438 at b2b89c7b
---
### 2026-11-20 · kaggle: board probes for the hidden population (design, no submission) · CPU only

The lead asked for subset probes that estimate population parameters rather than rank variants:
- the zero share and its failure modes, which the critic's mixture fit could not separate from a uniform ranking
  deficit;
- the C1 share under current conventions;
- the adduct mix;
- the absent ('not in PubChem') share.

Sized on the 2,750 archived eval queries (the .510 replay per query, the frozen eval lists' fused ranks and truth
flags, bench v3 adducts) by `scripts/kaggle/population_probes.py`. Outputs are in `data/tmp/kaggle_20261120/population/`
(`probes.csv`, `deficit.json`, `absent_map.csv`). Predictions are per mix. "Z" scales eval by the board's deficit
(.510/eval) as a zero stratum. "U" puts the same deficit into random demotion of listed truths, with geometric and
multiplicative shapes, fitted so that the top-25 RR falls by the same factor. Board SD is per-query SD/sqrt(133). Not
red-teamed yet.

Probe kinds:
- **Query mask:** .510 lists on a runtime-observable subset of queries.
- **Row mask:** .510 lists at their positions, with rows lacking a property replaced by never-true placeholders. Then
  probe(P) + probe(not P) = .510 exactly, and the score is the credit carried by truths with P.
- **Truncation:** the .510 list cut to its first answer.

| probe | kind | reads | prediction (board) | SD |
|---|---|---|---|---|
| `top1` | truncation | hit@1, so the rank shape of the board's credit | Z: .420-.433 at every mix; U: .29-.38 | .043 |
| `rows_not_pubchem` | row mask | credit of not-in-PubChem truths, a·RR_a, exactly | eval-like .12-.17; the macro's a·k_a ≈ .1-.2 implies .035-.07 | .026-.032 |
| `rows_library` | row mask | C1 credit under .510 conventions | eval-like .04-.12; the critic's 24-25% C1 implies about .20-.23 | .019-.030 |
| `queries_protonated` | query mask | the protonated-bag share (and adduct failures) | eval mix (85-98% protonated): .44-.51; an adduct-heavy board (60%) leaves .17-.20 to the complement | .035-.039 |
| `queries_formula_confident` | query mask | whether failures sit in formula-ambiguous queries | uniform: .24-.34 (mix-dependent); concentrated: .32-.50 | .039 |
| `depth_26_50`, `depth_51_75` | rank band | near misses past the boundary | ≤ .02 under both Z and U; \|z\| < 1 | .003-.011 |

- **The depth probes have no power** and are dropped. A deficit that cuts top-25 RR by a quarter mostly moves truths
  from rank 1 to ranks 2-5, not past 25. I had expected the opposite; the within-25 rank shape is where Z and U
  differ, which is what `top1` reads.
- **`top1` with `rows_not_pubchem` pins the absent share.**
  - The row mask gives a·RR_a exactly, and .510 minus it is (1 − a)·RR_p.
  - Each a then fixes the present-truth RR. A present RR below eval's is a ranking deficit, which lowers hit@1.
  - At absent credit .05, `top1` reads .29 at a = 0, .33 at .15, .39 at .30 and .42-.43 at .35-.40 (`absent_map.csv`;
    pub and native-judge mixes agree within .016).
  - That resolves a to about ±.08 near .35 and about ±.15 near .1. It separates the macro fork: a ≈ .15 with degraded
    catalogue ranking, against a ≈ .38 with eval-like ranking, at about 2 SD.
  - `rows_not_pubchem` alone also bounds a ≥ credit/RR_a,max (≈ credit/.34-.45 if hidden absent truths are no easier
    than eval's simulated deletions).
- Confounds:
  - `top1` pins the total hard-failure share: absent truths, plus wrong formula, unreadable input and present truths
    ranked far past 25. The formula and adduct masks split the remainder. Eval's formula failure is 2%.
  - The demotion shape is assumed. The geometric and multiplicative shapes agree within .02 on `top1`.
  - 'Not in PubChem' is relative to our PubChem table, which is not the host's; a truth missing only from ours counts as
    absent.
  - Writes and generated rows need a runtime PubChem lookup by ik14, because their provenance is null. This must be
    verified on the eval lists before use, as the NP-head mask was (1,315/1,315).
  - `rows_library` converts to a share through RR_C1, which is .79 (pub) or .92 (np) by eval. The NP-head result picks
    between them.
- The lead's two absent-probe suggestions are both weaker than the row mask:
  - "Keep only queries whose top-1 is a non-PubChem write" mixes in catalogue credit from those lists and sees only
    absent truths the writer heads.
  - "Zero all catalogue answers" without placeholders compacts the lists. That inflates the absent RR and loses the
    exact complement.
- Cost: one submission each. Writer releases are 208 MB each unless the probe name moves into a small dataset of its
  own. With the reduced commit, each probe is about 40 min of commit plus the ~3.5 h scoring rerun. Recommended
  order: `top1` and `rows_not_pubchem` (the fork), then `rows_library`, then `queries_protonated`;
  `queries_formula_confident` is optional.
- Implementation (not built): extend `w1.py` PROBES with truncation and placeholder row masks, and add the runtime
  ik14 lookups. Check each mask on the eval lists against `rr510·flag`, and check the placeholders against the local
  scorer and `check_submission`.

**Build, checks and red-team (later the same day).** The lead approved the CPU build, and submitting `top1` and
`rows_not_pubchem` as a pair if the red-team and the eval-list checks passed.
- Built in 1f5e4e2:
  - `w1.py` PROBES gained truncation and placeholder row masks.
  - The probe name moved into a small dataset (`casmi-probe-<name>`, `casmi-probe.json`), so one frozen writer release,
    `casmi-writer-c2-insert-probes` (a clone of the .510 release with the probe code and the 40-molecule reduced commit),
    serves every probe.
  - Correction to that commit's message: older releases reject `--probe`. Only the probes release carries it.
- Catalogue flags come from the frozen ranking's rows, matched by (qid, ik14). The ranking holds every DB and library
  structure in the query's mass window: 0 of 103,336 written structures outside it are in the 91M DB.
- Checks (`scripts/kaggle/probe_checks.py`, `data/tmp/kaggle_20261120/probe_checks/result.json`):
  - Eval (the exact .510 lists from the replay, 2,749 queries): the base reproduces rr510 with 0 mismatches.
  - Each mask and its complement sum to the base with 0 mismatches.
  - Credits: `rows_pubchem` .4686, `rows_not_pubchem` .1952, `rows_library` .0527 (0 mismatches against the truth
    flag), `top1` .5537 (0 mismatches against hit@1).
  - `rows_not_pubchem` has 7 mismatches against the truth flag (qids 507, 991, 1289, 1296, 1298, 1486, 1584). Each is a
    tautomer alias of a PubChem row, and all lean to `not_pubchem`, worth .0022 of credit.
  - Visible set (local dry run of the .510 release): every identity holds with 0 mismatches.
  - Placeholders: all 25 pass the frozen `check_submission`, and give 25 distinct metric and scorer keys. The host
    scorer ranks by position and never dedupes.
- Red-team verdict: **no-go on the pair, go on `rows_not_pubchem` alone.** The code and kernel paths were cleared. The
  inference was not:
  - **`top1` cannot pin a.** Present truths that score zero (wrong formula or adduct, unreadable input, ranked past
    every list) give the same reads as absent ones. The corrected map below shows it.
  - **P-A (58262076) already measured the rank shape.** W1 top-1 only scored .417 against W1's .484, a board
    hit@1/MRR ratio of .862, above eval's .807-.84 at every mix. Every random-demotion shape predicts a ratio below
    eval's. Carried to .510, the ratio predicts `top1` ≈ .44-.46.
  - **The Z/U split depends on the shape.** Alternative shapes fitted to the same top-25 loss give `top1` from .28-.35
    (one confusable rival) to .50-.51 (the deficit on the hardest queries). The geometric and multiplicative shapes
    sit at the low end. The P-A ratio lies between Z and hardest-first.
  - **The map's SD was the wrong one.** The .043 quoted above is unconditional. Given .510 and the absent credit, it
    is .013-.014.
- Corrected `absent_map.csv`:
  - The map now adds a zero share z of present truths and drops a below the absent credit (RR_a > 1).
  - At absent credit .05 (pub mix), `top1` reads .433 for each of (a, z) = (.40, 0), (.25, .2) and (.15, .3) ≈ .437.
    The probe reads a + z roughly, not a.
  - Over every mix, credit and z, the feasible maximum is .44-.45, at or below the P-A-based .44-.46.
- So `top1` is not submitted to estimate a. `rows_not_pubchem` reads a·RR_a, the absent truths' credit, directly. It
  gives a ≥ credit when RR_a ≤ 1, and a ≈ credit/.42 if hidden absent truths rank like eval's simulated deletions.
- Caveats:
  - Our PubChem snapshot (Oct 1 2026) and ik14-level matching make the probe read low against the host's 'not in
    PubChem' label, though not against 'absent from our catalogue'.
  - 20,072 COCONUT/LOTUS-only rows count as absent.
  - Probe runs keep only the cut lists, and the probes release uses the compile cache, whose T4 parity has not been
    verified. Before any probe score is read, its 40-molecule commit output is checked against .510's
    `v4_out/submission.csv` at the kept positions.

**`rows_not_pubchem` submitted (58641629, 2026-11-21 00:15 UTC), with the lead's approval for it alone.**
- Commit log: "commit run answers 40 of 400 visible molecules", and "probe rows_not_pubchem: 815 of 1000 answers
  kept, in 40 of 40 queries".
- Parity (`scripts/kaggle/probe_parity.py`, against `w1.probed` applied to the T4 .510 lists):
  - The probe's kept answers equal its own stage table's top 25 exactly (815 of 815).
  - That table's order differs from .510's T4 run. Ranks 1-7 are identical in all 40 molecules. 55 of 1,000 answers
    moved by 1-2 positions (all at rank 8 or below), and 2 crossed the 25 cut. 21 of 40 lists are affected.
  - Cause, found the same night (CPU only): W1's own run-to-run nondeterminism. Neither the compile cache nor the
    writer explains it.
    - `compile_cache.py` only restores a compiler archive when the kernel attaches one. This kernel attaches none, so
      the wrapper just calls `serve.main()`.
    - Locally, with the same inputs on the same GPU, the writer's tables are exact cold against restored
      (`data/tmp/pipefast_20261120/writer-cache/parity.json`).
    - W1's frozen lists before the writer (`writer/plain.csv`) already differ between the two T4 runs. 12 of 40
      molecules are affected, with 32 positions moved, earliest at rank 5, and 3 answers crossing the 25 cut.
    - W1's `score_joint` neural stage, replayed on the same saved inputs on one local GPU, is not exact
      (`data/tmp/pipefast_20261120/baseline/gpu-activity/stages.jsonl`: `inverse_replay_parity`, `"exact": false`, 3
      of 3). This matches the BF16 atomic-add reductions diagnosed in the FCP export entry (2026-10-14).
    - The commit's different batch composition (40 queries against 400) is not needed to explain it. The np_head
      probe's full 400-molecule T4 run also differs from v4's (96 of 400 W1 lists, never at rank 1).
  - So probe parity with the frozen release cannot be exact: every run of it, .510's scoring included, is one draw.
    Exact parity would need deterministic kernels in W1, which would change the scored release. Probe reads carry a
    run-to-run term instead, bounded as below. The same term applies to any resubmission of .510.
  - Effect on a read: a truth at a moved position changes RR by .004 on average, so ≲ .002 on the board, against a
    read SD of about .03. probe + complement = .510 holds to that tolerance, not exactly.
  - The local dry run in `probe_checks.DRY` (2026-11-17) predates the scored release, and its lists share nothing with
    v4's. Its visible-set checks stand as checks of the mask arithmetic only.
- Pre-registered prediction: eval-like .12-.17; a ≈ .1-.2 with eval-like RR_a implies .035-.07.
- **Read (2026-11-21 05:35 UTC): .063.** Board SD about .03 (.026-.032 by mix), plus the ≲ .002 run-to-run term.
  - Inside the macro range (.035-.07), and 2-3.5 SD below eval-like (.12-.17). The board carries about half the absent
    credit eval would at any of its mixes.
  - Absent credit a·RR_a = .063, 90% interval about [.015, .11]. So a ≥ .063 whenever RR_a ≤ 1, and a ≈ .15
    [.04, .26] if hidden absent truths rank like eval's simulated deletions (RR_a ≈ .42).
  - Present credit .510 − .063 = .447 = (1 − a)·RR_p, so RR_p ≈ .53 at a = .15. That is below eval's present-truth RR
    at the pub and native mixes, so the present truths carry a ranking or zero-share deficit. This is the macro
    fork's "a ≈ .15 with degraded catalogue ranking" branch. The other branch (a ≈ .38, eval-like ranking) needs
    RR_a ≈ .17, i.e. hidden absent truths 2.5x harder than eval's deletions. That is not excluded, but it needs a
    reason eval lacks. The np_head read (pending) bears on it: an Enveda-like board makes harder absent truths
    plausible.
  - For the ship track, the absent stratum the writer and slot_fill target is worth about .06 of the board under .510.
    Gains there are bounded by how much of the remaining (a − .063) absent mass can be moved into the top 25.

**`rows_library` pre-registered (design only, not submitted; it needs the lead's approval after the two pending
reads).** Sized by `scripts/kaggle/library_probe.py` (`data/tmp/kaggle_20261120/population/library_probe.json`).
- Probe: the built row mask. .510's lists stay at their positions, and every answer without a library reference
  becomes a placeholder. On eval it reads C1 credit exactly: a truth has a library reference exactly when it is C1
  (176 of 176), with 0 mismatches against the truth flag (`probe_checks`).
- Where the hidden C1 range of .16-.25 comes from. The old libonly submission scored .151 on the board. libonly's
  eval C1 RR is .600 (pub) and .922 (np), so that one number gives c = .25 if hidden C1 is pub-like and .16 if it
  is np-like. The share and the difficulty are confounded.
- .510 separates the two types much less (C1 RR .794 pub, .923 np). So `rows_library` read beside libonly identifies
  both c and the pub-like share m of hidden C1:
  - libonly = c·(m·.600 + (1 − m)·.922) + .001
  - rows_library = c·(m·.794 + (1 − m)·.923)
  The two reads cover the same 133 molecules, and their per-query correlation within C1 is .79-.96.

| hidden C1 | m from the libonly anchor | rows_library | SD alone | SD given libonly |
|---|---|---|---|---|
| .16 | 0 (np-like; the anchor needs c ≥ .164) | .148 | .030 | .008 |
| .20 | .53 | .171 | .032 | .015 |
| .25 | 1.0 (pub-like) | .199 | .033 | .021 |

- **Submitted 2026-11-22 03:35 UTC (58699964, lead-approved), from kernel marvintmb/casmi-w1-writer-probe-rows-library
  v1.** The commit run's log reads "probe rows_library: 69 of 1000 answers kept, in 40 of 40 queries; the rest are
  placeholders", and the submission was written at 2,081 s. Score pending.
- Separation:
  - Alone, z is .5-1.1. Without libonly it is not worth a slot.
  - Given libonly, .16 against .25 is 2.3σ, and adjacent levels are 1.1-1.4σ. Read as roughly one bit: np-like small
    C1 against pub-like large C1. Add the ≲ .002 run-to-run term.
- The lead's query mask (answer only where .510's head has a library reference) is worse.
  - It keeps 97% of C1 credit on eval.
  - It also admits non-C1 queries with a library head: .126 of pub C2 and .203 of pub C3. These leak about .04 of
    credit per unit of non-C1 share, which depends on the unknown rest of the mix.
  - The row mask has no leak and is already built and checked.
- Assumptions and confounds:
  - Hidden C1 is modelled as a mix of eval's two C1 types for both arms jointly. A hidden C1 with weaker library
    matches would lower both reads, and read as a smaller c with a higher m.
  - 16 of eval's 136 pub C1 queries have only copies of the query as references. The board's copy rate is unknown.
  - The libonly lists are the old submission's, replayed on eval by the critic's responses table.

**Novelty probes for judge's regime (design only, not submitted).** Sized by `scripts/kaggle/novelty_probe.py`
(`data/tmp/kaggle_20261120/population/novelty_probe.{json,parquet}`), on the exact .510 eval lists with eval's pub mix
reweighted between far (truth nn_lib < .4) and near truths.
- Judge's gate g is the median nearest-training-owner Tanimoto of the top-10 rows by kin2 + 2·inverse. Its notebook
  form needs no new models. The frozen overlay ships `casmi.eval.coverage.library_coverage`, identical to main's: Morgan
  Tanimoto to the nearest corpus structure with a different key, the function behind nn_lib. The assets ship the
  same corpus (274,194 structures, same sha256), linked where the function looks in the kernel. kin2 is not in the
  notebook, so .510's own top 10 issued answers stand in.
- The substitute tracks the band as judge's does: Spearman with nn_lib is .65 overall, .71 pub, .68 np, .46 e180
  (judge: .66).
- Query mask (.510's lists only where g < t) is weak. g < .4 gates 17% of far truths, and g < .5 gates 53% of far
  truths and 8% of near ones. Eval-like (far share .039) against .30 separates at 1.6σ (t = .4) or 1.8σ (t = .5).
  Adjacent levels separate at ≤ .7σ.
- Row mask on each answer's own coverage (answers at or above t become placeholders) is better. A matching answer is
  the truth, so it reads the far-truth credit f·RR_far exactly, with no near leak at t = .4. The same `w1.py`
  row-mask machinery applies, plus one coverage call over the 25 issued answers per query.

| far share f | row mask t = .4 | SD | query mask g < .4 | SD |
|---|---|---|---|---|
| .039 (eval pub) | .021 | .012 | .014 | .010 |
| .10 | .053 | .019 | .021 | .012 |
| .20 | .106 | .025 | .033 | .015 |
| .30 | .159 | .030 | .045 | .017 |

  - Row-mask separations: .04 against .10 at 1.5σ, .10 against .20 at 1.7σ, .20 against .30 at 1.3σ, .04 against
    .20 at 3.0σ.
  - t = .5 is weaker (1.0-1.4σ adjacent), because near truths within .4-.5 dilute it.
- What each reads:
  - The row mask reads the population parameter: the far share times .510's RR on far truths (eval .537).
  - The query mask reads the credit in the regime where a g-gated judge would act. That is the operational quantity,
    but it is too small to read on this board.
  - Judge's value in the regime is about (gated share) × .07.
- Confounds:
  - f and RR_far are confounded, as a and RR_a are. A board deficit concentrated on far truths reads as a smaller f.
  - Far truths overlap absent ones. Read it beside `rows_not_pubchem`, which shares the same molecules.
  - The run-to-run term is ≲ .002.
- Build cost if approved: a coverage row-mask kind in `w1.py` PROBES (corpus fingerprints in the kernel take about a
  minute of CPU), its eval identity check in `probe_checks`, and a 1 KB probe dataset. The probes release would need a
  new version, because `w1.py` lives in it.


### 2026-11-22 · `rows_library` read: .157 (58699964)

- **Read:** the public score of 58699964 (casmi-w1-writer-probe-rows-library v1) is **.157**, checked with
  `kaggle competitions submissions` on 2026-11-22.
- **Against the registered map** (rows_library .148 / .171 / .199 at hidden C1 .16 / .20 / .25, with libonly .151):
  - Linear interpolation puts hidden C1 at about **.18** (between .16 and .20, nearer .16), with m, the pub-like
    share of C1, about .2.
  - The probe's SD alone is .03, so C1 is roughly .13–.22.
  - The hidden-population refit predicted .18 [.08, .27], and the reading falls at its centre. The eval-like mixes
    (.04–.12 C1 credit) are disfavoured.
- **The reading is conditional.** The map's C1 axis comes from the October libonly anchor (.151). This read is
  therefore not an independent C1 anchor: if libonly's .151 is wrong, the C1 axis moves with it.
  - What it does establish independently: the "anchor too high" case needed a reading of .12 or below, and .157
    rules it out.
- **Assumptions:** hidden C1 is modelled as a mix of eval's two C1 types (above). A weaker-matching hidden C1 would
  read as a smaller C1 with a higher m. The run-to-run term is ≲ .002.
