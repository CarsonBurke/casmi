---
date: 2026-11-22
line: omni-scale
arm: step-0-which-of-the-domain-token-s-routes-carries
status: completed
result: "calib's np DiD survives the paired re-check (+.058 [+.010, +.101]); m1 holds e180 under the relabel (−.005), so the timsTOF label is miscalibration (confirmed at candidate level by step 0a: no chemistry axis, R² < .01); m2 trains (i) the density floor alone, (iii) dropout withdrawn (reconciliation section)"
topics: omni, domain-token, instrument-shift, np-chemistry, e180
parent: 2026-11-20: omni-scale, is omni under-trained or under-sized? (agent omni-scale; brief `docs/briefs/2026-11-20/common.md`; code `src/casmi/omni/{train,mine}.py`; runs `runs/omni/ladder/omni-{long,w}`, `runs/e2s/ktrain/kin2-w`; scratch `data/tmp/omniscale_20261120/`)
---
### 2026-11-22 · omni-scale step 0: which of the domain token's routes carries m1's np effect · GPU route surgery, read
Jobs 22923 (null token), 22924 (np direction) and 22925 (pub direction): 688–1686 s wall, 2.7–2.8 GiB host anon. VRAM
peaked at 6.4 GiB against 6 declared. Build: domroute/build.py. Read: domroute/split.py (split.json), top1 by
stratum, 90% paired query bootstrap.
- **What changed.** Row 7 ("other", empty in W1) of every per-domain parameter is set by route, and the swapped spectra (np timsTOF → 7, or pub qtof → 7) read through it:
  - chem: the chemistry rows (r_domain, Q's dr columns) from the target domain, everything else from the source;
  - calib: the reverse;
  - detect: floor, log_detect and Q's floor_shift from the target;
  - full: every row from the target.
- **The null-token read.** Every query spectrum is labelled unknown.
- **R's share.** Each effect's change in r_cell (score against score − r_cell).
- **Reproduction.** The full route reproduces 22853:
  - np/C2+C3: m1 +.048, base +.010; 22853 +.048 / +.010.
  - pub/C2+C3/qtof: m1 −.025, base +.002 on 515 queries; 22853 −.025 / +.004 on 526. The cell is taken from W1's modal domain here.

np/C2+C3 (n = 208), top1 effect of the swap (route read minus W1):

| route | m1 | m1, R's share | kin2 | DiD | DiD, R's share |
|---|---|---|---|---|---|
| chem | +.024 | +.019 | .000 | +.024 [−.005, +.053] | +.014 [−.019, +.048] |
| calib | +.038 | +.024 | −.019 | **+.058 [+.014, +.101]** | +.043 [−.010, +.101] |
| detect | +.019 | +.038 | −.019 | +.038 [+.010, +.068] | +.043 [+.005, +.082] |
| full | +.048 | +.034 | +.010 | +.038 [−.005, +.082] | +.034 [−.024, +.087] |
| null token | **+.053** | +.048 | −.034 | **+.086 [+.039, +.135]** | +.062 [+.010, +.120] |

By class (m1 / kin2; DiD):
- np/C2: calib +.035 / −.018 (+.053); null +.035 / −.035 (+.071 [+.018, +.124]).
- np/C3: chem +.032 / .000 (+.032 [+.011, +.063]); calib +.042 / −.021 (+.063); detect +.032 / −.021 (+.053 [+.011, +.105]); full +.063 / .000; null +.074 / −.032 (+.105 [+.032, +.190]).

pub/C2+C3/qtof (n = 515):
- chem: m1 −.006, kin2 +.004 (DiD −.010).
- calib: −.018 / −.002 (−.016).
- detect: −.002 / +.018 (−.019).
- full: −.025 / +.002 (−.027 [−.054, +.002]).
- null token: −.031 / −.019 (−.012 [−.040, +.017]).
- R's share of m1's full effect: −.025 of −.025.

**Reading.**
- **The calibration route carries chemistry.** The calibration-only swap moves m1's np by +.038 (DiD +.058, interval above 0), well past the lead's .01 line. The detection rows alone move it by +.019 (DiD +.038, above 0).
  - So arm (c), a token that enters only calibration, does not close the route as built.
  - By the registered rule, the floor and detection must be fitted per spectrum density, not per domain.
- **The effect lands in R.** On np, most of m1's effect under every route is in r_cell:
  - full: +.034 of +.048; detect: +.038 of +.019 (the rest goes the other way); null: +.048 of +.053.
  - On pub qtof, all of m1's −.025 full effect is r_cell.
  - So R reads the domain's consequences, plausibly through the calibrated per-peak quantities it sees. The routes check found the same: m1's np/C3 loss against kin2 is about −.07 of −.095 in r_cell.
- **The null token helps m1 on np more than any single route** (+.053, DiD +.086 [+.039, +.135]). It costs pub qtof −.031 (kin2 −.019, DiD −.012).
  - That isn't a serve-time fix: the null token is outside m1's training distribution, and pub loses.
  - But it says m1's np reading is better with no domain than with its own timsTOF label.
- **The routes are not additive** (chem +.024 and calib +.038 against full +.048). The rows interact through the emission and R.
- One swap realisation, one checkpoint per model, and n = 95–208 per np cell. The intervals are wide; the joint signs are consistent.

**e180 under the routes (lead: e180 is timsTOF too, and decides it), registered before the read.**
- If the null token helps np but costs e180, it removes the "timsTOF means e180 chemistry" prior. If e180 holds, the token is just bad calibration.
- The route tables relabelled only np timsTOF and pub qtof, so e180 needs its own direction: e180 timsTOF → row 7, rows set as for np. The null table already covers e180.
- Predictions (top1, m1 / kin2):
  - null: e180/C2 −.03 / −.01; e180/C3 −.04 / −.01;
  - routes, m1: chem −.02, calib −.02, detect −.01, full −.04; kin2 about −.01 under every route.
- If m1 loses e180 by about what it gains on np, the token is a chemistry prior. If e180 holds within ±.01, it is miscalibration, and per-domain serving of a dropout-trained null reading on timsTOF is safe for e180 too.

**Decision for m2's domain arm.** Neither re-routing the token (c) nor dropping it at serve is enough on its own.
- The token's consequences reach R through calibrated quantities.
- The Q probe (registered above) tests the parallel route: the domain inferred from the peaks.
- Candidates:
  - (i) floor and detection as functions of spectrum density, with no domain row;
  - (ii) R without per-domain-calibrated inputs, or with the domain-adversarial constraint on R's inputs;
  - (iii) token dropout at .5 in training, so the network learns a domain-free reading it can serve. The null read's +.053 suggests that reading is better on np.
- The choice waits for the Q probe's matched-density AUC and the dr intervention.


### 2026-11-22 · re-check against same-layout twins (lead's make-fast audit), registered before the read
- **Why.** Step 0 compared each route read against W1's own read, and the two used different shape families, so the comparison carries batch-layout noise: up to .056 top1 in a cell (lead). Step 0's numbers above stand as read until this re-check lands, but their intervals do not include that noise.
- **Design.**
  - Each direction is one table relabelled to row 7: w1-dr-np covers np and e180 timsTOF, 876 queries; w1-dr-pub covers pub qtof, 652 queries.
  - Each has a `-base` twin with W1's domains over the same rows. Only the reached queries are `ok`, and their lists are whole for R's list term.
  - The table and its twin are read in the same `score` call: jobs 22957 (np), 22958 (pub) and 22959 (null, beside w1-null-base, all of W1).
  - Effect = route minus twin. A query the relabel does not reach scores 0, so cell means are over all of the cell's queries, as before.
  - The e180 row comes from w1-dr-np with the np checkpoints, which replaces the cancelled 22950. The e180 predictions above stand unchanged.
- **Predictions.**
  - Determinism: on the twin, the chem, calib and detect checkpoints match `full` exactly, since row 7 is read by no W1 spectrum. Predict max |score| < 1e-3, and bitwise 0 if the captured graphs are deterministic.
  - Layout noise (twin against W1's solo read, on reached queries): mean top1 change within ±.01 per cell and model; mean |change| .01–.04.
  - Step 0 re-read: every effect within ±.03 of step 0's.
    - Calib's np DiD stays positive (+.03 to +.07) and keeps its interval above 0. This is the claim that kills arm (c); if the interval crosses 0, (c) is open again.
    - Null np m1 stays above +.03. Pub qtof null stays negative for m1.
    - R's share of m1's np effects stays most of it.
  - If any of step 0's signs flips, the claims above that rest on it are retracted in a new dated section, not edited.

### 2026-11-22 · state at night wrap-up
- **Running overnight** (all three are paired re-reads, worth finishing):
  - mlq 22957 (np and e180 routes) and 22958 (pub routes): tables w1-dr-{np,pub} beside their -base twins;
  - mlq 22959: null token beside w1-null-base.
  - Also running: the m2 draw under cpujob (omniscale-m2draw, 9G; log data/tmp/omniscale_20261121/m2draw/draw_prof.log, snapshot draw_prof.snapshot). At 395 s it was routing the generated stratum, at 6.4 GB anon.
- **What each decides.**
  - 22957 gives e180's row: whether the token is a chemistry prior (m1 loses e180 about as much as it gains np) or miscalibration (e180 within ±.01). The second makes per-domain serving of a dropout-trained null reading safe.
  - 22957 and 22958 together say whether calib's np DiD survives without layout noise. If it does, arm (c) stays dead.
  - 22959 gives the null token's paired effect, the case for (iii) dropout.
  - The m2 draw's memory profile decides the store/table jobs' declarations.
- **Predictions:** registered in the two sections above.
- **Next step.**
  1. Run domroute/read.py under cpujob (`PYTHONPATH=src cpujob --mem 4G --threads 2 -- python data/tmp/omniscale_20261121/domroute/read.py`) and report by stratum against the predictions.
  2. Read the Q probe's result (qprobe/, dump 22945 succeeded; the probe and intervention are with the agent, whose report may not survive the night: rerun qprobe/probe.py and intervene.py if their outputs are missing).
  3. Pick m2's domain arm. The prior is (iii) dropout plus (i) density-fitted floor/detect; R stays off domain-calibrated inputs only if the probe shows a matched-density direction.
  4. From the draw: build the store, table, r0 score and lists, each declared from measured peaks.

### 2026-11-22 · the m2 draw OOM-killed after the wrap-up (state correction)
- **What happened.** cpujob omniscale-m2draw was OOM-killed at its 9 GB cap after 626 s, in the generated stratum at 69,634 of 88,743 bags. Peak anon was 8.93 GB, in the keyed stage's successor rather than the keys. It is not resubmitted.
- **Where the memory goes.** The snapshot (m2draw/draw_prof.snapshot) peaks at 8.2 GB in `Roster._routes` (roster/__init__.py:388–429) under `edit_routes_many`, called from `mine.edit_sample` (mine.py:597).
  - Each 4,096-bag chunk materialises every edit route of its bags as numpy arrays and then as a polars frame: about 1,650 products per bag, so 6–7M rows a chunk across about 15 columns.
  - Only after that does edit_sample filter to `pgroup == tgroup`, so the product in the bag's own formula group is the only thing kept.
  - Under that sit the 28 GB cumulative of joins and 3.3 GB of `np.unique` cumsum.
- **Next step (fix, not a bigger cap).** Push the group filter into the route read: an optional per-bag target group in `_routes`, applied right after `product`/`inv` are known (`product_group[product][inv] == tgroup[bag]`) and before the per-route columns are gathered.
  - That drops the off-group routes, most of them, before any column exists.
  - Then re-measure under cpujob at 9G and declare from the measured peak.
  - The same edit also makes the keyed stage's route read cheaper.

### 2026-11-22 · paired re-check: 22957 and 22958 failed, resubmitted as 22986 and 22987
- **Failure.** Both failed at count time after about 9.7 h of queue wait. `score` asserts that a table's edges.npz holds exactly the instances it reads, and the restricted tables had symlinked W1's full count.
- **Fix.** build.py's `sub_edges` writes W1's count restricted to the ok rows' instances: 797,382 for np, 521,736 for pub. check_count.py confirms they equal `score`'s instance sets for both networks.
- **Resubmitted unchanged otherwise:** 22986 (np and e180), 22987 (pub).
- **22959 (null beside w1-null-base) succeeded.** Its read waits for read.py, which needs all three.
- **Q probe** (its own record): dr's domain direction is inert under intervention, so the m2 arm is provisional, (iii) plus (i), and final once this re-check reads.

### 2026-11-22 · paired re-check read (22986, 22987, 22959; domroute/read.py, route.json)
Top1 effect, m1 / kin2 (DiD m1 − kin2, 90% paired query bootstrap). Each route read is paired with its same-layout twin in the same `score` call.

- **Diagnostics against the predictions.**
  - Layout noise was predicted at a mean within ±.01 and a mean |.| of .01–.04. It is **0** on every reached cell: the twin's top1 equals W1's solo read, apart from .0025–.0045 on pub orbitrap's null-base cells and a kin2 e180 |.| of .003. So step 0's unpaired comparison was not layout-noisy for these tables; the .056 figure came from other shape families.
  - Determinism was predicted at a max |score| below 1e-3, bitwise 0 if the captured graphs are deterministic. It is not bitwise: max |score| is 6.4e-4 (np/m1), 7.9e-4 (np/kin2), 1.1e-3 (pub/m1) and 4.2e-4 (pub/kin2). One is just over the line. No top1 changes, since the layout rows are all 0.
  - Step 0's effects were predicted to re-read within ±.03, and they reproduce within .011 everywhere. The largest gap is np/C3 full m1, +.074 against +.063.
- **np (pooled C2+C3, n 208; every query reached).**
  - chem: +.024 / .000 (DiD +.024 [−.005, +.053])
  - calib: +.038 / −.019 (DiD **+.058 [+.010, +.101]**): positive and above 0, as predicted (+.03 to +.07), so **arm (c) stays dead**.
  - detect: +.019 / −.019 (DiD +.038 [+.010, +.067])
  - full: +.053 / +.010 (DiD +.043 [.000, +.087])
  - null: +.053 / −.034 (DiD +.087 [+.039, +.130]). m1 is above +.03, as predicted.
  - R's share of m1's effect: calib .024 of .038, detect .038 of .019, full .038 of .053, null .048 of .053. Most of it, as predicted.
  - By cell: np/C3 (n 95) carries most of it (full +.074 [+.032, +.116]). np/C2 (n 113) moves the same way at about half that (full +.035 [−.018, +.089]). np/C1 (n 40) is flat to negative: calib −.025, detect −.05, intervals ±.1.
- **pub qtof (pooled C2+C3, n 526).**
  - full: −.025 / .000 (DiD −.025 [−.051, +.004]).
  - null: −.030 / −.019. m1 is negative, as predicted.
  - calib: −.019 / −.004; chem: −.008 / +.006; detect: −.002 / +.015.
  - By cell: C2 qtof (n 337) full −.024 / +.006, C3 qtof (n 189) full −.027 / −.011, C1 qtof (n 53) full −.038 / −.038.
- **e180 (pooled C2+C3, n 628; C2 517, C3 111). The predictions here were wrong for the routes.**
  - Predicted for m1: chem −.02, calib −.02, detect −.01, full −.04, with kin2 about −.01 under every route.
  - Observed, m1 / kin2:
    - chem +.005 / +.006
    - calib −.006 / −.048
    - detect −.006 / −.008
    - full −.005 [−.027, +.016] / −.035
  - **So m1 keeps e180 within ±.01 under the full relabel** while gaining +.053 on np. By the registered rule, the timsTOF label is **miscalibration, not a chemistry prior** for m1. kin2's label does carry e180 (calib −.048, full −.035).
  - Null (predicted C2 −.03 / −.01, C3 −.04 / −.01):
    - C2: −.039 / −.079
    - C3: −.054 / −.054
    - pooled: −.041 [−.070, −.014] / −.075
  - m1's null cost is about as predicted; kin2's is far larger than predicted. The untrained null token costs e180 in both models, which relabelling to row 7 does not. That points to the null token being out of distribution, not to the domain information it removes.
- **Decision: m2's domain arm is final as (iii) + (i).** Token dropout at .5 makes a domain-free reading in-distribution. Floor and detection are fitted to spectrum density, not domain.
  - The re-check kills the alternative: the calib-only route carries m1's np effect without layout noise.
  - e180 holding under the relabel says a domain-free timsTOF reading need not cost e180.
  - Today's null token does cost e180 (−.041), so m2's reads must check e180 on its trained null reading. Registered for m2: e180 C2+C3 null-reading top1 within ±.015 of its labelled reading. np C2+C3 null-reading against labelled: +.02 to +.06.
- **Caveats.** One checkpoint per model and one relabel realisation. The np cells are small (95–208), and np/C1 runs the other way at n 40.

### 2026-11-22 · reconciliation with step 0a and the token-free frame (docs/model.md's flagged contradiction)
Three statements were in tension:
- This record's reading, that m1's timsTOF label is miscalibration and m2's domain arm is (iii) dropout + (i).
- Step 0a's reading, calibration-route (`2026-11-22_omni-scale_physics-keyed-omni-retrain-no-domain-token.md`,
  "revision" section; data/tmp/omniscale_20261121/slope/token_slope.json).
- The lead's frame, that the token comes out of the conditioning.

How they fit:
- **Miscalibration and calibration-route are one finding, measured two ways.**
  - Here: the route surgery (calibration rows carry +.023 of the full route's +.034 on np), and m1 holding e180
    within ±.01 under the full relabel.
  - In 0a: per W1 candidate, the token shift z(timstof) − z(qtof) has almost no chemistry axis. The e180-member gap
    is −.031 SD [−.072, −.006] on np and +.023 [+.017, +.027] on e180, and the R² of nine chemistry axes is .008 and
    .003. The inverse's token, by contrast, is a +.75 SD e180 prior.
  - Both say m1's token mis-sets acquisition physics for NP spectra. Neither finds a peak-independent e180 chemistry
    prior.
  - Scope: this holds for m1. kin2's label does carry e180 (calib −.048, full −.035, above), and 0a hasn't measured
    kin2.
- **(iii) dropout is withdrawn for m2.**
  - The lead decided m2 trains (i) alone, with drop_domain 0, since serving, dev e180 and training all give timstof
    index 0.
  - It is read paired against m2-ctl (the domain floor, the same kmine2 plan), with predictions in
    data/tmp/omniscale_20261121/m2/prediction.md.
  - "Decision: m2's domain arm is final as (iii) + (i)" above is superseded by this section.
- **The token-free frame is a different argument.** It is the principle that no table may key on a library's
  identity. For omni it stands on that principle, and on the fact that timstof's identity-keyed rows can't be refit
  without re-teaching e180 (the calibration refit was closed on that ground). It does not stand on a measured
  chemistry shortcut, which 0a didn't find on m1.
  - If step 0b (Q's metadata channel: the raw count or cut flag, and the stepped CE set) is also small, the class
    retrain is justified as the calibration fix (physics rows shared with public qtof, so NP spectra under timsTOF
    are read with beam-CID physics), not as a shortcut fix.
  - It would then be judged on the board-mix pairing and np under its own physics (the lead's rule), not on
    decodability.
