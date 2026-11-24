---
date: 2026-11-23
line: ranker
arm: x-m1-mk
status: completed
result: XGBoost GPU fit at quality parity (boardw @300 -.0058 against a 2-sigma bar of .0071), 81 s wall and 67 CPU-s against the CPU fit's ~300 s and ~990 CPU-s
topics: ranker-gbdt, speed, compute-infra, training-recipe
---

## 2026-11-23: x-m1-mk (ranker) · pre-registration

**Question (TARGETS.md, the ranker's make-fast item).** Boosting is ~80% of a CPU lab fit (LightGBM lambdarank, five
folds side by side, ~300 s wall and ~990 CPU-s at 600 rounds). LightGBM's CUDA learner fails the quality-parity bar: it
is not deterministic run to run (max |pred diff| 3.8 on fold 0's held rows), and its quantized mode refuses categoricals
(x:2026-11-23_ranker_x6-gpu-forest-scoring). XGBoost's GPU hist repeats bit for bit at .011 s/round. Does XGBoost's
GPU hist, with the incumbent recipe mapped onto it as closely as XGBoost allows, read at parity with the CPU learner on
the standard read? If it does, x-* arms can stand in for e-* arms at a fraction of the cost.

**Searched first.** `python -m casmi.records find ranker cuda` and `find seed boardw`. Found: the x6 record above (the
pricing); the one-fold-at-a-time CUDA record (one CUDA rerun moves boardw +.009 [-.002, +.024], so g-* reads below
about .01 are unreadable); fit-to-fit noise of the incumbent (per-population seed SDs at 600 rounds, held-out setup:
np/C2 .0126, np·member .0089, pub·member .0021; with eight seeds np·member .0059, np·non .0072); the release-rung
record (e-m1@300 is the release rung, boardw flat 150-1000 "within one seed SD"). No record gives the seed SD of
boardw itself, so this record measures it beside the parity read (read 2 below).

**Treatment and control.** `x-m1:mk` against its twin `e-m1:mk` (the release candidate, e-m1@300 on the mk table;
the e-* arm the lab compares against). Same rows, cleared copies (share .22), per-query weights (mean-1), family folds
over np/pub/e180, feature view (all 184 of mk), 600 rounds, read at the release rung 300 and at 600.

**The mapping (`casmi.xgbrank`, src/casmi/xgbrank.py; lab `fit_xgb`, commits below).** I read both objectives in
source (XGBoost v3.4.1 src/objective/lambdarank_obj.{h,cc,cu}, ranking_utils.cc; LightGBM rank_objective.hpp):
- The same objective. rank:ndcg with `lambdarank_pair_method=topk` and `lambdarank_num_pair_per_sample=25` builds
  LightGBM's truncated pairs exactly (each of the top 25 by current score against every row below it, equal labels
  skipped). Gain 2^l - 1, discount 1/log2(2 + rank), IDCG at 25, |delta NDCG| / (.01 + |score gap|) and the per-query
  log2(1 + sum)/sum normalisation are the same in both, with the query weight applied after it.
- Two scale factors differ, and both are closed exactly. XGBoost's pair Hessian is 2x LightGBM's. XGBoost scales every
  gradient and Hessian by c = n_groups / sum of group weights. So eta = 2 x .05 = .1, lambda = 2c x 1, and
  min_child_weight = 2c x 1e-3 (LightGBM's min_sum_hessian_in_leaf) give LightGBM's leaf values, and split gains c/2
  times LightGBM's, so splits rank the same. Unit test: XGBoost stumps give LightGBM's scores to 7e-6 relative over
  20 rounds, at mean-1 weights and at weights summing to 1e-3 of the group count; without the two factors they don't.
- Matched as they are: 31 leaves lossguide (LightGBM's leaf-wise), depth unbounded, feature/bagging fraction .8 per
  tree (colsample_bytree, subsample), max_bin 255, seed 0, base score 0 (LightGBM's lambdarank starts at 0).
- Per-query weights are XGBoost group weights. They are constant within a query in every lab arm (asserted), so this
  is the same objective as LightGBM's per-row weights.
- edit_kind and guided_kind enter as XGBoost categoricals (`feature_types` "c", codes as LightGBM reads them, NaN
  missing), at max_cat_to_onehot 4. Both learners partition-split these four-category features; e-m1:mk's fold 0
  holds 36 two-category splits among 466 on them.

**Recipe mismatches I could not close.**
1. min_data_in_leaf 50 has no analogue: XGBoost bounds a leaf's Hessian sum, never its row count. In its place,
   the count becomes a Hessian bound computed from each fold's training data (`xgbrank.row_hessians`):
   min_child_weight = max(2c x 1e-3, 50 x the mean row Hessian of XGBoost's round 0). Round 0 is computable in
   closed form: every score is 0, so each query ranks its rows in input order (XGBoost's stable sort of ties), the
   score-gap normalisation is off and every pair's sigmoid is 1/2. Each top-25 pair of differing labels adds
   |delta NDCG@25|/2 to both rows, then the query's log2(1+S)/S and its weight x c scale them. A unit test matches
   this against every leaf cover of a deep one-round XGBoost tree, on graded labels and queries past 25 rows, to
   1e-4, and the bound is invariant to the weights' scale, as the count is. Each fold logs the value, the floor and
   the mean. It is still a scale, not a count:
   - Rows carry unequal Hessians. A leaf of 50 tail rows (low Hessian) can fail the bound, while a leaf of fewer
     top-ranked rows or heavy-query rows can pass it.
   - Hessians shrink as the scores part (sigmoid off 1/2, larger S), so in later rounds the bound acts like more
     than 50 rows.
   - On the GPU, XGBoost's segmented sort may order tied round-0 scores differently from the CPU, which moves the
     mean slightly. That changes the bound's scale, not the objective.
   (The first draft dropped the count bound and kept only min_child_weight = 2c x 1e-3. The lead asked for a real
   leaf-size constraint before the read, and the bound above replaced that draft before any fit ran.)
2. LightGBM prunes its split search, and XGBoost does not. A feature whose best split at a node has gain <= 0 is
   marked unsplittable there and is never split below it (FeatureHistogram::is_splittable). On the unit fixture this
   hid a 2.78-gain split from LightGBM, which took a 1.79 one. So below the root the two learners' trees part at the
   first node where this binds. Found by the stump/deeper-tree test: stumps agree to 7e-6, and 7-leaf trees part at
   that node.
3. Bins. LightGBM bins each fold from a 200k-row sample (min_data_in_bin 3). XGBoost sketches every row of the fold,
   on the GPU, one sketch per fold.
4. Categoricals. LightGBM's cat_smooth 10, cat_l2 10 and min_data_per_group 100 have no XGBoost counterpart.
5. Row and feature subsampling use other generators: the same fractions, other draws.
- Constrained arms (prior/routes additive) are not twinned. XGBoost has interaction and monotone constraints, but not
  LightGBM's "advanced" monotone method.

**Shared quantile sketch across folds.** This is possible: `QuantileDMatrix(ref=...)` reuses one matrix's cuts. A
sketch over the union of the folds' training rows would bin each fold on cuts that saw the held-out fold's training
rows' feature values (no labels). That is transductive binning, which the CPU recipe does not do. The per-fold sketch
costs about 0.3 s on the GPU, so the shared sketch would buy nothing. Each fold sketches its own rows.

**Implementation.** Every row any fold trains on (trained queries, then kept copies, in the arm's view) is put on the
card once, into one preallocated tensor filled in chunks (no concatenation copy). Each fold's rows are gathered
there (torch) and handed to XGBoost through CuPy, without a copy, and the allocator caches are emptied before
boosting. Folds
train one after another. Each saves fold<f>.ubj, reloads it, and scores its held-out shortlist rows at every rung:
each rung is its own prediction of the first k rounds (`iteration_range`), so a rung is the truncated model exactly.
The OOF array is fit_gbdt's: rungs x 1,371,319 float32, each row scored by its own fold. Two GPU fits give the same
OOF bits and the same model bytes (unit test). LightGBM paths are untouched.

**Predictions (registered before the run).**
- P1, wall: 170 s [110, 300] (plan: 193 s). That is host tables ~60-120 s, putting ~1.4M x 184 rows on the card
  5-15 s, and per fold a gather and sketch of 1-3 s, boosting 6.6 s (600 x .011) and scoring ~1 s. CPU: ~200 CPU-s
  [120, 400], against ~990 for the CPU fit at 600 rounds, so ~5x fewer CPU-s and ~2x less wall.
- P2, GPU time: boosting ~33 GPU-s of the wall. Analytic minimum: one histogram pass over the fold's ELLPACK (~0.2 GB)
  per tree level at the card's bandwidth is under 1 ms/round, so 1-2 ms/round once launches are counted. The
  measured .011 s/round is 5-10x that. Lossguide grows one node at a time, with kernel launches per node: a make-fast
  item for after parity, not before. Depthwise growth would batch the launches, but it is another recipe.
- P3, memory: peak anon 1.5 GB [1.0, 2.5]. The minimum is ~0.3 GB of tables plus a 33 MB OOF; the CUDA contexts are
  most of the rest. Peak VRAM 3.0 GiB [2.2, 4.5]: 1.0 GB resident rows, a 0.8 GB fold gather, the ELLPACK, the
  booster and two contexts. Measurement: torch's max_memory_allocated misses XGBoost's and CuPy's allocations and the
  contexts, so the fit samples the driver's per-process count (nvidia-smi --query-compute-apps, every 0.25 s on a
  thread) and logs it as fit.json's vram_peak_mib. mlq reports no VRAM peak. The only GPU run so far is the unit
  test's 60-query fit (mlq 23851, passed), which says nothing about scale. The declaration rests on this arithmetic: --memory 4G,
  --vram 5G (above P3's upper end). The read job declares 6G, 2 CPUs and no VRAM.
- P4, quality-parity read, the standard one: `lab.py read x-m1:mk@300 --ref e-m1:mk@300 --e180 WHY`, and the same at
  @600. +2q best-of, family bootstrap, per population and boardw.
  - The noise bar is read 2. It is the CPU learner's single-seed boardw delta, measured from the stored seed fits:
    inc-s1..s7@600 against inc@600 (7 draws, held-out setup), e-inc-s1@600 against e-inc@600, and e-m1-s1@300
    against e-m1@300. σ is their RMS.
  - My prediction of σ, from the per-cell seed SDs above, is .004 [.002, .007].
  - Parity holds if |Δboardw| <= 2σ at @300.
  - Predicted Δboardw(x@300 - e@300) = -.002, 80% interval [-.010, +.006]. P(parity) = .6. Mismatches 1 and 2 above
    are the risk. The missing pruning lets XGBoost split finer, while the Hessian bound (1) is stricter on tail
    rows and in late rounds and looser on top rows. Their sum has no sign I can derive. My lean is slightly worse
    than the CPU learner, because the CPU recipe is the tuned one.
  - Per population, I predict at most one of np·member, np·non, pub·member, pub·non beyond 2x its single-seed delta
    SD (√2 x the eight-seed SDs). P = .7.
- P5, decision rule. At parity, x-* arms stand in for e-* arms in the lab's fits, each read against its x-* reference
  (GUARD_REFS["xgb"] = x-inc@600). Short of parity, mismatch 2 is the first suspect. The test is x-m1:mk with
  num_leaves at depth-equivalent growth (depthwise, max_depth 5), which the pruning affects differently.

**Jobs.**
- mlq 23851: the GPU unit tests (bitwise two-fit determinism, rungs against DMatrix prediction, the VRAM sampler).
  They passed: 844M resident peak.
- mlq 23864, `ranker-fit-x-m1_mk`: queued through `scripts/ranker/queue.sh x-m1:mk` at priority 2, declaring
  --memory 4G, --vram 5G, --cpus 2 and --time-limit 772 s (4x plan), with `uv run --with xgboost==3.4.1 --with
  cupy-cuda13x==14.2.0`. Its log is data/tmp/ranker_20261121/logs/x-m1:mk.log, and fit.json records the
  per-fold min_child_weight and vram_peak_mib. Predictions: P1-P3.
- mlq 23871, `ranker-read-x-m1_mk`, runs after 23864 succeeds. It declares --memory 6G, --cpus 2 and --vram 0, and
  writes these files in data/tmp/ranker_20261121/:
  - read_xgb_parity300.json and read_xgb_parity600.json: P4's parity read.
  - read_seed_inc600.json, read_seed_einc600.json and read_seed_em1_300.json: read 2, the σ bar.
  Its log is logs/read_x-m1_mk.log.

## 2026-11-23: x-m1-mk (ranker) · result

**Fit (mlq 23864).** 81 s wall (P1: 170 [110, 300]) and 67 CPU-s (P1: ~200 [120, 400]). Each fold: sketch ~1 s,
boosting ~10.5 s (.0175 s/round, above the .011 planned), ~13-15 s with gather and scoring. Peak anon 1.22 GB (P3: 1.5
[1.0, 2.5]), VRAM 3,154 MiB (P3: 3.0 GiB [2.2, 4.5]). Per-fold min_child_weight ~.285 (50 x the round-0 mean row
Hessian ~.0057, well above the 2c x 1e-3 floor of ~.003). Against the CPU learner: ~3.7x less wall, ~15x fewer CPU-s.
The declarations were 3x the use (4G against 1.3G resident); the next x-* fit declares 2G.

**Noise bar (read 2).** The CPU learner's single-seed boardw deltas (+2q best-of) are inc@600 seeds 1-7: +.0037,
+.0077, +.0010, +.0030, +.0015, +.0026, +.0021; e-inc@600 seed 1: -.0009; e-m1@300 seed 1: -.0037. sigma (RMS of the nine) is
.0035 (P: .004 [.002, .007]), so 2 sigma is .0071. The inc seeds lean positive: the reference seed is low among them, and
the RMS includes that offset.

**Parity (P4).**

| read | boardw e-m1:mk | boardw x-m1:mk | delta [95% family bootstrap] | board14w delta |
|---|---|---|---|---|
| @300 | .7693 | .7635 | -.0058 [-.0182, +.0042] | -.0049 |
| @600 | .7668 | .7625 | -.0043 [-.0169, +.0061] | -.0041 |

- Parity holds at @300: |-.0058| <= .0071 (P: -.002 [-.010, +.006], P(parity) .6). It is the low side of the bar, and
  both rungs lean the same way, so XGBoost may sit ~.005 below. That is about 1.5 sigma, inside the CI, and not
  separable from seed noise with one fit.
- By population at @300: np-member single-rung RR -.031 [-.055, -.009] without the +2q mix, and -.005 with it. np-non
  and pub are within noise. The np-member gap closes from @300 to @600 (-.017), which fits mismatch 1 (no split
  pruning: XGBoost's trees spend leaves differently on small populations).
- P5 decision: x-* arms may stand in for e-* arms in lab fits, each read against an x-* reference (GUARD_REFS["xgb"]).
  Any arm whose decision rides on a delta under ~.01 boardw is confirmed on the CPU learner before it ships.
