---
date: 2026-11-27
line: specworld
arm: judge-v2-physics-v4-null
status: completed
result: "The Physics v4 Judge blend gains +.013508 [-.008752,.034830] NP500-table MRR@25 and fails SwapGuard at .107690 perm and .153133 rho. Stage A and exact head pass .12 rho and miss their perm caps. IsoDiff reaches .175726 median max right correction and adds +.012174 [.000531,.025138] shuffled MRR versus Stage A."
topics: neural-ranker, shortcut-leakage, forward-model, eval-protocol
---

## 2026-11-27 · Stage A null and atom-local IsoDiff

The [DB-only Physics v3 assay](2026-11-27_specworld_judge-v2-physics-v3.md)
measured perm MRR .111511 for Stage A and .090225 for the exact head.
The exact head clears the usual .095 ceiling and misses the preregistered
.090 catalogue assay ceiling. On the shuffled lane, median within-bag
Spearman against frozen Physics v3 was −.449 for Stage A and +.879 for the
exact head. The exact head's median candidate span contracted 9.8× between
observed and shuffled views versus 4.4× for Stage A. Scaling Stage A
scores down 100× changed shuffled MRR by only −.001315. Uniform ties would
yield .100989 on the same nomination support. Fifty-two perm bags with
at most ten candidates account for .01455 of the .02546 pooled Stage A
MRR excess over frozen Physics.

Use exact match labels to fix the origin of Stage A's logits on observed
spectra and supervise zero candidate match probability on wrong spectra.
Apply the per-candidate Brier loss directly to sigmoid of the pre-IsoDiff
Stage A logits at unit weight, with the same candidate and donor masks as
the existing exact head. Keep the joint softmax and rank covariance.
The diagnostics favor testing direct null supervision. They do not
attribute the exact head's result to a specific loss in isolation.

The NP500-table median Top-16 Stage A span was 2.12549 and median maximum
IsoDiff contribution was .00009137. The raw auxiliary logistic loss
backpropagates to both motif layers and the last atom-query projection.
On 5,571 held truth–rival WL comparisons, 0.18% had no unique atoms,
37.44% selected all atoms on both sides, and median selected fractions
were about .92. The existing readout often compares nearly whole
molecule averages of shared peak context. Give it an explicit
interaction between atom identity, peak context and signed atom-local
physics credit. Keep the exact WL masks and antisymmetric subtraction.
Weight the local correction at its native scale and use matched Stage A
readout to measure its contribution.

The first Physics v4 read uses unit weights for Stage A null, direct
IsoDiff and rank covariance. The prediction is lower shuffled Stage A
MRR and a larger median absolute IsoDiff contribution than with Physics
v3. Check the exact head and locked blend separately at .090 perm and
.12 rho. A causal null-loss comparison requires a control on the same
Physics v4 checkpoint. A signed physics release binds the selected
owner epoch and the held lanes. The existing v3 objective and checkpoint
protocol remain reproducible. H2 stays sealed.

The new atom interaction touches B × T × A × D scalars for each view.
B4 T16 A64 D256 is about 1.05 million products per view plus two local
normalizations. The Stage A target adds two masked scalar reductions;
the physics and attention passes are shared with the existing objective.
Profile 25 signed updates once the selected Physics v4 release is
available. The prior v3 fit's 113 ms median pipeline time and 4.05 GiB
reserved VRAM are the starting admission estimates, pending v4
measurement.

### 2026-11-27 · Stage A target and compile baseline

After merging the native assay, rebase onto the shared compile-safe
masked-loss implementation. Its active-bag denominator is unchanged for
compact wrong views. Tighten the Stage A shuffled MRR target to .085
before a Physics v4 read. The exact head and blend retain the separate
.090 and .12 native-assay checks.

After rebasing, CPU job 28247 passed 66 tests, including full-graph
Dynamo capture of the Stage A loss with the eager backend and dense
versus compact wrong-view parity. The CUDA fit and held metrics remain
pending the Physics v4 release.

### 2026-11-27 · Signed release and admission

Rebased on Physics v4 release `2656c085`. Its selected fourth-epoch
checkpoint has SHA-256 prefix `691b9d098cbe` and passed Physics-only
SwapGuard at .084470 perm and .142857 rho. CPU job 28351 verified the
native five-panel drawing and acquisition rosters against its signed
held receipt. The locked Judge loss and model settings remain at unit
Stage A null, rank covariance and IsoDiff, with the explicit atom
interaction.

The B4 K16 profile 28344 measured 145.12 ms median wall and 57.13 ms
median CUDA stream time per warm step. Bounded geometry grouping of the
same selected owners, scans and candidates in 28355 reduced these to
65.76 and 20.43 ms, respectively. It groups within each 128-owner window
using fragment, peak and atom widths. The epoch samples remain drawn by
the original sampler, with batch order changed. The full fit samples
CUDA events once per 100 steps and reads timings after the epoch rather
than synchronizing every step. Use host pmon process SM measurements for
GPU busy and report epoch wall separately.

Priority-2 fit 28361 uses 6,000 updates, one configured epoch, on 24,000
sampled owner visits. The profile predicts roughly 395 seconds with
warm graphs before wider-bag and contention variance. Job 28363 waits
for the fit and scores the same five native panels using the released
Physics v4 drawing scores as the matched comparator.

### 2026-11-27 · Throughput recovery

Fit 28361 logged 2,000 updates with four compiled graphs. The second
1,000-update block took 184 seconds on the shared GPU, much slower than
the brief profile. Host pmon attributed 4.7% mean SM activity to the
process across 450 seconds of samples. Cancelled the attempt before
its time cap and cancelled its dependent held read. No weights were
published.

The recovery uses the merged exact formula-grouped isotope kernel and
ordered two-worker collation inside the width buckets. It preserves
sample selection, batch order and objective. CPU job 28385 passed 39
tests including signed selection parity, physics receipts and isotope
matching. Profile 28384 remeasures the admitted path.

Recovery measured 139.98 ms warm wall at B4 (28384), while B8 (28402)
measured 283.37 ms and used 7.42 GiB reserved. Doubling B did not reduce
wall per owner under the sampled contention. Before any held Judge
results, fix the admitted budget at B4 K16 and 3,000 updates (12,000
owner visits) to fit the 12-minute wall constraint using the slower
observed long-block rate. The objective, candidate and spectrum policies,
and held gates are unchanged. The smaller exposure limits direct
learning-quality comparisons with the 6,000-update v3 assay.

### 2026-11-27 · Budgeted fit

Job 28413 completed 3,000 updates with four compiled graphs. The fit
took 434.77 s. The configured epoch averaged 143.96 wall ms per update.
The final mean objective was 1.79034 and the checkpoint SHA-256 begins
`4425e9d9c208`.
Warm update wall time was 134.92 ms and CUDA stream span was 97.49 ms.
The CUDA measurement can include stream idle time. Trainer-process
GPU busy averaged 5.64% over 1,468 samples and peak PyTorch reserved
VRAM was 4.15 GiB. The scope reached 2.9 GiB peak anonymous memory.
The configured epoch visited 12,000 owners, or .151795 of the 79,054
eligible-owner epoch and .049917 signed V4 epoch equivalents. The
configured epoch met its 12-minute budget. The complete-roster
throughput target remains unmet.

### 2026-11-28 · Five native held panels

Job 28414 scored 331,532 signed DB drawings in 588.20 wall seconds.
Peak reserved VRAM was 5.75 GiB and peak anonymous host memory was
5.64 GiB. The fit and held receipts live under
`data/tmp/specworld_judge_v2_20261127/{physics-v4-null-fit,physics-v4-null-native-held}/report.json`.
The W1 comparator covers 1,713 disjoint queries. H1 covers all 154
native query bags. H2 stayed sealed.

| Panel | Physics v4 MRR@25 | Stage A | Exact head | Blend |
| --- | ---: | ---: | ---: | ---: |
| NP500 table | .527878 | .546322 | .543973 | .541387 |
| NP500 table perm | .084470 | .095527 | .094541 | .107690 |
| NP500 K128 | .523043 | .540651 | .539308 | .536712 |
| W1 disjoint | .223031 | .220848 | .218539 | .223783 |
| H1 K128 | .116579 | .101706 | .101657 | .098844 |

Paired 95% family-bootstrap intervals use the same drawings. The
Stage A, exact head and blend changes use Physics v4 as comparator.
The IsoDiff change compares the spectrum logit against Stage A.

| Panel | Stage A delta [95% CI] | Exact head delta [95% CI] | Blend delta [95% CI] | IsoDiff delta [95% CI] |
| --- | --- | --- | --- | --- |
| NP500 table | +.018443 [−.001166, +.037824] | +.016094 [−.003645, +.035347] | +.013508 [−.008752, +.034830] | −.005129 [−.018227, +.007200] |
| NP500 table perm | +.011057 [−.000597, +.022879] | +.010070 [−.001007, +.021051] | +.023220 [+.009667, +.036925] | +.012174 [+.000531, +.025138] |
| NP500 K128 | +.017608 [−.001130, +.036956] | +.016265 [−.003010, +.035380] | +.013669 [−.007804, +.034091] | −.004111 [−.016754, +.007422] |
| W1 disjoint | −.002182 [−.011990, +.007602] | −.004491 [−.014661, +.005471] | +.000752 [−.009944, +.010908] | +.002589 [−.003694, +.008741] |
| H1 K128 | −.014873 [−.035800, +.005186] | −.014923 [−.036529, +.005536] | −.017735 [−.041027, +.004521] | −.002837 [−.020789, +.011193] |

| SwapGuard arm | Perm MRR@25 | Perm cap | Median rho | Rho cap | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Stage A | .095527 | .085 | .118727 | .12 | Fails perm |
| Spectrum logit | .107701 | .090 | .155950 | .12 | Fails both |
| Exact head | .094541 | .090 | .119151 | .12 | Fails perm |
| Blend | .107690 | .090 | .153133 | .12 | Fails both |

The frozen Physics v4 comparator was .084470 perm and .142857 rho.
Stage A's perm improved by .015984 from the Physics v3 Judge assay,
which also used a different checkpoint and twice as many fit updates.
This comparison cannot isolate the effect of Brier supervision.
The NP500-table median max IsoDiff correction reached .175726
versus .00009137 under v3. Each right-spectrum paired IsoDiff interval
spans zero. The direct increase in shuffled MRR explains most of the
blend's excess over Stage A on the perm lane. On the predeclared
same-formula shared Top-5 witness subsets, the blend versus Physics v4
was +.014072 [−.016874, +.037230] across 29 NP500-table queries,
+.044436 [+.009288, +.089955] across 55 W1 disjoint queries,
and −.029498 [−.066213, −.000983] across 33 H1 queries.
