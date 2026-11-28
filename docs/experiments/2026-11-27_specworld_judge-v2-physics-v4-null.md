---
date: 2026-11-27
line: specworld
arm: judge-v2-physics-v4-null
status: running
result: "Locked Physics v4 Judge assay running. Geometry bucketing reduced profiled median wall step from 145.12 to 65.76 ms."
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
