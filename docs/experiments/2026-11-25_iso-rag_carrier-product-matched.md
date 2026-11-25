---
date: 2026-11-25
line: iso-rag
arm: carrier-product-matched
status: completed
result: Carrier-product missed +.02 gate on H1 −.0007 (154) and NP500 +.0030 (500); H1 heavy/minor +.0113 (34), NP500 right-minus-wrong +.0061 [−.0095,+.0221].
topics: architecture, omni, forward-model, formula-adduct, np-chemistry, eval-protocol
scratch: data/tmp/iso_rag_20261125/carrier-product
---

## Comparative product-ion and carrier transfer likelihood

The [H1 native physics read](2026-11-25_iso-rag_h1-adduct-physics.md)
found that heavy true drawings already cover .676 of selected
spectral weight, with only .0025 truth-exclusive and .0110
hard-rival-exclusive weight. Sodium’s carrier-only/proton-only
weight is .222/.018 and chloride reverses at .031/.254.
The 5 ppm core and relaxed peak cap leave little independent
heavy discrimination. The earlier
[kinetic-unfreeze comparison](2026-11-24_iso-unfreeze_joint-kinetic-axial.md)
has a paired archived NP500 read of +.0015 and excessive
wrong-spectrum residual correlation. That test changes the
backbone’s trainability. Here the signed native geometry and
frozen copy-closed backbone are common, and the model learns
to compare existing explanations by ion/cut and charge branch.

Fit two fresh comparative IsoFormer heads from the same initialization
and data order over a full signed one-epoch positive-bag plan. Freeze
the [copy-closed Omni V2 final EMA](2026-11-24_omni-np_v2-clean-restart.md)
(`f07f0c89c9b07407beef21fb67e3765b7cdca5748a3f62986ec82336d5a1d3ea`).
Use the native series/product-vetoed lists-s3-strict roster. Enforce
the three signed fit copy exclusions before splitting or planning.
Apply the existing inner formula split and inner metric-key
veto. Inherit no legacy axial weights. Fix one full cycle, both
with r-only loss .5 at the same width, p160, s12 and one shared
signed epoch plan. Read the final EMA independently of H1 and
NP500. The control uses the current Stream A/B model. The
treatment adds a zero-initialized comparative product-ion
branch to Stream A. The fit retains the registered zero-copy
scope, with no training on either outer panel's labels or scans.

The treatment distinguishes the compatible fragment/cut row,
its charged product composition and the complementary parent
loss. It learns retention vs transfer for actual external
carrier acquisitions, including competing alternatives in the
same observed peak and a null hypothesis. Plain proton adducts
have no carrier branch. Relative product evidence is conditioned
on the same-formula hard context, and regular Stream A, Stream B
and native likelihood remain shared. Width and coverage of the
geometric m/z support are held fixed. Parameter initialization
and dropout seed do not change for the common network.

Use exact same native H1 formula-sharded tables (154 owners,
76,600 candidates, 145 truth-supported) and NP500 union-128
(500 owners, 43,359 draws, 482 supported), including the NP500
signed wrong-acquisition twin. Preserve proposal, candidate
order, context, peak limits, labels and all-owner denominators.
Read both native issued score and standalone residual expected
MRR@25 by metric key. Report paired 95% query bootstrap,
heavy (>=550 Da), H1 actual modal-adduct strata, and NP500
Tanimoto >=.8. Wrong-spectrum `rho_r_iso` and right-minus-wrong
treatment lift test whether added separation is acquisition-driven.

Predict H1 delta +.01 to +.04, and NP500 delta +.005 to +.025.
The decisive advancement is >=+.02 on both all-owner MRR
reads, with positive transfer on the heavy/minor and close
isomer slices and positive NP500 right-minus-wrong effect.
A missed threshold retains the matched diagnostics and blocks
promotion. No outer-panel tuning.

### CPU plan and device admission

The positive native plan takes one signed geometry read and one
unit assignment for the fit and internal-validation rosters.
Expected 4–15 scoped CPU-s, analytic floor 3, peak .95–1.4 GiB
anon and <=3 GiB inclusive, three CPUs and 80 s. Bind the fixed
checkpoint, geometry, exclusions and all holdout receipts.
The device profile uses 30 actual optimizer updates from the
same registered epoch and measures steady CUDA event work,
prefetch delay and peak use. The reference frozen fit
measured 3,423 updates, 706 wall-s, 4.37 GiB scope VRAM
and 4.13 GiB anon. Profile forecast 6–12 useful GPU-s,
floor 5, peak 4.4–5.8 GiB device and 4.2 GiB anon (three
CPUs, 5.5G / 6.5 GiB initial declarations, 180 s wall ceiling).
Tune declarations from the profile before the fit. No
correctness decision relies on a partial training run.

CPU job 25626 reproduced 14,442 present rows, with 13,635
fit and 807 inner-validation bags after removal of the two
present exclusions. It then stopped at the worktree's default
raw spectrum path. Pass the registered shared corpus spectrum
store explicitly and bind its metadata and peak offsets in
the plan. Retry under the same compute declaration.

Job 25630 completed the guarded fit plan at 6,848 training
microbatches and 404 validation batches. Two microbatches
per update fix the comparison at 3,424 final EMA updates.
The plan used 2.21 scoped CPU-s, 1.00 GiB anon and 1.48 GiB
inclusive. It records the exact veto and raw acquisition bytes.

The unchanged architecture control can use the prior measured
frozen-fit profile. Budget 570–850 useful GPU-s (minimum
~500 GPU-s of exact kinetic work, axial updates and final
diagnostic validation), 4.2 GiB host with a 5.25G declaration,
4.37 GiB device peak with a 5.5 GiB declaration, three CPUs.
Lease 24m with checkpoint-at-boundary stop guard 1,290 s.
A pause resumes the exact common sequence before held scoring.

Treatment profile 25633 failed before completing its first
compiled backward. Inductor generated a slice width from a
symbol that the backward did not bind. Project the trainable
row and fixed-width chemistry features separately, then
combine their representations. This keeps the same model
factorization and a compiled branch. The failed lease used
47 CPU-s, 3.5 GiB anon, 5.2 GiB inclusive, and 3.0 GiB
VRAM before steady updates. Retry under the existing
profile declaration.

Seal held geometry and acquisition offsets before issuing any
held-score jobs. Reject exact H1/NP500 truth keys in any native
fit candidate row. Bind raw right acquisitions and existing
wrong-acquisition packs, the shared proposal and all row
identities. The NP500 wrong read retains the right-derived
nominee list and context by design, so its lift is conditional
on their common roster. Estimate 1–7 CPU-s, .65 GiB anon,
2G inclusive, two CPUs and 45 s with zero VRAM for this
projected preflight.

CPU job 25640 attested both signed held panels (154/500)
and verified zero outer-positive exact keys in the full
strict candidate roster. The first expanded CPU test lease
hit the CUDA visibility guard in an existing CPU NorMuon
test. Run the final CPU fixture set with an empty device list.

Held-input replay also identified a worktree-relative raw
spectrum path in the archived scorer bundle. Resolve it from
the sealed data root and attest the original raw precursor
metadata and exact peak offsets together with the native arrays.
Refresh job 25640's unsigned-path input read under the same
CPU budget before the held score launch.

### Held scoring admission

The signed held evidence including raw metadata and offsets
passed the worktree-independent attestation in CPU 25648.
Use one query unit, p160 and the same frozen formula context
in both arms. All 163,318 physical rows across H1, NP500
right and NP500 permuted tables are readable and required to
score. Retain all 654 outer owners in the metric denominator.

The prior native reader measured 10.32 GiB device on NP500
right and 15.3 on its wrong-acquisition twin. Declare 13.25
and 19.5 GiB including treatment headroom. Forecast 70–115
useful GPU-s per NP500 view, analytic floor 55 for exact
packed kinetic and axial reads. H1 formula shards justify
up to 16 GiB declared each at an estimated 12.8 GiB peak
and 65–125 useful GPU-s per part, analytic floor 55. Score
leases allow 5m per H1 or wrong-acquisition part and 4m30
for NP500 right, with three CPUs and 6G host caps until
peak measurements. Attestation and CPU rank aggregation use
only the signed source artifacts. The final CPU read expects
.003–.010 CPU-h, minimum .001 CPU-h, .85 GiB anon, 3G
inclusive, two CPUs and 75 s wall.

The split-projection GPU profile 25637 completed all 30
updates. The steady 25-update sample had median device
window 136.58 ms, wall 201.77 ms/update and 52.97 ms
prefetch wait. Peak was 3.9 GiB anon, 5.2 GiB inclusive,
and 4.0 GiB device; the entire compile-heavy lease used 63
CPU-s and about 4.5 GPU-s. Inner data preparation limits
steady throughput. Raise the treatment worker grant from
two loaders plus one trainer to three loaders plus one
trainer. Batch content and randomization are indexed by
the common plan and remain fixed. Use the existing warm
compiler cache. Predict 15–40 ms prefetch wait at four CPUs,
4.5–5.0 GiB anon (6.4G inclusive), 5.25 GiB VRAM declaration,
and ~4–6 useful GPU-s for the repeated throughput window.

The four-CPU profile 25662 left 1.71 ms/update of prefetch
wait (was 52.97 ms). Device windows were 180.89 ms at
203.08 ms/update wall, approximately .89 steady coverage
under concurrent work. Its 25 timed updates still equal
the original plan's exact first microbatch ordinals.
The train-mode step-zero score digest differed between
the two profile processes, so those digests are not a
claim of CUDA execution bit parity. Initial shared
parameters, RNG initialization and evaluation-mode
zero-correction parity are covered by the focused tests.

Control job 25634 completed all 3,424 updates. It used
629 wall-s, 1,070 CPU-s, 4.1 GiB anon and 4.7 GiB device
and attained .3815 final inner validation CE. Whole-lease
GPU busy was .42, including .08 memory stall.
NP500 right scorer 25651 emitted all 43,359 rows in a
68 s lease with 2.8 GiB anon and 10.3 GiB device.
The 132-test CPU integration suite (25664) passed.

The treatment fit uses four CPUs with three loaders,
3,424 updates and the same common recipe. Forecast
610–950 useful GPU-s against ~550 s minimum, expected
5.0 GiB device with a 6.25 GiB declaration, measured
profile 3.8 GiB anon / 6.1 GiB inclusive and a 6.4G cap
to retain its working pages. Use a 24m lease with a
1,290 s resumable stop guard. Both arms are read only
at the fixed final EMA.

Treatment fit 25667 uses the profiled four-CPU configuration.
The signed H1 control parts are 25672 and 25671 for h1-00
and h1-01. The NP500 control permutation is 25670. The
treatment uses 25683 and 25681 for the H1 shards, and 25682
and 25684 for the NP500 right and permuted acquisitions. All
four treatment score reads depend on the registered final
fit. The first completed H1 control shard, h1-01, scored all
38,108 drawings in 175 wall-s and peaked at 7.7 GiB device
against a conservative 16 GiB declaration.

The source integration into main's dispatch-profiling hooks
keeps the same native extraction and supplies the carrier flag
through the tracing wrapper. Recheck the prior CPU suite plus
the existing profile and native held-table fixtures and one
carrier extraction dispatch regression. Forecast 18–50 CPU-s
against a 15 s import and fixture floor, 1.8 GiB anon and 4G
inclusive with two CPUs, zero VRAM and a 100 s lease. The fit
and scoring jobs retain their immutable source snapshot.

Integration job 25712 passed 153 tests, with .74 GB anon
and 2.44 GB inclusive. The integration review also found
that an older frozen-fit checkpoint omits the three new
configuration keys in its signed resume binding. Normalize
only the disabled defaults, still requiring exact recipe
and plan equality. Verify legacy disabled resume, and reject
any opt-in or veto mismatch. Repeat the same focused suite
under the same CPU declaration and cost bounds.

The compatibility suite 25713 passed 154 tests, with
.74 GB anon and 2.45 GB inclusive.

Fit 25667 completed all 3,424 updates and final inner
validation at .36585 CE and .3246 residual CE. It used
741 wall-s, 1,267 CPU-s, 4.3 GiB anon, 6.1 GiB inclusive,
and 5.3 GiB device. Whole-lease GPU busy was .39 with
.06 host memory stall and page reclaims near the declared
6.4G cap. The steady device event fraction in the profile
does not represent whole-lease hardware utilization.

NP500 right treatment job 25682 completed all 43,359 rows
using 125 wall-s, 2.9 GiB anon and 10.7 GiB device
(+.4 GiB compared with right control). Correct the H1
outstanding declarations using the existing signed
`data/tmp/iso_unfreeze_20261124/held/h1-formula-sharded-layout.json`.
At one unit the unread h1-00 maximum has .852M edges,
.721M formula rows and 6.47M pairs versus h1-01
1.57M, 1.44M and 9.49M across its buckets. The control
already measured 7.7 GiB on h1-01. Predict <=7.8 GiB on
h1-00 control and <=8.5 GiB on H1 treatment, and use
9.75/10.75 GiB respective declarations. Keep the original
score snapshot, 5m wall, 6G host and three CPUs unchanged.
These replacements cancel queued attempts before any work.

H1 replacements 25720, 25721 and 25722 use the tightened
declared VRAM. H1-00 control 25720 scored all 38,492 draws
at 5.3 GiB VRAM and 4.0 GiB inclusive host peak over 160 s.
The treatment's NP500 memory increment was .4 GiB and the
h1-00 edge geometry has no larger tensor than the NP500
largest bucket. Expect at most 6.0 GiB VRAM and 4.2 GiB
inclusive on the matching h1-00 treatment. Replace queued
25722 at 7.5 GiB VRAM and 5.25G host, same source and scoring
settings, three CPUs and 5m.

H1-01 treatment 25721 scored all 38,108 drawings in 195 s
with 2.9 GiB anon and 7.8 GiB device. H1-00 treatment 25724
uses the measured tighter declaration. The unused larger
H1 declarations were canceled before start. The queued
NP500 perm jobs need a 19.5 GiB admission each, behind
active Stage 3 and Omni V3 fits. Once both H1 arms are
complete, emit the already registered right-acquisition
paired metrics before perm admits. Use the same signed
pairs, metric-key dedup, fixed strata, and family
bootstrap. The final gate still requires both NP500
perm arms and the fixed interaction. This partial
aggregation needs one read of each final right table,
estimated 4–14 CPU-s (3 CPU-s floor), .8 GiB anon,
3G inclusive, two CPUs and 60 s wall.

H1-00 treatment 25724 completed all 38,492 draws at
5.1 GiB device and 4.1 GiB inclusive in 240 wall-s.
Right-only CPU aggregation 25733 stopped at its fit
receipt comparison before reading any rank metric. The
two receipts differ only in `groups` and `sel`, unused
legacy paths resolved inside the different snap roots.
Check equality after removing just those fallback paths,
only for the strict fit path. Keep full receipts stable
within arms and match actual roster hashes, plan, optimizer
configuration and step. Retry the same partial read at the
same compute declaration.

Retry 25734 passed the strict fit match and stopped before
emitting metrics. The H1 roster has 33 missing family
certificates across 31 formulas; NP500 has none. Retain all
owners and bootstrap unresolved H1 by exact formula as a
conservative fallback cluster, with a distinct namespace
from certified families. This changes interval resampling
and leaves point ranks fixed. Retry within the same
registered CPU budget.

### Matched right-acquisition read

CPU 25735 completed the paired reads on all 154 H1 and
500 NP500 owners. The exact-key truth reach was 145/154
and 482/500. Each arm scored every physical drawing from
the signed right acquisitions. Bootstraps resample certified
families and use the registered exact-formula fallback for
the 33 unresolved H1 families. The fallback does not change
ranks or eligibility.

| Right-acquisition cohort | Owners | Control | Product/carrier | Delta [paired 95% interval] |
|---|---:|---:|---:|---:|
| H1 all | 154 | .16273 | .16200 | −.00073 [−.01949, +.01676] |
| H1 ≥550 Da | 49 | .07093 | .07789 | +.00695 [−.00435, +.01889] |
| H1 ≥550 Da, minor modal adduct | 34 | .08601 | .09730 | +.01129 [+.00069, +.02580] |
| H1 <550 Da, minor modal adduct | 41 | .11122 | .08691 | −.02431 [−.08024, +.01719] |
| NP500 all | 500 | .59858 | .60161 | +.00303 [−.00941, +.01575] |
| NP500 nearest Tanimoto ≥.8 | 96 | .43288 | .43836 | +.00548 [−.01731, +.02665] |
| NP500 ≥40 heavy atoms | 162 | .61965 | .61177 | −.00788 [−.02599, +.00874] |

The two all-owner deltas fall below the preregistered +.02
promotion threshold. The diagnostic inner validation CE
improved without a comparable transfer lift. The heavy/minor
H1 increase is local to the native blend; the standalone
residual falls .00561 [−.05534, +.02411] in the same slice.
The NP500 wrong-spectrum control remains the registered
acquisition-dependence check.

NP500 permuted control 25670 scored all 43,359 drawings
in 67 s, with 2.9 GiB anon, 5.7 GiB inclusive, and 15.2 GiB
device. Run the final CPU aggregation once 25684 succeeds.
The right-only aggregate peaked at .53 GB anon and took
one fully occupied CPU at most, so the paired read can
use one CPU with a 2G cap (2.5–8 CPU-s additional work
for the permuted pair and bootstrap, 75 s lease, zero VRAM).

### Completed NP500 permutation and verdict

The final carrier permuted scorer 25684 scored all 43,359
drawings in 78 s with 3.0 GiB anon, 5.7 GiB inclusive and
15.2 GiB device. Final CPU 25824 consumed the eight sealed
outputs, 326,636 physical scored rows in total, in 5 wall-s
at .53 GB anon and .65 GB inclusive. It produced
`data/tmp/iso_rag_20261125/carrier-product/gate.json` with
the exact fit and scoring receipts and the
`{h1,np500}-by-query.parquet` diagnostics. Both right reads
match 25735 exactly.

On the 500 permuted owners, native blended MRR@25 moved
.12779 to .12467, Δ−.00312 [−.01447, +.00780]. The paired
right-minus-wrong treatment lift was +.00615
[−.00950, +.02212]. The analogous standalone residual
interaction was −.00128 [−.01969, +.01674]. Median residual
right/wrong Spearman rose .2503 to .3032 over the 452
owners with enough finite, varying exact-key scores. The
interaction is uncertain and the residual exhibits more
rank stability to acquisition swaps.

The frozen matched implementation fails the registered
promotion gate on both all-owner panels. The heavy/minor
effect is a local lead about the native blend. This arm
adjusts charge and cut evidence conditional on native edge
coverage at one common positive-only training cycle.
The verdict leaves distinct objectives with explicit ion
supervision and alternate spectral support unresolved.
The experimental switch remains opt-in.

The final main integration combines the existing guarded library
sidecar read with carrier metadata in shared and native scoring.
Rerun the 154-test focused suite plus the current checkpoint and
forward fixtures and the joint carrier/library parity case. It
exercises a nonzero carrier head. Expect 18–65 CPU-s (18 s
fixture/import floor), 1.2 GiB anon, 4G inclusive at two CPUs,
zero VRAM and 110 s wall. The measured gate keeps its immutable
original scorer snapshot.

Final integration CPU job 25830 passed 181 tests and
skipped four CUDA-only forward fixtures. It measured
.84 GB anon, 1.54 GB inclusive and 21 wall-s. Both
carrier and guarded library features share the serving
backbone and agree exactly with the independent native
fixture read.
