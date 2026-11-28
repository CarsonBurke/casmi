---
date: 2026-11-27
line: specworld
arm: judge-v1
status: completed
result: "Isolated V4 catalogue fit (6000 updates) fails NP500 SwapGuard through median rho .464969 > .15, with perm .064878 <= .095. Joint-held W1/NP500 and native H1 MRR@25 .067647/.209857/.053269 vs matched native Forward-v4 .327409/.598545/.224008. IsoDiff adds +.001265/−.000807/−.000035 with all CIs spanning zero. Shared-miss strict Top-5 10/117 vs 18/117. No joint V4 generated-role fit."
topics: architecture, neural-ranker, shortcut-leakage, eval-protocol, speed
---

## 2026-11-27 · SpecWorld ComplexJudge

The [frozen design](../specworld-design.md) moves Stage 2 off archived pointwise
scores. The [frontier autopsy](2026-11-26_codex-frontier-autopsy_frozen-frontier.md)
found 117 same-formula cases among 120 shared Top-5 misses, with much more
unexplained TIC than other matched pairs. The [centered Stage 2 graph refit](2026-11-27_stage2-v6_consensus-tcv8b.md)
found a W1 K128 lift and failed NP500 SwapGuard. `casmi.records find 'SpecWorld'`
and `find 'unexplained TIC'` identify those scopes and the [operator audit](2026-11-26_codex-multistep-tic_frontier-residue.md).

### Prediction and decision

Stage 3A reads peak and analog context with physics-conditioned atom queries.
Within formula, compare independent peak support, the best rival's total
explained mass, and the minimum rival unexplained TIC. Stage 3B tests exact
membership of full WL hash tuples and estimates both directed motif readouts
before taking their difference. Expect the largest gains on reachable
same-formula shared misses. Compare an independently locked Stage-3A-only
read to the complete judge on the exact same bags. The decisive metrics are
MRR@25 and paired family intervals on W1 disjoint, NP500 and H1; on NP500 the
raw limits are perm <= .095 and median rho <= .15. The 117-query subset is
diagnostic and remains outside model selection. The wrong-spectrum difference
penalty reduces pair preference; the numerical gate is an empirical test.

Training deletes the DB truth roles in 30% of bags, keeping any generated truth
role. One marginal softmax trains the pure-spectrum scores and the absent
class. The three optional source coefficients are calibrated on an independently
held V4 split, against frozen spectrum scores. This phase does not read the
sealed H2 path or use NIST, PubChem SIDs or external model weights.

### Component profile

Before joint trunks and a V4-signed generated fit roster, profile the isolated
d128 model on the existing V4 physics adapter and its signed matched wrong
acquisitions. This path uses only V4 catalogue rivals and provides no conclusion
about DB+Gen training or the hard gates. Use B=4, K=16 and 20 measured updates
after five warm updates. Estimated work is 10–25 GFLOP/update (both views, adjoints
and exact motif lookup). The arithmetic floor is about .11–.28 ms/update at
90 TFLOP/s, with chemistry reads, projection and optimizer overhead expected to
raise the observed update time to 15–80 ms. Host anon prediction 4 GiB (minimum
about 2 GiB for the active V4 reader/roles and resident runtime), VRAM prediction
2 GiB (minimum about 0.5 GiB for fixed optimizer/context and live activation
tiles). Use priority 2, four CPUs, 6G host and 4 GiB VRAM through gpuscope.

### Held projection preflight

Reuse the existing W1 generated pool and NP500 proposal pack and verify
their packed rows against their exact SMILES in the shared molecule cache.
The NP500 right and perm runs receive the same frozen proposal identities.
Keep 48 native candidates and at most 16 generated candidates per query,
with no truth-dependent selection. H1 has an existing native physics slate
and no verified generated archive in this component projection. Assess
the 117 fixed misses on the archived family rosters. The role verification
requires about 10–25 CPU-s and 1.5–3 GiB anon (minimum audit work is one
read of the four selected projections and cache index joins, ~10 CPU-s).
Cap at 5 GiB and two CPUs for the no-score inspection.

### Isolated checkpoint decision

Profile 28008 measured 9.427 ms median judge updates and 67.329 ms median
warm pipeline intervals, 128.238 s total with cold compilation, 211.396
CPU-s, 3.267 GiB anon and .451 GiB reserved Torch memory (1.1 GiB device peak).
Of 79,054 matched signed V4 owners, use 6,000 deterministic B4 updates
(24,000 owner visits), K16, frozen in-house d128 physical states. The 5 warm
and 20 timed updates were a workload profile, not a fitted-model read.
Two earlier attempts stopped before scoring after finding placeholder WL
and an audited device renumbering respectively. The live path uses exact
WL hashes from the verified raw-bond files.

Predict roughly 0.40–0.55 ks warm wall for the fit plus cold shape builds,
about 55–60 GPU-s devoted to judge updates; the physical adapters and
active batch assembly account for most remaining wall in the profile.
Use 14m limit, 7G host and 2 GiB VRAM through priority-2 admission.
This is an isolated component checkpoint. The legacy generated archive
does not satisfy V4 training lineage, so treat the C3 projection as held
only and source coefficients remain zero.

The first role inspection exposed label-conditioned PP pruning in the NP500
joint verifier's prepared inputs. Use its exact graph lookups only. Take
the frozen k16 proposal pool preceding PA/PP labelling, and reuse all 390
missing exact drawings from the existing molecule cache in one supplemental
pack. The same generated keys are permitted on both NP500 lanes after
removing any already present in either lane's native roster. This is
spectrum-blind slate reconciliation. No held score from the first
inspection was produced or used. The supplemental pack only copies
existing graph records. Expect <10 additional CPU-s and <0.5 GiB anon over
the 1.14 CPU-s/.91 GiB measured initial inspection.

The corrected projection (28019) verified 6,144 W1 generated rows and
6,203 identical NP500 generated identities on each lane. Seven NP500
rows match their label key only after the fixed selection. The complete
read binds 1,713/500/500/154 queries and 88,240/25,650/25,650/7,392 slots.
The subset is 55 W1, 29 NP500 and 33 H1, plus the matching NP500 perm
queries. CPU inspection used 1.81 CPU-s and .85 GiB anon. The common
generated replay varies only in its acquisition input between right and
perm. Keep the two signed native nomination sets and quantify their
common metric-key support in the rho reader.

### Held component score

Score the isolated frozen checkpoint on all 674,183 selected
candidate–acquisition instances, transferring each packed graph bag once.
The isolated adapter's chemistry sums over acquisitions. Tile those sums
at eight scans to bound temporary tensors for the rare 106-scan NP500 bag;
concatenate the original peak evidence for one joint judgment. Measure
Stage A and final logits from one shared pass, and compare both to the
archived Forward-v4 scores on the same native support. Archive MRR, paired
family intervals, strict Top-5 count and NP500 perm/rho for both. The
matched Forward comparison omits generated scores. H1 uses native roles.

Warm estimated pipeline work 80–230 s with 15–45 GPU-s in judge/physics
kernels, minimum one compiled chemistry read per selected acquisition and
candidate, and one atom-to-peak cross read per selected bag. Allow a second
cold shape-build interval based on the 128 s isolated profile. Predict
4.3 GiB anon and 1.5–2.5 GiB device peak; cap at 7G host and 4 GiB VRAM,
priority 2, 13m. The isolated result does not establish joint SpecWorld
efficacy because its shared trunks and generated training roles were absent.

### Fit and archive correction

Job 28030 completed all 6,000 updates (mean loss 2.208832) after two
shape-compile failures. Fix the candidate axis while keeping atom and
peak widths dynamic. Five graphs held from update 1,000 through completion.
The locked checkpoint digest is
`17ca0645d9cf5694f0201241d7fceb16fed64a7b241f9feb1134eaa27326df05`.
The run used 466.824 wall-s, 403.985 CPU-s, 2.696 GiB anon and .785 GiB
Torch reserved. Median per-process SM activity was 3.7% after update 1,000.

Held job 28033 stopped before any scores when the verifier removed its
transient PA/PP graph pack. Recover from the same original unlabelled
proposal roster by copying each unique drawing directly from the shared
molecule cache. This preserves query and candidate identities and supersedes
the earlier 390-row supplement. Estimate 10–40 CPU-s, 1.1 GiB anon and
about 0.35–0.5 GiB disk, transferring only the graph/fragment columns that
the existing packed-reader interface requires. Use two CPUs, 3 GiB cap.

Job 28043 repacked the same frozen proposal roles in 2.72 CPU-s and
1.00 GiB scope anon. W1, H1 and both NP500 candidate slots and labels
match the prior projection exactly. Eight generated NP500 formula
strings now use the molecule cache's elemental counts without trailing
charge, identically on right and perm. The [verified projection](../../data/tmp/specworld_judge_20261127/projection-v3/projection.json)
binds the resulting 428 MiB graph pack. The earlier supplement and
its ordinal ledger were superseded.

### Isolated v1 read

Job 28044 scored all 2,867 query bags in 122.494 wall-s, 155.238 CPU-s
and 3.318 GiB peak anon. Fit used 24,000 V4 catalogue owner visits with
matched wrong spectra. The candidate mix, lack of analog context, and input
adapter make this a component assay. The source prior remained at zero.

| Panel | n | Forward-v4 on native support | Stage A | Judge | Judge minus Forward, family 95% CI | IsoDiff minus Stage A, family 95% CI |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| W1 disjoint | 1713 | .327409 | .066382 | .067647 | −.259762 [−.281432, −.239619] | +.001265 [−.000554, +.003190] |
| NP500 right | 500 | .598545 | .210664 | .209857 | −.388688 [−.426804, −.351659] | −.000807 [−.003380, +.000810] |
| NP500 right >=550 Da | 166 | .612530 | — | .291581 | −.320950 [−.381706, −.257672] | — |
| H1 native | 154 | .224008 | .053305 | .053269 | −.170738 [−.224372, −.118444] | −.000035 [−.000137, +.000044] |

Judge perm MRR .064878 passes .095. Median rho .464969 across 500
queries fails .15. Stage A alone has perm .064966 and the same median
rho. On the 117 fixed shared-miss subset, Forward-v4/Stage A/Judge
strict Top-5 counts were W1 7/5/5, NP500 6/3/4, and H1 5/1/1.
The selected bags held the truth on 41/26/21 of those queries.

Filtering the existing joint logits to native roles gives W1 .065845,
NP500 .320595 and H1 .053269, versus .063150/.316331/.048704 from
the frozen isolated physics checkpoint on the same native slots.
All three paired Judge-minus-physics intervals include zero. The
underlying physical adapter accounts for much of the W1/H1 deficit
relative to Forward-v4. On NP500, adding the generated ranks reduces
MRR from .320595 to .209857; 186/500 queries rank a generated candidate
first. The V4 catalogue-only fit provides weak evidence about a judge
trained on joint generated roles. IsoDiff's median maximum per-bag
adjustment is .00860 against a median Stage-A span of 4.06944 on NP500,
consistent with the small stage-ablation effect. A null penalty on
IsoDiff alone leaves the Stage-A shortcut unconstrained in this run.

Exact cross-formula competition and pair edges are isolated. The global
top-16 budget can still displace finalists when a different formula
enters above the cutoff. The CPU fixture tests verify exact candidate
permutation, antisymmetry, source-prior isolation, and truth deletion.
H1 has no separately signed generated slate. The full signed-plan
driver supports joint roles once the V4-qualified producer is available.
H2 stayed sealed and no third-party weights, NIST, or PubChem SIDs entered.

[Fit receipt](../../data/tmp/specworld_judge_20261127/fit/report.json),
[profile](../../data/tmp/specworld_judge_20261127/profile/report.json),
[held scores and exact intervals](../../data/tmp/specworld_judge_20261127/held/report.json),
[native-only diagnostic](../../data/tmp/specworld_judge_20261127/held/native_diagnostic.json).
