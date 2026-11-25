---
date: 2026-11-24
line: edit-proposer
arm: guarded-zero-delta
status: completed
topics: generation, editsearch-guided, metric-key, shortcut-leakage, c3-absent-truth
result: "z_np reach@64 6/204 real spectra, 6/204 structure-only, 5/204 permuted. Real vs structure 0 [-.0196,.0196], vs permuted +.0049 [-.0147,.0294]. Only 17/46 witness queries have a real-spectrum exact action in a witnessing parent top 64. Stage 1 missed."
code: scripts/editproposer/train.py, scripts/editproposer/evaluate.py
scratch: data/tmp/edit_proposer_20261124/
---

## 2026-11-24 · Matched spectrum-conditioned and structure-only switch heads

The [supply census](2026-11-24_edit-proposer_site-supervision.md)
confirmed 46/204 attainable queries across the frozen one-step
lanes. The exact 2-switch grammar reproduces every witness.
Catalogue and analogue parents support 27 of those queries.
[Pair translation](2026-11-11_legacy_pair-translation-result.md)
supports atom-local spectrum evidence for small substitutions.
The signed measured supervision inventory is narrower than
predicted at 2,592 prospective directed pairs, before exact
route, family and copy filters.

Use every case in the sealed copy-clean training pack in a
12-epoch fit. Match the shared parameters and minibatch order
across the two arms. The spectrum arm uses atom-to-peak
cross-attention and two parent fragment-support features. The
independently trained structure arm removes both sources of
query spectral evidence and sees the same graphs and action
masks. Zero delta is controlled for all cases. The loss is
negative log probability of the exact product key under a
512-slot legal action sample that retains all positive actions.
At inference score the full legal menus. Use width 64, four
heads, two graph blocks, batch 128, AdamW at .002, constant
schedule and the final step. Do not tune on z_np.

The independently packed blind z_np roster contains 3,031 parent
rows and 7,788,764 actions. The permutation changes the acquisition
bag while preserving the requested formula, parent, and action menu,
and reruns spectral preprocessing, including site evidence. Its
median absolute formula mass gap is 5.18 Da, with 13 exact-formula
assignments. Read the exact-formula cases descriptively and use the
matched structure-only arm to separate chemistry prior from sensitivity
to that distribution shift.

Score real spectrum, permuted spectrum and structure-only
on the same parent rows. Keep up to 16 distinct valid metric keys
per parent. Merge in fixed round-robin action rank with fixed parent
ties, issuing 25 and 64 unique keys. Preserve all 204 queries in the
denominator. Report the catalogue and analogy arms separately
from writer-inclusive results. Site top-1/5 is conditional on a
replayed exact-switch-compatible parent, while all-query reach
and MRR include absent parents and omissions. Scoring cannot
read the truth roster, which is loaded only by the evaluator.
This comparison retires no current proposer.

**Prediction.** The guarded real-pair pool is likely too small to
reach the .15–.22 absolute z_np proposal gate. Expect 7–24 queries
reached at 64 in the spectrum arm, 5–18 structure-only, with a
spectral advantage of 2–10 queries. The matched-scale spectrum
permutation should lose at least two hits. Conditional exact site
hit@5 may improve by 5–15 percentage points over structure-only.
The C3 search .059 beam mixes inherited sources and is an
external baseline. Standalone edits and unique reach must also
be reported on the full fixed read. A positive full-chain MRR
gate requires independent guarded scoring on the emitted edits.

**Compute gate.** Use a 50-step per-arm profile on real prepared
batches before the fit. Compile the exact static batch and capture
one CUDA graph per arm. Approximate floor is .2–.6 TFLOP for the
combined profile, 100 model and optimizer steps without feature
preparation, plus allocations and checkpoint verification. Expect
0.4–3 device-s in the measured replays and a longer first capture
from compilation. Forecast 1.0–1.8 GiB peak VRAM and 2.4 GiB host
anon including the compiler and guarded pack. Declare 2.5 GiB
VRAM and 3.5 GiB host, two CPUs, priority 2, 3 minutes. Use the
measured profile to set the full-fit declaration and quantify
device utilization versus the 75–80% target.

### 2026-11-24 · Fit pack sealed

CPU job 25163 sealed 1,209 directed measured cases and 3,118
exact positive actions from 1,322 doubly eligible pairs. The
1,209 cases have 1,057,558 legal graph actions before sampling.
Another 107 pairs yield no exact action on the corresponding
corpus drawings, and six fail neutral graph support. It ran
18 s and peaked at .32 GiB anon. The fit and profile consume
this exact pack on the registered schedule.

### 2026-11-24 · Profile read and final-fit registration

GPU job 25164 ran 50 captured real steps per arm in .488 s
spectral and .465 s structure. First capture and compilation took
17.5 and 5.9 s. It used 1.4 GiB anon, 1.2 GiB peak VRAM and 29 s
total, with 6% lease-wide GPU busy. Compilation and context
startup dominate the profile. Reuse the same snapshot, shapes
and shared Inductor cache for the final fit. It has 120 optimizer
steps per arm, with a 2.3 device-s estimate from the profile.
Declare 1.6 GiB VRAM, 2.5 GiB host, two CPUs, priority 2 and a
90-second cap. Read warmed lease efficiency separately from
captured step throughput.

The pack contains 611 unique unordered exact-key pairs, 1,159
parent keys and 1,160 child keys. The 1,209 directed cases
comprise 694 switch-archive and 515 localisation-archive cases.
Report the independent identity count with the directed sample.

### 2026-11-24 · Held scoring and exact issuance registration

Fit and held acquisition payloads are physically bound in their
receipts. The packed training and copy-screen corpus payload digests
agree. The code now checks this agreement during each future pack.

Score three arms on the complete frozen legal menus. Encode each
parent's atoms and spectra once per arm, then score fixed 1,024-action
chunks at batch 64. The profile below measures training only. Inference
reads 9,093 parent views and 23.37M action logits. An arithmetic
floor is about 2 TFLOP for all graph and action heads, plus one
host-device staging and write of the logits. Forecast .4–3 active
GPU-s and 2–20 s of cold static compilation. Declare 2 GiB VRAM,
3 GiB host, two CPUs, priority 2 and a 2-minute limit.

In the CPU read, materialise only proposals the fixed top-64
policies require. Reuse all common action drawings and the shared
metric-key cache across the two scopes and three arms. The
discrete ceiling is 78,336 emitted keys before cross-arm and
cross-scope sharing, with additional alias or invalid attempts.
Forecast .25–.8 CPU-h with an approximate .15 CPU-h floor from
exact keying on previously unseen emitted products. Use four
CPUs, 3.5 GiB anon cap and an 18-minute lease. The exact witness
subread uses the frozen independently verified positive parents.
A successful reach falsifier requires real spectra beating
both matched controls on the full held roster.

The frozen benchmark has meaningful acquisition shift. Median live
peaks fall from 72 in fit to 24 in the held parents, and atom fragment
support is nonzero for 1,176/1,209 fit cases and 2,018/3,031 held
cases. The exact-formula swap subset has only five witnessed queries.

Job 25166 completed the paired fit. Captured training totaled 2.21 s
with 3.58 s of first-step setup across the arms, and the lease was
11 s. Peak VRAM was 1.0 GiB, host anon 1.2 GiB and sampled GPU
busy 6%. The lease utilization target remains unmet. Proceed with
the separately registered held score and CPU issuance.

Job 25167 wrote all three signed held logit arrays on 7,788,764
actions. The score used 20 s wall, 1.1 GiB peak VRAM and 1.6 GiB
host anon, with 5% sampled lease utilization. The real-spectrum
warm variant reused by the permutation scores in .059 s. Cold
compilation and data staging dominate at this scale. Exact
metric-key issuance now runs on CPU.

### 2026-11-24 · Fitted action-product embargo audit registration

The joint guard excluded held measured structures as both endpoints,
and the copy screen excluded their acquisitions. The loss also sees
sampled virtual edit actions. To check the stricter exact-product
boundary, compare the actual fitted action rows with all known held
native keys and the registered held corpus keys. Restrict comparisons
to heavy-element composition compatible with exact identity. Hash
sampled action skeletons once per case and materialise only
compatible products for exact-key comparison. Scope covers native
z_np, clean-z, np500, W1, H1 and all signed embargo keys resolved in
the corpus atlas. Expect zero intersections after the existing
endpoint family exclusions. Any positive intersection invalidates
the affected fit and triggers exact action masking and a rerun.

Forecast .012–.07 CPU-h (minimum .008 from examining those legal
sampled actions once), .9 GiB anon (floor .35 GiB), two CPUs,
2.5 GiB cap and three minutes. No GPU. This audit checks the signed
fit pack that was actually consumed, without changing its features
or its blind issuance. Final scientific claims require the audit.

### 2026-11-24 · Exact action negative correction registered

Audit 25172 found six virtual negative actions on five fit cases
whose products have five registered embargoed corpus keys. It
found zero matches to any of the explicit held benchmark truth
keys. The provisional checkpoints and scores from 25166/25167 are
superseded. Cancelled their CPU read 25169 before evaluation.
The audit compared 10,396 known-target combinations and used
15.4 CPU-s and 1.26 GiB peak anon.

Mask these six known negative slots in a derived immutable pack.
Leave all positive actions, graphs, measured spectra, minibatch
schedule and blind menues fixed. Re-run the exact audit on the
derived pack and require its passing receipt before GPU admission
in the trainer. Expect zero matches, about .007 CPU-h and 1.3 GiB
anon. Use two CPUs, 2.5 GiB and a three-minute limit for masking
and audit. The corrected fit and held score use the previous
preregistered warm-fit and inference budgets. Re-issue the same
CPU policy on corrected logits only.

Mask-and-recheck job 25173 verifies zero remaining intersections
across the same 10,396 comparisons, retaining all 1,209 rows.
The corrected checkpoint and held scorer run in one warm GPU
lease. The model recipe is unchanged. The preexisting timings
imply about 2.3 captured training GPU-s and under 3 held inference
GPU-s, with warm setup and staging in both processes. Use two
CPUs, 2.5 GiB host, 1.6 GiB VRAM and a 90-second cap.

GPU job 25175 emitted the corrected checkpoints and complete
held scores. It used 20 s wall, 1.1 GiB VRAM, 1.5 GiB host anon,
4% sampled lease utilization and 1.36 s of captured fit replay.
Read only the corrected score receipt and fixed parent issuance.

### 2026-11-24 · Parent-localization loss read registration

The sealed real-spectrum issuance contains 6/204 exact matches
in its top 64. Measure how far the exact actions sit inside their
independently witnessed parent menus, isolating action score loss
from round-robin issuance. Use the best witnessing parent per
query and the optimistic action rank under ties. Expect a material
gap between query reach and the fraction of exact actions in each
parent's top 16–64. This does not change the issuance comparison.
Analytic floor is rechecking those 53 compatible parents once
and aggregating their three already written score vectors.
Forecast .004 CPU-h and .7 GiB anon with two CPUs, 1.5 GiB,
a one-minute cap, zero GPU.

The exact parent-local audit (25195) finds these query counts on
the 46 reachable queries across 53 scored witnessing parents.

| Arm | Raw action top 1 | Top 5 | Top 16 | Top 32 | Top 64 | Median best action rank |
|---|---:|---:|---:|---:|---:|---:|
| Real spectrum | 1 | 5 | 11 | 15 | 17 | 380.5 |
| Permuted spectrum | 1 | 3 | 11 | 12 | 16 | 347 |
| Structure only | 1 | 5 | 6 | 9 | 16 | 333.5 |

The real-spectrum head places a witness among the best 64 raw
actions on 17 of 46 queries, even with the best witness parent
chosen retrospectively. Action ranking loses most reachable
queries before the cross-parent budget. The shortlist can
lose additional cases among the locally ranked actions. This
diagnostic counts action rows and their ties before product-key
deduplication. The CPU read peaked at .34 GiB anon and took 32 s.

### 2026-11-24 · Corrected held results

| Same frozen parents, all 204 z_np queries | Reach@25 | Reach@64 | Standalone MRR@25 | Conditional action hit@5 |
|---|---:|---:|---:|---:|
| Real spectrum | 4 | 6 | .00247 | .1132 |
| Structure only | 2 | 6 | .00070 | .1132 |
| Permuted spectrum | 3 | 5 | .00218 | .0755 |

Conditional action hit@5 counts 53 witnessed parent rows and
integrates score ties. All three have .0094 conditional hit@1.
The exact-formula null has five witnessed queries and zero
conditional hit@5 in all arms. Catalogue and analogue parents
alone reach 2/204, 1/204 and 0/204 at 64 respectively, with zero
top-25 matches in each arm. These are ordinal issuance scores
over unique exact keys. The real-spectrum arm's paired query
bootstrap reach@64 delta is .0000 [−.0196,.0196] vs structure-only
and +.0049 [−.0147,.0294] vs permuted. Its MRR@25 delta vs the
structure control is +.00177 [−.00014,.00463].

The run misses the 30-query Stage 1 minimum and the spectrum
falsifier. The route audit confirms all 46 known one-step
queries are expressible by this grammar. Best-parent action
ranking leaves only 17 of those in a local 64-action budget,
so improving cross-parent allocation alone under the same
local budget cannot meet the gate. The 611 unordered training
pairs, 72-to-24 median live-peak shift, and inherited parent
retrieval scope delimit this comparison. The older 12/204
discrete-beam figure has its own proposal and ranking policy.
Independent full-chain MRR and W1 C3 insertion remain unmeasured.

CPU job 25178 completed the exact candidate read in 988 wall-s,
1,751 CPU-s and .91 GiB peak anon. It reads the corrected
`scores-clean/score.json`. The six issued arms and paired results
are in `read-clean/`, and the exact action rank diagnostic is in
`localization-audit.json`. The corrected 4% sampled GPU lease
utilization misses the efficiency target.
