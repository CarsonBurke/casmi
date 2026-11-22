---
date: 2026-11-20
line: legacy
arm: physics-64-versus-128-peaks-expanded-adaptive-fit
status: legacy
result: pooled judge, 61 readable control lists: cap64 RR@25 .25946 vs cap128 .25790, 128-64 -.00156 [-.01033,+.00662]; no basis to pay for 128 peaks
topics: forward-model, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20255 at b2b89c7b
---
### Physics · 64 versus 128 peaks, expanded adaptive fit

Astra's signed adaptive selection supplied 256/263 physically usable
fit bags, 3,616 drawings and 18,298 views. Exact spelling admitted
254 complete bags (3,588 rows) to both arms. Two unsupported drawings
excluded their entire lists. No signed control formula appeared in
either training source, and no control acquisition appeared in
measured fit. The adaptive control roster was byte-identical to the
first comparison, so both read the existing bank and tokens. This
expands the measured training set on the same controls.

On the same 61 readable lists, cap64 RR@25 was .25946 and cap128 was
.25790 (128−64 −.00156, paired 95% interval [−.01033, +.00662];
7/47/7 wins/ties/losses). Both ranked two truths first. All-64 RR
was .24730/.24581. Neither arm exceeded its first-fit point estimate
on these controls. Cap128 moved far truth-win rates by +.014 for
c2 writes (219 pairs), 0 catalogue (59), +.033 generated (30) and
−.009 c5 writes (114). The far c2 sign changed from the smaller fit.
The larger measured read still gives no basis to pay for 128 in this
pooled head. Full .510 ranking and leaderboard transfer are unmeasured.

The adaptive bank reused 9,060 views under identical raw scan file
stamps, physical m/z coordinates and fragment-store generations. It
matched 9,238 remaining views and serialized 5.843M edges. This took
7.13 CPU-s and .402 GiB scope anon. Process RSS was 1.000 GiB versus
.90 forecast, while scoped file pages at the anon peak were .558 GiB.
The initial reuse attempt stopped before writing after comparing
serialized stamp lists to live tuples. Normalizing the comparison
fixed it. Exact spelling used .513 CPU-s/.077 GiB anon. The fit price
was 51.31M total paired edge visits as an upper bound. Fit and
scoring used 95.04 CPU-s (.02640 CPU-h), .764 GiB anon and 1.538 GiB
RSS, with zero GPU. CPU time exceeded the 79 s forecast by 16 s.
The measured-stage timings were 19.29 and 27.28 wall seconds for 64
and 128, respectively. The fit receipt does not isolate the overrun
between sparse gather, list attention and optimizer work. RR and
origin reads used .227 CPU-s combined. The final binding check
verified signed scan order and all 18,298 bank links in .036 CPU-s.
[Bank receipt](data/tmp/physics_20261119/peak_cap_fit256/bank/build.json) ·
[Fit receipt](data/tmp/physics_20261119/peak_cap_fit256/fit_cpu/usage.json) ·
[Paired ranks](data/tmp/physics_20261119/peak_cap_fit256/control_read/control_rr.json) ·
[Origin × Tanimoto](data/tmp/physics_20261119/peak_cap_fit256/bands/origin_bands.tsv).

