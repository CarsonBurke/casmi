---
date: 2026-11-26
line: path-ion-full
arm: generative
status: completed
result: Full 1.602M-scan v3 passes NP500 perm .0855 but misses W1 clean pairs .6056 vs .7022, W1 disjoint fusion .5737 vs .5852, H1 heavy .0297 and NP500 fusion .6346.
topics: forward-model, architecture, eval-protocol, shortcut-leakage, training-recipe
code: scripts/path_ion_full/train.py
scratch: data/tmp/path_ion_full_20261126
---

## 2026-11-26 · Full measured corpus generative PathIon

V2 closed some of the W1 pair gap but improved little
on heavy full slates. Test broad measured supervision
with its guarded physical FiLM route law and fresh
weights, with no rank gradient. Learn the normalized
mass allocation and scan-only null through measured
positive log likelihood. Keep the entire allowed
charged-ion partition, including items without a match.
Start from fresh weights and normalize over the full
legal item distribution. Keep acquisition conditioning
and the optimizer schedule fixed before held scoring.
Keep the native monoisotopic windows and the same
sqrt-intensity scoring convention as v2. The primary
read serves the generative likelihood directly. Hold
the optional slate calibration for a separately
qualified decision after the primary read.

**Admission.** Audit all 1,601,698 putatively eligible
V4 positive scans and their owner/drawing ordinals
against the full 3,406 W1/NP500/H1 truth-key list,
registered series and processed acquisition-copy
embargo. Reconcile the source-pure donor subpopulation,
the realized V4 MLE archive, and the v2 likelihood and
ranking doses. Count heavy (≥550 Da), sodium and
chloride by distinct physical scan. Stage a cover-once
epoch in stable physical order within each batch and
interleave batch order for training. Verify equality
of the actual admitted physical scan set with the tape
and charge every accepted scan once per complete pass.

**Prediction.** Coverage of the pure positive spectrum
corpus will improve W1 pairs and NP500 standalone over
v2. Heavy close-isomer ranking may still require
orthogonal route and comparative evidence. Gate
clean W1 pairs on archived Fwd-v2 .7022, issued W1
disjoint K128 fusion on .585196 full_2q, H1 heavy
on a matched archival Fwd-v2 score and report the
requested .167 reference separately if it describes
another scope. Report Na and Cl pairs and all H1
issued MRR. Require NP500 K128 .64 and positive lift
with the preregistered fixed v9+.5z read, documenting
standalone .64 attainment separately. Keep independent
NP500 true/permuted K64 physical nominations and
table_perm ≤.10. Any retrospective held-family
fusion fits are confined to the original W1 folds.

**CPU admission forecast.** Audit a single pass of
the existing signed corpus/split/role ledgers and V4
plan. Expect .015 CPU-h, minimum .004, 1.6 GiB anon
peak, .6 minimum, 2.75 GiB cap and two CPU slots.
The complete epoch build reuses mapped graph, fragment,
acquisition and count arrays. Expected .18–.70 CPU-h
(floor .12), 3.4 GiB anon peak (floor 1.4) at six
CPU slots and a 5 GiB cap. Use no GPU for either job.
Re-estimate the archive's compressed footprint from
the realized shapes. No graph reconstruction.

**GPU forecast.** Plan five complete shuffled replay
passes, covering the full sealed physical inventory
each pass. Choose the fixed schedule before opening
any held result. At 800–1,500 batches per epoch and
25–55 ms per step expect 100–413 useful GPU-s,
analytic minimum roughly 95 for 8M positive draws
and the graph + fused likelihood adjoints. Cold
compilation forecast 85–145 s. Based on the v2
threaded replay and new positive-only shapes expect
3.3 GiB anon (floor 1.8) and 6.8 GiB VRAM (floor 4.6).
Declare 5G host, 8.5 GiB device, four slots and a
14m30s limit. Measure real warm steps and complete
scan counts inside the fit. Held scorer uses the five
signed native and true/perm lane buffers, with
70–200 useful GPU-s (floor 54), 2.5 GiB host and
4.8 GiB device forecast. Use 4G host, 6 GiB device,
four slots and a six-minute lease. CPU held report
forecast .003 CPU-h, floor .001, 1.5 GiB anon peak,
2.5 GiB cap, two slots.

[V2 dosage and held result](2026-11-26_path-ion-v2_heavy-slate.md) ·
[Exact K128 guard and issued protocol](2026-11-26_path-ion-fit_guarded-slate.md) ·
[V4 positive corpus and actual MLE schedule](2026-11-25_omni-np_v4-two-stage.md)

### Pre-fit admission and realized compute plan

Audit 26935 binds every physical pair in epoch 26931.
There were zero exact-key, series-owner, held-owner,
raw-scan or processed-copy veto intersections in the
active measured roster. Retained owner ledger entries
without spectra contribute zero training draws. Source-mixed
owners account for the 10,137 scans between the full
1,601,698 and the source-pure donor view 1,591,561.
The measured corpus has 240,400 active owners, 65,430
heavy scans, 79,821 sodium and 23,984 chloride scans,
including 9,978 heavy sodium and 1,204 heavy chloride.
V2 actually drew 540,208 distinct likelihood positives,
including 23,280 heavy, 2,864 heavy sodium and 522
heavy chloride. The reported 734 heavy draws counted
wide ranking examples in the first 3,000 steps. Omni
V4 MLE A/B reached 1,179,598 distinct scans, including
30,094 heavy. Keep physical breadth and repeat dose
separate. Audit 26935 used 15.565 CPU-s and .835 GiB
anon. Pack 26931 used 25.44 CPU-s and 1.14 GiB anon.

The exact signed epoch has 812 batches and two shapes,
1.014B drawn routes, 459.1M counted edge hits and 111.45M
retained peak observations. Five passes yield 4,060
updates, 8,008,490 physical scan draws and 5.070B
route draws. The realized minimum is about 95 GPU-s.
At the registered 25–55 ms warm estimate this is
102–224 GPU-s, plus cold compile and replay. The
14m30s limit includes warm execution, cold compilation
and variance; the run admits the original memory
forecast. CPU focused tests 26936 use two slots and
a 2.5 GiB cap, forecast .004 CPU-h (floor .002).

The archived Fwd-v2 H1 .166953 is likelihood MRR@25
on all 154 K128 bags. On the
same 49 heavy K128 bags its likelihood was .035808
and readout .050671. Report the requested .167 heavy
hurdle separately from this matched archival test.

### Admission retry, before any optimizer update

26937 exited in its CPU preamble because the opener
compared the source manifest digest with the full
audit binding dictionary. Both seals agreed on the
actual inputs. Match the complete V4 corpus-binding
objects and assert the audited epoch digest as well.
Verify the exact common loader on CPU before retrying
the identical five-pass fit and dependent held read.
26939 preflight forecast .003 CPU-h (floor .001),
1.1 GiB anon, two slots and 2.5 GiB cap.

Preflight 26939 reopened the same signed corpus and
epoch with the production loader. Fit 26940 and held
read 26941 use snapshot `d09e8e91e48c`. The initial
focused suite 26936 passed. Re-run with the added
held report receipt regression in 26942, forecast
.004 CPU-h (floor .002), two slots at 2.5 GiB.

### Completed fit

26940 exited 0 in 256 s process wall, including
248.95 s measured from the first replay through
the fixed EMA write. All five passes executed the
exact 1,601,698 scans, for 8,008,490 draws and 4,060
updates. No native match overflow, unsupported hit,
nonfinite update or draw-count discrepancy occurred.
The first 64 updates took 80.41 s including both
shape compilations. Warm p50/p90 were 40.65/45.67 ms.
Last-window measured NLL was .90513. Observed signal
responsibility was .73673 in that window. This is
the intensity-weighted posterior of a modeled match
in the final training window.

Fit process peak was 2.8 GiB anon and 4.4 GiB VRAM
(3.34 GiB PyTorch allocated, 3.74 reserved). The 8.5
GiB reservation was high. Lease busy was 37%, below
the utilization target. The two cold compilations
consumed most of the first 80.41 s. Warm 64-update
windows took about 2.7 s and include H2D, host launch
and optimizer overhead. An identical fit can declare
5.5 GiB from the measured device peak.

Checkpoint SHA256 `7ad1bb918a7bd5ee2472d7cd2c118ad390eb421f712471132909572c42114166`
at `runs/forward/path-ion-v3-full/ema_fixed.pt`.
The paired right/permuted lane and all issued rankings
use this one endpoint.

### Held result

26941 scored all 464,268 issued drawing rows over
1,750,180 physical candidate/scan instances in 215 s
(1.9 GiB anon, 5.2 GiB device, 46% lease busy).
26943 evaluated the issued rows and fixed pair IDs in
10 s process wall, 5.66 measured CPU-s and 1.30 GiB
Scope anon. Use the exact same frozen endpoint on
every lane. Intervals are paired by family component.

| Gate or diagnostic | PathIon-v3 | Reference |
| --- | ---: | ---: |
| W1 clean pairs, n=1,548 | .60562 | Fwd-v2 .70220 |
| W1 disjoint K128 held-family fusion, n=1,713 | .57368 | full_2q .58520 |
| H1 K128 whole panel, n=154 | .12808 | Fwd-v2 LL .16695 |
| H1 K128 heavy, n=49 | .02969 | Fwd-v2 LL .03581, readout .05067 |
| H1 heavy fixed pairs | 15/40 | Fwd-v2 23/40, E2E v9 9/40 |
| H1 sodium fixed pairs | 10/17 | Fwd-v2 10/17, E2E v9 4/17 |
| H1 chloride fixed pairs | 3/9 | Fwd-v2 4/9, E2E v9 2/9 |
| NP500 K128 standalone | .54484 | target .64000 |
| NP500 fixed E2E v9 fusion | .63463 | E2E v9 .63074, target .64000 |
| NP500 K64 true / table_perm | .54426 / .08545 | perm ceiling .10000 |

The W1 clean pair deficit to Fwd-v2 is -.09658
[-.12501, -.07006], with the same point win rate as
v2 raw likelihood and a paired delta interval
[-.02626, +.02564]. Held-family fusion on W1 loses
-.01151 [-.01623, -.00704] against `full_2q`.
The NP500 fixed fusion adds +.00389 [-.00613, +.01397]
over E2E v9. H1 heavy misses both matched archival
comparators and the requested .167 hurdle.

Relative to v2's **raw likelihood**, v3 standalone
adds +.01632 [+.00613, +.02668] on disjoint W1 and
+.01694 [-.00063, +.03417] on NP500. Compared with the
v2 slate-corrected scores those changes are +.00115
and -.00762. H1 heavy changes -.01176 relative to the
v2 raw likelihood. Exposure breadth and the removal
of slate training changed together. This test rules
out the promotion of the registered five-pass pure
generative recipe. The individual
effects of the larger corpus and the objective change
remain unidentified. With
two issued MRR gates and the W1 pair gate missed,
the primary result stands without an additional
post-hoc slate calibration fit.

Exact inputs and paired outputs are in
`data/tmp/path_ion_full_20261126/report/report.json`.
26942 passed 19 focused tests. Ruff and records checks
passed.
