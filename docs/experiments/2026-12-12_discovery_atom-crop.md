---
date: 2026-12-12
line: discovery
arm: atom-crop
status: completed
result: "41348, 41353, 41355. Strict scan interval training internal .64953 NLL 1.81952. Historical .23954, prospective .48582. W1 joint .25 −.00439 [−.01234,.00356]."
topics: inverse, architecture, instrument-shift
code: scripts/discovery/atom_crop.py
scratch: data/tmp/discovery_atom_crop_20261212/
---

## 2026-12-12: atom-crop (discovery)

Records find scan dropout and acquisition dropout located [SpecUni](2026-12-07_specuni_v35-unfrozen-xattn.md) shared CE-drop. [41206](2026-12-12_discovery_atom-measurement.md) observed 20,663/424,020 missing FIT energies vs 401/2053 historical and 1,702/8,369 prospective. A measurement tied to a single molecule can present as a long series of controlled scans or one unknown exposure. Preventing reliance on that distinction should help transfer.

[41306](2026-12-12_discovery_atom-race.md) control, matched model and regime. Hide the entire owner CE tuple independently at .35 probability. For half of owner presentations restrict measurement inputs to a random cyclic interval containing one or two scans, sampling the same 128 quadrature points from the corresponding original mass strata. Preserve full spectrum decoder targets and all validation and issue observations. Predict .63 internal, history .25, prospective .49, .36 W1 member-only. Predict historical and prospective group-preserved .25 +.006/+.011 and W1 −.002. Same grade and promotion rules as [atom menu](2026-12-12_discovery_atom-menu.md) and 41306.

Fixtures .002 CPU-h 2G two CPUs 22s, .6 GiB RSS vs .45 imports. Train 11,616 steps ~108 GPU-s, .031 CPU-h, 2.7 GiB RSS 1.85 anon vs 26s dense + 5s loading. Additional work ~16k integer addresses per step. 4G host 11 GiB device two CPUs 145s alone, 240s under measured 2.1× contention. Issue as 41314, 9 GPU-s .003 CPU-h host 4G 2.5 GiB RSS vs 1.6 GiB anon + 4s fixed staging, 5 GiB device 22s. Grade two CPUs 4G 36s .006 CPU-h 2 GiB RSS vs .93 GiB anon plus mapped data.

### 2026-12-12 · Crop precision

41324 passed two fixtures on powers of two and CE masking. Independent review found a boundary approximation for uneven scan counts in 41325. The quantile is rounded to its containing precomputed stratum, whose midpoint can be in a neighbor. With three scans, start 0, width 1, last quantile 1023 maps to midpoint 341.5 of 1024 and hence scan 1. On the 61,952 training scan counts the expected outside fraction is .03453% of tokens or 4.074% of training presentations with at least one such token. All tokens refer to authentic scans of the same owner. Interpret this as approximate cropping. For exact crops clamp source addresses to the selected interval of midpoint indices before wrapping. Leave the active signed implementation unchanged.

### 2026-12-12 · Approximate crop and corrected arm

41325 e24 .64897 internal, NLL 1.84622, 180.27s alongside another fit, 2.59 GiB RSS and 1.86 anon. [41343/44](../../data/tmp/discovery_atom_menu_20261212/crop/grade.json) joint historical .24598, prospective .49230, W1 .06721, .35828 conditional among members. At .25 historical −.00102 [−.01156,.00952], prospective +.00855 [.00044,.01667], W1 −.00316 [−.00930,.00298]. NLL still worse on W1 than global. No promotion.

Run the exact interval version with all other settings fixed to resolve the outside-token defect. Estimate change under .01 raw RR in each exposure, no claim that floating training paths remain matched. Fixtures include every start for uneven scan counts and all eight views. Same fit, fixture, release and grade costs. Added scalar integer operations per owner for midpoint bounds.

### 2026-12-12 · Strict crop

41347 tests every cyclic start for n=1…64 and both widths over all eight views. 41348 selected epoch 24, RR .64953, NLL 1.81952 vs [41306](2026-12-12_discovery_atom-race.md) .65065 and 1.97311. 105.77s, 106.78 CPU-s, 1.92 GiB anon, 8.24 reserved. [41353/55](../../data/tmp/discovery_atom_menu_20261212/strict/grade.json) joint .23954 history, .48582 prospective, .06439 W1, .34309 member conditional. Raw NLL 4.3623/2.5080/6.3704 vs 5.4270/2.9692/7.2496. At .25 history +.00075 [−.01069,.01218], prospective +.00696 [−.00109,.01500], W1 −.00439 [−.01234,.00356]. Use strict bounds for further work. No promotion.
