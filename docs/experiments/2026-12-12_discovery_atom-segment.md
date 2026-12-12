---
date: 2026-12-12
line: discovery
arm: atom-segment
status: completed
result: "41434 internal .76528, raw history .31939 prospective .58428. Removing ring marks costs .04264 [.02930,.05598] prospective, W1 addition −.00341 [−.01034,.00352]."
topics: inverse, architecture, forward-model
code: src/casmi/inverse/atom_segment.py
scratch: data/tmp/discovery_atom_segment_20261212/
---

## 2026-12-12: atom-segment (discovery)

Records searches two-cut and path-alias found [39205–08](2026-12-12_discovery_path-alias.md) +.02576 supplied and +.02038 historical on a different physical model. [41401](2026-12-12_discovery_atom-endpoint.md) intact attention gets .02676 prospective over preserved counts. Do larger partial components explain more ions when learned in that same model?

Add all connected two-boundary fragments to the three physical heads. A pair of bridges retains only the central connected component. A pair in a cyclic edge class can retain either arc. Charge a two-nat complexity penalty per head relative to the one-cut witness, retain the strongest available assignment at an atom, and otherwise respect the same evidence thresholds. Allow six H shifts in either direction for two cuts as in ion_two_cut. Protect the ungrounded head. Compare the full result to 41394 and drop the additional marks without retraining. Measure K2-only multiplicity control if materially improved. Same 61,952 supervised owners, 4,008 selection, [41399/41401 support](2026-12-12_discovery_atom-endpoint.md). Predict internal RR@25 .753, historical .335, prospective .58, W1 member-only conditional .43. Expect frozen K2 removal to cost .020 prospective. Expect .25 addition historical +.002, prospective +.006 and W1 −.003. Require positive historical and prospective plus no W1 regression for deployment.

Fixtures synthetic covering branched and nested cuts, complementary ring paths and H-shift bounds. CPU 2G 2 CPUs 24s .002 CPU-h .6 GiB RSS vs .45 imports. GPU small fixture 4G host 6 GiB device 2 CPUs 42s including first compile. Predict 13 GPU-s .004 CPU-h 1 GiB RSS vs ~3s import and <.01s compute and .5 GiB anon. Real cost before training.

### 2026-12-12 · Fixtures and cost

41409 device fixture passed, 41410 CPU passed. Profile 64 updates and validation per width where available. Predict 16 GPU-s .005 CPU-h 3.1 GiB RSS vs ~6s setup, ~2 GiB anon plus mappings, ~.7 GiB extra device resident and minimal dense compute 2.2ms/step on common widths plus sparse pair comparison. 4G host, 16 GiB device 2 CPUs 49s allowing cold compile. Intervention columns single, ring, chain always include one-cut evidence, with no pairs, cyclic pairs alone, bridge pairs alone respectively.

### 2026-12-12 · 41427

12.81s, 13.62 CPU-s, 2.78 GiB RSS 2.01 GiB anon, 9.58 device reserved. Warm medians 7.08/8.06 ms at widths 24/32 with 303/169 of 484 batches. Forecast 11616 steps ~112 GPU-s .033 CPU-h, 2.9 GiB RSS vs ~28 dense GPU-s, 6s upload and 2.01 GiB anon. Allow 4G host 13 GiB device 2 CPUs 241s including one concurrent run. Release with controls estimated 14 GPU-s .005 CPU-h 2.7 GiB RSS vs 4s load 1.6 GiB anon. 4G host 7 GiB device 42s. Two readouts .006 CPU-h each at 2.5 GiB RSS vs .95 GiB anon, 4G 2 CPUs 37s each.

### 2026-12-12 · 41434, 41438, 41441 and 41443

At e24 internal .76528 vs .73480, NLL 1.10973 vs 1.28814. 225.26s overlapping retrieval, 221.15 CPU-s 2.75 GiB RSS, 1.96 anon, 9.54 reserved. [Fit](../../data/tmp/discovery_atom_segment_20261212/fit.json) 95626a583011edc5d722accc1685cf32c653ce03029f2571c3c37ec9367a4131. 41438 16.60 CPU-s, primary 031322e79921de5cde5afd31ef4a1d20ff7af9377eadeb44f7e554a64992c82b and controls 4b0716d0167d4d0d0f6eb355b1023f65845a8bc74485db7c678d8bfa6a9b6d80. 20s/.81 GB and 16s/.85 GB anonymous for grades.

| RR@25 | History | Prospective | W1 |
|---|---:|---:|---:|
| Standalone | .31939 | .58428 | .08170 |
| Added .25 | −.00509 [−.01609,.00591] | +.00738 [−.00031,.01507] | −.00341 [−.01034,.00352] |
| Intact − remove rings | +.01956 [.00405,.03508] | +.04264 [.02930,.05598] | +.01609 [.00686,.02533] |
| Intact − remove paired bridges | +.00941 [−.00842,.02724] | +.01382 [.00157,.02608] | −.00467 [−.01374,.00440] |
| Intact − remove both | +.02177 [.00293,.04060] | +.03161 [.01727,.04595] | −.00017 [−.01122,.01089] |

W1 member conditional .42539. Intervals simultaneous within readout and panel. Ring support influences all three standalone results, and prospective addition +.00512 [.00012,.01013] vs chain only. Bridge and ring interventions interact through max support and a nonlinear reader. No direct promotion.

Compare 41434 vs separately trained 41394 with atom_contrasts, 4G 2 CPUs 42s .006 CPU-h 2.5 GiB RSS vs .95 anon. K2 multiplicity test now warranted. Under a uniform random reassignment of the additional marks among sites not already at the head's K1 ceiling, the expected partition equals the sum of all K1 terms plus the unmarked-site partition times the mean K2 factor. Compare intact and this control, both subsets removed to K1 and all marks randomized. Expect ~+.010 prospective over the K2 count control. Same 41438 issue budget but allow additional reductions for 23 GPU-s .007 CPU-h, 4G host 8 GiB device 55s, 2.7 GiB RSS vs .6 GiB model and tables and 1.6 anon. Grade as 41443.

### 2026-12-12 · 41448 and 41454/58

41448 trained K2 vs trained K1 on the same tapes +.01150 [−.01659,.03958], +.02696 [.00903,.04489], −.00122 [−.01465,.01222], simultaneous within each role. 18s .91 GB anon. 41454 reproduced the primary logits bit for bit. [Conditional control](../../data/tmp/discovery_atom_menu_20261212/segment_counts/grade.json) preserved K1 locations and K2 multiplicities among sites with room. Intact minus this expectation +.01624 [.00251,.02997] history, +.01656 [.00544,.02767] prospective, +.00446 [−.00470,.01362] W1. Against all counts +.03818 [.01898,.05738], +.05511 [.04016,.07005], +.01765 [.00586,.02945]. No corresponding .25 effects exclude zero. 41458 20s .88 GB anon. This assigns part of the gain to the location of the new marks on the two raw development products. Direct transfer to the incumbent remains unresolved.
