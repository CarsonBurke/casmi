---
date: 2026-11-12
line: legacy
arm: november-7-18-48-utc-v3-replacement-contrasts-and-queue
status: legacy
result: v3_swap vs full +.0021 [-.0029,+.0070] headline, route-free +.0060 [-.0008,+.0128] (LB lower bound below 0, does not qualify); v3_swap_all (no fwd_readout) -.0136 [-.0312,+.0059]
topics: forward-model, decision-layer-2q
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 7801 at b2b89c7b
---
### November 7, 18:48 UTC: v3 replacement contrasts and queue check-in

Three more five-fold OOF contrasts completed on the same frozen A3 shortlist, expected-tie
RR@25, 78/22 annotation clearing and original full/route-free references. Values below are
arm-minus-reference point deltas with paired 2,000-draw, cell-stratified 90% intervals.

| readout | v3_swap/full | v3_swap/route-free | v3_swap_all/full |
|---|---:|---:|---:|
| headline | +0.002104 [-0.002904, +0.006969] | +0.006012 [-0.000784, +0.012750] | -0.013648 [-0.031239, +0.005916] |
| LB mix | +0.001944 [-0.004332, +0.008134] | +0.005879 [-0.001405, +0.013477] | -0.008935 [-0.031923, +0.017583] |
| np/C1 | +0.012058 [-0.002750, +0.032108] | -0.008953 [-0.033953, +0.006573] | -0.019363 [-0.054376, +0.012595] |
| np/C2 | +0.014224 [+0.002588, +0.031261] | +0.022154 [-0.001023, +0.057976] | -0.003150 [-0.028661, +0.021809] |
| np/C3 | -0.002754 [-0.012036, +0.006334] | -0.008670 [-0.025238, +0.006050] | -0.045198 [-0.070389, -0.021542] |
| pub/C1 | -0.002499 [-0.016500, +0.010200] | +0.005140 [-0.003011, +0.013415] | -0.005747 [-0.027553, +0.015241] |
| pub/C2 | +0.000242 [-0.010431, +0.009688] | +0.007498 [-0.004287, +0.019328] | -0.001879 [-0.039590, +0.043246] |
| pub/C3 | +0.005509 [+0.001519, +0.010230] | +0.015943 [+0.004401, +0.029826] | -0.017230 [-0.028018, -0.007733] |

Full-reference headline/LB remains .594619/.668738; route-free .553608/.647796. Absolute
headline/LB readouts are .596723/.670682 for v3_swap/full, .559621/.653675 route-free, and
.580971/.659803 for v3_swap_all/full. Complete precision, commands, feature/source/reference
hashes and all cells: `data/tmp/refactor_20261106/{v3_swap_full,v3_swap_route_free,v3_swap_all_full}_paired.json`.

Shared command: `uv run python -m casmi.studies.poe --resume --smooth 0.03 --out data/tmp/refactor_20261106`,
with `--extra data/tmp/refactor_20261106/v3_set_only.parquet` and the following exact tag/drops:

| tag | drop prefixes | fit/readout seconds |
|---|---|---:|
| v3_swap_full | fwd_ll fwd_explained | 255.842888 |
| v3_swap_route_free | fwd_ll fwd_explained generated guided edit_kind guided_kind seed_ n_routes | 199.265161 |
| v3_swap_all_full | fwd_ll fwd_explained fwd_readout | 232.324996 |

All three bind PoE source `1431b199720c04ca8ac7aa0769e154731d3d42bcaee9e148c590d1ad117c5f9d`
and the complete-key v3_set_only extra (SHA256
`8ff2fa84de9e0605321c8f51ed38e8f3bcff152c047269edf6c32cd8c326c7b8`). Timers are wrapper
fit/readout elapsed, excluding extra validation, upstream scoring, queue waiting and other
attempts. Different features/host load prevent interpreting these times as a measured Polars
speedup or an architectural inference-speed comparison.

Decision: v3_swap does not qualify because its route-free LB lower bound remains below zero,
despite positive mixture points. It also retains the old v2 readout, so it is not full forward
retirement. Removing that readout in v3_swap_all/full gives negative headline/LB points; C3
cell losses are unadjusted observations, not a general rejection of fragment-set attention.
Its route-free companion is running, so no completed two-protocol interpretation is claimed
for that variant. The already qualified v3_add remains preferred under the frozen ordering.
Selected v3_gate synthesis, all_features interaction, scaled CSLS, and chimera calibration/
heads/ranking are still pending; Phase 2/3 has not started. All intervals remain conditional
and unadjusted for program-level selection and inherited guided-pool dependencies.

Queue snapshot at 18:48 UTC: unpaused, only CASMI `18266` active at priority 0/exclusive1,
with CleanRL `18312` queued at priority 11. There is no CASMI/CleanRL overlap or priority
promotion. The earlier paused snapshot is a historical event; no queue or source setting was
changed by this documentation update.

