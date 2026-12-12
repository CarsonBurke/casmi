---
date: 2026-12-12
line: discovery
arm: peak-multiplicity
status: completed
result: "41028/44/45. Independent count-only reader historical .551993 vs .545285 scalar, .557866 directed (counts−directed simultaneous [−.01137,−.00038]). Prospective .758560 vs .757743 and .759461. Retained E180 .907492."
topics: inverse, neural-ranker, architecture, e180, eval-protocol, forward-model
code: scripts/discovery/peak_multiplicity_fit.py, src/casmi/inverse/peak_multiplicity.py
scratch: data/tmp/discovery_peak_multiplicity_20261212/
---

## 2026-12-12 · What can the rate and multiplicity account for?

Records searches for count-only, conditional mark and Duplex found no independently learned control for [40977](2026-12-12_discovery_directed-peak-competition.md). The [Duplex gate](2026-12-12_discovery_duplex-regate.md) can expose different supports under the same physical geometry. Keep [peak competition](../ideas/peak-graph-competition.md) geometry, optimizer, roles, signed 40783 and 40515/16 total scalar prices and grade conventions. Remove the 32 input channels of six-hop directional assignment. Learn only from the frozen scalar, the quantized K1/K2 route counts, frozen physical foreground rates, acquisition tags and peak data. Trigger the same family-internal early stop as 40977. Predict +.009 historical weighted, +.002 prospective, Enveda-180 retained +.001. Compare paired against the directed model as well as the scalar. Require positive simultaneous lower bounds for historical and prospective promotion. No protected or supplemental outcomes.

Expect 4.9s per training pass, 16–40 passes, .056 CPU-h, 3.3 GiB RSS and 5.5 GiB device vs ~1.3s bandwidth floor at 2+ TB per pass plus 5s staging, 1.4 GiB anonymous and 4 GiB device inputs plus activations. Use 4G and 7 GiB, 310s guard. 40969/40977 profiled this path including the extra 7.88 GB branch. Single fixture .002 CPU-h and .7 GiB RSS vs .001 imports and .5 GiB. Reuse 41006/9 costs for first held prices and tie-aware grades, predict 9 GPU-s, .003 CPU-h, 3.2 GiB RSS and 1.3 GiB device for frozen issue vs 7s checks and 1.6 GiB anonymous and .8 GiB device, 4G / 2 GiB 25s. Grade .007 CPU-h, 3.1 GiB RSS vs 16s upstream anchors and 1.3 GiB anonymous, 4G 2 CPUs 45s. Preregister fresh Duplex issues separately when the locks exist.

### 2026-12-12 · Independent control

41025 five fixtures including identical readout at equal weights and zero chemistry. 41028 [training](../../data/tmp/discovery_peak_multiplicity_20261212/train.json) selected epoch 6/15 via the same stop as 40977. 103.51s, 102.80 CPU-s, 3.35 GiB RSS / 1.46 GiB anonymous, 5.06 GiB reserved and shared card mean 470 W. Steps warmed at 8.86s per pass sharing the device and 4.17s when unshared. 41044 [issuance](../../scripts/discovery/peak_multiplicity_issue.py) 5.46 CPU-s, 3.17 GiB RSS / 2.05 GiB anonymous, .54 GiB reserved and one shared sample 182 W. 41045 [grade](../../data/tmp/discovery_peak_multiplicity_20261212/grade.json) 18.57 CPU-s, 2.94 GiB RSS / 1.38 anonymous.

Historical weighted .551993 vs scalar .545285 Δ+.00671 simultaneous [−.00140,+.01482], vs directed .557866 Δ−.00587 [−.01137,−.00038]. Retained historical conditional .775401, v13_C2_np .586139, N-free O≥4 .416823. Prospective .758560 vs scalar .757743 Δ+.00082 [−.00378,+.00542], vs directed .759461 Δ−.00090 [−.00508,+.00328]. Enveda-180 RR .843967 and retained within .907492. Prospective NP examples .765424 and N-free O≥4 .534422. The independent fit loses more historically than first suggested by erasing assignment states at fixed weights. Training dynamics, the number of passes and directional inputs all differ, so the causal mechanism is unresolved. No promotion on this evidence. Next compare [Duplex joint menus](2026-12-12_discovery_peak-duplex.md).
