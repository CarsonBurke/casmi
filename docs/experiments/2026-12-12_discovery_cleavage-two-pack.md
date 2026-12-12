---
date: 2026-12-12
line: discovery
arm: cleavage-two-pack
status: running
result: unknown
topics: inverse, architecture, speed
code: src/casmi/inverse/cleavage_two_pack.py, src/casmi/inverse/cleavage_two_features.py
---

## 2026-12-12 · Joint incidence of one and two boundary measurements

Records searches for two-cut, cleavage-reader and ion-two-cut found [38852](2026-12-12_discovery_cleavage-reader.md), .70374 vs .59111 transfer with most rescues on different peak supports, [the K2 representation](2026-12-12_discovery_ion-two-cut.md), and [38696](2026-12-12_discovery_ion-bridge.md). Preserve both incoming K1 bond links for the central product of a bridge pair. Include the two physical directions of each ring interval and the theoretical K2 exposure per molecule. Network inputs should not leak the arbitrary orientation of ring prefix coordinates. Test every orientation against exact neutral product and complementary inventory arithmetic. Preserve the full hydrogen budget of ±6. No answers, grading or fitting.

CPU fixtures via cpujob 2 workers 4 GiB 55s, .003 CPU-h and .8 GiB RSS vs .45 GiB imports and tiny synthetic rows. Subject to lead confirmation, compare bit-identical CPU and GPU packed tensors on nonadjacent repeated owner ids and over-capacity schedules, and explicit torch vs BF16 fused feature transforms. Priority 2 GPU parity and graph replay with 3 GiB host, 3 GiB device, 2 CPUs and 55s including cold Triton compilation. Predict .005 CPU-h and 7–20 GPU-s vs 3 GPU-s initialization plus compilation and <1ms synthetic workloads; 1.5 GiB host and 1 GiB VRAM vs ~.8 GiB Torch/native launch. Profile the signed real operator after the K2 projections exist. Estimate traffic ~64 bytes per ring and ~230 bytes per event after avoiding materialization of every theoretical pair. No target-dependent selection.

### 2026-12-12 · Directions and empty data

38981 exposed zero strides on the NumPy empty hit shape in the torch marks oracle. Short-circuit the empty shape. 38983 passed all seven CPU checks. 38988 exposed the same stride issue in the preexisting K1 GPU upload on a synthetic database with zero K1 events. The unchanged signed K1 datasets always have events. Make the K2 upload handle empty NumPy rows and use one K1 event in this fixture. 38989 passed the updated seven CPU cases (0.34 GB anonymous, 2 s). 38990 and 38995 exposed a scalar tensor allocation mistake and Triton loop type conflict. 38998 passed CUDA replay and independent gathered CPU bytes and feature parity after both fixes (peak 484 MB anonymous, 558 MB resident, 698 MB device, 4.10 s pytest). All launches stayed in the original aggregate test budget.

Profile on the 845 exposed historical owners in the signed K2 tape, 4,963,930 events. No targets, measurements only. Expect <0.4 ms median K2 pack + roots + sides + marks per 32 owners. The minimum traffic for about 185k events includes ~24 MB features, 5 MB packed events and links, 2 MB roots and 2 MB static event words, ~.02 ms if saturating HBM. Compare packed bytes against the independent CPU gather and BF16 feature channels against the K1-compatible torch expressions. Predict zero crossed pairs or padding leaks and ≤1 BF16 step disagreements except near zero calibrated residuals. Approved priority 2 GPU through mlq and gpuscope, 2 CPUs, 3 GiB host, 3 GiB device, 55 s cap. Estimate .004 CPU-h, 11 GPU-s incl opening and native launch, 1.5 GiB RSS, 1.7 GiB device vs .001 CPU-h imports + authenticated arrays, 3 GPU-s setup, ~.9 GiB host and .8 GiB device unavoidable runtime, mappings, static store and oracle buffers.
