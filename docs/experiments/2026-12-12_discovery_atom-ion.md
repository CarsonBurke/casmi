---
date: 2026-12-12
line: discovery
arm: atom-ion
status: completed
result: "41275, 41283, 41285. Joint vs ion +.01372 [−.00048,.02792] history and +.00572 [−.00626,.01769] prospective. Joint .25 on W1 −.00436 [−.01107,.00235]."
topics: architecture, inverse, forward-model, neural-ranker
code: src/casmi/inverse/atom_ion.py
scratch: data/tmp/discovery_atom_ion_20261212/
---

## 2026-12-12 · Which atoms explain an acquisition?

Records search atom pretraining and masked atom found [the October joint model](2026-10-03_legacy_plan-one-shared-inverse-forward-model.md), which trailed separate forward and inverse. [40905](2026-12-12_discovery_peak-graph-competition.md) fed one pooled site vector per drawing plus log marks, gained .00046 history and .00373 prospectively. [41180](2026-12-12_discovery_ion-decoder.md) showed that independently decoding ion weights improves indexable molecular directions even without any serving-time change. [41105 and 41183](2026-12-12_discovery_v13-scalar-audit.md) locate robust relative improvement in peak readout against actual opponents. [40958](2026-12-12_discovery_biosynthesis-positions.md) found strong synthetic attachment accuracy and poor transfer to competing live isomers. These motivate a [joint atom and ion model](../ideas/atom-ion-foundation.md) with direct measurement supervision, individual atoms throughout the comparison, and real competing graphs.

Only 39785 FIT supplies training comparisons. Use 61,952 reached training owners, 4,008 internal reached checks by published family split with missing checks retained separately. OOF candidate selection can depend indirectly on other families, so internal scores are development. Seal all prediction axes before external grades. Use exposed 40569/70 raw 845 and 1,438 plus W1 v13 archived positions, keeping exposure and original weighted denominator explicit. No access to protected roles. Design, symmetric controls, predictions and costs below before jobs.

### 2026-12-12 · Context training design

Train the spectrum and graph from scratch. Approximate the full observation with 128 samples from a depth-stratified quadrature over the actual per-scan fragment distribution. Equal scan mass, sublinear peak weight, attenuate intact precursors. Eight interleaved views per owner. Retain actual peak pairs, losses, abundance, charge state and CE. Generate the quadrature addresses in a single pass over [the measurement release](../../scripts/discovery/atom_measurement_release.py) with no target or graph access. Estimate ≤.003 CPU-h projection and 1.4 GiB RSS vs one read of 880 MB and 73M indices in bounded chunks. Include the fitting addresses in the training budget.

Learn a graph score alone, a global graph–spectrum match and an ion-by-atom compatibility, reporting atom, ion and joint as cumulative logits. Apply context mixing over chemical bonds and spectral self-attention. Fit actual alternatives in 39785, holding out internal families. Require the molecule code to predict the distribution of native fragment and loss coordinates [as in 41180](2026-12-12_discovery_ion-decoder.md) on reached positives. Include reciprocal in-batch classification so that acquisition-specific chemistry must agree with a particular molecule. No candidate numbers, outcome indicators or archive ranks as model inputs. Unavailable graph drawings are explicit in the receipt.

Predictions before first real training. Within supplied FIT internal 4,008 reached expect atom .25, ion .56, joint .64 RR@25. Expect joint above ion by +.016 on exposed 845 DB and +.020 on 1,438 raw DB, and at fixed .25 addition within formula and source at preserved log mass +.006 over v13 W1. Standalone RR@25 primary, all candidates scored. Composite diagnostic .25 and 1 per arm, original formula and member/hypothesis evidence, unknown graphs preserved in combination and separately report matched coverage. Exposed archive includes supervised upstream overlap, W1 historical labels participated in v13. No blind interpretation. Require joint improvement on exposed history plus prospective for further deployment effort. Check cell heterogeneity, source membership and paired family intervals. Publication through atom_menu_issue before atom_menu_grade.

Initial fixtures CPUjob 2 CPUs 3G 30s .002 CPU-h .8 GiB RSS vs ~.45 imports. Profile real FIT after storage and model shapes established. Aim for 192 or 256 wide, 128–256 owners × 8 decisions, 48 atoms per graph typically. At 62k × 8 × 32 atoms and 62k × 128 peaks, 24M token instances/pass × 6 × ~1.5M parameter uses per token is 216 TFLOP/pass, ~1.1s dense-only at 200 TFLOP/s. Measure utilization, input representation and attention before setting training cost.

### 2026-12-12 · Real-path timing design

41226 two fixtures passed, 4.03s pytest, .51 GiB anon. Train on B128 × 8 alternatives from 61,952. First draw three best 39785 OOF nonanswers then sample four more without replacement with same-formula preference exp(1.5). Mask unfilled slots. Classification weights .25 structural, .5 global, 1 local plus 1 each reciprocal minibatch identification and molecular decoder CE. Train 24 shuffled passes with AdamW at .0006 peak, .025 decay, warmup and cosine decay. Select minimum internal full-list joint NLL on one fixed quadrature view at epochs 1,2,4,6,8,12,16,20,24. The decoder background sees only the 61,952. Training includes neither a separate masked-atom task nor a pretrained initialization. Test a separate masked prior after identifying information constraints here.

Profile first 64 batches plus at least one instance of every actual width and 80 held owners spanning both size extremes. Same signed releases. Project cold startup 9–16s (Numba, ~3GB hashing, transfer, indexing) and 2–5s replay inclusive of graph captures, .007 CPU-h 21 GPU-s 3.5 GiB RSS vs 6s imports and native reads / 1.7 GiB anon and ~.3s ideal dense replay. Device ~2.5 GiB data and ~5–12 GiB activations plus graph pools, request 19 GiB device, 6G host, 2 CPUs, 42s. Reprofile after kernel improvements before training.

### 2026-12-12 · 41242 profile and kernel correction

Cold 7.30s, 16,479,493 parameters, median B128 10.46/12.73ms at L24/32. Observed 306/166/11/1 batches L24/32/48/96, one warmup on the largest two. Process 11.70 CPU-s 3.00 GiB RSS 1.87 anon, 7.64/10.76 GiB device. [41239/52](2026-12-12_discovery_atom-context-store.md) verified the FP32 fused site partition and sparse typed edge projection. Use these and report canonical expected RR using relative tie tolerance. Initial internal timing used best rank in a tie and has no grade. Same profile, expect cold compilation of four new width signatures, allow 57s with 5 GiB host 15 GiB VRAM. Estimate 18 GPU-s, .006 CPU-h vs 7s data load and subsecond warm replay.

### 2026-12-12 · 41257/58 kernel census

Fixtures pass. L24 median 10.46→9.35ms after fused local reduction and typed adjacency. Collect four warmed L24 real graph replays on a profiler-only instance. 5 GiB host, 15 GiB device, 2 CPU, 36s. Predict .005 CPU-h, 14 GPU-s and 3 GiB RSS vs 5.3s load and ~2 GiB anon plus a graph per observed width.

### 2026-12-12 · 41260 normalization choice

Warmed 9.56ms/update. LayerNorm scale and offset gradient 1.46ms, forward .51ms and input gradient .44ms, copy and conversion kernels at least 1.21ms. Use non-affine normalization with FP32 reduction and activations retained at input precision, matching the bias-free linear maps. This changes model parameterization before training. Expect ~7ms median after this change. Recheck the same 64-step profile with 14 GiB device 5 GiB host 2 CPUs 32s, .005 CPU-h 13 GPU-s and 2.6 GiB RSS vs 5.3s loading and 1.8 GiB anon.

### 2026-12-12 · 41266/67 full fit decision

Two fixtures pass. Real replay medians 7.06/8.07ms for 24/32 sites, 2.50 GiB process RSS, 1.77 anon, 8.22 GiB reserved. Include 41265/73 verified deterministic atom lookup (expected ~.2ms per update savings). Full 11,616 steps at measured widths ~87s plus 9 × 1.83s full validations, ~8s cold load and capture. Forecast 115 GPU-s, .034 CPU-h and 3.1 GiB RSS with ~1.8 GiB anon and mapped input. Arithmetic floor ~26s dense + ~5s loading excluding attention, optimizer, irregular operations and validation. 5G host 14G device 2 CPUs 171s with compilation variance.

### 2026-12-12 · Issuance profile

Encode each scan group at eight fixed views once, reuse across historical menus. Score one molecule per position and average logits. Time up to four chunks of at most 2,048 graphs per length bucket per role with no prediction output, plus all data loading and view encoding. Predict 13 GPU-s and .005 CPU-h, 3 GiB RSS vs ~5s fixed load, ~1.5 GiB anon and subsecond ideal dense compute. Allow cold compilations, 6G host and 10 GiB device, 2 CPUs 36s.

### 2026-12-12 · 41275 fit and 41282 profile

41275 selected epoch 20 joint NLL 2.42365. RR .07708/.51312/.51068 on 4,008 reached. Epoch 24 .07572/.51678/.51322 and global/joint NLL 2.33025/2.47577. Local scores worsen held calibration as training continues. 104.48s elapsed, 105.51 CPU-s, 2.56 GiB RSS, 1.76 anon and 8.18 GiB VRAM reserved. 41281 grouping fixture passed. 41282 cold 5.76s, 2.33 GiB RSS, 1.57 anon. Warm 19.24ms/8192 at 24, 21.45ms/4096 at 64. Full issue projects 2.4s GPU work plus 4s staging and ~2s launch, .003 CPU-h 9 GPU-s 2.5 GiB RSS vs 1.57 GiB anon plus mapped rows. Allow new tail shapes. 4G host 8 GiB GPU 2 CPUs 23s.

### 2026-12-12 · 41283 and 41285 interpretation

41283 sealed 5955f0fc854492ec9c43d381d4605a9f38f5709f36c33f35885756fd09de2ad9, 6.64s, 7.61 CPU-s, 2.33 GiB RSS, 1.56 anon, 2.06 reserved. [41285 independent comparison](2026-12-12_discovery_atom-menu.md). Historical .16652→.18024, prospective .37915→.38486. At .25 with group mass preserved, historical −.00213, prospective +.00612 [.00020,.01205], W1 −.00436. Joint calibration worse than ion on all three. W1 raw .04296. On 571 reached member answers, limiting to member alternatives moves .03858 to .28313. The graph never saw generated alternatives in training. Even among members it misses the incumbent by a wide margin. No deployment. Independent review found no gradient or alignment defect. The local term operates on four averages of soft site matches with peak weights independent of each candidate, so this test cannot assess the learnability of joint site assignment.
