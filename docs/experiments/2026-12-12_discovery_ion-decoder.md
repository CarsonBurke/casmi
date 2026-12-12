---
date: 2026-12-12
line: discovery
arm: ion-decoder
status: completed
result: "41180 supplied TRAIN 18,038 RR@25 Duplex .60215→.61326 free (+.01111 [.00612,.01610]), tied .60362. Fixed joint free .79070→.79355 (+.00285 [.00009,.00561])."
topics: inverse, forward-model, training-recipe
code: scripts/discovery/ion_decoder.py
scratch: data/tmp/discovery_ion_decoder_20261212/
---

## 2026-12-12 · Make molecular vectors informative about observed ions

Search for forward reconstruction and dual decoder found no direct precedent. Spectrum reconstruction found [v33](2026-12-11_v33_augment-acquisitions.md). [38467](2026-12-12_discovery_objective-audit.md) attributes 69% of wrong-logit gradient to undrawn unmeasured alternatives. [40887](2026-12-12_discovery_retrieval-amplitude.md) fits sampled negatives almost perfectly by the final step. [41089](2026-12-12_discovery_ion-depth.md) did not improve standalone by adding an observed trajectory. The synthetic route in [decoder custody](2026-12-11_posterior_decoder-custody.md) has overlaps under the current protocol. Use only measured FIT to identify a [forward constraint](../ideas/inverse-ion-duality.md).

Keep 40887 Duplex exactly, add a proper scoring term for the distribution of native amplitudes on retained fine fragment and loss bins pooled together. Target mass is proportional to the original nonnegative weight and excludes all metadata, nominal and precursor channels. Predict a log density ratio to the FIT marginal, scaled dot product of the normalized learned molecule embedding with either a free dictionary or the compressed branch's ion embedding. Use 50 times the inner product to start at logit SD 2, compare one unit of cross entropy against the original four loss terms. Decoder sees undropped observed targets. Both arms retain exactly the 40887 inference equation. Anticipate shared embedding can regularize unseen structure scores, or spurious correlated peaks can make it favor corpus frequencies. No simulated data.

Follow 40887 and 41089 signed TRAIN 70,902 FIT, 24 passes × 70 updates, same exposures and grade. Freeze both tapes on all 88,171,434 positions before answers. Include 446 misses in 18,038 supplied RR@25 primary. Report first and recall@128, 5,003 overlap and complement, fixed 39981 repricing and simultaneous three contrasts via 4,096 family draws. Predict .608 free and .615 tied vs .60215 Duplex standalone, .793/.797 vs .79070 joint. No protected roles. Does not measure raw deployment.

Cost using 41055–89. Fixture and plan cpujob 2 CPUs 3 GiB 27s each, .002 CPU-h .9 GiB RSS vs .45 imports. Profile real 140 updates/arm via gpuscope 2 CPUs 5 GiB host 27 GiB device 39s, .006 CPU-h 19 GPU-s vs 7s replay plus full fine head (~100 GFLOP forward per step and its gradients), 3.2 GiB RSS vs 1.7 anon. Full estimate 96–125 GPU-s .037 CPU-h 4.5 GiB RSS vs 75s base replay + ~10s dense decoder and 1.83 GB publication. Revise from profile. Issue 2 CPUs 5 GiB host 10 GiB device profile/full 25/101s, .004/.019 CPU-h 10/61 GPU-s vs 5/29s measured uncontended, 3.1 GiB RSS vs 1.5 anon. Judge cpujob 2 CPUs 4 GiB 32s .004 CPU-h 1.8 GiB RSS vs 8s/.88 anon.

### 2026-12-12 · 41107/08/13

Both CPU fixtures passed including dense loss and gradient parity for empty and inactive rows. --pin b857d177c60e4fa52719c65c464b05a25aedb4f2a6a4964ceb13acc373ba0cc5 --sources 7f74b02aefe375c80ccc69175d7e50877bc4f99a5d61ce2a74dde1a2dd67f2b7. Real profile 14.85s, 15.46 CPU-s 2.80 GiB RSS 1.65 anon, 16.20 allocated / 23.10 reserved device. Second-pass 70 updates 1.798s free and 1.899s tied vs ~1.5s Duplex. Added 4–6ms per step includes ~310 GFLOP and ~2 GB softmax/gather/backward traffic plus optimizer or strided gradient. Project 88.7s replay plus 12s assembly, .031 CPU-h 3.7 GiB worker RSS (both decoder heads discarded). Allow 137s under sharing, 6 GiB host 25 GiB VRAM.

### 2026-12-12 · 41118/54/60/80

[Fit](../../data/tmp/discovery_ion_decoder_20261212/fit/fit.json) c71d6c48eef3817af3f32a3e897ae2ba31bb59d7e34ca398831d26aab57a78b0. 44.45/45.66s replay, 96.83s worker, 97.25 CPU-s, 3.41 GiB RSS 3.31 anon. Expanded NLL .01654/.02140 and ion cross entropy 5.710/5.816. Release profile 6.82 CPU-s 2.80 GiB RSS 1.35 anon, 5.56 GiB device reserved. [Issue](../../data/tmp/discovery_ion_decoder_20261212/issue/scores.json) e9a4bd12d24ea66f555eb07c95fc9f7cc57047067f4fcecba78839af32da603d, 30.05s including 4.73s reads, 35.84 CPU-s 2.80 GiB RSS 1.32 anon. [Judge](../../data/tmp/discovery_ion_decoder_20261212/grade.json) d76448328665efa0084d8b642f52a820a1fbb89f11d221e7d9b11b0611dae546 10.18 CPU-s 1.58 GiB RSS .97 anon.

|Arm|RR@25|First|Recall@128|Fixed joint|5,003 contacts RR|13,035 clear RR|Close RR|
|---|---:|---:|---:|---:|---:|---:|---:|
|Duplex|.60215|.48373|.93569|.79070|.65701|.58109|.50913|
|Free|.61326|.49443|.93907|.79355|.66608|.59298|.52283|
|Tied|.60362|.48273|.93835|.78999|.65731|.58302|.51261|

Tied minus free −.00963 [−.01419,−.00508], joint −.00356 [−.00616,−.00096]. The forecast got the sign of this contrast wrong. The generative target is native amplitude, and the compressed input weights are optimized for a different distribution and coordinate frame. Free improves held ranking despite worse final sampled loss than 40887. The closer measured rivals also benefit, but no inference yet about ranking generated answers, live raw support or deployment.
