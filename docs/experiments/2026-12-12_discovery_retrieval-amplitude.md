---
date: 2026-12-12
line: discovery
arm: retrieval-amplitude
status: completed
result: "40887 TRAIN 18,038 supplied RR@25 .57697→.60215 (+.02517 [.01964,.03071]), unchanged 39981 physical menus .78454→.79070 (+.00616 [.00286,.00946]). Broad .57414."
topics: inverse, architecture, neural-ranker, training-recipe
code: scripts/discovery/retrieval_amplitude.py
scratch: data/tmp/discovery_retrieval_amplitude_20261212/
---

## 2026-12-12 · Which weak ions should survive global pooling?

Records find 2,048 spectral identified [38364](2026-12-12_discovery_capacity.md). The spectral width improvement on double decisions and the structure width gain on overall RR were never combined without changing the objective and observation too. Search intensity exponent, dual intensity and power transform found older forward model experiments but no matched test here. [40817/21](2026-12-12_discovery_retrieval-subspaces.md) found random structural masking hurt exact rankings and the effect narrowed on fixed menus. Test [the bandwidth of the inverse](../ideas/inverse-query-rank.md) on the spectrum side instead.

Two independent trials, the 38350 architecture with spectral width doubled to 2,048 and unchanged 1,024 learned molecular width. Broad uses original pooled channels. Duplex divides the input map equally across native amplitude and square root of pooled amplitude renormalized to the native row norm. Apply one common dropout mask across views. This allows the residual network to read relative magnitude alongside weak co-occurrences without treating a trace signal as confidently present. It may amplify noise. Keep all coordinates, including metadata, no new peak or structure store. Same signed 70,902 FIT role, 1,680 updates, 24 passes and all rotated negatives as 38350.

Predict broad .581 and duplex .591 vs Structure .576972 on 18,038 TRAIN development queries with supplied formula. Predict .786 and .789 vs .78454 with 39981 fixed geodesic_joint physical logits and only the fitted native term replaced, as [40821](2026-12-12_discovery_retrieval-subspaces.md). Use identical 128 slots for this diagnostic. Keep 446 misses at zero and 5,003 negative contacts, report complement. Freeze ordered scores on all 88,171,434 positions before grade. Report all three pair contrasts with 4,096 family-clustered maximum absolute standardized intervals per metric, standalone RR@25 primary, first and recall@128 secondary. Do not infer a fresh policy from fixed menus.

Costs from 38350, 40790, 40793 and 40809. Fixture and plan cpujob 2 CPUs 3 GiB 27s each .002 CPU-h, .9 GiB RSS vs ~2s/.4 GiB imports. Real training profile two full passes without publication 2 CPUs 4 GiB host 26 GiB device 37s. Base 6s upload plus ~6s replay, 1.4 GiB anonymous minimum, expect 15–23 GPU-s .007 CPU-h 2.9 GiB RSS, 23 GiB reserved. Full 68–98 GPU-s .028 CPU-h, ~4 GiB RSS vs 65s replay + 1.6 GB unique weights, revise from profile. Issue shared candidate path as 40809, extra .8 GB weights. Profile and full via gpuscope 2 CPUs 5 GiB host 10 GiB device, 23s/61s, 6–13 / 35–49 GPU-s, .004/.014 CPU-h, ~2.9 GiB RSS vs 5s/30s plus 1.8 GiB. Grade and direct transfer via cpujob 2 CPUs 4 GiB 36s, .004 CPU-h and ~2 GiB RSS vs ~6s/.75 GiB anonymous, frozen support.

### 2026-12-12 · 40842 / 40844 / 40849

Physical plan d4b8ffbc825a1a67896688103780977414351d2d9e53e4ecb4b49443b8fde726 and source a7ec116b860cbe649b3e31752f0e7c98492f4576cdeaaefa2f90bf8737c9f763. Both [fixture tests](../../tests/test_discovery_retrieval_amplitude.py) passed, including independent projection and derivative. Real profile 15.26s, 15.04 CPU-s, 2.69 GiB RSS and 1.89 GiB sampled anon. 202,415,104 parameters each, broad and duplex replay 1.419/1.499s per 70 steps. Device allocated 15.72 and reserved 21.93 GiB. Project full 70.05s replay plus setup, checkpoint and controller 12–20s. Allow 118s accounting for 40793 contention and file reads. Expect .026 CPU-h 4.2 GiB worker RSS and ~3.8 GiB sampled anonymous including 1.51 GiB weights. Use 6 GiB host 24 GiB VRAM 2 CPUs.

### 2026-12-12 · 40855 fit / 40868 profile

[Two frozen models](../../data/tmp/discovery_retrieval_amplitude_20261212/fit/fit.json) 16072f627ffdaaa71f1ed8f70ede3a377781256151ce977a7c08a8e20337a8af. 35.05/36.46s training, 78.78s worker, 83.44 CPU-s and 3.44 GiB worker RSS. 3.28 GiB sampled anonymous vs 5.70 GiB with file cache, memory.high reclaimed during the 1.62 GB weight write. Final sampled NLL .02380 broad and .01545 duplex. [Issuer](../../scripts/discovery/retrieval_amplitude_issue.py) three 262,144 regions .430/.425/.386s, 6.44 CPU-s 2.60 GiB mapped RSS and 1.21 GiB sampled anonymous, 5.56 GiB device reserved. Full unchanged prediction, 4 GiB host, 8 GiB VRAM, 2 CPUs and 69s limit allowing for concurrent training during release.

### 2026-12-12 · Shared GPU timing

40874 passed 8.39M of 20.79M rows after ~35s from submission while 40858 shared the card, 522 W/100% utilization. That pace projects 80–90s and exceeds even the original 69s limit. Set this attempt to 105s including the remaining 12.4M-row sweep and 705 MB write. No preference or parallel-run restriction.

### 2026-12-12 · 40874 independent issue and 40887 paired read

[Price tape](../../data/tmp/discovery_retrieval_amplitude_20261212/issue/scores.json) aa7c02c15fbb6b67f544e00a1d675df3165edba3c788c0aef099b862a2437f39. Both treatments at every supplied catalogue position. 64.61s sweep including 4.81s reads, 69.48 CPU-s, 2.61 GiB RSS and 1.22 GiB sampled anonymous. Shared-card sweep was roughly twice 40809's time despite similar reads. [Grade](../../data/tmp/discovery_retrieval_amplitude_20261212/grade.json) f0b0bf59d5268389767cd2ef3c955c7ef6f7fb4e33afec4236c2c91774a6c2b9 via [joint judge](../../scripts/discovery/retrieval_joint_grade.py), 7.32 CPU-s 1.51 GiB RSS/.84 anonymous.

| Model | Native RR@25 | First | Expected recall@128 | Fixed 39981 joint RR@25 |
|---|---:|---:|---:|---:|
| Structure | .576972 | .456204 | .934139 | .784539 |
| Broad | .574135 | .452628 | .933030 | .784883 |
| Duplex | .602147 | .483729 | .935691 | .790701 |

| Paired contrast | Catalogue RR@25, simultaneous 95% | Joint RR@25 on unchanged slots |
|---|---:|---:|
| Broad − Structure | −.00284 [−.00788,.00221] | +.00034 [−.00266,.00334] |
| Duplex − Structure | +.02517 [.01964,.03071] | +.00616 [.00286,.00946] |
| Duplex − Broad | +.02801 [.02291,.03312] | +.00582 [.00268,.00895] |

Duplex minus Structure on 5,003 exposed negatives +.01932 [.00931,.02933], 13,035 complement +.02742 [.02101,.03383]. Close subset 6,343 +.02454 [.01489,.03420] standalone and +.00970 [.00275,.01664] fixed joint. The width contrast alone cannot account for this change. The second pathway increases the influence of weak pooled coordinates, including acquisition context and metadata. It does not establish which channels mattered, whether two powers are better than one, or how much improvement generalizes through raw search. Expected recall uses uniform credit at tolerance ties. Actual selected positions on new menus are not measured. 39981 repricing retains all other terms including native-dependent memory. No reserve or leaderboard claim.
