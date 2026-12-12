---
date: 2026-12-11
line: discovery
arm: rotation-fit
status: completed
result: "38224 and 38232, TRAIN 18,038 supplied formula. Rotating negatives gained .00981 on catalogue and .00979 on paired at fixed steps. Paired .54135 vs .52845 for the original catalogue."
topics: inverse, retrieval-recall, training-recipe, eval-protocol
code: scripts/discovery/rotation_fit.py
scratch: data/tmp/discovery_rotation_fit_20261211/
---

## 2026-12-11 · Expand rival coverage at fixed training work

[38057](2026-12-11_discovery_isomer-fit.md) improved by .02612 with catalogue training rivals. [38114](2026-12-11_discovery_isomer-hard-grade.md) lost with chemical targeting that changed inclusion weights too. [Rotation support](2026-12-11_discovery_rotation-support.md) samples new catalogue rivals for each pass without changing the target, the sample size, population weighting or molecular tower. The [idea](../ideas/rotate-catalogue.md) aims to break dependence on a narrow draw. Test with the original catalogue profile and the best full-panel treatment from [38194](2026-12-11_discovery_round-fit.md), explicitly adaptive on the TRAIN development panel. If the second treatment trails the reference, include it only if the mechanism can still be tested at comparable performance. All inference stays identical to each treatment's reference. Preserve all 446 absent controls, all representative ties and exactly the reference input for each owner.

Prior to observing the 38194 comparison I predict the rotating catalogue .5390 vs .52845 and +.007 on the matched 38194 arm, with higher sampled training loss. This is possible if more realistic rare rivals outweigh the extra variance of the sampled denominator and if most mistakes reflect failure to learn the evidence common to many alternatives. Frequency matching and catalogue-specific biases may also grow. Compare nearest and non-nearest effects. No public or independent estimate.

Profile by replaying two epochs for actual time and memory including rotation upload, address verification and graph capture, without exporting any weights. Original 38191 achieved .55–.605s per epoch. Initial budget 2 CPUs/5G anonymous cap/23G VRAM 40s, expected 8–19 GPU-s, 4 GiB RSS, 2.4 GiB anonymous vs minimum 5s and 1.4 GiB. About 10 GiB of additional packed inputs should be memory mapped and never copied wholesale on CPU. Expect ~4s read at 2.5 GB/s effective. Estimate two complete arms 32–55 GPU-s plus ~.016 CPU-h, ~4 GiB RSS, 3 GiB anonymous. Set post-profile fit budget separately. Unit tests and plan via cpujob 1–2 CPUs/3G, 30s, 2–7 CPU-s, ~1.4 GiB RSS vs 1.7s/.5 GiB imports.

## 2026-12-11 · Choice locked after 38204

Use catalogue and pair with the exact old observations. Of the six, pair reached .531558 and had the highest strict double win count on close pairs, with 129/438 and 49/169 acquisition-matched. Views came very close on all owners at .531349 but gave 114 and 40 respectively. Pair's .003104 advantage over catalogue includes zero under the [simultaneous intervals](2026-12-11_discovery_round-grade.md). Predict rotating pair .53856 as above. Keep both predeclared arms even if their scores disagree. The GPU profile tests integer address validity on every pass and immediately around the signed and unsigned 32-bit byte limits with the true packed store, including the last physical molecule and the zero sentinel. Retain every 1,680-step fit.

## 2026-12-11 · 38217 stream correction

38212 tests passed, 38216 role accepted. 38217 timed out on the first physical stream at 40s, 1.2 GiB anonymous. After 32s the worker had used only eight CPU-s and by second 38 was waiting on a file page with 11.16 GB of storage reads. The upload used mmap and MADV_DONTNEED, which releases mappings but can leave a job charged for file cache. Switched to the same [bounded sequential loader](../../scripts/discovery/refit_model_catalogue.py) as 38199, reading into two preallocated pinned buffers and retiring each completed 128 MiB with POSIX_FADV_DONTNEED. Rebind the loader in the source hash. Test role, remap, address bounds and repeat the same real profile without raising the limit. Prior 38199 achieved 3.79s for 23.95 GB on this path.

## 2026-12-11 · New transport measurement

38219 plan 9026a461cbe690908c1655dbbe7f7dbbfbf381dc3518f36639749a94e8f6c7cd sources d9d0e10e377c62f5b7cbeca2c5fc81ccf49216e59ca38be26ed0fd2f1a53c612. 38220 passed 7/7 checks. Under the original lease settings, 38221 completed the real path profile in 9.228s, 5.015s including setup and upload, with just 1.730s for the 10.622 GB expanded rival store. Peak RSS 2.529 GiB and sampled anonymous 1.430 GiB. GPU allocated 12.966 GiB, reserved 20.674 GiB. The gather exactly reproduced unpacked rows including offsets near the 32-bit limits. Schedule 6be220c5 covered 9,808,756 distinct training alternatives. Warm epoch .587s catalogue with interleaved fixed shapes and .555s pair. Full fit projection 27.4s replay plus controller, hydration and serialization, 34–41s, ~.012 CPU-h, worker RSS ~2.7 GiB and controller plus worker anonymous ~2.4 GiB. Use 4 GiB/24 GiB, 2 CPUs, 53s with cold-read and scheduler variance.

## 2026-12-12 · Matched optimization and independent grade

38224 receipt `00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc`. Both complete fits took 33.15s together in the worker, 1,680 updates each. Scope 35.74 CPU-s, 1.939 GiB sampled anonymous, 2.504 GiB worker and 3.757 GiB controller peak RSS including mapped inputs. Device allocated 12.965 GiB, reserved 20.516 GiB. Coverage went from 2.25M to 48.20M distinct training owner-rival pairs in the same 24 passes. Final sampled losses increased from .01176 to .04030 and .01383 to .05061.

[38232](2026-12-11_discovery_rotation-grade.md) measured catalogue .538268 vs .528454, +.009814 simultaneous 95% [.005512,.014117]. Paired .541350 vs .531558, +.009792 [.005881,.013703]. The two gains look alike. The paired increment on top of rotation remains uncertain. The [exposure check](2026-12-11_discovery_rotation-exposure.md) found most of each gain on outputs never sampled as negatives. Close acquisition matched double wins stayed 46 and 49 of 169. [Transfer to an exposed historical shortlist](2026-12-11_discovery_inverse-live.md) was far below the incumbent. Keep both models as research weights only.
