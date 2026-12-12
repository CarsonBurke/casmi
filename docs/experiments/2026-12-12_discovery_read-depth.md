---
date: 2026-12-12
line: discovery
arm: read-depth
status: completed
result: "38485 TRAIN 18,038, supplied formula. Perfect rereading first 25 tops out at .868001, first 128 at .934139. Smallest fixed depth allowing .90 is 47. A 128-wide reader needs 90.44% of available gain to reach .90."
topics: inverse, retrieval-recall, dev-panels, eval-protocol
code: scripts/discovery/read_depth.py, tests/test_discovery_read_depth.py
---

## 2026-12-12 · Where would joint ion and graph reasoning have to operate?

Search for Structure and shortlist found earlier benchmarks but no depth frontier on the 18,038. [38465](2026-12-12_discovery_prefix-coverage.md) bounds an intervention on interleaving two fixed orders. [38420](2026-12-12_discovery_join-grade.md) records every true placement even beyond the first 25, including a verified Structure control. Ask instead how much credit can be obtained by a perfect posterior over the first d existing indexed candidates under the correct composition. This is an optimistic counterfactual for a computationally expensive conditional reader, and measures how much information the first-stage pruning already destroys.

Commit to depths 2, 5, 10, 25, 32, 64, 128 and 256. Move the true answer to first if present within d, otherwise leave all ranks unchanged. Charge all 446 missing answers zero even for d > 25 (the stored rank for a missing answer is a sentinel). Integrate uniform tie ordering before taking the intervention. Bootstrap net RR against original by family, simultaneous 95% across all depths. Count activation work in candidate-query pairs. Compute minimum depth and minimum fraction of available loss recovered to reach .65, .70 and .90 on this conditional panel. No claim for actual performance, raw search, ability to tell which observations to read or public transfer.

Forecast ceiling .72 at 5, .868 at 25 by definition, .93 at 128. Expect .9 to require a depth of 40–95 under zero regressions, at least .80 of 128-depth available gain. Compute by summing harmonic differences and verified counts, no repeat scoring. Each CPU fixtures and analysis via cpujob 2 CPUs 4 GiB 34s, estimated 2–8 CPU-s (.0023 CPU-h), 1.3 GiB process RSS and .8 GiB anonymous against 2 CPU-s/.45 GiB imports and hashing. Keep no new persistent tape.

### 2026-12-12 · Exact prefix repair bounds

38484 passed eight tests, enumerating exact positions in tie groups, crossing both cutoffs and keeping missing answers unpaid. 38485 confirmed .576972 Structure and .975274 as the catalogue coverage ceiling. Ran `python -m scripts.discovery.read_depth` under the declared cpujob, 1.58 process CPU-s, .898 GiB process RSS and .435 GiB sampled anonymous. No raw inference or grade changes.

| d | Query × candidate calls | First after repair | RR after repair | Net RR [simultaneous 95%] | Fraction needed .65 | .70 | .90 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 36,068 | .592028 | .644884 | +.067912 [.064734, .071091] | — | — | — |
| 5 | 90,115 | .731345 | .745206 | +.168234 [.162820, .173648] | 43.4% | 73.1% | — |
| 10 | 180,014 | .801586 | .805888 | +.228916 [.221651, .236181] | 31.9% | 53.7% | — |
| 25 | 448,443 | .868001 | .868001 | +.291029 [.281265, .300793] | 25.1% | 42.3% | — |
| 32 | 573,102 | .881833 | .881833 | +.304861 [.294393, .315328] | 24.0% | 40.4% | — |
| 64 | 1,138,561 | .912684 | .912684 | +.335712 [.324375, .347049] | 21.8% | 36.6% | 96.2% |
| 128 | 2,249,921 | .934139 | .934139 | +.357167 [.345233, .369101] | 20.4% | 34.4% | 90.4% |
| 256 | 4,400,204 | .950383 | .950383 | +.373410 [.361320, .385501] | 19.6% | 32.9% | 86.5% |

A perfect intervention that reorders just the first d can still receive residual credit down to rank 25. A pipeline that **discards** the remaining candidates is bounded by the first-after-repair column instead. Minimal fixed depths giving room for .65, .70 and .90 under the former convention are 3, 4 and 47. Even the 64-wide oracle has only .01268 slack against .90. These are exact opportunity calculations on the selected population, with family sampling intervals on the eight gains. Fraction needed means net required RR increase divided by perfect repair gain, including all regressions. A useful system targeting .90 must move answers upward before the expensive final comparison or give the reader a way to request new hypotheses.

### 2026-12-12 · Independent check

Direct enumeration of the possible tied positions in the signed counts gives 16,229/18,038 at depth 46 (.899712), and 16,253/18,038 at 47 (.901042). Neither boundary crosses a tied group. The 446 absent answers all carry the excluded sentinel. Simultaneous bands apply only to the eight predeclared gains, so there is no interval estimate for the selected minimum.

Recheck the combined touched test files including the six mechanism audits via cpujob 2 CPUs 5 GiB 80s. 38422 used 34 seconds and 1.46 GiB sampled anonymous before the new fixtures. Expect 36–56 CPU-s (.0156 CPU-h), 2.3 GiB peak process RSS and 1.8 GiB sampled anonymous vs 32s, 1.46 GiB for the prior fixtures and imports. Retain no additional measured data.

### 2026-12-12 · Combined verification

38489 passed all 837 tests on the changed paths in 32.53s pytest, 35s wall. Peak sampled anonymous 1.61 GiB under a 5 GiB cap. Two multi-process isolation fixtures reported >300 MB, archived v13 fanout (1,140 MB) and energy worker output (409 MB). Neither participates in this computation.
