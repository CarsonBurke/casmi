---
date: 2026-12-12
line: discovery
arm: challenge-issue
status: completed
result: "38327. Five separate fits, 440,857,170 finite FP32 scores on 18,038 TRAIN queries with supplied formulas. One 23.95 GB catalogue pass in 18.93s. All shared prefix parity checks passed."
topics: inverse, eval-protocol, architecture, retrieval-recall
code: scripts/discovery/challenge_issue.py, tests/test_discovery_challenge_issue.py
scratch: data/tmp/discovery_challenge_grade_20261212/issue/
---

## 2026-12-12 · Score five single-network treatments on the intact catalogue

The rotating pair search located [38231](2026-12-11_discovery_rotation-issue.md) and [38232](2026-12-11_discovery_rotation-grade.md). Rotating paired training reached .541350 on the 18,038 supplied-formula TRAIN receivers, but only 49 of 169 close acquisition-matched pairs were both correctly resolved. Compare risk, exchange, acquisition, tower and joint in that order. Joint is one independently trained network. Retain individual outputs without score averaging. The read supplies 106,004 original scans and exactly the same 20,785,817 representatives, formula ranges and 88,171,434 physical comparisons as 38231. Every absent target remains a miss. Each fit must provide all 1,680 updates over the signed complementary training role. The issuer sees no answer positions, final grades, reserve or test data. Controls enter only at the separate [judge](2026-12-12_discovery_challenge-grade.md).

Expect the one-pass candidate kernel to reproduce native FP32 scores exactly on each profile witness tile and the first full tile. Expect 2,540 full tiles in the same order, every score finite and a new 1,763,428,680-byte sealed price matrix in five independent rows. Any different support, arm registry, fit recipe, source digest, physical order, attachment of control scores, nonfinite value or incomplete address span invalidates the issue. The feature width is 9,472 throughout, even if the internal spectrum representation changes. Scores are internal diagnostics only.

**Resources.** CPU fixtures and a separate non-scoring metadata validation under cpujob each use one CPU, 3 GiB cap, 32s limit. Predict 2–7 CPU-s (≤.002 CPU-h), .92 GiB peak RSS versus 1.5s and .43 GiB imports. Lead owns the GPU lease. [38198/38199](2026-12-11_discovery_round-issue.md) cost .35s per warmed 262,144-row window and 25.8s per full sweep with seven arms. Here five arms and two wider spectral encoders should take 5–13 GPU-s, ≤.004 CPU-h and 2.8 GiB RSS for profile, versus 3–5s, 1.5 GiB host and ~6 GiB device for authentication, query projection, transfer and inference. Skeleton lease for profile via mlq and gpuscope 2 CPUs, 4 GiB host, 12 GiB device, 29s. A full pass should cost 23–35 GPU-s, ≤.010 CPU-h, 3.0 GiB RSS, 8.5 GiB reserved device versus ~18s, ~1.6 GiB host and ~6 GiB device for one 23.95 GB stream, five separate candidate projections and 440,857,170 retained scores. Update the full budget from the profile before issue. Preserve the two signed rotation rows as controls only at grade, with no repeated control inference.

## 2026-12-12 · Frozen receiver path

38299 passed five synthetic checks in 1.58s, .45 GiB sampled anonymous. They cover transfer of the identical original observations to all five independent models, arm order, score coverage, rotation identity, receiver changes, truncated or changed checkpoint rosters, signed tape size and corruption. 38300 recomputed the catalogue binding and checked control SHA-256 `27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee`. The old physical owner hash is `3df8969b`, score offsets `97e9c1ae`, rotation `cc3c28cc`. No outcomes read. 1.04 CPU-s, .782 GiB RSS, .374 GiB sampled anonymous. The [issuer](../../scripts/discovery/challenge_issue.py) is frozen at SHA-256 `c3d38706feddeb7df758b4aef26d0f6499dbdc7391af2508d963ee559c63893c`. Lead commands inside the admitted GPU jobs are `python -u -m scripts.discovery.challenge_issue profile --fit <fit-receipt-hash>` and the same with `issue` replacing `profile`.

One final CPU-only check after the trainer registry exists will reconstruct the exact proposed issue axes and the model dimensions on meta tensors. No checkpoint data, device inference, predictions or answers. Use the same 3 GiB and 32s cpujob budget as 38300. Expect 1–6 CPU-s and 1 GiB RSS vs 1s/.78 GiB imports and metadata. The five 9,472-wide query arrays use 3.18 GiB on the device and new scores 1.64 GiB. The 1024-wide hidden state of two models affects their parameter and query computation cost, while the output width and catalogue projection cost remain identical.

38309 matched the trainer registry to the signed catalogue and 38231 axes. Source contract at this metadata read `cd3e8b7f412bc1ee4191a784dd9301014a87c2f6fc1b0375105a2b97d19da509`. Each of risk, exchange and acquisition has 22,354,176 parameters. Each of tower and joint has 87,835,392. All five can share the exact normalized candidate fingerprint prefix and preserve the original output width. No training scores read. 1.509 CPU-s, .848 GiB RSS, .438 GiB sampled anonymous.

## 2026-12-12 · 38323 profile and full issue budget

[38315 fit](2026-12-12_discovery_challenge-fit.md) `1b260aa505b0630f218e01bdbcb45473cba10c54a0bbe124fab16e75beb0fe6a` passed all source, physical and completed-step checks. On the three disjoint 262,144-row profile windows, every shared FP32 prefix reproduced each model's direct score exactly at the first tile. 32 tiles each, .307/.293/.257s, .059/.052/.061s summed host reads. 4.84 CPU-s, 2.04 GiB peak RSS and 1.15 GiB sampled anonymous. Device 6.93 GiB allocated and 7.87 GiB reserved. Forecast 22.7s shared catalogue scan plus 6–9s for model loading, query projection and output. Estimate ≤.010 CPU-h. Request 2 CPUs, 4 GiB host, 10 GiB device, 43s for completed issue to include stream variance and file cache.

## 2026-12-12 · Sealed issue 38327

[Receipt](../../data/tmp/discovery_challenge_grade_20261212/issue/scores.json) `cf9d87eb2f8a6cc5aa8b97713b2b6331f2748d22aed6e317b2b2e5a661910d2c`, 4,764 bytes. Dense payload `scores.f32` SHA-256 `238532d77193d643e37a309d70291b83a0c640b8469a514219f2c7da05fbe880`, 1,763,428,680 bytes. These are the inputs to the [independent decision audit](2026-12-12_discovery_challenge-grade.md). Correct coverage across 2,540 tiles, 234,695,464 rectangular comparisons per arm, all five distinct rows checked separately. The scan took 18.927s including 3.807s of host reads. Main process 22.971 CPU-s, 2.042 GiB RSS, sampled anonymous 1.155 GiB. Device 6.927 GiB allocated, 7.865 GiB reserved. Actual lead lease 2 CPUs, 3 GiB host, 10 GiB device, 43s. Elapsed time at the scope was approximately 33s including output publication and authentication.
