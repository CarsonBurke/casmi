---
date: 2026-12-12
line: discovery
arm: v13-domain-axis
status: completed
result: "41987 matched W1 12,254/12,254 live prefixes, 7,429 axis overlaps r .999996 BF16/FP16, p99 error .0216/.0247. Pure molecular measurement, no grade."
topics: domain-token, inverse, kaggle-serving
code: scripts/discovery/v13_domain_axis*.py
scratch: data/tmp/discovery_v13_domain_axis_20261212/
---

## 2026-12-12: Restore calibrated molecular projection across native slots

Records search u_other and token_axis found [22968/22971](2026-11-22_inverse2_inverse5-is-the-inverse-s-np-qtof-minus-own-gain-a-structure.md), a projection of the frozen v3_frag molecule embedding onto the mean reassignment shift of non-NP spectra. [41983](2026-12-12_discovery_v13-domain.md) found exact literal coverage 7,429 of 12,254 among native W1 leaders. The [idea](../ideas/v13-domain.md) needs complete attributes independent of reader origin. Provide raw dot and original scale times dot, no centering, projected on all literals. No outcomes, query spectra, external actions or model updates. Only cached molecule geometries and fingerprints and a constant 512-vector are used. Check every supported reference, predict correlation above .999, median error below .015, p99 below .1 for a BF16 forward, compare FP16. Refuse if any live slot nonfinite, correlation below .995 or p99 error above .15. Zero padding must bind to the existing contest identity.

CPU pack 4 cores 6G cap 12–56 CPU-s (.016 CPU-h) forecast 2.5 RSS / 1.8 anonymous vs Python imports .6, projected 421k keys and literal strings, 12.2k packed records and ~40MB static tower inputs. GPU exact first 1,024-molecule batch both precisions, then remaining batches after checking paired overlap, no compilation, projected 8–20 GPU-s (.008 CPU-h), host 4G cap 1.8 RSS / 1 anonymous vs ~.7 loaded torch and 145MB model, device 5 GiB cap ~2.5 incl context vs 256 × 136 graph tokens and at most 1,025 molecular slots, 4.7M relation elements per attention head. One projection vector, one shared checkpoint, no pair scores. All 12,214 distinct literal molecules are the profile and full read in one process.

### 2026-12-12: All 845 owner positions restored

[41986 CPU packing](../../data/tmp/discovery_v13_domain_axis_20261212/pack.json) (ed1a2b38) reads the exact challenge axes and score projection from atom_challenge_issue. No labels or spectra. 845 × 15 positions, 12,254 live, 12,214 distinct spellings. The prior 22971 roster is exactly aligned by query and key, and only identical SMILES qualify as controls. In the 22968 archive, every row of u_other is identical. Use a single 512-number FP32 copy with raw SHA c746cbced1101e65451433864341249df6705783076db44ec745e44a21d8aa16. No NP spectrum information enters this constant. The mean was taken over previous E180 and pub observations, so it is population-sensitive. 11.82 process CPU-s, .91 anonymous / 2.83 RSS GiB. Thirteen transient tower batches, 38,007,775 bytes including comparison and address inputs.

[41987 issue.json](../../data/tmp/discovery_v13_domain_axis_20261212/issue.json) SHA 7c126864732393bc1a493083167f7c214fa7cd1c7a570ab34476594e39009c55 signs [axis.npz](../../data/tmp/discovery_v13_domain_axis_20261212/axis.npz) 0567bf1e7f79931d433db50f9d15f5733af47150c3b2e287daad1109246a0fff. Leading address 69219f47, anchor 7d35e8eb. The axis array is in original 22971 units, scale 55.021987915 × unit molecular embedding dot u_other. The dot array omits scale. Both have FP16 counterparts with suffix _fp16 and zeroes outside valid. 7,429 prior axis overlaps including 638 on the first block. BF16 Pearson .9999962 / median absolute error .00518 / p99 .02158 / max .04126. FP16 .9999966 / .00558 / .02469 / .04159. The pinned Stage B src files for inverse model and scorer match the local tree. CPU packing used ordinary existing local caches. Device scoring used the pinned Stage B source via CASMI_SRC, 5090, 1.96 s BF16 cold and .695 s FP16 warm, 1.215 GiB reserved. 5.04 process CPU-s, 2.30 RSS / 1.66 anonymous due to checkpoint load, imports and buffers. The portable module and [constant](../../data/tmp/discovery_v13_domain_axis_20261212/u_other.npy) can reuse the 145 MiB Stage A inverse checkpoint. No T4 timing, cold-cache hidden qualification, active deployment or board credit. Any future serving should preserve original owner scores on unsupported geometry.
