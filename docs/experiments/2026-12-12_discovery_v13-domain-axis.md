---
date: 2026-12-12
line: discovery
arm: v13-domain-axis
status: running
result: unknown
topics: domain-token, inverse, kaggle-serving
code: scripts/discovery/v13_domain_axis*.py
scratch: data/tmp/discovery_v13_domain_axis_20261212/
---

## 2026-12-12: Restore calibrated molecular projection across native slots

Records search u_other and token_axis found [22968/22971](2026-11-22_inverse2_inverse5-is-the-inverse-s-np-qtof-minus-own-gain-a-structure.md), a projection of the frozen v3_frag molecule embedding onto the mean reassignment shift of non-NP spectra. [41983](2026-12-12_discovery_v13-domain.md) found exact literal coverage 7,429 of 12,254 among native W1 leaders. The [idea](../ideas/v13-domain.md) needs complete attributes independent of reader origin. Provide raw dot and original scale times dot, no centering, projected on all literals. No outcomes, query spectra, external actions or model updates. Only cached molecule geometries and fingerprints and a constant 512-vector are used. Check every supported reference, predict correlation above .999, median error below .015, p99 below .1 for a BF16 forward, compare FP16. Refuse if any live slot nonfinite, correlation below .995 or p99 error above .15. Zero padding must bind to the existing contest identity.

CPU pack 4 cores 6G cap 12–56 CPU-s (.016 CPU-h) forecast 2.5 RSS / 1.8 anonymous vs Python imports .6, projected 421k keys and literal strings, 12.2k packed records and ~40MB static tower inputs. GPU exact first 1,024-molecule batch both precisions, then remaining batches after checking paired overlap, no compilation, projected 8–20 GPU-s (.008 CPU-h), host 4G cap 1.8 RSS / 1 anonymous vs ~.7 loaded torch and 145MB model, device 5 GiB cap ~2.5 incl context vs 256 × 136 graph tokens and at most 1,025 molecular slots, 4.7M relation elements per attention head. One projection vector, one shared checkpoint, no pair scores. All 12,214 distinct literal molecules are the profile and full read in one process.
