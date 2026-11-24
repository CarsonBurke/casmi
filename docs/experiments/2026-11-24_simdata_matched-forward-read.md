---
date: 2026-11-24
line: simdata
arm: matched-forward-read
status: planned
result: unknown
topics: forward-model, eval-protocol, np-chemistry, dev-panels, speed
---

## 2026-11-24: matched-forward-read (simdata)

Score the guarded NP cuts-only model and the incumbent forward-v2 and Omni likelihoods on the same candidates and acquisitions. Use np500 DB rows and the served H1 shortlist. Count only one rival per stereo-free tautomer-canonical metric key and expected ties at rank 25, with misses in the all-query denominator. Keep the registered H1 acquisition regime with missing absolute CE. No outer panel selects a checkpoint. [np500 kin2 likelihood reference](2026-11-24_gemini_scorer-failure-2-25-anatomy.md) · [H1 baseline](2026-11-24_lead_h1-e2e-bet-a-falsifier.md)

**Prediction before CPU staging.** The frozen row populations have 303,162 and 76,619 candidates, 500 and 154 queries, and 500 and 145 exact-key truth hits, respectively. No new model scores are used in staging. The preparation reuses cached molecules and writes the actual native batch records to disk so repeated score arms do no CPU collation in their GPU lease. The H1 pack should be below 42 GiB, np500 below 96 GiB. The minimum is one exact representative identity/cached graph lookup per distinct candidate, one candidate/acquisition match and compact native write, rather than a second pass for each arm. CPU forecasts for H1 0.20 CPU-h (minimum 0.08) and np500 0.55 CPU-h (minimum 0.24), with 2.7/3.1 GiB anon peaks and minima 0.9/1.2 GiB for the cache projections plus two native batch buffers. Use two CPU threads and a 5 GiB cap per stage. GPU cost for this stage is zero.
