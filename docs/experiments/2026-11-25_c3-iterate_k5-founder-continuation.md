---
date: 2026-11-25
line: c3-iterate
arm: k5-founder-continuation
status: completed
result: "Neutral continuation adds 370 generated rows with zero exact gain. K16-Morgan transfer changes 1,583 founder slots, yields 7/6 vs 9/6 exact founder certificates, and leaves K25 at 23/204 and 3/534."
topics: generation, c3-absent-truth, retrieval-recall, editsearch-guided
code: src/casmi/absent/live_beam.py, scripts/editsearch/c3_k5_scaffold.py, scripts/editsearch/c3_formula_site_portfolio.py
scratch: data/tmp/c3_k5_founders_20261125
---

## 2026-11-25 · Recover local paths and replace catalogue-order founders

The [sealed prior portfolio](2026-11-25_c3-iterate_formula-site-portfolio.md) reached 23/204 z_np and 3/534 z_other at K25, with zero outside-direct exact structures. The [diagnostic](2026-11-25_c3-iterate_site-distance.md) found 15 exact structural opportunities on the actual truth-formula plans. Five of eleven two-step-only cases require traversing a target-formula intermediate. The historical oracle-formula DB-PMI ranker supplies 69 more exact witnesses beyond both actual founder rosters, all with the right formula already in fitted K5.

First repeat the archived prior arm on the entire signed 738-query panel with exactly the same founder, formula and issue policies. Allow target-formula intermediates to use spare places in the existing four-leg second-hop budget after the historical off-formula queue. Preserve the 20 original founder attempts per query, ten local generated products, explicit second-hop reserve and final K25. Keep all direct lanes. A path back to an original founder is excluded from exact issue. Compare founder plans and measured acquisitions to the sealed baseline, open labels after sealing, and count exact outside-direct wins and losses.

Also rank the same admitted NP catalogue groups under the fitted K5 using copy-closed K16 spectral donors. Reuse their signed hybrid spectral scores and the installed Morgan bits. Score each candidate by the maximum across donors of nonnegative spectral score times Morgan Tanimoto. Use four candidates per formula with physical row ties, zero data fitting and catalogue-order backfill when evidence is missing. Compare to matched catalogue order under the corrected beam. This transfer score is a fast structural retrieval control for the [partial native PMI probe](2026-11-25_c3-iterate_pmi-retriever.md). Keep all query groups, use group-specific founders, leave truth keys outside proposal inputs, and mark archive-only structural witness matches as diagnostics.

Predict the correction exposes at least one previously unreachable exact route on the fixed founder offers before K25. Exact K25 gain may remain zero because the remaining four-leg and six-child caps can eliminate the certified intermediate. Predict 1–8 more outside-direct exact founder certificates from spectral Morgan transfer and 0–4 new K25 keys. A candidate-ranking control is only useful if it changes admitted founder reach relative to the same corrected beam. Final verification and learned site effects are outside this arm.

The retrieval floor is one signed catalogue projection and roughly 0.36M packed fingerprint comparisons. Estimate 8–30 CPU-s (floor 5) and .9–1.5 GiB anonymous peak with 2 CPUs, 3 GiB admission and 180 seconds through cpujob. The CPU beam floor is one native request per signed qid/formula pair (3,680) over the original founder cap, about 350 CPU-s. Expect 650–920 CPU-s and 2.0–2.5 GiB anonymous for each prior-only condition. Use two CPUs, 3.8 GiB headroom, and a 720-second attempt limit, scheduling CPU arms sequentially if the shared host is under pressure. The late read is a linear projection of the sealed output and uses at most ten additional CPU-s. All these paths use zero VRAM.

### 2026-11-25 · Neutral continuation read and founder replay

Jobs 26273 and 26274 completed. The Morgan control produced 3,698 ranks from 343,060 comparisons in 1.25 scoped CPU-s at .74 GiB anonymous peak. The fixed-founder follow-up kept all 14,720 archived founder rows in the same order (ignoring the unused site-evidence flag). It returned 11,513 generated rows across 3,680 requests, 370 more than the previous prior arm. Mean K25 width rose from 16.11 to 16.44 on z_np and from 16.22 to 16.49 on z_other. Exact reach stayed at 23/204 and 3/534, with no outside-direct gain. The proposal took 565.52 scoped CPU-s and 2.15 GiB peak anonymous. All 21 beam and portfolio fixtures passed. The next registered replay replaces only the catalogue order with the sealed per-formula structural transfer ranks.

For the founder treatment, repeat the established held path census on the sealed actual offers with the recipe-specific portfolio directory. Its 26261 analogue took 36.59 scoped CPU-s. Estimate 35–120 CPU-s, floor 20, and 1.4–2.2 GiB anonymous. Run this late read through cpujob with 2 CPUs, at most 3.8 GiB and an eight-minute sub-job bound, or within the wider combined lease where time permits. The original target-formula intermediate diagnostic remains defined against the historical off-formula rule.

### 2026-11-25 · Local trace of the certified continuation cases

The fixed-founder replay found no exact gain. Trace all five certified two-step-only queries for which no nonzero remaining-delta route was certified in the original audit. Reuse the exact frozen truth-formula founder offers and the live six-child first-hop ranking. Check whether any of its target-formula products has a legal second edit to the held key, and where the earliest such product falls relative to the four-leg allocation. First-hop pruning and continuation allocation mean different things. This is a conditional diagnostic with late labels outside proposal and ranking. Predict that fewer than three of five retain a certified first hop under the six-child cap. The floor is one cached graph and bounded first-hop projection on the five fixed requests, about 1 CPU-s. Budget 2–12 CPU-s, under .9 GiB anonymous, one CPU and 2 GiB / 90 seconds through cpujob.

Trace job 26280 stopped before opening data because direct invocation of the scratch script omitted the worktree root from the module search path. Retry through `runpy.run_path` from the worktree. The data and resource bounds are the same.

Retry 26281 completed the five-query trace. None of the five certified first hops survived the existing six-child first-hop ranking. All five also filled the four continuation legs with off-formula paths. A neutral slot by itself would therefore recover none of the five cases. The trace used .35 scoped CPU-s and .64 GiB anonymous. [Trace receipt](../../data/tmp/c3_k5_founders_20261125/neutral-trace.json) · [Trace script](../../data/tmp/c3_k5_founders_20261125/trace-neutral.py)

## 2026-11-25 · Matched founder replay

Job 26279 retained the same 3,680 fitted formula requests and 14,720 offered founder slots. Relative to corrected catalogue order, the Morgan transfer changed 1,583 slot identities across 560 of 738 queries. The exact outside-direct founder census drops from nine to seven z_np queries (one gain and three losses) and stays at six z_other queries. The raw generated menu again contains one direct-catalogue-supported z_np truth and zero z_other truths. Issued K25 stays at 23/204 and 3/534, with zero gains, losses or new structures from a rescued formula. The corrected beam can take a neutral second hop, and first-hop ranking still eliminates the certified cases traced above.

The scaffold proposal used 1,010.85 CPU-s and 2.18 GiB anonymous. Its exact-path census used 34.74 CPU-s and 1.91 GiB anonymous. The combined job completed in 646 seconds with zero VRAM. Five portfolio tests, including a signed admitted-catalogue backfill fixture, passed. This result covers transfer from at most 16 actual guarded spectral neighbours over the physical NP catalogue. It leaves native PMI as a separate measured scoring arm.

[Fixed-founder read](../../data/tmp/c3_k5_founders_20261125/neutral-catalogue/read/read.json) · [Scaffold K25 read](../../data/tmp/c3_k5_founders_20261125/neutral-scaffold/read/read.json) · [Scaffold founder certificates](../../data/tmp/c3_k5_founders_20261125/neutral-scaffold/distance/read.json)
