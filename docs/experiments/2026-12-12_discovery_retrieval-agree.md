---
date: 2026-12-12
line: discovery
arm: retrieval-agree
status: completed
result: "41176–78 within formula .25 Agree RR@25 W1 .77706 vs .78051, H1 .55698 vs .55442, NP500 .83053 vs .83485. No consistent sparse transfer."
topics: inverse, training-recipe, kaggle-serving
code: scripts/discovery/retrieval_agree.py
scratch: data/tmp/discovery_retrieval_agree_20261212/
---

## 2026-12-12: Does kernel alignment strengthen the v13 isomer decision on sparse data?

Records find NP500, v13 and calibration recovered [corrected H1/NP500 historical](2026-12-11_discovery_v13-ko-rank.md) panels and [independent exposed v13](2026-12-12_discovery_retrieval-v13.md). [41121](2026-12-12_discovery_retrieval-frame.md) Agree vs Duplex +.00193 overall, +.02019 on 1,721 with ≤320 tokens [.00185,.03852], +.02541 on 1,265 without negative contacts [.00426,.04655]. These are measured direction changes on supplied-formula TRAIN, not raw natural-product performance. Transfer the same [agreement regularizer](../ideas/inverse-direction-coverage.md) to the balanced production schedule at fixed weight 32, computing Gram means and residuals over all live cross-formula pairs, without changing any of the balanced weights on the original objective. Keep all 3,336 updates and same inference state. Verify matching losses for profile vs full. Predict final sampled training NLL .026.

Primary comparisons exposed W1-845, H1-154 and NP500 independently, no pooling. Use the original slopes .125, .25 primary, .5, 1.0 on a within-formula transformation. For each formula fixed in a v13 roster rerank its members by original v13 score plus slope times native likelihood. Assign the sorted original score slots within that formula. This preserves every formula placement exactly and permits candidate switches within formula, including across the two sources. Leave unresolved formulas unchanged. Require exact control reproduction. Compare both production Duplex and production Agree and report native alone, paired family intervals and sparse subset (≤320 tokens); do not pool with W1, where baseline outcome already known. Predict Agree .25 within-formula minus Duplex .25 +.004 W1, +.010 H1, +.006 NP500, with +.014 sparse pooled expectation at each exposed panel. No performance claim for hidden pools. Follow the original eligibility protocols for exposed candidate and scan access. No submission.

Costs from 40909/21. Plan cpujob 2 CPUs 3 GiB 25s ~.002 CPU-h 1 GiB RSS vs .45 GiB imports. Two real passes via 5 CPUs 5 GiB host 24 GiB VRAM 48s .016 CPU-h 24–34 GPU-s 2.7 GiB RSS vs 12s load + 6s replay + imports. Full forecast ~95–116 GPU-s .036 CPU-h 3 GiB RSS vs 12s load, ~73s training plus 810 MB publication. Issue and grade budgets before run.

### 2026-12-12: Exposed H1 and NP500 input preparation

Pin raw H1 154 and NP500 500 molecule IDs via archived Stage-B queries, join exactly their measured scans, read only those slots' qid/ik14/smiles from the corrected v13 replay's source base-slot tables. NP500 right uses a subset of the 2000-row bench, no other NP500 observations or labels. Reuse [41104 CSR](2026-12-12_discovery_retrieval-v13.md) to gather only 76,681 + 253,845 literal offers. 4 CPUs cpujob 7 GiB 111s .025 CPU-h 4.7 GiB RSS vs 41112 4.16 GiB and ~10s, allowance for missing cache features and acquisition JIT. Use the first 8,192 as timed subset and require exact valid drawing coverage. No molecule truth, original rank or deployed scores used by the scorer. Grade via corrected v13 reader after pricing.

### 2026-12-12: 41140 plan / 41142 profile

Plan ce69505d7677123ee0359c04d9d0c7033d6fa349d0978abeedcfe8cb756d8f02. Profile f529e1c8ad8f05afda86036d30b66ef792455dd4c90e5b8a6703d226c59efbef, 25.62s, 53.97 CPU-s, 2.58 GiB RSS/1.87 anonymous and 19.55/21.91 device allocated/reserved. 2.82s steady replay per 139 updates, 67.7s accelerated minimum + ~19s fixture setup and output. Full 5 CPUs 5 GiB host 24 GiB device 132s, estimate 92–114 GPU-s .037 CPU-h 3 GiB RSS.

### 2026-12-12: 41158 decoder cache binding

Standalone provider JIT cache recorded the canonical discovery_provider module name under 41136. Loading the same file from observed_runtime.module under an anonymous private name produced a cache import failure before input publication. Use the original import name and verify its exact source file. Frozen launcher always imports its own static path. Repeat same CPU cap.

### 2026-12-12: 41161 locked historical inputs and read plan

[Inputs](../../data/tmp/discovery_retrieval_agree_20261212/observed/receipt.json) 29e24624e0ae1f96fa4f5b478be40434d5c34fc4e8030882a7f8b0e3455dec77. 73,274/252,878 unique historical drawings, 1,997/3,569 input scans, all owners supported. H1 25 and NP500 108 owners with ≤320 nonzero coordinates. Input 31.82 CPU-s 4.04 GiB mapped RSS/2.44 anonymous. First 8192 drawings 5.52/.88s. W1 uses [41112/19](2026-12-12_discovery_retrieval-v13.md) pack and signed baseline. Score only missing model/panel combinations, gpuscope 2 CPUs 5 GiB host 6 GiB device 38s ~.006 CPU-h, 12–21 GPU-s 3.5 GiB mapped RSS 1.7 anonymous vs 41119 6.6 CPU-s for W1, ~2.5GB authentication and ~4s projection. Grade W1 and each archive separately via cpujob 2 CPUs 5 GiB 56s .008 CPU-h, ~2.6 GiB RSS, 1.8 anonymous vs 41123 W1 ~6.5 CPU-s, corrected D1 owner-local grade plus 11 permutations and one bootstrap. Use corrected TreeCross and owner-local coverage. For each candidate's within-formula order assign original rank position as a unique monotone score, preserving even cross-formula ties before canonical deduplication. Offer formula from v13 is a served field, including fallback. Guard the control in each panel. Separate cpujob fixture 2 CPUs 3 GiB 26s .002 CPU-h 1 GiB RSS vs imports .45 GiB.

### 2026-12-12: 41159 fit, 41174 issue, 41175 fixture and 41176–78 historical results

[Fit](../../data/tmp/discovery_retrieval_agree_20261212/fit/receipt.json) c09e5b9e3a8a4800e64ecabfe9204d5b20ac663a0c70c30618efcd51bbe76b5a. 68.64s replay, 98.94s worker, .03041 sampled NLL and mlq 2.4 GiB anonymous. [Issued](../../data/tmp/discovery_retrieval_agree_20261212/issue/receipt.json) 768e2d561788f07892167f6784129a7ec3a8d04b9f98086bee1dcbb9f9842d28, 3.71/.78/2.18s per panel, 11.24 CPU-s 2.33 GiB RSS. Exact slot conservation test passed, including ties and unknown formulas. Reproduced all 845 W1 RR and H1/NP500 owner-local control within 5.1e−7. No missing formulas. Outcome sets remain exposed.

| Panel | Control | Duplex .25 | Agree .25 | Agree minus Duplex paired nominal family 95% | Native Duplex | Native Agree |
|---|---:|---:|---:|---:|---:|---:|
| [W1](../../data/tmp/discovery_retrieval_agree_20261212/w1.json) mixed | .780506 | .774780 | .777058 | [−.00211,.00600] | .16614 | .20238 |
| [H1](../../data/tmp/discovery_retrieval_agree_20261212/h1.json) | .554422 | .559805 | .55698 | [−.01544,.00878] | .04992 | .04359 |
| [NP500](../../data/tmp/discovery_retrieval_agree_20261212/np500.json) | .834846 | .823646 | .83053 | [.00071,.01347] | .05358 | .06054 |
| W1 sparse 232 unweighted | .69261 | .68213 | .68240 | [−.00879,.00717] | .08351 | .10080 |
| H1 sparse 25 | .52741 | .52737 | .52187 | [−.01230,−.00045] | .09030 | .05060 |
| NP500 sparse 108 | .72276 | .72273 | .71893 | [−.01564,.00493] | .05554 | .05454 |

Grade used 8.91/9.97/13.57 CPU-s and 1.33/2.44/2.85 GiB RSS. W1 C2 with truth in NP database (381) .76426/.75749/.75888. No reliable sparse improvement or reason to replace v13 at these slopes. Very low standalone order on H1 and NP500 requires a mapping and source audit. [38597](2026-12-12_discovery_rel-live-swap.md) comparable W1 historical absolute range. Check all input-to-price indices and signed sparse vectors, 256 literal witnesses against the original CSR packer, and separate the correct-source and listed-only native ranking opportunities. Predict much of the loss on listed answers arises from competing hypotheses. No new claims about a public query. cpujob 2 CPUs 5 GiB 64s per panel .009 CPU-h 3.5 GiB mapped RSS vs 41176–78 reads plus 2s synthetic verification and CSR page requests, <2.0 GiB anonymous.

### 2026-12-12: 41189 and 41190 independent axis checks

[H1 audit](../../data/tmp/discovery_retrieval_agree_20261212/h1_audit.json) 929269704b8a48221f0b656d46ab29f978e808b54a0e536d23ba7509113d86ac, 7.78 CPU-s 2.54 GiB RSS. [NP500 audit](../../data/tmp/discovery_retrieval_agree_20261212/np500_audit.json) 972e00ef681270e1072a2380f802927a176f16b5a9e70f653a4453811b9c9aaa, 10.07 CPU-s 3.12 GiB RSS/1.72 anonymous. Reordered raw sparse encodings, exact literal associations and 256 distinct fingerprint witnesses per panel matched. Among 145 H1 member hits, ignoring other-source competitors raises Duplex native RR .0530→.2442. Median 11 listed and 101 hypotheses above truth. On 478 NP500 member hits .05593→.3002, median 6 listed and 84 hypotheses above truth. Four additional NP500 answers in hypotheses. These use strictly higher scores after canonical deduplication and are optimistic conditional diagnostics. Preserving source positions in the [free decoder trial](2026-12-12_discovery_retrieval-free.md) tests actual ranking benefit without truth-dependent exclusions.
