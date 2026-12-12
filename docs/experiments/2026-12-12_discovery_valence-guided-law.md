---
date: 2026-12-12
line: discovery
arm: valence-guided-law
status: completed
result: "41234. Mixed price plus FIT score 24→37 paid NP, zero of five newly reached paid. Standalone FIT score 34 paid, one new. Mixed-price control has different source offsets, see guided-align."
topics: generation, writer, inverse, c3-absent-truth
code: scripts/discovery/valence_guided_law*.py
scratch: data/tmp/discovery_valence_guided_20261212/law/
---

## 2026-12-12: valence-guided-law (discovery)

Search valence-law found [41050](2026-12-12_discovery_valence-law.md) with four blind exchange additions, rising from none to three in top 25 after adding chemistry and ions. [41069](2026-12-12_discovery_valence-global.md) found a substantial cost when that same chemistry was applied to database alternatives. [41214](2026-12-12_discovery_valence-guided.md) expanded the generated set enough to swamp five new NP answers and one genuine non-tims answer. Transfer the fixed 41048 law without refitting to all 2,930,192 offer positions as a test of [guide-conditioned repair](../ideas/proposal-conditioned-graph-repair.md). Keep the identical supports and populations, compute K1/K2 terms on actual scans and chemistry terms with full FIT counts divided by two. Primary native plus log parent support and precursor replaced by full conditional FIT score plus same log support and precursor. Ablate chemistry and ion terms independently, compare the full learned law alone. On the same historical and prospective axes report rank 1/25/128 among all generated on new and existing support, with no transfer into joint prices. Expect two of five new NP within 128, one paid, retain ≥4 of six mask Enveda within 25 and move the one new genuine into 128. Additional diagnostic on overall blind generated rank conditional on coverage. No new fitting, no protected queries.

Projection four CPU 5 GiB 87s estimated .018–.036 CPU-h and 2.45 GiB RSS 1.3 GiB anonymous vs .015 CPU-h and .86 GiB imports, authenticated arrays and 41038 throughput. Evaluate prices in query chunks and keep five scores only. Grade two CPUs 5 GiB 65s .008 CPU-h RSS 2.9 GiB and 1.65 GiB anonymous vs ~.004 and 1.2 GiB, warmed caches, sorted incidence and hash checks. Zero GPU.

### 2026-12-12 · Source mismatch

41227 [signed prices](../../data/tmp/discovery_valence_guided_20261212/law/receipt.json) ad19ca0d 205.29 scope CPU-s / 2.41 GiB RSS / 1.04 anonymous. Cost higher than anticipated from 41038. At roughly 70 microseconds per incidence instead of 19, operating on the much larger directly edited historical molecules and their two-cut opportunity sets is a material cost. 41234 [read](../../data/tmp/discovery_valence_guided_20261212/law/grade.json) 6ae125d0 19.80 scope CPU-s / 2.62 GiB RSS / 1.20 anonymous. All matched key, owner and rank controls verified.

Primary NP 24→37 paid and 9→10 firsts, 0/5 new reached in 128. Standalone 34 paid, 8 firsts with one new at rank 24. Historical masked Enveda 27→29 firsts, 2→1 of six new. Standalone 37 firsts and 2/6. Genuine 5→7 firsts, even the standalone law does not put the new answer in the top 128. The latter is the only chemistry change without different effective offsets for proposals within the same composition. [41214 correction](2026-12-12_discovery_valence-guided.md) invalidates generalization from mixed-source interventions. A uniform prior is required to compare like with like.
