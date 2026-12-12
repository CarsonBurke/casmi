---
date: 2026-12-12
line: discovery
arm: trajectory-site-alias
status: completed
result: "39784. 101 close heavy historical leaders. Old K1/central/ring local inputs collide on 33.6/7.9/25.3% of matched assignments. Six native hops split 35/47/56% of these. Central span splits 29%."
topics: inverse, architecture, dev-panels
code: scripts/discovery/trajectory_site_alias.py
scratch: data/tmp/discovery_trajectory_site_20261212/
---

## 2026-12-12 · What can the independent reader see at competing sites?

Search for environment, endpoint, conjugation and alias found [39070](2026-12-12_discovery_cleavage-environment.md), [39188/89](2026-12-12_discovery_observed-overlay.md), [39205–08](2026-12-12_discovery_path-alias.md), [39213/14](2026-12-12_discovery_path-reader.md) and [39451/52](2026-12-12_discovery_withheld-grade.md). Correcting historical root loss with fixed single-cleavage weights moved RR by <.00005. Equal supported peaks and exact aligned physical routes are different questions. [Broken-graph context](../ideas/ion-site-geodesic.md) asks if event scores can exploit positional chemistry even when mass agreement and hydrogen transfer do not decide.

Label-free audit of products-128 on all 845 and 1,438 reused raw development owners. No outcomes, FIT signals, test, reserve or submission. Anchor each query on 39213/14 independent's leading live physical slot and compare every other drawing on that formula and carrier profile. Also count the closest-scoring same-formula rival separately. Count competing explanations at the same peak with the same H state, carrier retention, isotope, mass errors, parent and retained composition. Distinguish K1, central K2 and ring K2. Include exact aromatic inventory, root features, old shell counts and for a chain the oriented inventory of each constituent primary event in the old key. Compare increments beyond this key from conjugation, two, four and six rounds of native directed graph refinement, the separation of the retained pair after both cuts and a concise nearest-chemistry description. Native labels are stereo-free. This counts aliases in the inputs to a local rate or mark. The final K1 posterior also observes other measured peaks, prior terms and total opportunity differ and many distinct chemical codes could still yield the same score. Use 64-bit mixed signatures only for the count, no hashed model inputs.

Predict 10–30% of same-mark competing explanations with indistinguishable K1 chemistry, 5–20% central and 5–20% ring. At least a third of those will separate with four directed refinement steps. Expect retained-path separation alone to split <20%, and support for richer chemistry to persist at measured precursor m/z ≥550. Find the cheapest transferable state capturing most of these distinctions, testing survival of attachment labels on adversarial rings in fixtures.

Fixtures .004 CPU-h vs .002 minimum Numba compile and framework imports, 1.1 GiB RSS, .75 anonymous vs .45 GiB import floor, 3 GiB cap and 43s. Audit under cpujob with 3 CPUs, 4 GiB, 143s, around .02–.04 CPU-h including verification, graph refinement and collision counts. Floor .006 CPU-h from [39136](2026-12-12_discovery_observed-two-channel.md), one verified pass of 2.5 GB of native coordinates and reading the directed assignments. Forecast 2.8 GiB mapped RSS and 1.8 GiB anonymous vs 1.1 GiB observed K1/K2 opening plus ~150 MB of native atoms and edges. Process one role at a time with no expanded pair storage. Record CPU and peak via casmi.usage. Zero GPU.

### 2026-12-12 · Fixture types

39748 failed in the fixture when nesting rel_sites._pack after the repository test harness had compiled its quotient for int64 edge indices. The oracle drawing now passes that exact input type at its boundary. Audit-native bond arrays remain byte-packed. Recheck with the same caps.

### 2026-12-12 · Native descriptors

39751 reached nearest chemistry but Numba rejected int8 aromaticity among eleven Boolean fields. Explicitly cast to Boolean and retest. Same declarations.

### 2026-12-12 · 39758 shell parity

Three checks passed in 4.13s, .46 GB anonymous. Raw counts agree with the published two-step tensor oracle, which conflates the two nitrogen sites beyond the second shell in the fixture. Verify the counter under the same fixture budget with known multiplicities. Separately report same-formula runner-up counts where the independent gap is ≤2 natural-log score units.

### 2026-12-12 · 39777 and 39781

Counter fixtures 4/4 passed, .63 GB anonymous. Raw K1 is a reconstructed RAM array while K2 is read-only. Numba rejected heterogeneous write flags at tile compilation in 39781 (1.26 GB anonymous). Pass immutable views of both releases to the kernel. Same CPU and memory ceiling, zero outputs left to reuse.

### 2026-12-12 · 39784 native site census

[All blocks](../../data/tmp/discovery_trajectory_site_20261212/alias.json), SHA bd93da2253e47a3c927d940af71db6d07f29693ab7ee37a63e550feb13f92674. 37.45 CPU-s process (33.78 after imports), 2.59 GiB mapped RSS, 2.06 GiB anonymous peak. 76,438 historical and 140,843 prospective physical drawings, 77,441 and 142,267 active slots on the leading formula across 825/845 and 1,386/1,438 queries. Legacy root and raw shell count keys condition on both directed inputs for each implicated bond, the former enforcing exact elemental side inventory on central chains. A count equality before BF16 is sufficient for equality afterwards. Distinct counts can still round to the same value. Use the actual accepted assignment multiplicity. Larger and more symmetric structures can dominate pair totals.

|Role and contrast|Channel|Mass matched|Legacy alias|Additional distinctions at 2 / 4 / 6 hops|Nearest / separation|
|---|---|---:|---:|---:|---:|
|History all same-formula rivals|K1|993,799|116,297|4.8 / 40 / 55%|31 / 0%|
|History all|Central|23,001,326|783,240|12 / 43 / 62%|44 / 32%|
|History all|Ring|2,379,785|95,925|4 / 63 / 83%|43 / 0.6%|
|Prospective all|K1|1,198,753|57,063|10 / 68 / 88%|57 / 0%|
|Prospective all|Central|4,919,447|169,877|28 / 70 / 90%|61 / 47%|
|Prospective all|Ring|4,606,273|128,659|7 / 69 / 88%|49 / 0.1%|
|History heavy close second|K1|6,313|2,123|5 / 22 / 35%|13 / 0%|
|History heavy close second|Central|383,803|30,425|18 / 34 / 47%|29 / 29%|
|History heavy close second|Ring|9,152|2,316|5 / 35 / 56%|17 / 0%|
|Prospective heavy close second|K1|2,011|486|12 / 54 / 62%|43 / 0%|
|Prospective heavy close second|Central|52,952|5,011|21 / 60 / 78%|49 / 68%|
|Prospective heavy close second|Ring|5,377|1,354|3 / 30 / 61%|12 / 0%|

Heavy uses maximum measured precursor m/z ≥550 and close means gap ≤2. The same-formula runner-up exists on 101 heavy close historical and 31 prospective. At least one legacy K1/central/ring alias on 76/76/43 of those historical comparisons. Six steps split one on 63/75/37, nearest descriptors on 37/59/23. The analogous prospective six-step counts were 13/18/21 of 16/20/21. Adding just the cut's conjugation and ring flags separates zero aliases throughout. The full native branch refinement carries stereofree bond labels and atom states to the original cut. In cycles a long walk may return to the origin via another bond. The separation statistic explicitly excludes both original cuts.

Assignment ambiguity was lower in the broad mass-matched comparison than predicted. It remains substantial at the closest heavy competitors. Nonlocal context and retained central geometry can distinguish matching assignments where simple flags add nothing. Deciding if these differences transport requires refitting a chemistry-aware likelihood, including a control for the new model's depth. This census cannot establish that an extra feature improves ranking or estimate leaderboard score.
