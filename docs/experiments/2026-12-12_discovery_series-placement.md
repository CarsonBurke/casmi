---
date: 2026-12-12
line: discovery
arm: series-placement
status: planned
result: unknown
topics: generation, catalogue-prior, dev-panels, np-chemistry
code: scripts/discovery/series_placement*.py
scratch: data/tmp/discovery_series_20261212/
---

## 2026-12-12: series-placement (discovery)

Search for bio-position and substituent placement found [41604–06](2026-12-12_discovery_bio-position.md). Exact branch position oracle +.00766 W1, +.00519 H1 and +.02291 NP500, zero prior rescues and 1/0/2 spoils. Independent public neighbours are weak at assigning which site is decorated. [41949–52](2026-12-12_discovery_series-site.md) degree pressure hurts. Test an actual conditional location law on [41540](2026-12-12_discovery_head-contest.md) same-formula same-source matched contests.

Every legal cut exposes an occupied site on the core. For each of the 23 common non-H tokens and H, count observed attachments by rooted local graph context of radius one, two and three. Estimate competing B vs H decoration log odds from a hierarchical beta-binomial rule. For a new drawing remove the proposed substituent and cap with H. Compare the occupied site to all accessible H positions on the exact same residual scaffold with the same root element under the same attachment. Normalize against uniform sites. Also compare directly when both candidates share the same capped scaffold and substituent. No full molecule or specific owner supplied. Score only from other public molecules using removal by whole elemental formula hash fold. A drawing and all same-formula isomers always share a fold. Keep donor exclusions from 41912 and only previous 41540 head lists. No fitting on query outcomes.

Expect direction .59 on hard exact location comparisons, .53 across general same-formula rivals. Swap top only if calibrated incumbent log-score gap is overcome by .25 times the log conditional prior difference. Diagnostics .5, 1 and direct same-scaffold contrast. Report losses to correct heads and opportunities in both formula and source fixed head contests and measure listed-only separately. Transfer to H1/NP500 on identical settings, preserve simultaneous uncertainty and no promotion absent concordance. Alternative-site counts over sites, candidate votes collapse equivalent cuts.

Index 2 threads CPUjob 6 GiB 94s .018 CPU-h 3.3 GiB RSS 1.9 anonymous, floor .004 CPU-h and 1 GiB for 15.9M cut contexts and sorted 64-bit context runs. Score 2 threads CPUjob 5 GiB 89s .015 CPU-h 2.5 GiB RSS 1.6 anonymous versus .003 CPU-h .8 GiB for 22500 frozen positions and alternative probes. Grade 2 threads 4 GiB 58s .007 CPU-h 1.8 GiB RSS 1.1 anonymous versus .002 CPU-h .6 GiB for signed controls and paired bootstrap. No GPU.
