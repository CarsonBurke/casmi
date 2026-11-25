---
date: 2026-11-25
line: c3-iterate
arm: formula-site-archive
status: completed
result: "Same-budget no-eviction atom append adds one z_np truth (22 to 23/204), with no other gains or drops. Prior and shuffle stay at 22 and 3."
topics: generation, formula-adduct, editsearch-guided, c3-absent-truth
code: scripts/editsearch/c3_formula_site_archive.py
scratch: data/tmp/c3_formula_portfolio_20261125/archive
---

## 2026-11-25 · Insert sealed fitted-formula site candidates at the incumbent K25 budget

The [two-hop experiment](2026-11-25_c3-iterate_formula-site-portfolio.md) has timed out twice under host-wide memory stalls, without a sealed end-to-end slate. A smaller exact read is available from the [original guarded K1 plus MSG replay](2026-11-25_c3-iterate_formula-c3-reach.md) and the [three matched fixed-menu one-port score tapes](2026-11-25_c3-iterate_site-posterior.md). Their standalone reach is already known. Joint issue at 25 exact keys is unmeasured.

Keep every incumbent K25 key. In each bag append up to five distinct candidates from the fixed-menu one-port order, stopping at K25. Compare prior, atom and mask shuffle on the same incumbent. Open exact truth after sealing merged output. Count exact reach, changes within the same K25 budget, and additions on queries whose incumbent formula was wrong. Only candidate availability is evaluated. The append order carries no verifier ranking claim. The candidate set and chemistry come wholly from signed archival runs.

Predict zero to three z_np wins and no other exact gain. New keys may disappear if the incumbent already fills that bag. The minimum is one projected read over the signed slate tables, one exact-key union per bag, and one exact late join. Forecast 4–12 CPU-s, .65 GiB peak, with one CPU, 1.5 GiB admission and a 150-second limit. Zero GPU.

## 2026-11-25 · Paired K25 replay

Job 26250 kept every original guard plus MSG candidate and appended 361 drawings per arm across 101 of 738 queries (118 z_np, 243 z_other). The atom-ranked order yielded 23/204 z_np versus 22/204 for the original guard, formula/donor prior and mask shuffle. All four arms reached 3/534 z_other. There were zero dropped truths. The additional query is 25030, with the exact candidate at issued rank 24. The original guard already supplied the correct formula for 25030. None of the three arms recovered a new structure on an incumbent-wrong formula query.

The result measures the shared K25 availability of already generated one-port candidates, with an append cap of five. It shows a one-query ordering difference. The two-hop chemistry remains the separate [portfolio arm](2026-11-25_c3-iterate_formula-site-portfolio.md).

The full job passed 24 fixtures across the archive, portfolio partition, site and beam code and used 32.38 CPU-s, 53.05 wall-s, and .62 GiB peak anonymous with zero VRAM. The proposal itself used .086 CPU-s. The [sealed issue](../../data/tmp/c3_formula_portfolio_20261125/archive/slate/issued.json) and [late read](../../data/tmp/c3_formula_portfolio_20261125/archive/read/read.json) bind the exact records.
