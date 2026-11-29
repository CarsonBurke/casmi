---
date: 2026-11-28
line: ideate-system
arm: fragment-isotope-eligibility
status: completed
result: 'W1 isotope-like fragment M+1 occupancy 69.35% vs 20.29% sidebands; weighted C1/C2 top-five availability contrast +.02309 [.01544,.03118]. M+2 contrast +.01290 [.00696,.01931]. H1 M+1 +.01212 [−.00524,.03204]. Availability only, exact structural localization unmeasured.'
topics: forward-model, formula-adduct, decision-layer-2q, eval-protocol
---

## 2026-11-28 · Predictions before scanning the archived peaks

Use the W1/H1 ceiling-audit physical acquisition identities, original centroid stores and calibrated high-res flags. Use only common singly charged monomer adducts [M+H]+, [M-H]-, [M+Na]+ and [M+NH4]+. Reuse the registered clean-z isotope-pair predicate: fragment anchor at least 5% base peak and more than 3 Da below precursor, satellite intensity .005–.80 of anchor, ±3 mDa mass tolerance, three isotope offsets and four fixed sidebands. Use scan identity and metadata only during extraction and load the exact query score labels after all flags are fixed. Keep unobserved or unsupported owners in the denominator. Report per-owner any true-offset and sideband hit rates and TIC summaries separately for M+1 and the union of the two M+2 channels.

Bound W1 C1/C2 perfect promotion opportunity among truth ranks 2–5 and supported isotope-like fragments. A sideband subtraction on the same outcomes measures possible enrichment and does not identify an isotope availability probability per owner. Price H1 on the older signed K128 ranking archive as an external acquisition check. No new structure feature or formula gets computed.

Predict W1 M+1 true-offset coverage exceeds the mean sideband by at least 10 percentage points (P=.75). Predict the W1 M+2 combined and sideband-subtracted top-five oracle is below +.01 (P=.75), and the M+1 counterpart has a point below +.02 (P=.65). A true-offset concentration does not prove which candidate's fragment produces the peaks. Reject a dedicated +.01 structural correction justified by this availability if even the perfect raw eligible upper bound is below .01. If enriched support is large, require actual fragment-origin localization on exact same-formula pairs versus offset and unrelated-view controls before assigning +.01 odds.

Floor one projected metadata pass, 6,279 short peak windows and bounded binary search for the 15 shifts. Forecast 2–25 CPU-s, active RSS .25–.65 GiB, under 1.1 GiB including projected file cache under normal conditions. Queue one CPU at priority 2 with 2 GiB cap because the mmap regions are large and the host is shared. H2 sealed, zero fits and GPU.

## 2026-11-28 · Read of held acquisition support

| Signal | W1 coverage, true spacing / mean sideband | W1 C1/C2 raw perfect top-five availability bound | W1 C1/C2 true-offset minus sideband bound [95% family interval] | H1 true-offset minus sideband bound |
| --- | ---: | ---: | ---: | ---: |
| M+1 | 69.35% / 20.29% | +.03423 [.02500,.04384] | +.02309 [.01544,.03118] | +.01212 [−.00524,.03204] |
| Either M+2 | 53.59% / 31.47% | +.03133 [.02223,.04126] | +.01290 [.00696,.01931] | +.01337 [−.00873,.03536] |

The same W1/H1 physical rosters provided 4,046/1,668 admitted scans across 1,664/127 covered owners. The W1 M+1 occupancy excess is 49.07 pp [47.03,51.10]. Its mean satellite TIC across admitted scans is 3.61%, versus a .040% sideband average. H1 M+1 is far weaker at .046% TIC against sidebands .012%. One H1 M+2 sideband alone averages 1.09% of scan TIC, higher than the true-offset proxy .051%. Chance and instrument artifacts are not exchangeable at all neighboring offsets. For the M+2 intensity diagnostic use per-scan maximum mass of the two offset channels, while occupancy and the ranking read use their union.

The >=10 pp W1 occupancy prediction held. Both preregistered regret-enrichment upper points were too pessimistic. The .02309 and .01290 numbers price coverage times ideal top-five action. They cannot distinguish useful fragment isotope signatures from redundant evidence already represented in the forward reader, and sideband subtraction is not an identified causal probability. Neither passes a decision gate. Require direct likelihood-ratio information at fixed mass support and exact same-formula rivals before sizing a contribution. The weak H1 comparison is a counterexample to uniform transport.

Brier .349 over three correlated availability events. MLQ 29888 used one CPU at priority 2. Measured .83 process CPU-s, .305 GiB process RSS, sampled .09 GiB cgroup anon and .82 GiB including page cache. No fits or GPU work. [Existing spacing predicate](2026-11-25_c3-iterate_formula-isotopes.md) · [Reproducer](../../data/tmp/ideate_system_20261128/isotope.py) · [Signed reduction](../../data/tmp/ideate_system_20261128/isotope.json)
