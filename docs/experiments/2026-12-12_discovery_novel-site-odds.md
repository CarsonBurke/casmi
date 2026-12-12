---
date: 2026-12-12
line: discovery
arm: novel-site-odds
status: completed
result: "40683 FIT. 519 reachable unlisted generated-only RR .17036→.22054 (+.05018 simultaneous [.01874,.08163]) NLL 5.54029→4.91290. Matched omissions 620 .18318→.25218. Deterministic opportunities 56 .19653→.17003."
topics: generation, writer, c3-absent-truth, np-chemistry, training-recipe
code: src/casmi/inverse/novel_site.py, scripts/discovery/novel_site_mix.py
scratch: data/tmp/discovery_novel_site_20261212/
---

## 2026-12-12: novel-site-odds (discovery)

Records search for cross-parent site placement found [40290](2026-12-12_discovery_rel-placement.md) showing paired assignment .83048 RR among 605 nontrivial natural opportunities given a correct donor. [40604](2026-12-12_discovery_novel-operator.md) scored .14118 among the 519 reachable natural FIT owners with uniform positive supervision and uniform site probability, .43505 under an intervention forcing the correct site on correct donors. [40646](2026-12-12_discovery_rel-branch.md) now supplies the complete held-family assignment log probabilities over competing legal alternatives. [40603](2026-12-12_discovery_analog-presence.md) found useful physical source arbitration in an exposed earlier public-resource menu. Its odds and labels are excluded from this FIT experiment.

What fraction of the operator upper bound is retained after resolving competing positions and marginalizing routes? For each distinct complete graph within an owner, sum the joint probabilities of each mechanism that could produce it. Normalize operators exactly once per owner and placements exactly once per operator. Sum over certified graph aliases. Include every competitor, including catalogue matches. Use the frozen physical 40543 support without ranking changes, crossed with 40598 and 40646 predictions. Both models are held by family within each upstream exclusion fold. No new supervision, no fitting to held predictions, no molecular identifiers in the scores.

Primary policy uniform-positive operator supervision × paired site. Compare against measured parent and uniform-operation allocation × native site, measured × paired, uniform-positive × native, inverse terms, one cut, away from parent and formula, omission-only, then any-operator, graph-marginal, genuine-only and omission-only operators × paired. For scale include the original uniform-site RR under uniform-positive supervision from 40604. Freeze all selected scores before reading 40558 targets, report graph NLL and tie-aware expected RR within 25 against the complete candidate menu, simultaneous family intervals across contrasts. Primary panel 519 of 1,790 genuine absences with support. Separately show 620 of 1,539 matched catalogue omissions, plus stratification by independent parent count and singleton opportunity. Exact drawing identity only. Estimate .285–.345 genuine RR primary, .218 measured × native, .045 advantage for uniform vs measured at fixed paired assignment, .018 for paired vs native at fixed uniform. Expect smaller gains under single-parent / single-position scarcity. No claims on aliases, exportable coverage, catalogue odds or public scores.

Fixture CPUjob one CPU 2G 42s .002 CPU-h .70 GiB RSS vs .001 CPU-h and .36 GiB imports and JIT. Issue CPUjob 2 threads 4G 72s .009 CPU-h 2.45 GiB RSS 1.3 GiB anonymous vs .004 CPU-h .94 GiB for authentication, ~190M log marginals, one contiguous output stream. Grade CPUjob one CPU 4G 53s .006 CPU-h 2.13 GiB RSS 1.2 GiB anonymous vs .002 CPU-h .83 GiB authenticated fixed inputs, one pass over recovered graph probabilities, family intervals. Final competition and absolute native tests are distinct questions to register separately.

### 2026-12-12: Held-family read

40672 two exact probability and hostile support checks passed in 2.62s, .11 GiB anonymous measured by cpujob. [40678 issue](../../data/tmp/discovery_novel_site_20261212/issue.json) 179e6614504070857c6cc9af593d172f6843c536c994043cec6c66f481f3e419. 1,952,157 legal nonempty operations, 15,900,277 positions, 15,315,024 owner–graph pairs. Maximum incoming normalization error 1.60e−6. Aggregated in float64, log probabilities stored in float32. Process CPU 6.92s, peak RSS 1.93 GiB and anonymous 1.01 GiB.

[40683](../../data/tmp/discovery_novel_site_20261212/read.json) 3fab9eb47c71c996c2e9494dca8723f5b198c10f0ee0ec973e13279125288990. 3.66 CPU-s, 1.56 GiB RSS and .79 GiB anonymous. Family-simultaneous intervals over twelve comparisons per metric. Genuine and matched-omission controls retain all generated competitors including proposals already listed in the catalogue.

| Operator | Site | Genuine NLL | Genuine RR | Genuine firsts | Omission RR |
| --- | --- | ---: | ---: | ---: | ---: |
| Measured | Native | 5.54029 | .17036 | 46 | .18318 |
| Measured | Paired | 5.25030 | .18105 | 51 | .20214 |
| Uniform positive | None | 5.88119 | .14118 | 42.42 | .16665 |
| Uniform positive | Native | 5.20305 | .19982 | 62 | .23170 |
| Uniform positive | Inverse | 5.09822 | .21791 | 68 | .24366 |
| Uniform positive | One cut | 4.91430 | .22241 | 70 | .25327 |
| Uniform positive | Paired | 4.91290 | .22054 | 68 | .25218 |
| Any operator | Paired | 4.92075 | .21064 | 62 | .24811 |
| Graph marginal | Paired | 4.95066 | .21087 | 62 | .23924 |
| Natural only | Paired | 4.99700 | .21032 | 62 | .23097 |
| Omission only | Paired | 5.10641 | .19255 | 58 | .23152 |

Primary 519 genuine graph NLL Δ−.62740 [−.78031,−.47448], expected RR +.05018 [.01874,.08163], first probability +.04239 [.00046,.08432] vs measured × native. At paired assignment, uniform-positive supervision over measured +.03949 [.01019,.06878]. At fixed uniform-positive, paired vs native +.02072 [.00271,.03873], vs one-cut −.00187 [−.00754,.00380]. 620 matched omissions primary +.06900 [.04201,.09600] vs measured × native. Primary fell below the .285–.345 genuine prediction, despite both interventions helping. Conditional assignment given the correct source was a weak guide to actual graph assignment in competition with other plausible sources.

Among the 344 genuine cases with one distinct positive parent, measured and native .12860→.15097 primary. Two (119 cases) .21949→.32145, three or more (56 cases) .32243→.43347. Among 56 cases with only deterministic correct operators, uniform-positive × uniform-site .23973 falls to .17003 under paired placement. This is possible even when every correct site receives probability one because conditional placement boosts wrong rivals too. For 463 with at least one nontrivial correct opportunity the same comparison improves .12926→.22665. Retain absolute physical scores even on singletons and test a normalization across all graphs together. Catalogue comparison and alias handling remain separate.
