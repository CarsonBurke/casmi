---
date: 2026-12-12
line: discovery
arm: novel-operator
status: running
result: unknown
topics: generation, writer, c3-absent-truth, np-chemistry, training-recipe
code: scripts/discovery/novel_operator.py, src/casmi/inverse/novel_operator.py
scratch: data/tmp/discovery_novel_operator_20261212/
---

## 2026-12-12: novel-operator (discovery)

Records search for conditional parent operator, shift and donor assignment found [40290 conditional site placement](2026-12-12_discovery_rel-placement.md), [39934 event and donor loss](2026-12-12_discovery_rel-fit-contact.md), [40052 inverse oracle](2026-12-12_discovery_novel-fit-unlisted.md) and [40475 pre-operator support](2026-12-12_discovery_novel-full-sources.md). The measured calibrated 512 distinct-source policy retained 519 of 1,790 truly unlisted keys but only 70 first parents. Use only this fixed policy including the 512th-score displacement threshold. Restrict to the 3,329 FIT recipients already approved. Never use target witnesses or catalogue presence as input features. Retain all physically legal competitors including graph products duplicating known keys. Verify exact operator recovery independently of reverse-site addresses by comparing certified 40479 and 40491 product identities against the signed native target identity store, allowing no extra or missing positives.

Every proposal is an owner, parent graph, donor edit and physical site. The total probability of a graph sums over all parent and operator pairs able to issue it. Predict useful parents by comparing the conditional event of any viable source with the conventional uniform-positive objective and with the marginal likelihood of the emitted graph under uniform position uncertainty. Treat all placements in the same operator yielding an identical graph as one observed event. Separate donor-op selection from site conditioning and from source arbitration. Count support over distinct parents and correct for competing child count. Corroboration across legal witnesses must distinguish independent parents from multiple operators of the same source. No donor chemical identifier enters the law. Baseline prior is the 40475 score over each legal origin, conditional on active nonempty operations, split uniformly across operators sharing a displacement.

Forecast 519 genuine and 620 omission cases with a legal target site after correct closure, 2–3M measured operations, fewer than 2M nonempty. Expect among genuine contact cases at most 60 first observed graph positions under the baseline operator choice and uniform placement. Predict better correction via conditioned likelihood by at least .03 RR and .12 nats on graph event likelihood, with larger gains on synthetic omissions. Penalizing uniform sibling count should help when one operator presents many alternative sites. Multiple parent routes could reverse this prediction when a supposedly large fan-out mostly repeats the same products available from concentrated alternatives. Exact attribution remains unresolved.

First build the physical operator graph and agreement features, excluding labels. CPUjob 2 threads 4G 60s estimate .006 CPU-h, 2.6 GiB RSS and 1.85 anonymous versus .003 CPU-h and 1.25 GiB planned arrays, authentication and one sparse projection. Separate CPUjob for positive and mass checks .009 CPU-h 2 threads 4G 68s expected 2.4 GiB RSS 1.45 anonymous vs .003 CPU-h 1.0 GiB signed projection, existing certificate checks, label reads and eligibility counting only. The previous reverse audit retained successful moves but no failed-move audit by owner. Count eligible topological operations and catalogue formula access directly with cached graph arrays, computing no candidate graph anew. Reuse 40052 successful witnesses as the only supervised positive source. Fixture CPUjob 1 CPU 2G 45s .003 CPU-h .63 GiB RSS vs .001 CPU-h .45 GiB imports and first compile. GPU objective, fold protocol, controls and budget registered after this diagnostic.

### 2026-12-12: 40543 physical graph and 40558 positive contact read

40533 passed owner-local vote, exact alias, empty owner and uniform mass controls in 1.30s and .09 GiB anonymous. [40543 physical projection](../../data/tmp/discovery_novel_operator_20261212/physical.json) 7889b4f4d4f4af43ca60f90f7f34086c37a0a4a7fc6f689c55c3fa51dd1049a0. 2,332,625 admitted parent operations, 1,952,157 nonempty, 15,900,277 legal sites and 15,315,024 owner–graph pairs across 3,329 FIT owners. Median 598 operations and 4,456 candidate graphs, maxima 820 and 11,630. 336,120 graphs have at least two independent originating parents, 15,888 at least four. 7.46 CPU-s 2.05 GiB RSS 1.21 anonymous.

[40558 targets](../../data/tmp/discovery_novel_operator_20261212/targets.json) 12e042fcc0419463e21f3091e95ffaac33f7ec88962a47966727cc58ab54ea69. 5.74 CPU-s 1.60 GiB RSS .97 anonymous. Counted the same 1,244,708 raw reverse movements as 40052 by local valence alone. Every FIT case has legal edits and at least one permitted catalogue source formula. All 2,371 exact graph-positive operator positions in the calibrated arm matched independently certified 40052 contacts. Among 1,790 true absences, 672 have a required donor graph in the allowed catalogue (1,118 lost to physical topology or unsupported operations despite median 68,886 source positions at compatible compositions). 519 reachable at 512 donors, 153 lost. Among 1,539 synthetic omissions, 763 have a donor and 620 remain. The earlier absence of target formulas cannot be assessed under this FIT selection.

| Conditional read | n | True operations | Single-site | Any operator NLL | Graph NLL | RR | Expected firsts | Correct-site diagnostic RR | Correct-site firsts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genuine | 519 | 851 | 148 | 4.62346 | 6.20340 | .11955 | 36.60 | .33785 | 140.5 |
| Matched genuine | 441 | 694 | 107 | 4.65154 | 6.25587 | .11703 | 31.90 | .33572 | 117.5 |
| Matched synthetic | 620 | 1520 | 276 | 4.62009 | 6.14428 | .12779 | 45.83 | .34153 | 170.0 |

The correct-site intervention sends the full mass of each true operator to its target while every other operator remains exchangeable. All reciprocal ranks are tie-aware over generated graphs alone. No reallocation of operator probabilities, actual site inference, catalogue competition or export is included.
