---
date: 2026-12-11
line: discovery
arm: bridge-checks
status: completed
result: Blind development 58/159 natural vs 29 shuffled, 28 fragment-only shuffled, 18 precursor plus priors. Exact Hit@25 family sign p=.000011, joined p=.000265. 49 hits at nearest T ≥ .50.
topics: shortcut-leakage, generation, c3-absent-truth, retrieval-recall, eval-protocol
scratch: data/tmp/bridge_checks_20261211
---

## 2026-12-11 · Independent checks on measured assembly

This is a retrospective stress test of [36542](2026-12-11_discovery_far-proposer.md), selected because 58/159 versus 29 shuffled was surprising. [The panel](2026-12-11_discovery_far-panel.md) already guards whole-structure overlap. The [assembly rule](../ideas/measured-bridge-assembly.md) also rewards exact local matches. The [source study](2026-12-11_discovery_far-proposer-source.md) separately assesses source concentration. Only the existing 739 development owners, 4,492 training owners, their frozen inputs and existing cached chemistry are in scope.

### Before rerunning

Rebuild the rooted dictionary and spectral matrix from the signed compact training files. Require equality of the complete postings and all values. Remove acquisition identities, equipment, order and original owner names. Reverse the scan rows, retain only grouping, precursor, adduct and peak arrays, and reproduce all ordered answers including misses. Test exact reused scans and matching contiguous runs of eight peaks across roles irrespective of precursor. Expect no change or complete reused rich scan.

The original shuffle can move the intact precursor into the scorer's fragment window. Freeze two additional controls on all owners before reading the judge. Permute intensities only among positive peaks actually seen by the scorer, preserving their multiset and all excluded peaks. Separately remove fragment evidence including cosine, keeping precursor error, the same grammar, empirical attachment rules and frequencies. Expect both below 45/159 natural hits. A strong rise from the original shuffle would narrow the evidence attributed to intensity alignment.

Check every roster, grade by matching emitted route IDs to independently reconstructed canonical witnesses and compare both original grades. Include unsupported queries in every primary denominator. Report stage losses separately. Check the protected relationships and compute the largest shared rooted heavy fragment. A local analogue has a shared rooted skeleton leaving at most two heavy atoms on each side unmatched. Test whether over half of natural hits admit this path despite the .65 whole-fingerprint cutoff. Join reported families across repeated rooted heavy skeletons spanning at least half the answer with at least four atoms. Compare owner means, equal-family and largest-influence deletion. Use exact paired two-sided sign symmetry tests for Hit@25 and family sign flips for RR for the original comparison. Show multiplicity across four populations and two outcomes. Family symmetry is an assumption. One shuffled draw and post-selection preclude confirmatory testing or a leaderboard prediction.

Two threads under cpujob, 0 GPU. Fixture imports and checks have ~1 CPU-s minimum, predict 2–8 CPU-s and .6 GiB anonymous, 2G cap. Dictionary and four-policy replay minimum ~8 CPU-s from 137k rooted records, 513M mass-legal routes and 74k retained drawings. Predict 13–27 CPU-s, under .9 GiB anonymous and ~2 GiB RSS, 4G cap, 57s limit including startup. Working arrays ~100 MiB plus imports and mapped pages. Independent closure and grading minimum ~2 CPU-s to gather cached drawings and keys, compare ownership, and index matches. Predict 4–14 CPU-s, .8 GiB anonymous and ~2 GiB RSS, 4G cap, 36s limit. Use only previously computed canonical keys. No new fits, held populations or tuning.

### 2026-12-11 · Control lock

36570 caught a mixed-integer fixture construction error. 36574 passed three issuer fixtures after making m/z floating point. 36576 rebuilt the complete compact training signal, 95,174 rooted sides, their postings and priors. Replacing owner identifiers, stripping all auxiliary fields and reversing row order reproduced all 739 ordered lists per arm. No query scan matched a training scan exactly after sorting. None shared eight consecutive sorted m/z and intensity pairs rounded to 1e−4 Da and 1e−6 recorded intensity, ignoring polarity and precursor. This does not exclude edited copies or source effects. The narrower permutation changed 1,340 scans. All four lists of ordered route IDs and the donor sizes are frozen in `routes.npz`, digest 7f09d97ee5aff159ee93d4c75c73ee4b5fbf2c683d3d09608c782bb10fda1820. Issue receipt 6c53f5a69b567d0274e34b87407825a5d134db2c1a4963c0efd116ebd17c91ee. 16.62 process CPU-s, .72 GiB anonymous, 1.84 GiB peak RSS and 3.80 GiB scope total including mapped pages.

Use exact integer RR units from the least common multiple of 1–25 to avoid losing ties in sign tests. Enumerate all signs up to 16 nonzero family contrasts. Otherwise draw 131,071 symmetric signs with plus-one correction. Bonferroni factor eight for the original family definition on the four fixed cohorts and two metrics. Alternative groupings and additional controls remain sensitivity analyses.

### 2026-12-11 · Read and limitations

36617 matched all 1,069 mass and 761 canonical witnesses in aggregate, the stage counts, both hit totals and both mean reciprocal ranks in each stratum. Every score below counts all owners in the row. Scores are Hit@25 count / mean RR@25. The last four columns assign each factual miss to its earliest failed stage.

| Population | n | Factual | Original shuffle | Visible-only shuffle | Precursor + priors | No split | Mass miss | Key miss | Rank miss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 739 | 122 / .07342 | 79 / .03393 | 75 / .03348 | 66 / .02517 | 470 | 24 | 11 | 112 |
| Natural | 159 | 58 / .19351 | 29 / .05980 | 28 / .05227 | 18 / .01681 | 40 | 8 | 6 | 47 |
| Hidden | 324 | 41 / .04768 | 32 / .03060 | 32 / .03702 | 29 / .02779 | 244 | 5 | 1 | 33 |
| Catalogue controls | 256 | 23 / .03139 | 18 / .02207 | 15 / .01734 | 19 / .02706 | 186 | 11 | 4 | 32 |

Conditioning on 105 reachable natural cases would inflate 58/159 to 58/105, and .19351 to .29303. The restricted shuffle left excluded peaks fixed and had similar performance to the original. This supports an intensity-alignment effect on this panel. Each shuffle is a single draw. The precursor + priors arm retained measured adducts, all mass windows, donor frequencies, allowed attachment elements and the same tie rule. The 18 hits there demonstrate some reach with no fragment evidence.

Direct cross-role checks found no shared owner, family, opaque ID, truth key, alias closure, original scan, skeleton or nonempty scaffold. Integer all-pairs comparison of existing Morgan bits gave maximum T=.64935065. My local analogue prediction failed. Only 6/159 natural cases had a rooted heavy side within two unmatched heavy atoms of both target and training owner, even allowing bond orders to differ. Two were factual hits. Nine had at least one exact reconstruction with both sides available from one donor, including five hits. These are existence checks, independent of which route won. A stronger caveat is the fingerprint distribution. Among 110 with nearest T in [.50,.65), there were 49 hits vs 25 original shuffled. Among 49 with nearest T below .50, there were 9 vs 4. Almost 85% of natural hits came from the upper band. These comparisons use cached fit drawings and observed roles. They do not exclude every possible partial match.

Of 159 natural cases, 23 hit in both original arms, 35 factual alone and 6 shuffled alone. Joining families with repeated rooted heavy skeletons of at least four atoms and half the answer reduced 125 natural groups to 60, largest 32. Across the full roster 599 reduced to 450. The joining rule connected owners transitively across all strata before subgrouping. Natural paired RR was +.13371, +.13754 if weighting each original family equally, +.14312 if weighting each joined family equally. Deleting any single joined group left +.12045 to +.14091.

| Factual vs original shuffle | Exact Hit sign p | RR sign p (sampled) | Hit p × 8 capped | RR p × 8 capped |
| --- | ---: | ---: | ---: | ---: |
| All | .00000170 | .00001526 | .00001361 | .0001221 |
| Natural | .00001086 | .00000763 | .00008687 | .0000610 |
| Hidden | .09314 | .06738 | .74512 | .53900 |
| Catalogue controls | .26685 | .35572 | 1 | 1 |

Joined natural group sensitivity gave exact Hit sign p=.000265 and sampled RR sign p=.00001526. The natural original RR estimate reached the simulation floor. The sign comparisons assume independent symmetric family contrasts. The eight-way adjustment only covers the stated comparison table. Neither adjustment nor joining can repair selection of a surprising result, unmeasured dependence, or a common acquisition environment. [All 159 natural owners carry GNPS labels](2026-12-11_discovery_far-proposer-source.md). The controls support an effect for these same development owners. They offer no estimate of transfer to the hidden leaderboard population.

36614 passed eight fixtures, 36633 passed all 17 including direct corruption probes for every protected role. 36617 used 4.70 process CPU-s, .55 GiB anonymous, 1.53 GiB peak RSS and 3.80 GiB total including mapped pages. The [issuer](../../scripts/discovery/bridge_checks_issue.py), [accounting](../../scripts/discovery/bridge_checks.py), [judge](../../scripts/discovery/bridge_checks_grade.py) and [fixtures](../../tests/test_discovery_bridge_checks.py) use only existing signed artifacts and the shared cache in read-only mode. The issuer's replay checks reconstructibility without source fields. It does not enforce OS-level isolation. Controls share the original scoring kernels, chemistry certificates and canonical key store. The independent parts are fit reconstruction, input projection, controls, direct mass arithmetic, witness-route membership and statistical accounting.

Aggregate `data/tmp/bridge_checks_20261211/report.json` SHA 4a0f963640355feb7b5590255b622ea6de344a712a4ddeeda8bef68fc6b571d9. Keep the co-located `issue.json` and `routes.npz` as grading inputs only. The issue directory is exclusive, so reproduction with existing controls starts at the judge. Run `scripts/host/cpujob --mem 4G --threads 2 --name bridge-checks-grade --time-limit 36s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.discovery.bridge_checks_grade` to recompute the aggregate. Runtime and memory metadata change its digest.
