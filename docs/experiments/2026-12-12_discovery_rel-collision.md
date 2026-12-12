---
date: 2026-12-12
line: discovery
arm: rel-collision
status: completed
result: "38579 and 38600 TRAIN 18,038. One exact rooted answer alias, resolved by frozen price. None of 3,148 displaced Structure firsts within four changed sites. Removing every blocker within eight gains .00791 Joint vs .01074 Structure."
topics: inverse, architecture, dev-panels
code: scripts/discovery/rel_collision.py, tests/test_discovery_rel_collision.py
---

## 2026-12-12 · Can the reader distinguish the retained answer in principle?

Records searches for structure-envelope, rel-sites and rooted collision found [38456](2026-12-12_discovery_structure-envelope.md) with 22 owners sharing Morgan-2 and none sharing all 9,216 bits with another catalogue candidate, and [38525](2026-12-12_discovery_rel-sites.md) with only 138 incomplete graphs of 1,966,449 distinct receiver drawings. These do not test the new [reader](2026-12-12_discovery_rel-reader.md). The methyl branch on an 18-carbon chain can move from site 8 to 9 without changing the multiset of radius 0–3 neighborhoods. No root sees both the branch and a main-chain end, so the incidence of these neighborhoods is identical.

Use the signed TRAIN receiver menus and packed sites only. Attach [38502](2026-12-12_discovery_rel-issue.md) answers in the judge. Keep 18,038 supplied-formula owners including 1,188 outside events. For every retained answer, count its exact competitor equivalence class within the 128 returned hypotheses under the multiset of tuples of emitted rooted codes through each radius. Compare with separately counted marginal codes at every radius and with the actual tuple plus the exact frozen price gap. Compute tie-aware oracle RR@25 by placing the indistinguishable class first, misses at zero. Report the fixed-order price fallback within a class separately. This is an information bound under permutation invariance, with no learned parameters or score adjustment. It does not measure generalization or public performance.

Forecast 5–45 owners with an indistinguishable competitor through radius three, fewer than five still ambiguous with the exact price, loss under .001 RR from graph aliases alone. Expect most to reflect chain lengths beyond local reach. On every remaining tuple collision compare lossless paired color refinement at radius three, four and to stabilization. This separates emitted hash collisions, finite range and residual topology or packing failures. Give actual drawings from the existing isomer text arrays. No new storage, RDKit, model fit or GPU.

Before running, CPU fixtures under cpujob one CPU, 3 GiB, 27s. Expect 2–7 CPU-s (.002 CPU-h), .95 GiB peak RSS and .55 GiB anonymous versus 1.5 CPU-s and .4 GiB imports. Full census via cpujob two CPUs, 4 GiB, 54s. Forecast 7–24 CPU-s (.0067 CPU-h), 2.0 GiB peak RSS and .9 GiB anonymous. Floor approximately 3 CPU-s to import, verify 755 MB of sites and traverse the first color of up to 94.4 million padded atom slots. Resident minimum approximately .55 GiB imports plus one bounded block and menu axes. Screen with a necessary additive invariant of radius zero before computing deeper codes on each distinct survivor once. Validate against the reader and profile the first production block. This tests a frozen representation only.

### 2026-12-12 · 38577 and 38579

Four [fixtures](../../tests/test_discovery_rel_collision.py) passed in 2.43 pytest seconds with .45 GB sampled anonymous. The synthetic methyl shift separates at exactly radius four. [The census](../../scripts/discovery/rel_collision.py) used 3.112 CPU-s, 1.638 GiB peak RSS with .422 GiB sampled anonymous. The 32,768-graph first block took .0128s. The necessary screen, grouping and mapping took .5960s, production rooted codes of 38,964 distinct survivors .1483s and exact comparisons .0280s. Of 2,082,555 live answer–rival comparisons, 33,309 passed the necessary first-color test. All tied even under full radius-zero histogram equality. Actual score denominators include all 18,038 owners. The higher endpoint is 16,850/18,038 = .93413904. Reader SHA `f5385f7c`, script `fba31e07`, menu `5d586a96`, labels `49c2ceba`, graph inputs `b6dc1df3`.

| Evidence | Equal pairs | Affected owners | Maximum tied rivals | Oracle RR@25 |
|---|---:|---:|---:|---:|
| Root atom | 33,309 | 8,149 | 105 | .73841400 |
| Through one bond | 552 | 512 | 5 | .92676294 |
| Through two bonds | 13 | 13 | 1 | .93395886 |
| Through three bonds | 1 | 1 | 1 | .93412518 |
| Four independent histograms | 1 | 1 | 1 | .93412518 |
| Through three bonds plus price gap | 0 | 0 | 0 | .93413904 |

The forecast overstated alias counts and missed the cause. The sole pair belongs to owner 62537. SIDs 90501025 and 90501022, ranks four and six with prices 21.56531 and 21.16619. The peptide answer includes `NC(=O)C(C(C)CC)NC(=O)C(CCC(=O)N)NC(=O)C(C)(C)NC(=O)C`. Ignoring stereo, the alternative moves a carbon between side chains, giving `NC(=O)C(C(C)C)NC(=O)C(CCC(=O)N)NC(=O)C(C)(CC)NC(=O)C`. The 48-site representation indicates packing loss and cannot split them even with collision-free refinement to stabilization. Preserving original price order within this equivalence class also reaches .93413904. Perfect joint incidence buys zero extra exact identities over independent histograms. The [observed .01367 RR drop when scrambling sites](2026-12-12_discovery_rel-reader-grade.md) therefore measures sensitivity of learned responses, including out-of-distribution inputs. It cannot be explained by losing exact graph identities. This bound gives a perfect reader access to its entire set of input codes, well before its 48 reduced responses.

### 2026-12-12 · Near-equality and the exact source of the one collision

Search for site distance, near-alias and structure-envelope found 38456 but no count of near-equal rooted histograms. [38570 and 38580](2026-12-12_discovery_rel-reader-grade.md) give the pinned joint, prior and Structure grades and identify 3,148 native firsts displaced by joint. On these three fixed orderings, measure the minimum number of tuple replacements between the retained answer and every rival that outranks or ties it. Match identical roots with multiplicity. Estimate the maximum score recovered by removing all such rivals within four and eight replacements or half the graph. For exact leaders, separate displacements of Structure firsts. Compare tuple distances with the maximum separate histogram distance to ask whether aligning the radii usually makes close rivals more distinct. Expect fewer than 5% of Joint's displaced firsts within four changed sites, less than .010 RR oracle gain there and less than .003 of the joint vs Structure gap explained by these errors. The few exact ties and large learned losses make widespread ranking changes among clearly distinct local environments more plausible. This is a descriptive measurement on fixed TRAIN scores. No causal or public inference.

Use the existing drawing cache to check 63 sites and full-width atom and bond neighborhoods on the single alias. Predict that 63 may still contract the distinction, while the original neighborhoods differ by radius one. Extra script `scripts/discovery/rel_collision_near.py`. Under cpujob one CPU 3 GiB 27s fixture as before. Counterfactual audit two CPUs, 4 GiB 39s, estimated 5–15 CPU-s (.0042 CPU-h), 1.8 GiB peak RSS and .95 GiB anonymous vs 3 CPU-s and .6 GiB imports, signature checks and bounded indexing. Compute colors only once over the union of actual blocker addresses. No new GPU work, labels, training or stores.

### 2026-12-12 · 38598 and 38600

Six fixtures passed in 2.76 pytest seconds, .47 GB sampled anonymous. [38600](../../scripts/discovery/rel_collision_near.py) reproduced the three frozen RR values within 1e−12 of [38570](2026-12-12_discovery_rel-reader-grade.md). The union comprised 309,162 owner–rival pairs and 310,710 distinct drawings. Oracle deletion uses the correct key to remove selected rivals and is unavailable for inference. These counters describe the complete issued population. Ties use expected competition credit for RR, first issued index for leader counts.

| Ordering | Higher or tied rivals | Wrong leaders | Median changed roots vs wrong leader | RR gain ≤4 | RR gain ≤8 | RR gain ≤half |
|---|---:|---:|---:|---:|---:|---:|
| Structure | 102,525 | 8,621 | 19, median share .8750 | 0 | .01074 | .03891 |
| Prior | 180,606 | 10,600 | 20, median share .9524 | 0 | .00832 | .03176 |
| Joint | 175,941 | 10,634 | 21, median share .9583 | 0 | .00791 | .03085 |

Of the 3,148 Structure firsts displaced by Joint, zero replacements are within four site changes, 102 within eight, and 398 within half the sites. The median changed count is 21, the median fraction .9565. The Joint vs Structure deficit grows by .00282 after removing all blockers within eight. For the displaced firsts, moving from the largest individual histogram distance to the joint distance increases the count in only 124 cases, by .0403 sites on average over all 3,148. The median fraction changed over all blocking pairs in each arm is 1.0. A single edit can change many radius-three codes, so these numbers say how distinct the inputs are to this reader, leaving chemical and spectral similarity open.

Both colliding peptides have 82 atoms. The original eight atom features give equal histograms. Their exact one-bond environments differ. The 63-site encoding distinguishes them even at radius zero via changed contracted atom descriptors, contrary to the forecast. Neither graph is fully recovered, with 128 of 166 edges retained across the two drawings. This test uses the topology of one affected pair. It cannot establish an accuracy gain from expanding the site budget. The historical lists have [different contraction exposure](2026-12-12_discovery_rel-sites-wide.md).

The useful question for the next reader is how it assigns reliable evidence to these many distinct environments. A larger code vocabulary alone can recover at most .00001386 through exact disambiguation before price and zero after price on this population. More expressive context can still improve the quality of learned comparisons. Distinguish this from the separate ceiling imposed by the 1,188 search misses.

38600 spent 5.675 process CPU-s, 1.903 GiB peak RSS and .818 GiB sampled anonymous, within the predicted CPU and anonymous budget. The mapped inputs contribute .75 GiB of file pages at peak anonymous usage. Reproduce with `scripts/host/cpujob --mem 4G --threads 2 --name rel-collision-near --time-limit 39s -- env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=2 .venv/bin/python -m scripts.discovery.rel_collision_near`. For the exact scan use `scripts.discovery.rel_collision` under the same admission, 54s limit. No new data retained.
