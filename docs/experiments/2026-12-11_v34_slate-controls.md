---
date: 2026-12-11
line: v34
arm: slate-controls
status: completed
topics: eval-protocol, shortcut-leakage, shortlist, metric-key
result: "839 dev. Mask AUC from proposal counts and geometry .8001 [.7533,.8440] within library and panel fold, .5768 [.5225,.6293] holding library out. Omit the answer from route counts and .7760 becomes .4767 on reached owners."
---

## 2026-12-11: slate-controls (v34)

### 2026-12-11 · Registered negative controls

Could a system detect the historical masked condition without reading the spectrum? [Direct](2026-12-11_discovery_choice.md) fixes 34,615 canonical alternatives on 845 development owners and [the slate projection](2026-12-11_v34_slate-inputs.md) reuses this support. [Leader evidence](2026-12-11_discovery_leader-channel.md) found 221/238 masked answers generated on that shortlist, 569/607 member answers retrieved, and no masked PUB cell. A class shortcut might improve the simulated member/generated decision with no transferable gain. Search for mask prediction and slate controls found no matching mask-classification read on this support.

Judge-only, no RR, tuning, ranking, or per-owner exports. Assemble the original Direct union, verify ordered key digest and signed geometry, then discard keys, scores, ranks and order. Test width only, counts by proposer (search-only, shared, writer-only), those counts split by catalogue retrieval, unordered pairwise Morgan overlap summaries, and their joint evidence. Include acquisition library alone as a diagnostic for selection and library plus joint evidence. For a placebo, reassign each joint feature vector to another owner in its library and fold before fitting, using no labels. The support was itself proposed using spectra and a historical masking policy. These probes withhold direct spectrum access only. Never feed any mask-derived result to a ranker.

Fit the same generic histogram gradient boosting classifier in every arm, 40 trees with at most five leaves, learning rate .1, minimum 20 examples per leaf, L2 of 2 and no early stopping. Refit after deleting the same exposed writer families as Direct. Hold out each panel fold and each library, always removing every relative of any held owner from training. Report the binary mask AUC comparing masked and member only within each held fit, pooling by number of pairs. Also restrict pairs to an identical source library, report NP and Enveda separately, and count one-class strata without manufacturing an AUC. Report family bootstrap 95% intervals from 4,096 common resamples conditional on fixed fits, including paired differences vs placebo. These are descriptive diagnostics on an already reused panel.

Predict library alone exceeds .70 in panel folds but is exactly .50 within library. Most widths should equal 41, with width AUC below .55. Joint evidence should exceed .60 on ordinary folds and lose at least .05 under source matching. The primary challenge is whether its within-library AUC exceeds .55 on exposure-purged, library-held refits and beats the placebo with a positive lower paired bound. A pass flags a potential shortcut. A failure cannot certify transfer or refute a richer shortcut. Neither read identifies any gain on naturally absent structures.

Use scripts.v34.slate_controls on main under cpujob, one CPU, 3G cap, 43s, 0 GPU. Minimum one narrow signed read of the Direct source, W1 provenance and cached pair counts, one set of fit exclusions plus grouped AUC computations (~2 CPU-s and .55 GiB). Expect 6–20 CPU-s (<.006 CPU-h), <1.5 GiB peak RSS. Unit fixtures <.002 CPU-h and .7 GiB, cap 2G. Retain only a small aggregate diagnostic under data/tmp/v34_slate_controls_20261211/. No protected input or new chemistry.

### 2026-12-11 · Primary read and mechanism prediction

[36895](../../data/tmp/v34_slate_controls_20261211/report.json) took 2.75 CPU-s, .630 GiB RSS, .39 GB peak anonymous. SHA256 c564e246. 36893 passed five unit tests. All 34,615 keys agree in order with the [slate input](2026-12-11_v34_slate-inputs.md), SHA256 of ordered slots 1cf1dad8. Independently reconstructed proposer and generated indicators agree with [slate priors](2026-12-11_v34_slate-prior.md), SHA256 7f7e199a and 445a613a respectively. The best drawing rule and an any-catalogue-witness rule differ on one alias. 21,125 search-only, 3,105 shared and 10,385 writer-only keys. Their generated counts are 8,032, 1,270 and 10,385. 842 of 845 slates have width 41. Geometry features are mean, SD, max and share ≥ .65 of all pair Tanimotos and mean and SD of their fingerprint union sizes.

| Mask classifier on 839 purged owners | Panel folds | Same library within panel fold | Whole library held out | Held NP | Held Enveda-180 |
|---|---:|---:|---:|---:|---:|
| Width | .5000 | .5000 | .5000 | .5000 | .5000 |
| Proposer counts | .5583 | .4444 | .4161 | .4352 | .4082 |
| Proposer × generated counts | .7643 | .7620 | .5246 | .7375 | .4363 |
| Geometry | .6833 | .5418 | .5461 | .5644 | .5384 |
| Joint | .7999 | .8001 | .5768 | .6194 | .5591 |
| Library | .7701 | .5000 | .5000 | .5000 | .5000 |
| Joint + library | .9170 | .8033 | .5839 | .6350 | .5626 |
| Reassigned joint | .6720 | .4980 | .5175 | .4968 | .5261 |

Purging three exposed writer families retains 839 owners in 578 families, 235 masked, 604 members. NP has 94 masked and 99 members, Enveda-180 has 141 and 159. The remaining 346 have no masked counterpart in the same library. There are 28,487 comparable pairs within held panel fold, 6,341 within both fold and library, 31,725 within a held library. Pair counts are dependent. All intervals below resample shared families. Source matching alone did not remove the joint signal, falsifying the .05-drop prediction. Matching both fold and library gives .80011 [.7533,.8440], paired difference +.30208 [.2292,.3695] over reassigning features in that same block. Holding the library out drops joint to .57677 [.5225,.6293], +.05926 [−.0183,.1360] vs reassigned. The primary challenge fails the paired bound. The proposer × generated arm scores .73753 [.6745,.7994] held NP versus .43628 [.3738,.4983] held Enveda-180. These are opposite effects despite the same classifier and features. On full 845 in 581 families the within-fold-and-library joint AUC is .78515 [.7364,.8288], whole-library .56277 [.5075,.6152], paired +.03860 [−.0380,.1110]. Scores are descriptive on reused development support. Even reassignment preserves library differences, visible in its pooled AUC.

[Upstream loss](2026-12-11_discovery_upstream-loss.md) showed the deliberate masks changed catalogue support. [Provenance](2026-12-11_posterior_proposal-intervention.md) identified that proposal identity can affect scoring. Is the probe picking up the route of a single answer-bearing key or the rest of the slate? This is a post-primary explanation check. Freeze the original proposer × generated classifier in each split after the writer-family purge. At the judge only, on the common answer-present population, subtract the true key's one count at evaluation. Compare this with the expected mask probability after subtracting one uniformly selected key from the same proposer category as the answer or, separately, one uniformly selected key from the entire slate. These are AUCs of mean predictions, with exact marginalization over at most six distinct count vectors. Fit on unchanged training data including misses. Keep the missing counts explicit. Never change issued lists. Report original and omitted contribution means per source and class, using the new signed slate and prior projections and the same family resamples as the primary result. Expect removing the actual key to lower within-fold-and-library AUC at least .10 vs a proposer-matched deletion. If so, channel-specific reconstruction of the withheld key can explain part of the probe. If it remains high, the surrounding slate needs inspection. Subtracting a contribution leaves the upstream support fixed and can itself induce a signature.

One CPU on cpujob, 2G cap, 19s, zero GPU. The previous 2.75 CPU-s read bounds most work. Floor one narrow signed read plus 13 fit groups, 4,096 paired resamples and exclusions, about 1 CPU-s/.3 GiB. Expect 1.5–6 CPU-s (.002 CPU-h), .6 GiB RSS. Fixtures as above.

### 2026-12-11 · Diagnostic ablation

[36952](../../data/tmp/v34_slate_controls_20261211/routes.json) took 1.35 CPU-s and .492 GiB RSS, .30 GB peak anonymous. SHA256 08de2761. 36946 passed six tests. Reconstructed channel arrays exactly agree with the independent shortlist and prior projections (7bf65f43 and e1b477c9), including the one alias noted above. Both classifier splits reproduce every primary matched route AUC and interval. Of 839 purged owners, 787 have a truth key and 52 miss (17 masked, 35 members). Of the 787, 312 lack a masked counterpart in their library, leaving 183 NP and 292 Enveda-180 owners for this within-library diagnostic.

| Mask AUC on reached owners | Original | Uniform subtraction | Same proposer subtraction | Answer subtraction | Answer minus same proposer, 95% family interval |
|---|---:|---:|---:|---:|---:|
| Panel folds, within library | .77604 | .77367 | .67949 | .47667 | −.20282 [−.2421,−.1650] |
| NP only | .75567 | .75966 | .74341 | .57879 | −.16462 [−.2365,−.0992] |
| Enveda-180 only | .78380 | .77901 | .65515 | .43778 | −.21737 [−.2671,−.1724] |
| Held libraries | .53627 | .53698 | .52273 | .43632 | −.08641 [−.1084,−.0657] |
| Held NP | .76038 | .77263 | .73800 | .57773 | −.16026 [−.2143,−.1063] |
| Held Enveda-180 | .44798 | .44415 | .43793 | .38062 | −.05731 [−.0776,−.0394] |

The answer was shared between writer and search and identified as generated on 170/218 reached masked owners versus 1/569 reached members. Within NP the mean number of shared generated keys was 2.059 masked and .827 members. Omitting the answer changes those means to 1.247 and .827. Enveda-180 has 2.301 and 2.208, becoming 1.541 and 2.201. Within Enveda-180 shared catalogue counts are .556 masked vs 1.453 members, becoming .556 vs .585 without the answer. Each library carries different evidence, partly because its other candidates have different proposal provenance. In particular a rule trained to privilege shared generated counts in one library may mislead on the other.

The first probe can exploit a footprint of the simulation. A substantial part involves recovering a masked answer among proposals that read the spectrum upstream. Inferring mask identity this way does not establish a direct label leak or reveal which key is correct when a catalogue genuinely lacks the structure. Subtracting the true contribution at fixed support is a diagnostic with access to labels. It cannot reproduce retrieval against a different catalogue. Keep the scoreable member controls, held-source contrast, and independently built naturally absent support in any deployment interpretation. No decision based on these probes should select a ranking treatment.

### 2026-12-11 · Reproducibility read before finalization

The first two receipts include run-specific CPU and PID fields. The saved resource scope also displaced the purpose string on serialization. Keep both original receipts immutable, and check the measurements and inputs against frozen deterministic hashes when rerunning, separating descriptive purpose and compute metadata. Require exact reproduction of all scalars, intervals, counts, and ablations after generalizing the paired bootstrap comparison names. CPU-only validation on the same signed inputs, floor ~4 CPU-s and .63 GiB RSS from 36895 and 36952. Predict 4–8 CPU-s and <1 GiB RSS, 2G cap, one CPU, 22s. Fixtures as before.

### 2026-12-11 · Verification

36992 passed seven fixtures, reproduced both measurements exactly and retained the original receipts. Primary 3.79 CPU-s and .594 GiB peak RSS, deletion 1.44 CPU-s and .492 GiB peak RSS. The job ran with .33 GB peak anonymous. Ruff checks passed on the three modules and test file. The verification hashes edb14fa8 and d93139ad cover inputs and numerical results, excluding code and runtime metadata. A fresh report stores its purpose separately. The initial files retain the original resource scope and no purpose field.

Run `scripts/host/cpujob --mem 2G --threads 1 --name v34-slate-controls-verify --time-limit 22s -- env CUDA_VISIBLE_DEVICES='' bash -ec '.venv/bin/python -m pytest -q tests/test_v34_slate_controls.py && .venv/bin/python -m scripts.v34.slate_controls && .venv/bin/python -m scripts.v34.slate_controls_routes'`. Outputs under `data/tmp/v34_slate_controls_20261211/` total 45,141 bytes. Consume only the aggregate reports as diagnostic evidence.
