---
date: 2026-12-12
line: discovery
arm: rel-completion-density
status: completed
result: "38595 TRAIN 446 supplied misses. Harmonic bridge ratio +.03325 [.01765,.04885] missing RR on original and +.02848 [.01255,.04441] conditional. Raw union loses −.03298 and −.02826 on 1,024 indexed."
topics: inverse, generation, writer, dev-panels
code: src/casmi/inverse/completion_density.py, scripts/discovery/rel_completion_density*.py
scratch: data/tmp/discovery_rel_completion_density_20261212/
---

## 2026-12-12 · Are the best synthesized rivals composed of plausible neighboring sites?

Search for independent re-pairing found no record. The [earlier attachment audit](2026-12-11_discovery_attachment-rank.md) found very strong site preference even from chemistry alone. [38553](2026-12-12_discovery_rel-completion.md) gave us a matched explicit challenge. A real root and learned spectrum signal can recover exact missing molecules, yet 13.84 summed RR is lost among 252 shared answers versus 1.08 gained on 27 new answers. [38465](2026-12-12_discovery_prefix-coverage.md) bounded a pure order-preserving merge. The [splice-density idea](../ideas/splice-density.md) changes the individual key score using properties of bonds inside the proposed molecule.

**Distribution.** Use the physically approved [38376](2026-12-12_discovery_counterjoin.md) inventory of 196,004 distinct balanced cuts in 69,094 of 70,902 FIT owners. The count for one cut is the reciprocal of the number of cuts in its owner. Use both orientations equally. For each contact define its two context levels. The coarse level contains element, hydrogens, charge, occupied heavy degree, and presence of an aromatic bond. The rich level appends the sorted multiset of its internal neighbor bond types and neighbor coarse labels. Ignore identities of owners, labels in the receiver, support of whole molecules in the catalogue, corpus/library identity and public performance.

Let C(a,b) be the joint weight in real cuts and I(a,b)=C(a)C(b)/N the corresponding independent weight. Smooth R=(C+0.5)/(I+0.5/R_parent) with parent one on coarse and parent the coarse ratio on rich pairs. Unseen endpoints inherit their parent. This is the posterior mean of a Poisson intensity multiplier with a Gamma prior of shape .5 and mean R_parent. For each generated graph use the harmonic mean of all balanced bond ratios as the estimated real-versus-random multiplier. The derivation assumes one exchange with a uniformly chosen latent site and independent endpoints. The actual proposal law is spectrum-selected, further constrained by formula, and permits multiple bridge changes. This surrogate is tested as is. The simple arithmetic mean, which lets unrelated strong contacts dominate, and no correction are controls. Evaluate both original and conditioned 38553 menus with identical graph reach and checkpoint. Issue every correction before reading answer keys. Deduplicate against the catalogue using 38424's exact-drawing rule. Preserve total log-sum-exp on the fresh generated list so raw source mass cannot explain a difference. Also evaluate separately normalized .15 and 446/18,038 prior allocations. No changes to the DB score, no fitting on receivers.

**Forecast.** At raw union on conditioned menus expect missing RR +.020 to .145 and indexed +.005, with +.008 missing RR vs arithmetic. A positive signal on novel answers would motivate a richer learned adjustment using on-policy chemistry. Primary contrasts harmonic versus unchanged and versus arithmetic on both fixed menus and four RR mixtures (indexed, missing, observed, .15), joint 4,096 paired family draws for all 16 raw contrasts. Report all fixed-presence rates and generated-only as diagnostics. Previous runs on these development owners informed this comparison. No reserve and no leaderboard interpretation.

**Resources.** CPU only. Unit tests 1 CPU 3G 34s, ~.002 CPU-h and .9 GiB RSS vs .46 GiB imports and 2s minimum. Score 1,943,291 distinct physical records once under cpujob 4 CPU 5G 86s, .025 CPU-h, ~2.1 GiB process RSS and 1.0 GiB anonymous vs .006 CPU-h and .64 GiB for graph cache checks and per-bridge decisions. Cost profile on 65,536 real nonempty rows 2 CPU 4G 45s, .004 CPU-h, 1.1 GiB RSS vs .001 CPU-h and .6 GiB for authenticated inputs. Grade from the signed scores 2 CPU 5G 60s ~.005 CPU-h and 2.3 GiB RSS vs 6s .0017 CPU-h and .65 GiB anonymous matching 38553.

### 2026-12-12 · Real density profile

38582 passed three core tests with .54 GiB sampled anonymous. 38585 computed the prior and profiled the two scored menus. The vocabulary contains 18 coarse endpoint types, 442 rich endpoint types and 6,780 observed ordered rich pairs. One-pass iterative bridge finding on 65,536 evenly spaced physical rows took .077s after 1.60s load, 2.87 CPU-s, 1.82 GiB peak RSS, .51 GiB anonymous. Reuse existing physical rows when different owners request the same graph, including 284 overlaps between the new and initial lists. Only the original and conditioned policies require this correction, so exclude additional rows for retrieval and methyl-only control owners from the earlier upper bound of 1,943,291. Revised expected cost .002 CPU-h and 2.1 GiB RSS with .63 GiB anonymous vs .0013 CPU-h and .5 GiB minimum for auth, physical inputs, generation and save. cpujob two threads 3G 22s.

### 2026-12-12 · Locked correction

38586 [issued](../../scripts/discovery/rel_completion_density.py) `5490b5ca05a3920ad74c4390be9d7b1a12ba52eeb0848dfc9640ec935c8d43e2` on 1,704,040 unique graphs (1,373,356 original and 330,684 further). Median log harmonic ratio −.3950, median log arithmetic ratio +.6713. Input checks 1.09s, first 8,192 rows .56s including compilation, remaining physical projection 1.44s. 5.76 CPU-s, 1.85 GiB RSS, .532 GiB sampled anonymous. 38592 passed [5 tests](../../tests/test_discovery_rel_completion_density.py), .55 GiB sampled anonymous. The judge must reproduce every rank count and audit entry from 38553 for both uncorrected rows.

### 2026-12-12 · 38595, improved relative evidence and greater displacement

[Grade](../../scripts/discovery/rel_completion_density_grade.py) `7932e9913468875a2904dfc5ea540968cc285253d8785e0f85dfb561c78ce607` reproduces the original and conditioned 38553 raw and fixed allocation counts. Process 8.22 CPU-s, peak RSS 2.13 GiB, .564 GiB sampled anonymous. All 1,470 TRAIN queries, 1,269 families, 4,096 shared family resamples. Missing means 446 exact catalogue absences in the supplied inventory. Generated witnesses are exact physical drawings. All decisions retain the original database positions.

| Menu and correction | Missing first / paid | Missing raw RR | Indexed first / paid | Indexed raw RR | .15 fixed prior delta vs DB | Observed fixed prior delta |
|---|---:|---:|---:|---:|---:|---:|
| Original plain | 36 / 183 | .153335 | 136 / 537 | .218341 | +.003300 | −.000027 |
| Original harmonic | 52 / 189 | .186589 | 94 / 535 | .185363 | +.003834 | +.000044 |
| Original arithmetic | 50 / 191 | .175734 | 117 / 535 | .203996 | +.003930 | +.000043 |
| Conditioned plain | 28 / 171 | .124736 | 111 / 475 | .179856 | +.002682 | −.000132 |
| Conditioned harmonic | 41 / 188 | .153216 | 80 / 469 | .151595 | +.003261 | −.000044 |
| Conditioned arithmetic | 41 / 183 | .147971 | 92 / 468 | .164457 | +.002847 | −.000066 |

| Harmonic minus | Indexed | Missing | Observed mixture | .15 mixture |
|---|---:|---:|---:|---:|
| Original plain | −.03298 [−.04386,−.02210] | +.03325 [.01765,.04885] | −.03134 [−.04195,−.02073] | −.02304 [−.03251,−.01358] |
| Original arithmetic | −.01863 [−.02683,−.01044] | +.01085 [.00176,.01995] | −.01790 [−.02589,−.00992] | −.01421 [−.02126,−.00716] |
| Conditioned plain | −.02826 [−.03806,−.01846] | +.02848 [.01255,.04441] | −.02686 [−.03642,−.01730] | −.01975 [−.02837,−.01113] |
| Conditioned arithmetic | −.01286 [−.02011,−.00561] | +.00524 [−.00354,.01403] | −.01241 [−.01949,−.00534] | −.01015 [−.01535,−.00385] |

The 16 intervals are simultaneous, critical value 2.7122. The fixed-prior columns are diagnostics. At 446/18,038 their values are too small to establish a gain. The raw correction conserves the total exponential weight of all genuinely new draws after catalogue duplicate exclusion. It also redistributes that weight toward individual wrong structures. The decline in indexed raw firsts at near-unchanged paid count indicates more competition at the top. Missing assignments gained .02848 instead of the forecast .020. The indexed +.005 forecast had the wrong sign. Never promote by the missing-only result.

The [harmonic estimator](../../src/casmi/inverse/completion_density.py) used no extra learned network. Compared with the highest-ranked incorrect fresh drawing, it preferred the correct structure on 140/260 reached originals and 160/279 reached conditioned examples, with median log ratios .0488 and .0693 higher. These comparisons condition on both generator reach and the frozen model's highest wrong candidate. They identify within-list information but say little about source probability. The physical projection uses all qualifying bridge locations in a drawing. Repeated returned rows do not increase their own mass after physical deduplication, though symmetry-equivalent bridge locations count as locations.

Reproduce by running `scripts.discovery.rel_completion_density issue` then `scripts.discovery.rel_completion_density_grade DENSITY_SHA` under cpujob. Both modules consume the immutable 38542 output. No hidden fold, unknown precursor, unseen adduct or leaderboard claim.

### 2026-12-12 · Interval transcription correction

The final table's rightmost cell for conditioned arithmetic has simultaneous bounds **[−.01644,−.00385]**. The lower bound above was mistranscribed. The original 38595 signed JSON stores `raw.simultaneous95[3][3]` as [−.01644181783894146,−.0038492514577373946]. All decisions use the original values.

### 2026-12-12 · Incidental negative exposure

[38801](2026-12-12_discovery_rel-source-calibration.md) recovered the contact indicator against FIT rotations. On 287 previously contacted indexed owners original → independent correction .220444 → .183560 under raw competition. On 737 without contact .217522 → .186066. No exact contact among the 446 absences.
