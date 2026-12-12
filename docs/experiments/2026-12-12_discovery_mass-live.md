---
date: 2026-12-12
line: discovery
arm: mass-live
status: completed
result: "38459 exposed historical 845 mixed RR@25, Structure .182112. Mass .183995, Δ+.00188 [−.01671,+.01909]. Anchor .184289, Δ+.00218 [−.01137,+.01617]. Joint .179996, Δ−.00212 [−.02195,+.01631]. Simultaneous family intervals. Mass helped unused rivals, lost same-formula equal-count rivals."
topics: inverse, eval-protocol, dev-panels, architecture, training-recipe
code: scripts/discovery/mass_live*.py, tests/test_discovery_mass_live.py
scratch: data/tmp/discovery_mass_live_20261212/
---

## 2026-12-12 · Does changed mass resolution transfer to real historical search proposals?

[38428](2026-12-12_discovery_challenge-live.md) isolated a precise dependence of an archived peak reader on fragment m/z. Rounding those inputs alone changed mixed RR@25 .303626→.212570. A perturbation at inference does not identify the gain from training on more precise observations. [38377](2026-12-12_discovery_challenge-live.md) put the independently trained Structure at .182112 on these 845 exposed development queries and .146952 on expanded menus. [38364](2026-12-12_discovery_adaptive-grade.md) found .576972 on its different supplied-inventory TRAIN panel. The active Morgan-2 alignment deficit survived restricting rivals to equal count and composition. Prior [38257](2026-12-12_discovery_inverse-cross.md) found that reusing the historical objective and short fingerprint alone underperformed.

Test mass, anchor and joint from the [new 2×2 fit](2026-12-12_discovery_mass-issue.md) against the signed 38369 Structure projection. Keep all four predictions independent. The second factor increases direct supervision of Morgan-2 coordinates. Reuse the exact 2,053 acquisitions in the authorized historical input order, plus all 34,615 retained and 88,562 supported sampled unused slots (123,177 combined). Authenticate the new grid, verify observation order and preserve prior feature stores unchanged. Drawings and owner axes remain the same as 38377. No temperature adjustment, selection, re-fit, combination, historical scorer, protected or official data, or submission claim.

**Forecast.** New retained mixed RR@25 .196 mass, .185 anchor, .200 joint. Expanded .158/.149/.162. Predict at least +.005 Morgan-2 true-position alignment from anchor with smaller standalone RR gains. Expect the changed mass grid to improve the 3,841 same-composition and equal-count pairs by .015 absolute. Test rather than assume interaction. Increased resolution can fragment nearby measured peaks across bins when measurement variance is high, and cannot recover within-peak association after pooling.

**Judgement.** Canonical metric-key tie order, all 53 retained misses at zero, RR@25 with the same .85 members and .15 masked mix on all 845. Repeat on the expanded slates and 656 outside historical contact families, preserving the original control on every axis. Primary retained 845 three native differences against Structure with simultaneous 95% Bonferroni intervals using 8,192 shared family draws over the 581 merged families. Also report the two average factorial effects and interaction as descriptive effects with separate simultaneous intervals. Never combine predictions. Compare explicit and learned coordinates separately. Use 38392's posterior Morgan-2 alignment, held pair rates by count and composition, the fixed nearest ≥.80 cohort, primary-origin crossing credits and 83,264 supported tail decisions for the 792 retained positives. Require the entire reference order and paired ledger to match 38377 where available.

**Compute.** CPU signed projection via cpujob 2 CPUs, 4G 37s. Forecast 4–16 CPU-s (.0045 CPU-h), 1.8 GiB RSS vs 2s/.65 GiB for authentication and sparse mapping, based on 38365. Fixtures 1 CPU 3G 30s, 2–7 CPU-s (.002 CPU-h), .95 GiB RSS vs 1.5s/.45 GiB for imports. GPU once via mlq priority 2 and gpuscope 2 CPUs, 4G host 7G device, 36s limit. Reuse the controlled Structure tape and only upload the three new sets of weights and one candidate dictionary. 38369 took 5.94 worker s over six independent networks. Estimate 4–10 worker s, 6–15 CPU-s (.0042 CPU-h), 2.6 GiB RSS and 3.5 GiB device vs ~3s, 1.8 GiB RSS and 2.3 GiB bounded workspaces to authenticate, project and compare. CPU grade via cpujob 2 CPUs 4G 46s, expected 7–20 CPU-s (.0056 CPU-h) 2.4 GiB RSS vs 5s/.8 GiB for the signed exposure masks, all ranks and family bootstrap.

### 2026-12-12 · Inputs and tests before fit scores

38437 authenticated all 845 owners and 2,053 scans against the earlier acquisition order. New [prefix supplement](../../data/tmp/discovery_mass_live_20261212/observations/receipt.json) 5e48483c uses the signed vocabulary 4d0eaf8c. m/z tokens 83,439 → 85,021, 548 owners at cap 128. Reconstructed rows were exact including the entire prior suffix, largest absolute power difference 2.84e−8. 6.95 CPU-s, 1.473 GiB RSS, .909 sampled anonymous.

38442 passed 3/4 fixtures including independent projection and sorting parity. A negative power fixture changed both prefix and suffix and raised the suffix check first. Correct it to change only prefix power within the wider full-row normalization tolerance. Rerun with the registered fixture limits, expected 4 CPU-s and .9 GiB RSS.

### 2026-12-12 · Locked descriptive slices before historical scoring

38445 reran 4/4 passing, .46 GiB peak anonymous. Search found [older top-128 observation sensitivity](2026-11-20_legacy_full-stored-positive-f-observation-on-the-signed-w1-blockers.md) on another model. [Physical displacement](2026-12-12_discovery_mass-displacement.md) addresses raw TRAIN scans. For these historical queries the cap may partly offset gains when improved m/z assignment creates distinct bins. Use the existing signed input lengths in the same CPU grade to describe unweighted RR@25 on the 548 capped vs 297 uncapped in the new grid and the corresponding pre-existing split. Retain all misses, observe candidate support counts. Predict mass minus Structure +.010 at cap vs +.020 below, and smaller gains on ≥.80 nearest neighbors than on all supported. No causal attribution, cap change experiment or additional queue.

New cap accounting fixture before score access. Rerun these five fixtures via cpujob under the original limits, 4 CPU-s, .9 GiB RSS vs imports.

## 2026-12-12 · 38458 projection and 38459 independent assessment

38450 passed 5/5 fixtures in 3.48 pytest seconds and .46 GiB peak anonymous. [38458](../../data/tmp/discovery_mass_live_20261212/issue/receipt.json) db905549, issuer 836c5987, projected the three [38446](2026-12-12_discovery_mass-fit.md) fits 33992486 separately. Molecular vectors, bit probabilities and native score decomposition passed the frozen checks. [38459](../../data/tmp/discovery_mass_live_20261212/grade.json) f5d38a02, issuer 44719fe0, scored after ordering all positions without the answer. The control reused all seven pre-existing Structure tapes. Its complete canonical native top 25 matched the reference routine on both menus. All published point scores, cohort means, first and top-25 counts, unused-rival ledgers and observed answer BCE matched the corresponding prior read.

Same 845 exposed historical cases. Mixed RR@25 uses .85 × 607 members mean + .15 × 238 masked mean. Intervals on the retained differences are simultaneous across the three rows against Structure, conditional on these fits and offer sets.

| Model | Members | Masked | Mixed | Δ vs Structure [simultaneous 95%] | Expanded mixed | First / top 25 | Beat / lost to Structure |
|---|---:|---:|---:|---:|---:|---:|---:|
| Structure | .167662 | .263996 | .182112 | – | .146952 | 72 / 642 | – |
| Mass | .170171 | .262335 | .183995 | +.00188 [−.01671,+.01909] | .149451 | 77 / 657 | 311 / 300 |
| Anchor | .173662 | .244510 | .184289 | +.00218 [−.01137,+.01617] | .149406 | 69 / 639 | 268 / 274 |
| Joint | .170205 | .235480 | .179996 | −.00212 [−.02195,+.01631] | .145208 | 66 / 676 | 330 / 308 |

Average mass effect −.00120 [−.01772,+.01477], anchor −.00091 [−.01078,+.00882], interaction −.00618 [−.02723,+.01452]. These describe differences in independently achieved RR. The differences do not resolve the sign. On 656 outside known incumbent contact families, retained .211447/.210606/.213862/.205507 and expanded .176143/.177721/.179751/.172716 in table order. This contact filter changes case mix. It provides no independent holdout.

### Which rivals changed?

Per-owner averages on available positions only. Unused comparisons are 83,264 against the 792 retained answers. The near .80 subgroup comprises 300 with a retained Morgan-2 rival at or above .80. Each component read projects one fitted network alone. 

| Read | Structure | Mass | Anchor | Joint |
|---|---:|---:|---:|---:|
| Unused pair wins | .803857 | .819395 | .799589 | .814491 |
| 7,249 different known formula comparisons | .781623 | .796565 | .777129 | .795028 |
| 24,382 same formula comparisons | .662786 | .658868 | .657069 | .669653 |
| 3,841 same formula and count | .670510 | .661753 | .666363 | .656700 |
| Same formula and count, active Morgan-2 posterior | .648123 | .656336 | .638259 | .639368 |
| Retained RR, 792 supported | .207830 | .209254 | .206573 | .201210 |
| Retained RR, near .80 | .160441 | .152972 | .166452 | .154570 |
| Retained mixed RR, fingerprint coordinates | .179791 | .187148 | .186450 | .187419 |
| Retained mixed RR, learned coordinates | .167553 | .168012 | .176053 | .162276 |
| Retained mixed RR, active Morgan-2 posterior | .175549 | .179559 | .172422 | .176493 |

The expected +.015 matched-pair improvement failed, mass instead changed the native order by −.00876. Mass improved the active Morgan-2 matched rate +.00821, but its other coordinates did not preserve this advantage. The clearest positive movement is against sampled unused and different-formula alternatives. Gains against those rivals can coexist with little change in credit when a few strong rivals remain. Joint brings 34 more answers into the top 25 while sacrificing six firsts. Weighted origin movement for mass/anchor/joint respectively was +.00321/−.00058/+.00402 for database answers against database rivals, −.00131/+.00568/−.00162 for database against generated, −.00018/−.00119/−.00148 for generated against database, and +.00017/−.00174/−.00303 for generated against generated.

Among the 548 at the new m/z limit, unweighted retained Structure→Mass RR .244285→.240209. Among the 297 below, .103480→.114798. The 516 at the original limit moved .243783→.238456, the 329 below .117962→.129745. This direction agrees with the predicted split but reflects different populations, including different support (528/548 vs 264/297 at the new limit). Saturation is a marker of spectrum complexity. No cap was changed in this study.

### Why a higher alignment can lose

Per true drawing on 792 observed positives, posterior logits clipped at ±9.21. Mean bit loss = constant + dispersion − alignment. The constant is the loss of predicting each owner's mean logit everywhere. Dispersion is the excess log normalizer relative to that constant, and alignment measures the evidence on true positions above the owner's mean logit per bit.

| Term | Structure | Mass | Anchor | Joint |
|---|---:|---:|---:|---:|
| Constant | .152945 | .161304 | .187617 | .195966 |
| Dispersion | .052536 | .059926 | .064006 | .072917 |
| Alignment | .102013 | .112063 | .123695 | .131205 |
| BCE nats/bit | .103469 | .109167 | .127928 | .137678 |
| True active logit | −1.84698 | −1.79112 | −2.38225 | −2.41435 |
| True inactive logit | −6.35652 | −6.74412 | −7.82068 | −8.17949 |

Anchor increased alignment +.02168 beyond the .005 forecast. It moved inactive logits down more than active ones, increasing the separation while also moving the mean active score down. The +.03467 constant and +.01147 dispersion costs outweighed that alignment gain. Equal-count losses survive cancellation of any per-query intercept and common positive scale. Correcting calibration alone cannot restore those orders. Beside the original [38428 sensitivity](2026-12-12_discovery_challenge-live.md), distinguish a fitted model's reliance on fine mass from the ability of a new lookup, pooling policy and supervision to learn those distinctions. The evidence motivates direct tests of whether same-inventory competitors have their differing fragments preserved across scans and assigned to the right structural features.

### Cost and scope

38458 consumed 4.412 worker seconds including 2.901 for verification and upload, 7.47 process CPU-s, 2.403 GiB peak RSS, 1.288 GiB sampled anonymous, GPU 2.635 GiB peak allocated and 3.814 reserved. mlq attempt 9.29s including startup and shutdown. The running-set sample was 65 W and 1.4 GiB peak observed by gpulog, too sparse to resolve the short allocation peak. Peak CPU .99, future same-size issuers can request 1 CPU and 2 GiB host based on measured anonymous use. 38459 consumed 8.77 process CPU-s, 2.375 GiB peak RSS, .918 GiB sampled anonymous. Kept only the signed measurement supplement, issue and aggregate grade (11,151,606 bytes). All decisions remain historical diagnostics. No models combined, no protected or official data opened.
