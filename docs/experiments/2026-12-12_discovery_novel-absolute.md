---
date: 2026-12-12
line: discovery
arm: novel-absolute
status: completed
result: "40722 genuine held FIT 519 generated-only RR .22054→.27074 (+.05019 simultaneous [.00973,.09066]), 68→89 firsts from absolute energy with parent count. Omitted 620 .25218→.28964. Deterministic sites 56 .17003→.51609 under harmonic opportunity."
topics: generation, writer, c3-absent-truth, training-recipe
code: src/casmi/inverse/novel_absolute.py, scripts/discovery/novel_absolute.py
scratch: data/tmp/discovery_novel_absolute_20261212/
---

## 2026-12-12: novel-absolute (discovery)

Records search for absolute placement and source attribution found [40290](2026-12-12_discovery_rel-placement.md) and [40683](2026-12-12_discovery_novel-site-odds.md). The latter's conditional model loses evidence whenever an operation has only one legal placement. It also makes a parent yielding entirely incompatible structures as credible as an equally scored parent producing several compatible options. An independently trained parent law cannot solve this if it never sees product evidence. [40646 and 40676](2026-12-12_discovery_rel-branch.md) preserved position log probabilities and their absolute log normalizers on every nonempty operation, including singletons. Native Structure is a common scale. The conditioned learned inverse and cut slopes use question-relative evidence, hence only the native scale can be interpreted across product identities.

Reassemble each graph's absolute energy before any normalization, checking every repeated witness for consistency. Retain one observation per owner and exact graph, preserving the parent with maximum measured plus adjusted price divided by both its active operator count and the operation's number of eligible children. Additional mechanism fields retain exposure to independent parent molecules, repeated operators, distinct parent compositions, sibling count, harmonic opportunity, average source proximity and concentration. No generated-candidate catalogue indicators, labels or fitted site coefficients enter. Include every legal graph in the denominator.

Test one physical quantity at a time. Direct graph compatibility under measured mass, calibrated formula evidence, plus independent-parent log count, plus log harmonic opportunity, and calibrated evidence alone weighted by measured parent rather than actual child score. Compare each with [40683](2026-12-12_discovery_novel-site-odds.md) primary and measured × native on the fixed 519 genuine reachable and 620 matched catalogue omissions. NLL and tie-aware expected RR among generated drawings with simultaneous family intervals per metric. Predict calibrated direct .242 RR genuine, calibrated plus independent parent count .256, harmonic .210. Larger gain on omitted from count, genuine on deterministic placements. Predict fewer improvements on synthetic omission if directly pooling parent evidence. These are scores conditional on availability only, with actual catalogue competition and identity handling still outside this measure. Global learned graph features and likelihood to be committed separately after support accounting.

Reconstruction and consistency checks have no GPU need. Fixture CPUjob 1 CPU 2G 40s .002 CPU-h .71 GiB RSS vs .001 CPU-h .38 GiB imports and first compile. Physical projection via CPUjob 2 threads 5G 69s estimate .008 CPU-h 2.6 GiB RSS 1.8 anonymous vs .004 CPU-h 1.12 GiB for authenticated precursor, position, scale and physical inputs and one pass over 15.9M positions. Compact output expected <240 MB by storing supplemental consensus only for ~.5M graphs with multiple positions. Grade after seal CPUjob 1 thread 4G 59s .005 CPU-h 2.13 GiB RSS 1.5 anonymous vs .002 CPU-h .88 GiB for exposure, direct raw contrasts and bootstrap.

### 2026-12-12: Absolute graph evidence

40718 exact deterministic, shared and conflicting-parent fixtures passed 2/2 in 1.19s with .09 GiB cpujob anonymous. [40719 graph](../../data/tmp/discovery_novel_absolute_20261212/energy.json) 11e6dbc05a1f5e6ba824659a4eebe4d9e180e03ea36dad03b59137b9f1c1c3bd, 5.16 process CPU-s, RSS 2.03 GiB, anonymous 1.06 GiB. 321,460 deterministic active operators. Every one of 484,096 repeated graphs with 585,253 extra emitted positions received the same raw native score to 2.87e−6 or better and the same owner-local formula. Up to 30 routes and 18 distinct composition shifts converge.

[40722 read](../../data/tmp/discovery_novel_absolute_20261212/read.json) 73c9eee3debcdd6958e8e94473051abde0559667baeae0e3d4c2e6a3b8b69adb, 6.55 process CPU-s, RSS 1.63 GiB, anonymous 1.17 GiB. Each direct law normalizes once over all graphs, including all listed opponents. Parent allocation is 40543 reference under uniform sites. Opportunity is the sum of 1/(operation count × operation width) over routes, and independent count is the exact number of originating distinct parent structures. Simultaneous family intervals across 14 contrasts per metric.

| Assignment | Genuine NLL | Genuine RR | Genuine firsts | Omitted RR |
| --- | ---: | ---: | ---: | ---: |
| Parent allocation | 6.20340 | .11955 | 36.60 | .12779 |
| 40683 primary | 4.91290 | .22054 | 68 | .25218 |
| Native child + measured mass | 4.90853 | .25651 | 86 | .24202 |
| Native child + adjusted mass | 4.87440 | .25836 | 86 | .24205 |
| Above + log independent count | 4.76121 | .27074 | 89 | .28964 |
| Instead + log opportunity | 4.75250 | .25943 | 85 | .29062 |

Among 519 natural cases, adjusted native + log independent count against 40683 took +.05019 [.00973,.09066] RR. NLL −.15169 [−.34509,.04172]. Adding the count at fixed adjusted native gave +.01237 [−.00581,.03055], so these data support replacing the normalization more than any specific count law. Omitted RR over 620 +.03745 [.00101,.07389] vs 40683 under the same count assignment. Absolute native without parent count among 344 genuine one-parent identities reached .25596 vs .15097 primary. With two parents, adjusted native .24225 and + count .30087 vs .32145 primary. With at least three parents, .30737 and .43346 vs .43347 primary.

Among 56 genuine cases with exclusively deterministic positive operators, adjusted native .31538, + count .30126 and + opportunity .51609 vs .17003 primary. On the 463 with positive alternatives, .25147, .26704, .22839 vs .22665. This retrospective split requires the target. It motivates estimating a smooth mechanism prior using the candidate's own number of possible sites. It cannot be used to select a law by owner in inference. These figures remain conditional on known availability under this generator. No claim about board scores.
