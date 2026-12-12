---
date: 2026-12-12
line: discovery
arm: duplex-regate
status: completed
result: "41021/22 Duplex+D scalar+C+W historical 845 .608448→.608591 (+.00014 CI [−.01006,.01012]), prospective 1438 .770441→.778364 (+.00792 [.00068,.01537]) vs balanced. Enveda-180 700 +.01153."
topics: inverse, dev-panels, eval-protocol, writer
code: scripts/discovery/duplex_regate*.py
scratch: data/tmp/discovery_duplex_regate_20261212/
---

## 2026-12-12: duplex-regate (discovery)

Searches 40887, 40174, 40232, 40569 found [amplitude](2026-12-12_discovery_retrieval-amplitude.md), [production](2026-12-12_discovery_retrieval-production.md), [joint gates](2026-12-12_discovery_deployment-regate.md), [scalar](2026-12-12_discovery_regate-innovation.md) and [balanced writers](2026-12-12_discovery_writer-balanced-grade.md). Test the production Duplex [inverse](../ideas/inverse-query-rank.md) across 247,143,324 raw positions. Reissue exact late and products prefixes with canonical refill. Use the frozen .9092803001403809 joint coefficient, D after admission, then 40469 scalar correction. Measure weighted historical (.85 member/.15 masked) and all prospective RR@25 with paired 8192 family draws, including every exposed query (845/1438). Exposed diagnostics, no promotion or protected queries. No fitting or coefficient selection.

Primary comparisons to balanced are products alone, scalar with D on fixed support, scalar with D on fresh support, and fresh minus fixed scalar. Include fresh without D, cached shared-physics sensitivity and .75/1.25 native slope sensitivity at fixed new admission. Predict +.014/.010 products, +.003/.004 fixed scalar, +.005/.005 fresh scalar, ≤5 net added answers per role at K128. Rebuild the entire physical layout from stored graph columns because BF16 packing can change prices. Check aligned shared residuals against the signed balanced reader, report sensitivity. Sign both populations before DB grading. Separately measure fresh C+W on this catalogue, comparing external with DB, C only, paths, missing and early gates, C with DB as 40894, plus full external vs 40894. Predict +.033/.007 over Duplex DB and +.004/.004 vs balanced full. Freeze both stages before writer grades. No method selection from strata.

Priority 2. CPU fixtures .002 CPU-h 3 GiB cap vs .5 GiB imports (.8 expected), gate .013 CPU-h 2 CPUs 6 GiB cap 103s vs 40232 35 CPU-s for multiple models (minimum 12s for verification and joint contraction). Estimate 2 GiB anonymous, 5 GiB mapped RSS. Physical layout per role .012 CPU-h 3 CPUs 5 GiB 93s, expected 1.8 GiB anonymous 3 RSS vs .004 CPU-h and 1 GiB native arrays and imports, extrapolating 40875 and allowing mounted graph reads. GPU gpuscope mlq 2 CPUs 5 GiB host 5 GiB device 31s, both releases together 6–12 GPU-s .004 CPU-h 2.5 anonymous 3.3 RSS 2.4 reserved vs 40889 7.5s for twice the position count and 1.7 GiB startup. Seal/grade 2 CPUs 4 GiB 43s each .004 CPU-h 1.3 anonymous 2.3 RSS vs .0015 CPU-h .8 GiB one set of scores and imports. Fresh writer stages follow 40894 caps and measured lower bounds. Per role 4 CPUs 6 GiB .08 CPU-h rendering vs .066 measured/3.05 GiB anonymous, expect 3.4 anonymous and 4 RSS. 3 CPUs 5 GiB .01 CPU-h geometry vs .0045 measured/1.42 GiB anonymous, expect 2.4 anonymous/3 RSS. GPU and grades as for catalogue. Retain signed controls, raw orders, effects and outcomes, remove transient GPU packs.

### 2026-12-12 · Prior checks

40947 passed both overlap and padding tests in 8 s with .63 GiB peak anonymous. Check the shared positions against the 40569 sentinel tolerance 3.1e−5 + 1e−6 abs(control). Deployment packing can move the physical response beyond sentinel tolerance. Review deviations and their cached sensitivity before treating them as comparable. Both empirical treatments use the same globally masked diagnostic D table (selection_admit.TABLE). Separate serving-only D is excluded from this comparison. Combine both DB roles in one authenticated graph read with separate 128-wide assignment to avoid decompressing the same native blocks twice. Combined cap 6 GiB 3 CPUs 119s, predict .018 CPU-h 2.8 GiB anon and 4 RSS vs .007 CPU-h 1.6 GiB resident floor.

### 2026-12-12 · Duplex fresh admission and physical read

40956 [gate](../../data/tmp/discovery_duplex_regate_20261212/receipt.json) ba1c386eadfcf12b4dd27a8784785d854369d3a32f12a3cef74b58b4a20fe1ce from 40944 raw 60839d43 and 40921 fit ee3aa6a5. Repriced every raw position, changing first products choices for 361/845 historical and 532/1438 prospective, adding 36,758 / 66,180 new owner-SID pairs. On 71,338 / 114,400 shared positions independent repricing agrees to 7.11e−15 or better. 23.54 process CPU-s 1.75 GiB anonymous / 3.76 RSS. 40962 checked both roles in one graph pass in 29.58 CPU-s 1.74 anon / 2.32 RSS. 40973 restored all 108,096 + 180,580 active slots in 10.90 CPU-s 2.45 anon / 3.16 RSS, 1.61 reserved, 5.1s model process after imports. 40976 [catalogue](../../data/tmp/discovery_duplex_regate_20261212/catalogue.json) fbd9f85c20c63abc5d987612b9ab431158f6fc6c32b2ba9373f0a106d38bfab9 in 5.47 CPU-s .60 anon / 1.54 RSS. Of all shared slots only 24 / 9 changed physical response, at most 1.91e−6 and none outside sentinel tolerance. Replacing all shared physical outputs with the original cached values leaves both scores unchanged. Keep signed effects and orders, remove transient DB physical packs.

40984 [history](../../data/tmp/discovery_duplex_regate_20261212/history/grade.json) 53a3dd5c in 11.22 process CPU-s .79 anon / 2.41 RSS, 40983 [prospective](../../data/tmp/discovery_duplex_regate_20261212/prospective/grade.json) 283fae28 in 8.86 CPU-s .76 anon / 1.60 RSS.

| RR@25 | Historical weighted | Prospective |
| --- | ---: | ---: |
| Balanced products | .439675 | .597227 |
| Duplex products | .450012 | .613864 |
| Balanced + D scalar | .573834 | .762887 |
| Duplex fixed on balanced + D scalar | .573831 | .767457 |
| Duplex fresh + D scalar | .572633 | .770387 |
| Duplex fresh scalar excluding D | .571893 | .770033 |
| .75 joint inverse slope at fixed fresh admission | .572673 | .769169 |
| 1.25 slope | .565031 | .769443 |

Fresh vs balanced D scalar −.001201 historical nominal paired CI [−.01152,.00830], simultaneous [−.01485,.01245], +.007500 prospective [.00058,.01482], simultaneous [−.00220,.01720]. No reliable separation across both populations. K128 matches changed from 532→531 (+11/−12) and 1,238→1,249 (+18/−7). Prospective gains split between new support (.4862 average on new against .4738 average on fewer dropped) and the 1,231 shared answers (.88848→.89282). Enveda-180 n700 .844136→.851684 fixed→.853436 fresh (+23/−11 firsts). Its loss unavailable .07286→.06714, within .0830→.0794 and cross 0. Prospective train-and-v13-clear n1367 +.00846 nominal [.00134,.01575]. History outside weighted −.00474 [−.01584,.00631]. Historical C2 NP n381 .61550→.61380 with within loss .2369→.2300 but cross .0085→.0145. Changing the retrieval slope after admission gives no consistent improvement.

### 2026-12-12 · Joint proposed support

[Duplex C](2026-12-12_discovery_duplex-completion.md) rank pins 6f8c9396/ca15706a and [W](2026-12-12_discovery_duplex-donors.md) 135bd5c5 were linked to the 40944 query, gate seeds and aligned owner hashes. Preserve the 14 prospective owners with no admitted catalogue row. 41000/40999 produced 212,004/351,025 distinct native spellings, in 223.66/267.33 CPU-s, 3.52/3.81 GiB sampled anonymous peak and 3.74/3.10 GiB main process RSS. 41014/15 prepared C 108,012/177,480 and W 106,169/176,445 measured placements in 20.08/19.30 process CPU-s and 1.36/1.63 GiB anonymous / 1.96/2.22 RSS. Retain local rendered columns to support downstream diagnostics with exact native ordering.

### 2026-12-12 · 41021/22 paired complete pipelines

41016 [writer effects](../../data/tmp/discovery_duplex_regate_20261212/writer_effects.json) 2c89af99 for all 568,106 live generated slots, 12.86 process CPU-s and 2.48 GiB anonymous / 3.20 RSS. 2.38 GiB device reserved and 7s measured after imports, including 2.76s waiting for pack reads. 41019 [lock](../../data/tmp/discovery_duplex_regate_20261212/prices.json) d3586493c634aeb355bce8d1952b4f9c923190527d13e5ec7ccfb9c3ed31219e, 6.23 CPU-s .75 anonymous / 1.32 RSS. 41020 repeated the two overlap and padding fixtures, both passed (.56 GiB anonymous). 41021 [historical](../../data/tmp/discovery_duplex_regate_20261212/history/joint_grade.json) 93f4e877 and 41022 [prospective](../../data/tmp/discovery_duplex_regate_20261212/prospective/joint_grade.json) c51630d9, 11.58/8.32 CPU-s .93/.94 anonymous 2.52/1.79 RSS. Replayed signed control credits and independent DB grade. Kept 444,459,996 bytes including reusable columns.

| RR@25 | Historical weighted | Prospective |
| --- | ---: | ---: |
| 40894/93 balanced + D scalar + C + W | .608448 | .770441 |
| Duplex + D scalar | .572633 | .770387 |
| + C only | .589274 | .775941 |
| + C and W path marginal | .605621 | .777768 |
| + C and absent formula W | .589037 | .779258 |
| + C and W early gate | .607773 | .778248 |
| + C and W external gate | .608591 | .778364 |

Full external versus prior full +.00014 [−.01006,.01012] historical, +.00792 [.00068,.01537] prospective. Single paired primary contrast of complete systems. Both 8192 family draws. Secondary comparison of external versus Duplex DB +.03596 simultaneous [.02643,.04549] historical, +.00798 [.00146,.01449] prospective. External minus C only +.01932 [.01057,.02807] and +.00242 [−.00178,.00663] simultaneous. The absence-only policy has the highest prospective point estimate, but recovers little of historical W's gain. Keep the original external policy. Versus DB, C/W won 11/19 historical and 6/4 prospective firsts, losing 0 and 2 firsts. Among newly paid keys C/W found 89/63 historical and 16/8 prospective, at cost of one previously paid key per role.

Raw query slices comparing full balanced with full Duplex. Historical n845 .548081→.549747 (22 gained / 16 lost firsts), C2 NP n381 .618887→.617402, outside n656 .566813→.566040. Prospective unindexed n89 .137453→.148060, Enveda-180 n700 .853336→.864865 (26 gained / 12 lost firsts), tims n738 .848047→.858786, train-and-v13-clear n1367 .770195→.779012 (43 gained / 25 lost). Repeated exposed panels with possible train contacts. Keep the observed upward transfer for prospective as an estimate specific to that population. The historical weighted result does not distinguish these systems.
