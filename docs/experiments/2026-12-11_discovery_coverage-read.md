---
date: 2026-12-11
line: discovery
arm: coverage-read
status: completed
topics: writer, generation, retrieval-recall, eval-protocol
result: 739 matched owners, 119 substitutions recovered 0 of 24 crowded hits and lost 0 of 76. RR@25 Δ+.000337 [−.000021,+.000832] entirely from shared hits.
---

## 2026-12-11: coverage-read (discovery)

[Assembly union](2026-12-11_discovery_assembly-union.md) 36937 found 100 any-log hits and 76 union hits on 739 matched owners, with 173 reachable by full grammar. Records find found no coverage-read. Can observed route redundancy recover the 24 crowded answers without sacrificing existing hits? Predict 1–5 recoveries, at least as many displacements and absolute RR change below .002. Retain for further study only with positive net hits and positive RR, report paired uncertainty.

Single intervention [route_policy.select](../../scripts/discovery/route_policy.py) default. Preserve spelling votes, measured parent/site split, original input ranks and union ties. Divide by within-group ordinal for identical measured/pure/mixed presence patterns. No chemistry inference or new proposals. Compare only to signed union at 25 paid slots including nulls, same matched factual and shuffled lists separately. Freeze output digest before judging. No target or store input to selection. Bind signed 36937 grade, issue, component parquet digests and linked judge targets. Use only already held metric keys for grading, since 36937 keys_sharing stored every possible match. Require exact component and union hit counts, RR agreement within 1e−12 and any-log counts. No generation, fits or closure reconstruction.

Report recovered, lost, shared rank effects, remaining misses and paid substitutions, all and natural/deleted/control strata. Primary owner mean RR@25 and hit change, paired 4096 whole-family draws per far_panel_replay. Shuffled as diagnostic. Repeated development panel, no release inference.

One CPU job scripts/host/cpujob priority 2, 2 threads, 3G cap, 38s limit allowing import and store latency. Predict 4–12 CPU-s (.0011–.0033 CPU-h), 1.25 GiB RSS, .8 GiB anonymous, GPU 0 s. Minimum ~2 CPU-s, .6 GiB RSS for imports, authenticated lists, one grouped held-key lookup and shared bootstrap. Synthetic tests 1 thread 2G 24s, 2–6 CPU-s .8 GiB RSS, floor ~1 CPU-s .45 GiB imports, GPU 0.

### 2026-12-11 · Paired read

37105 froze issue 069e109f7583afd9c920bedec73bc2ebd76f2cbf788200a5d26023bec94b577f before reading judge inputs. Read 84dd901776c1bd8e8cf9476a9680e3ea1706388713df1f7fe8f24e0e945d9358. Authenticated lists and signed target order, reproduced all component and union grades and logged hit counts in both arms and every stratum. Each arm paid 18,475 slots. Paired intervals use 599 connected families.

| Factual | N | Changed sets | Replacements | Logged | Union → trial | Remaining | Trial RR | ΔRR [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| All | 739 | 90 | 119 | 100 | 76 → 76 | 24 | .033990 | +.000337 [−.000021,+.000832] |
| Natural | 159 | 15 | 18 | 26 | 22 → 22 | 4 | .025532 | +.000017 [0,+.000056] |
| Deleted | 324 | 40 | 58 | 44 | 32 → 32 | 12 | .042535 | +.000804 [−.000016,+.001904] |
| Controls | 256 | 35 | 43 | 30 | 22 → 22 | 8 | .028427 | −.000054 [−.000177,0] |

No factual recoveries or losses. Reach Δ0 [0,0] because every owner retained its hit status. All movement came from shared-hit ranks. Shuffled lists changed 93 slots across 76 owners, recovered zero and lost one deleted hit (56 → 55 of 74 logged), ΔRR −.000038 [−.000264,+.000233]. Full splits in read.json.

Keep union. The prediction of at least one recovery failed. The route proxy changed membership for only 90 owners and its substitutions reached none of the 24 crowded answers. This constrains this allocation on these ballots. It says little about structural neighborhoods or deeper search. Repeated development use limits inference.

[Reader](../../scripts/discovery/coverage_read.py), [tests](../../tests/test_discovery_coverage_read.py). Run via scripts/host/cpujob --mem 3G --threads 2 --priority 2 --time-limit 38s --name discovery-coverage-read -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.discovery.coverage_read in a fresh output location. Retain data/tmp/discovery_coverage_read_20261211/{issue,read}.json only, 5,126 bytes. Process 3.49 CPU-s, scope after imports 2.13 CPU-s, RSS 1.34 GiB vs 1.25 predicted, .55 GiB anonymous and 1.57 GiB including file pages consistent with mapped key reads. GPU 0. 37092 corrected two fixture expectations for a tied ballot and remaining misses, 37101 passed both tests (.43 GiB anonymous). Ruff passed.
