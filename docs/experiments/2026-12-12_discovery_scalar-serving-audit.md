---
date: 2026-12-12
line: discovery
arm: scalar-serving-audit
status: completed
result: "All 10,000 hosted scalar literals, ranks and catalogue group addresses match the independent heap. 398 of 400 visible leaders within 10 ppm of median, all 400 lists. 41085 passed four reorder and fallback fixtures. No hidden accuracy inference."
topics: kaggle-serving, metric-key, formula-adduct
code: scripts/discovery/scalar_serving_audit.py
---

## 2026-12-12 · Separate address integrity from transfer

Records search for 59755626, v13, dimer and unsupported adduct found [scalar](2026-12-12_kaggle_discovery-scalar.md), [40579–40600](2026-12-12_discovery_observed-scalar.md), [v13](2026-12-11_kaggle_v13-no-fwd5.md) and [adduct audit](2026-11-23_farrival_formula-adduct-misassignment.md). The hidden score fell .194 below v13. No record for scalar-serving-audit. Reconstruct the published visible CSV by owner directly from the isomers byte heap and the signed physical addresses. Bypass both serving decoder and submission helper. Check every address against the index representatives, stable FP64 order, sample IDs and precursor mass via the v13 median rule. Predict zero literal mismatches, 390+ leaders within 10 ppm and zero owners lacking a readable carrier. No answers, leaderboard inference or model selection from visible data. Single CPU .001 CPU-h, .45 GiB RSS, zero GPU versus .0002 CPU-h and .19 GiB for imports and sparse reads.

### 2026-12-12 · Visible independence and hidden-order control

`POLARS_MAX_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.discovery.scalar_serving_audit` reproduced all 10,000 ordered literals and 400 IDs from the hosted CSV SHA 28fd7173, the 40579 selected IDs, FP64 prices and 40378 product nominations. All selected catalogue IDs are representatives in the expected groups. 400 have a readable neutral center. Applying the v13 median rule to these measurements, 398 leaders, 400 lists and 361 complete lists fall within 10 ppm. This checks ID-to-formula plausibility, never answer keys. .264 CPU-s, .258 GiB peak RSS. Ruff passed.

All 400 visible first-occurrence IDs already coincide with sample order. Direct AST comparison of the signed scalar reader/serve.zip with source found identical submit, select, fill_short, complete, _nearest, read, project, acquisitions, channels, measurements, retrieve and enumerate_routes. Run existing reorder, unknown-only, missing owner and suffix fixtures against those functions. Expect all four to pass. CPUjob 1 CPU 3G cap 37s .003 CPU-h, 1.1 GiB RSS vs .5 GiB and .001 CPU-h imports and small arrays. No GPU.

### 2026-12-12 · Hidden failure hypotheses

41085 passed four [bundle](../../tests/test_discovery_observed_bundle.py) and [owner-axis](../../tests/test_observed_search.py) fixtures. 3.65s pytest, .55 GiB peak anonymous and .56 resident. Scalar reorders by string ID when the sample roster matches, as [v13](../../scripts/v8_release/run_v8_stage.py) requires. With a stale sample scalar keeps test order. Both emit semicolon-separated strings under molecule_id,smiles. v13 additionally computes every final metric key. Scalar resolves ambiguous skeletons before selection and pads short suffixes with disjoint skeletons. [Scorer audit](2026-11-22_kaggle_metric-key-against-the-scorer-s-key-on-s2o-nbl-s.md) found 8 key differences among 13,745 inspected answer keys and zero hit losses. The heap comparison does not validate every string against the hidden scorer.

The [v13 converter](../../src/casmi/data/test_set.py) and [scalar loader](../../scripts/discovery/observed_search.py) both filter to 22 adducts. v13 also strips peaks above precursor +2 and clips to the strongest 512. Scalar retains all positive peaks for the inverse, 96 for the physical reader. It ignores instrument, source, absolute base peak and original energy units. Energy in eV is optional. Invalid supported arrays, duplicate scan IDs or missing sample would raise before emission, inconsistent with a completed .335. Silent losses are possible on unsupported-only owners. [38673](2026-12-12_discovery_observed-search.md) saw 12/1,438 unsupported-only, 26/1,438 with no visible formula. [38604](2026-12-12_discovery_prospective-raw.md) found all 1,184 NP scans in vocabulary. Unknown hidden data could differ.

[40569/70](2026-12-12_discovery_regate-innovation.md) balanced D scalar on the 607 historical controls scores .67510 vs .68049 removing cross-formula displacement. Prospective tims .839558 vs .839562 on 738. This conditions the contrast on the same 128 admissions. [41079](2026-12-12_discovery_v13-scalar-audit.md) assigns .03457 weighted deficit to pruned offers and .06888 to common reachable truths, .000 to raw misses. Historical assignment and training exposure prevent extrapolation to public. [59109045](2026-11-29_board-anatomy_channel-split.md) previously credited .074 nonmember hypotheses on .518, leaving .444 complementary member credit. That historical public comparison exceeds the new .335 by .109 even using only member credit. Membership includes library flags and v7 differs from v13. It is evidence for testing stronger member admission and ordering alongside generated hypotheses. No evidence here recommends changing the CSV decoder. No hidden measurements, uploads or submissions.
