---
date: 2026-12-11
line: v35
arm: live-bridge
status: completed
result: "37525 passed 45 synthetic checks. One Forward per live block, byte-identical V34 controls and all four V35 means within 1e−11 with identical weak orders and ordered top 25. No asset replay or release."
topics: release, kaggle-serving, eval-protocol
code: scripts/v35/live_reader.py, src/casmi/v35/grid.py, scripts/v35/live_model.py, src/casmi/v35/ranking.py
---

## 2026-12-11: live-bridge (v35)

### 2026-12-11 · Prediction before synthetic integration

[Deploy trace](2026-12-11_v35_deploy-trace.md) found that the existing raw reader
discards the shared Forward grid before V35 can consume it. [Raw equivalence](2026-12-11_v35_raw-equivalence.md)
checked the three physical columns. Test [steps 2–5](../reports/current-replay-2026-12-11.md#from-a-supplied-roster-to-a-deployable-ranker)
with a supplied packed roster and optional incumbent. Preserve V34 block boundaries,
physical projection and arithmetic. Project the same grid into complete scan-major
V35 slates, score the four fixed arms and restore equal-weight acquisition means
in original slot order. Use externally supplied keys and Direct scores for optional
rank exchange. No fit, new selection, asset reads, historical tapes, release or grade.

Predict one Forward grid per nonempty block, bitwise V34 parity and V35 errors
≤1e−11 with identical weak orders, including ties, versus independent synthetic
reference projections. Exercise repeated drawings, interleaved owners, changed
rival order, missing scans, zero observed ions and malformed payloads. Reject
oversize complete slates before Forward. Compare ordered keys at the 25/26 boundary.
These fixtures cover integration semantics only. The upstream roster, Direct scores,
fitted weights, production packaging, release identity and raw gate remain separate.

### Fixture budgets

All jobs use cpujob with generated fixtures and 0 GPU-s. Floors cover imports
and a single minimal fixture for each interface. Predictions include fixture
variants, startup and first-call compilation.

| Synthetic check | CPU-s floor / expected | CPU-h upper | GiB RSS floor / expected | CPUs, cap, wall limit |
|---|---|---|---|---|
| Combined reader and grid | 2 / 4–12 | .0034 | .4 / .9 | 2, 4G, 45s |
| Model load and score | 2 / 3–8 | .0023 | .4 / .7 | 2, 2G, 28s |
| Incumbent exchange | .35 / .8–3 | .00084 | .1 / .2–.5 | 2, 2G, 19s |
| Independent ordered parity | 1.8 / 3–9 | .0025 | .4 / .9 | 1, 2G, 32s |

### 2026-12-11 · Component checks and integration refinement

* 37500 passed all 25 exchange fixtures, including 384 support masks and
  permutations with byte-identical reassigned scores against V34 Slots.
  .604 CPU-s, .239 GiB peak RSS, .100 GiB sampled anonymous.
* 37501 passed all seven model checks. Four arms were byte-identical to
  issue.score on a ragged 57-slot fixture spanning widths 1–42 and on 2,050
  zero-ion slots across two batches. 2.569 CPU-s, .409 GiB RSS, .404 GiB anonymous.
* 37502 passed both independent parity checks on 32 interleaved slots with
  two unsupported, then 34 with repeats. Each neural arm agreed with the
  separately built score and mean reference within 1e−11 with no changed weak
  order, including a 25/26 tie after exchange. Four seconds wall on one CPU,
  .42 GiB resident and anonymous.

Move canonical key, Direct and limit checks before Forward. Reuse the bound
incumbent order when applying the chosen challenger. Include the same ranking,
model and independent parity files in the combined reader/grid fixture job
under the original combined budget. This shares imports and uses no new inputs.

### 2026-12-11 · Shared bridge result

37525 passed 45/45 across [the integrated reader](../../tests/test_v35_live_reader.py),
[grid](../../tests/test_v35_live_grid.py), [models](../../tests/test_v35_live_model.py),
[exchange](../../tests/test_v35_live_ranking.py) and [independent oracle](../../tests/test_v35_live_parity.py).
The unchanged V34 packer preserved the fixture's measured instrument domains,
removed a duplicated scan and retained the zero-scan owner. The forced three-block
comparison used exactly the same three Forward requests as V34 and reproduced
all three physical outputs and counts byte for byte. Both readers consumed the
same synthetic evidence. The four neural arms passed the independent weak-order
and ordered-cutoff check again after moving validation ahead of Forward.
No Forward calls occurred for malformed incumbent input or 43 distinct supported
rivals. A 43-slot roster with one repeated row produced all 43 means.

The [adapter](../../scripts/v35/live_reader.py) takes a supplied raw reader, V35
weight bytes and their independent SHA-256. Use `score` with observations, store,
slot IDs and store rows, or `score_packed` on the existing packed axes. It returns
seven means and scan counts per supplied slot. With both canonical keys and
float64 Direct scores, the optional exchange defaults to the full arm. Emit the
returned order directly. The rank offsets follow the packed owner order and
the indices reference original input slots. Absent rosters fail. Short rosters
produce fewer than 25 entries. Zero-scan owners retain the incumbent positions.
The caller remains responsible for authenticating the roster, chemistry keys,
incumbent scores, model pins and staged runtime. No learned fusion was estimated.

The combined run used 3.362 scope CPU-s (.000934 CPU-h), .958 GiB peak process
RSS, .497 GiB anonymous and .511 GiB cgroup peak including file pages. The
process RSS also counts shared mappings. CPUjob used 2 CPUs, 4G and a 45s limit
with CUDA hidden and one BLAS thread. Reproduce the fixture assertions with

```sh
scripts/host/cpujob --mem 4G --threads 2 --name v35-live-bridge --time-limit 45s -- \
  env CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q --tb=short tests/test_v35_live_{reader,grid,model,parity,ranking}.py
```

The measurements cover synthetic fixtures only. No signed data, production
weights or GPU were used. Packaging, representative throughput, the supplied
Direct comparator's provenance and release checks are still separate work.

### 2026-12-11 · Additional independent boundary fixtures

Direct retains all tied cutoff keys so its width can exceed the measured grid maximum. Check the signed planner on widths through 42, wider complete scans and exact memory-budget errors in the opt-in wider path. No change to the staged width cap. Synthetic-only tests through cpujob, 1 CPU, 2G, 25s. Expect 2–6 CPU-s (.0017 CPU-h), 1 GiB RSS, minimum imports ~1 CPU-s and .4 GiB. Submission interface checks on small synthetic scores require ~3–5 CPU-s (.0014 CPU-h) and .55 GiB RSS vs .35 GiB and ~1s imports, 1 CPU 2G 29s. No GPU or real submission.

### 2026-12-11 · Adjacent interfaces and larger lists

37570 passed 16 [wide-plan checks](../../tests/test_v35_wide_plan.py), 1.39 scope CPU-s, .68 GiB RSS. All four outputs at widths 43 and 48 matched independent complete-scan calculations within 1e−11 and preserved tied order. Removing the 43rd candidate changed scores on other candidates. This optional plan needs a separately pinned runtime. The frozen reader still rejects more than 42 active rivals.

37583 passed seven [CSV contract fixtures](../../tests/test_v35_submit_contract.py), 3.19s pytest and .47 GB peak anonymous. Final ranking preserves tied boundaries, the selected spelling, and incumbent positions on unsupported keys. Empty responses and padding require explicit handling. [The roster handoff](2026-12-11_v35_live-roster.md), [frozen CPU package](2026-12-11_v35_live-stage.md) and [cached CUDA comparison](2026-12-11_v35_live-replay.md) establish separate pieces of the system. They do not cover the raw proposal and scoring chain together.
