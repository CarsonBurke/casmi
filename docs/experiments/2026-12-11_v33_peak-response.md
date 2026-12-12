---
date: 2026-12-11
line: v33
arm: peak-response
status: completed
topics: architecture, forward-model, eval-protocol
result: 35964 EMA on 96 affected dev owners, expected MRR@25 .70055 fixed → .71600 measured-first (+.01545 [−.02048,+.05034]), .71965 expanded, .68867 drop-only. Every paired interval includes zero. Diagnostic only.
scratch: data/tmp/v33_peak_response_20261211/
---

## 2026-12-11 · Which measurements and absences change the rank?

[Measured-first](2026-12-11_v33_measured-first.md) restored 49,346 packed observations on training inputs at the cost of up to 49,346 absence slots. [Weak-ion profile](2026-12-11_v33_weak-ion-profile.md) and [reciprocal-score](2026-12-11_v33_reciprocal-score.md) measured physical mechanisms. This separate experiment tests the inference response to an input change with the existing failed 35964 EMA. No refit or policy selection. A benefit from retraining with more measurements remains possible even if this intervention loses. This conditional diagnostic on retained development slates cannot resolve retrieval performance, model eligibility, confirmation, submission value or transfer.

Freeze the [35964](2026-12-11_v33_joint-forward-pairformer-factorial.md) final EMA SHA-256 4d352760016f012ca9f4843b40c2d65389e59e08b5c2bfce4fe24c0ce4699c0c at step 3350, epoch 5. Use 5c882b188 live code with the new allocation. Read only the six previously registered development shards under data/tmp/v33_blind_20261211/dev, verify their split and input digests, and use the associated packed observations. No reserved roster read, physical reassembly, new candidates, test information, labels in scoring or checkpoint selection. Filter only on eligible observation count after precursor separation, first four scans. Of the 2,951 retained development questions keep those with >64 eligible observations, sort ascending by SHA-256 of UTF-8 "peak-response-v1/" followed by the owner ID, and score the first 96. All others ungraded. Keep every selected acquisition or abort. Blind targets, owner, truth formula, truth keys and fold before model use. Keep the full issued candidate list, no truncation, all formulas and K ≤128.

Paired 2 × 2. Fixed uses 64 measurements + 64 absences. Expanded uses up to 128 measurements and all original 64 absence slots. Measured-first takes min(eligible,128) measurements and the remaining 128 minus measurement count as absence budget. Drop-only retains the original 64 measurements and exactly that same reduced absence allowance. Empty absence slots remain empty. Same frozen priors, template pool, scans and physical model. With one shared live Forward, remap observed edges by scan and local peak index. Recompute observed normalization, template match flags and static features. Re-select the smaller absence priority prefix from the same predictions and align by scan and mass bin. The returned physical columns have already been re-sorted by acquisition, so taking their first N would silently drop the wrong absences. Check direct inference on the first selected partial and first saturated question when present. Require exact static fields, matched dynamic grid to 5e−5 absolute plus 1e−5 relative and identical expected RR on each control, with maximum score difference reported. Stop rather than grade on disagreement.

Primary statistic is paired measured-first minus fixed expected RR@25 under the full readout with equal question weights. Use casmi.metric.grouped_rr with canonical metric keys and a missing truth worth zero. Report physical and prior-cleared heads separately. Include gross increases and decreases per question, changed top-one credits, truth margin, added observation weight, template feature changes, absent counts, 65–127 versus ≥128 eligible observations, and pointwise paired 95% intervals from 4,096 formula-cluster bootstrap draws. Use the same resampled formulas across arms. Compare expanded minus fixed for adding measurements, drop-only minus fixed for removing absences, measured-first minus drop-only for adding measurements at reduced absences, and measured-first minus expanded for removing absences with more measurements. Their difference of differences tests interaction. Predict measured-first absolute full MRR shift below .02, more movement on fully displaced questions, and smaller absolute net effect than the gross gains plus losses. No confirmation or claim of precision outside this selected subset.

CPU fixtures only, tiny synthetic two-scan calls, 0 GPU-s. Predict 5–15 CPU-s vs ~3s imports and miniature calls, .9 GiB RSS floor ~.55 GiB, 3G two CPUs 49s. Hardware minimum 96 shared Forward and 384 physical reader evaluations with cheap context rescoring, up to six direct control comparisons. [36519](2026-12-11_v33_weak-ion-profile.md) had 43 ms warm shared physical passes on bounded training examples. [36550](2026-12-11_v33_reciprocal-score.md) took 34s with heavy-tail shapes. Expect 45–135 GPU lease seconds against ~10–20 GPU-s minimum at K128 including Pairformer, 35–120 CPU-s (.033 CPU-h), ~3.2–4.7 GiB host vs ~1.5 GiB runtime plus mapped pages, 5–10 GiB GPU vs ~2 GiB for the smaller model pass. Single-question batches, two host workers and depth two. Use 7G host, 3 CPUs, 14G GPU priority 2, 227s including observed cold-start variance. Keep only an aggregate JSON, no per-owner predictions or answer file.

### 2026-12-11 · Fixture and roster checks

36629 passed 4/4 CPU tests, ~7s wall, .50 GB resident. Both a partial and a full treatment matched independently called controls on the synthetic architecture. A changed template flag and nonprefix physical absence indices are covered. Verify the real split and script bindings on CPU before GPU dispatch. Count affected bags and hash selected order only. No scoring or checkpoint read. Minimum six dev shard reads (215 MiB), imports and eligible scan counts. Predict 4–12 CPU-s with 1.3 GiB process RSS against ~3 CPU-s and .8 GiB floor. Use 3G two CPUs 37s.

### 2026-12-11 · Bound diagnostic dispatch

36632 verified the ten code bindings under 5c882b188, SHA-bound development and acquisition files and 848 eligible questions. The deterministic 96-owner selection digest over owner, acquisition and ordered candidate keys is e6c53286378a329141c3c4ba4903e9a348022d3e39e1a00326fad372457ec058. The other 2,855 retained questions remain ungraded. Preflight 3.17 CPU-s, 1.18 GiB process peak RSS and .76 GB resident by mlq. Require that digest again before any model scoring. [Reader](../../scripts/v33/peak_response.py) SHA-256 a8688ec6020dd272d2aa387e0ddc7ee3c1d9e4e981a8e52fe2c7b2a077d96749, [grader](../../scripts/v33/peak_response_report.py) 33500599c24d98e4b2e2e51ea213b936fb9a6ab9721caa03c1f49fc197e46c23. Pinned script copies under the registered tree, main working directory.

```bash
P="$PWD/.worktrees/v33-peak-response"
mlq submit --json --name v33-peak-response --cwd "$PWD" --priority 2 \
  --memory 7G --cpus 3 --vram 14G --time-limit 227s \
  --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus \
  -- "$PWD/scripts/host/gpuscope" --mem 7G --vram 14 --time-limit 227s -- \
  env CASMI_SRC="$P/src" PYTHONPATH="$P:$P/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$PWD/.venv/bin/python" "$P/scripts/v33/peak_response.py"
```

### 2026-12-11 · Measured response

[36640 aggregate](../../data/tmp/v33_peak_response_20261211/report.json), SHA-256 d232bd8f9a917d5688922918550509093f09f0163bbc0572f713bc3f8861f6f7. The 96 questions span 95 answer formulas. Equal-question means below use expected reciprocal rank at cutoff 25, including ties. All three scores use the same predictions. Physical removes the second stream. Cleared reruns that stream with catalogue priors zeroed.

| Reader input | Total MRR | Physical MRR | Cleared MRR | Total top-one | Total truth margin |
|---|---:|---:|---:|---:|---:|
| Fixed | .70055 | .60323 | .64747 | 51/96 | 2.106 |
| Expanded | .71965 | .61799 | .66618 | 54/96 | 1.917 |
| Drop-only | .68867 | .59635 | .63832 | 50/96 | 1.868 |
| Measured-first | .71600 | .61048 | .65994 | 54/96 | 1.817 |

| Full score, paired difference | ΔMRR | Formula bootstrap 95% | RR up / down | Gross increase / decrease | Top-one gained / lost |
|---|---:|---:|---:|---:|---:|
| Measured-first − fixed | +.01545 | [−.02048, +.05034] | 13 / 10 | .04407 / .02862 | 7 / 4 |
| Expanded − fixed | +.01910 | [−.01871, +.05698] | 17 / 11 | .04922 / .03013 | 8 / 5 |
| Drop-only − fixed | −.01189 | [−.04027, +.01723] | 6 / 15 | .02032 / .03221 | 3 / 4 |
| Measured-first − drop-only | +.02733 | [−.00269, +.05870] | 15 / 6 | .04044 / .01310 | 6 / 2 |
| Measured-first − expanded | −.00365 | [−.02924, +.02276] | 8 / 10 | .01907 / .02272 | 3 / 3 |
| Added-measurement effect at reduced minus full absence budget | +.00824 | [−.02324, +.03847] | — | — | — |

At matched capacity the physical change was +.00726 [−.02589, +.04032] and catalogue-cleared +.01248 [−.02431, +.04936]. Adding observations at either absence allowance moved the mean in the positive direction on all three heads. Conversely, reducing the absence allowance at either observation count moved all three means downward. Every interval includes zero. The full top-one count rose by three under measured-first, yet physical top-one fell by two and cleared top-one stayed level. Average truth minus strongest rival logit margin shrank by .289 on the full read. Interventions change score scale, and this mean cannot identify the cause of the top-one changes.

3,228 observed positions were restored, 33.625 per query, representing 14.00% of mean per-query weight within the expanded axis. Template matching flags changed in 3,817 cells. With the cap binding, each restored observation displaced one of 6,144 absences. For all 73 partial budgets the selected absence set differed from a prefix of the returned physical order. Re-selecting by priority and then aligning by scan and mass avoids that error. Six direct control checks (three per saturation group) passed the registered grid tolerances, exact static metadata, expected RR and top-one checks on all three heads. The maximum post-reader logit discrepancy was .009334. The scoring paths are not bitwise equivalent. Direct checks cover two questions.

On the 23 questions with ≥128 measurements, absolute movement averaged .13913 and net change +.08841 [−.01244, +.18768], 7 up and 2 down. On the other 73 with 65–127, absolute movement averaged .05176 and net change −.00754 [−.04161, +.02641], 6 up and 8 down. The registered absolute-shift, relative movement and gross-turnover forecasts held. The 23 have more measurements, greater scope for displacement and potentially different composition. No isolated density or absence effect follows from comparing groups. Leave the input default unchanged. This read covers only a selected slice of a previously examined development roster under failed gates. It does not establish a trained-reader improvement or leaderboard effect.

19.07s packing plus inference, 26.18s total job, 24.45 CPU-s by mlq. 4.22 GiB process peak RSS, 2.36 GiB anonymous and 5.80 GiB including file cache. PyTorch maximum 2.63 GiB allocated and 4.09 GiB reserved. gpulog sampled 4.0 GiB and 152 W with a concurrent CPU job, 32 W at startup. No memory-pressure events. Estimates based on 36550 overstated wall and GPU cost for this one-question batching policy with the current code. Keep the aggregate only. No reserved questions or remaining 752 affected development questions scored by this run.
