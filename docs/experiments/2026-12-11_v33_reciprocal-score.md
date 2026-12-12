---
date: 2026-12-11
line: v33
arm: reciprocal-score
status: completed
result: "35964 EMA, 35 matched development pairs. Physical assigns 31 correctly but solves both directions for 22 vs Forward 21. Removing templates and/or mass and isotope leaves 22. No gate change."
topics: forward-model, shortcut-leakage, eval-protocol
scratch: data/tmp/v33_reciprocal_score_20261211/
---

## 2026-12-11: reciprocal-score (v33)

### 2026-12-11 · Fixed diagnostic

Can the failed [35964 live EMA](2026-12-11_v33_joint-forward-pairformer-factorial.md) distinguish the two structures on both sides of a reciprocal comparison? The recorded swap gave .545 physical AUROC, yet a fixed literature prior gives .71086 after swapping on these 35 pairs. [Paired exchange](2026-12-11_v33_paired-exchange.md) distinguishes positive assignment from solving both directions. Report both on the frozen 35 owner-disjoint, graph-aligned pairs of 36476. Each side gets its own scans, templates and extras in the exact same candidate order. The 34/35 pairs with catalogue answers on both sides limit generalization. No use of reserved questions. No training, model choice, change to a gate or promotion.

Use the SHA-bound diagnostic last.pt EMA at epoch five, step 3350 and code at 15e36b13b. Compare live Forward, physical, catalogue-cleared total and fixed metadata controls. On the same live Forward evidence run a 2 × 2 comparison of actual versus absent templates and actual versus zero inherited mass and isotope extras. Keep the four live Forward summaries. The crossed observations exchange only retained proposal inputs in Stream B. For A-minus-B logits dA and dB under A and B, use (dA−dB)/2 for exchange, |dA+dB|/2 for absolute intercept, and dA > 0 > dB for correct reversal. Also report original and swapped AUROC against every common same-formula rival. Predict positive physical exchange on >20 of 35, correct physical reversals on 10–24, fewer correct reversals without templates, and an absolute change ≤3 pairs on removing mass and isotope. Report paired uncertainty over the 35 formulas conditional on this subset. The zeroed input interventions may be out of distribution.

Minimum one Forward per selected acquisition (70), 35 two-acquisition batches, four Pairformer calls per batch, and a light Stream B rescore per crossed context. One host prepack per pair, two workers and depth two. 35954 measured .139 GPU-s/bag K128 including other overhead. At median K54 estimate ~4 GPU-s minimum plus imports, hashing and CPU preparation, 14–35 GPU lease seconds with cold startup and batch tails, 15–45 CPU-s (.013 CPU-h), .9 GiB resident floor plus graph pages and CUDA, forecast 2.5–3.1 GiB host, 4–7 GiB VRAM. Use 4G host, 3 CPUs, 9 GiB VRAM, 103s limit allowing cold compilation and shared GPU variance. Focused CPU fixtures only before that read, 3G/2 CPUs/48s, ~3 CPU-s and .5 GiB minimum, 5–14 CPU-s and 1.1 GiB RSS expected. Keep the aggregate under data/tmp/v33_reciprocal_score_20261211/report.json.

From main, run the following once under lead control.

```bash
P="$PWD/.worktrees/v33-attribution"
mlq submit --json --name casmi-v33-reciprocal-35964 --cwd "$PWD" --priority 2 \
  --memory 4G --cpus 3 --vram 9G --time-limit 103s \
  --env XDG_RUNTIME_DIR=/run/user/$(id -u) --env DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus \
  -- "$PWD/scripts/host/gpuscope" --mem 4G --vram 9 --time-limit 103s -- \
  env CASMI_SRC="$P/src" PYTHONPATH="$P:$P/src:$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$PWD/.venv/bin/python" scripts/v33/reciprocal_score.py
```

### 2026-12-11 · CPU checks before dispatch

36543 on main passed 3/3 fixture tests in 3.29s, 5s job, .53 GB peak anonymous and .72 GB including page cache. The four interventions and crossed contexts match independent full calls on a synthetic two-scan pair. Also run the same fixtures with the exact SHA-bound GPU import tree and source-file checks, same CPU and memory budget as 36543, no model checkpoint load or panel read.

36544 verified the eight source files and passed all three CPU fixtures on 15e36b13b, 4s, .53 GB peak anonymous and .60 GB including page cache. One warning about an unrelated slow-test marker with conftest disabled. Verify metric-key grading after changing the lookup to handle aliased graph rows. Same fixture budget and pinned tree.

36546 passed all four CPU fixtures on the pinned tree including aliased rows, 4s, .53 GB peak anonymous and .59 GB with page cache. No actual model scores in these fixtures. The launcher retains no owner-level predictions.

### 2026-12-11 · Trained reciprocal discrimination

[36550 report](../../data/tmp/v33_reciprocal_score_20261211/report.json), [reader](../../scripts/v33/reciprocal_score.py) at b4a855a63 with 15e36b13b model and the registered failed EMA. All checks passed for the diagnostic inputs. All prior training failures stand.

| Readout | Original AUROC | Swapped AUROC | Correct assignment | Both correct | Both wrong | Same winner | Mean exchange | Mean absolute intercept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed literature | .71086 | .71086 | 0 | 0 | 0 | 17 | 0 | .791 |
| Live Forward | .85372 | .64634 | 30 | 21 | 3 | 11 | 3.013 | 1.132 |
| Physical | .87567 | .66243 | 31 | 22 | 2 | 11 | 7.897 | 3.211 |
| Physical without templates | .87516 | .66163 | 32 | 22 | 2 | 11 | 7.869 | 3.192 |
| Physical without mass and isotope | .87524 | .66267 | 31 | 22 | 2 | 11 | 7.913 | 3.217 |
| Physical without either | .87498 | .66127 | 32 | 22 | 2 | 11 | 7.886 | 3.199 |
| Cleared total | .89119 | .69710 | 31 | 22 | 2 | 11 | 6.944 | 2.752 |

Counts out of 35. Literature has 18 additional tied pairs. All assignment contrasts for this fixed input are zero. No learned head tied the two answers on either individual acquisition. AUROC compares each answer against *all* common same-formula rivals. Assignment and reversal use the two known answers only. Swapped AUROC can exceed .5 even for a fixed prior and for a reader that usually chooses the right assignment. The 35 are selected for mutual answer support, 34 have both answers always in the catalogue, and matching did not control instrument and energy. This does not estimate the causes or size of the all-development .545 failure.

The assignment and reversal forecasts held. Physical both-correct 22/35 (.629, paired bootstrap [.457,.771]) exceeded Forward by one ([−.104,+.143] in fractions). Original AUROC gain +.02195 [−.00834,+.05439]. Absolute logit scales differ across heads, so the larger mean exchange cannot quantify accuracy gain. Physical losses split into **nine** with positive assignment but the same winner, **two** with the same winner and nonpositive assignment, and **two** fully reversed. For those nine, a change in acquisition moved the answer difference in the right direction but by less than the absolute intercept. The model can learn the assignment while failing the single-spectrum decisions.

The predicted loss from removing templates did not occur. In all three physical interventions the both-correct difference was zero [0,0] in the observed sample. This bootstrap cannot exclude changes outside the sample. Original AUROC gain from templates +.00051 [−.00146,+.00262], from mass and isotope +.00044 [−.00056,+.00186], from both +.00069 [−.00107,+.00270]. With catalogue priors cleared, holding proposal inputs at the destination during a swap changed swapped AUROC from .69710 to .69510. Mean route contribution to exchange was −.01026 of +6.94430. Routes changed on some common row in 31 pairs but on an answer in only one. This read cannot adjudicate generated-answer arbitration.

Cost from casmi.usage was 28.88 CPU-s, 3.16 GiB peak RSS, 2.48 GiB anonymous, 3.80 GiB cgroup peak with file cache. PyTorch allocated 3.75 GiB and reserved 5.95 GiB. Packing and inference took 28.64s of a ~34s job. The 4G host declaration caused MemoryHigh reclaims despite a modest anonymous footprint. The optimistic 4 GPU-s arithmetic omitted the extra Pairformer interventions, 35 small batches and heavy-tail shapes. No second model pass needed to count these outcomes.
