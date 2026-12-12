---
date: 2026-12-11
line: v33
arm: reciprocal-score
status: planned
result: unknown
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
