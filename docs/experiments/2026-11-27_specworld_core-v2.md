---
date: 2026-11-27
line: specworld
arm: core-v2
status: stopped
result: Full signed K17 analog-enabled fit reached 100% competitive and copy-disjoint null coverage, but median rank CE stayed 2.83012 vs uniform 2.83321 in the final logged window. Evaluation stopped at lead direction before scores. Serving and retrieval gates unmeasured.
topics: architecture, training-recipe, shortcut-leakage, neural-ranker, analogs, retrieval-recall
code: scripts/specworld/core_v2.py, scripts/specworld/analog_stage1.py, scripts/specworld/train_stage1.py, scripts/specworld/evaluate_stage1.py
scratch: data/tmp/specworld_core_v2_20261127/
---

## 2026-11-27 · Competitive lists, matched derangement and measured analogs

[Core v1](2026-11-27_specworld_core-v1.md) recovered 65/111 W1 K128-pruned truths at rank 128 given their formulas, with .37264 overall W1 donor-disjoint R@128, .11077 archived NP500 permutation MRR and .75165 matched rank correlation. Its sampled fit had 151,771/240,400 singleton lists and 51,934 owners with a valid control. Its analog path was off. The v2 arm changes the competitive roster, null loss, and analog pathway together. It cannot attribute any improvement to a single change.

Give every signed owner one positive and at least 16 distinct rivals. Preserve signed same-formula hard rivals first, then complete the list with in-batch measured owners and nearest neutral-mass signed owners. No source fields enter the model. A minimum-cost within-batch derangement prefers smaller neutral mass gaps and matching adducts while forbidding the same key or formula. The null score reuses the wrong owner's entire spectral representation, including its analogs. Candidates matching the wrong key or formula are removed from the null term. Keep uniform cross-entropy and add detached-std truth-contrast and right/null covariance penalties, with .12 scale floor and .50 overall null weight. The normalized terms target rank dependence that survives variance shrinkage.

Fit analogs use the published [writer K32 nomination cache](2026-11-27_writer-analog_analog-v5-24k.md). Both endpoints need every underlying archive scan admitted by the current signed V4 roles, with donor aggregates restricted to signed measured donor-role scans. Chosen alignments read compatible raw measured acquisitions after excluding the query key and all its copy components. Use up to eight remaining nominees in archive order and apply a query-common spectral-similarity radius on half the draws (uniform .60–.90). Original K32 cutoffs constrain recall, so this measures guarded cached nominations within the signed subset. Dropped donors and missing views are padded. Held analogs use [frozen pointwise acquisition-bound Flash ledgers](2026-11-26_codex-modifinder-align_site-diff.md), independently for right and permuted acquisitions. H2 stays sealed.

### Preflight and predictions

The first CPU audit (28045) found no fit analogs because the writer tape's `spec_id` field was treated as provider metadata. It is a raw row ordinal. The corrected job 28047 verified one full traversal of 240,400 K17 lists, all with 17 eligible null cells. Wrong-spectrum median neutral mass gap was 4.96 Da and 194,972/240,400 wrong pairs shared the primary adduct. V4 admitted 239,892 query and 71,493 donor aggregates. Of the actual fit visits 137,473 had at least one donor before dropout and 136,704 after dropout. 58,990 kept all eight after dropout. Held preflight 28049 found admissible analogs for 2,049/2,736 W1, 434/500 NP500 right, 430/500 permuted, and 143/154 H1 queries.

Predict increased conditional recall throughout W1 disjoint, NP500 and H1 relative to v1. Hard gates are NP500 expected-tie MRR@25 at most .098 on archived and matched-right permutation rosters and matched median Spearman at most .15. Report W1 111 pruned and 91 disjoint-pruned counts separately. Exact whole-slice read supplies the signed true formula and ranks all drawings by metric identity. These are conditional retrieval numbers.

### Analytic costs before profile

V2 encodes up to 300 distinct graphs per B12 step, about 200–300 GFLOP for graph and spectral blocks at actual sibling sizes. Dense arithmetic floor is 2–3 ms/update at 100 effective BF16 TFLOP/s. Shared atom conditioning adds up to B12 × L8 × P384 × A96 = 3.54M attention cells before masking. The deranged path reuses one spectral encoding per owner. No additional search index or permanent features are built. CPU role audit took 18 s including signed array checks and peaked at 1.18 GiB anon. Forecast profile 3.5 GiB anon and 2.8 GiB device, declared 5G/4G with a 7 min cold-compile allowance. Measure eight warm and 24 representative updates on the actual signed fit path before setting full-v2 caps.

### Profile and physical alignment amendment

Initial profile 28052 completed in 45.8 s with 2.47 GiB anon and 1.58 GiB device peak. Review identified two physical refinements before fitting. Analog matches are now masked at each peak by the donor's adduct, including on a mixed-adduct scan view. The exact writer role arrays and certified clean-owner mask bind the original nomination strata. Wrong views must also have disjoint V4 copy components across all included scans. These guards preserve the original task and add no new training inputs. Remeasure the final path at 4G/2.5 GiB with the same profile.

### Final fit and evaluation protocol

Final audit 28054 reproduced all 240,400 competitive and copy-disjoint wrong views. Binding the physical clean array changed the eligible aggregate counts to 239,848 fit queries and 71,449 measured donors, with the same actual analog histogram. Profile 28056 exited zero at 2.4 GiB anon and 1.6 GiB device. Run the same one-pass 20,034-step budget as v1 and select the final EMA. Use priority 2, 4G host / 2.5 GiB device and a 15 min fit limit. At the profile's dense arithmetic count the 20,034 updates require about 2.8–3.6 PFLOP before padding, about 28–36 GPU-s at 100 effective BF16 TFLOP/s. Expected kernel-span total is about 145–300 GPU-s. Idle gaps from CPU loading and cold compilation raise wall time.

Eval reuses the same frozen 8.26M catalogue drawings and all 3,390 queries. The held donor atom cache encodes each distinct graph once per checkpoint. Report a same-checkpoint no-analog read on the whole-slice panels, sharing molecule slots and query peaks, to measure what the learned analog path contributes. No additional ranker is fitted. Use 5G host / 2.5 GiB device with the 18 min attempt limit. The 1.4 PFLOP graph-encoding minimum is unchanged from v1. The spectral ablation adds a second slot read only for views with donors.

## 2026-11-27 · Fit completed, evaluation stopped

Fit 28058 exited zero at 20,034 updates. Checkpoint `fit/ema.pt` SHA-256 is `9d8862e5739dfec4480683171709d23206eb8ab3d471403c16f7a1ca325e630c`, from clean snapshot `d74a1a07039c` at `b95e4af8`. The project lead requested cancellation after observing the late training plateau. The fit finished before cancellation, and eval 28059 received SIGTERM after validating the held roster and caching 260,796 analog atoms. It had written no scores. H2 remained sealed. [Role audit](../../data/tmp/specworld_core_v2_20261127/role-check.json) · [Resources](../../data/tmp/specworld_core_v2_20261127/usage.jsonl) · [Artifact digests](../../data/tmp/specworld_core_v2_20261127/artifacts.sha256)

| GPU job | Wall s | CPU s | Peak anon GiB | Peak VRAM GiB | GPU busy |
|---|---:|---:|---:|---:|---:|
| 28052 initial profile | 45.8 | 62.4 | 2.47 | 1.58 | 4.3% |
| 28056 physical profile | 38.5 | 44.0 | 2.36 | 1.58 | 0.8% |
| 28058 full fit | 300.3 | 715.2 | 2.65 | 1.88 | 47.5% |
| 28059 cancelled evaluation | 17.7 | 21.9 | 1.79 | 1.02 | 0.0% sampled |

The final profile's warm medians were 8.29 ms device-span, 13.37 ms wall, and 143.18 GFLOP/update of counted encoder, analog attention, and retrieval work. Radius dropout removed 6,638 of 674,473 admitted analog slots (0.98%) over the actual fit roster. The signed K32 coverage ceiling and same-adduct requirement remain.

| Logged fit window | Median ranking CE | Median null loss | Median gradient norm |
|---|---:|---:|---:|
| Updates 1–1,000 | 2.83355 | .03419 | 1.29525 |
| Updates 15,001–17,500 | 2.83011 | .00257 | .21259 |
| Updates 17,501–20,034 | 2.83012 | .00295 | .20568 |

Uniform K17 CE is 2.83321. The completed treatment gained .00309 nats over that reference in its final logged window, while the null loss fell by about 91%. That pattern is consistent with score-amplitude collapse under this null objective. Slot norms and right/null rank statistics were unmeasured, so the mechanism has not been isolated. The result does establish that competitive and wrong-view coverage plus guarded analog inputs did not make this recipe learn strong sampled-list ranking.

**Disposition.** Keep the verified data-role and adduct/copy guards. No serving promotion. W1, the 111 pruning misses, NP500, H1, SwapGuard, and the same-checkpoint analog ablation remain unmeasured after the cancelled read. Thirteen focused tests, Ruff, and the experiment-record validation passed.
