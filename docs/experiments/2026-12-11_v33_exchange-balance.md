---
date: 2026-12-11
line: v33
arm: exchange-balance
status: completed
result: "38 CPU tests passed. Historical fold-1 permits 403 unique matched binary pairs across five rosters, 37 with both drawings retained in both original lists. No source labels or fitted gain."
topics: training-recipe, forward-model, shortcut-leakage
---

## 2026-12-11 · Suppress the shared preference when both spectra select one structure

### Before implementation

On the [36550 reciprocal read](2026-12-11_v33_reciprocal-score.md) 31/35 scored assignments were positive and 22/35 pairs were correct on both spectra. Nine positive assignments still gave the same winner to both. All counts require identical metric keys, formulas and graph rows on both sides. Rejected drawings and one-sided unsupported answers are outside this estimate. The [matched training objective](2026-12-11_v33_paired-exchange.md) already includes both directional binary CE and an assignment CE. Test whether the shared candidate preference can be penalized independently of the exchange direction.

For a two-structure slate in identical order under both acquisitions, write the A-minus-B physical log odds as d1 and d2, after division by the existing temperature. The intercept v = (d1+d2)/2 and the assignment response u = (d1−d2)/2. Both directional decisions are correct exactly when u > |v| for A measured first. Under independent softmax draws the probability of different winners is cosh(u)/(cosh(u)+cosh(v)). Its maximum at fixed u is attained at v = 0. Train on the negative log probability relative to that maximum, log[(cosh(u)+cosh(v))/(cosh(u)+1)], blocking gradients through u. The penalty needs no assignment label. It is the excess two-direction CE at fixed response, so it adds twice the ordinary mean single CE gradient along v and zero along u. A doubled single CE comparison is important. The balance gradient is a projection in logit space. Shared parameters can still move both directions after an optimizer step.

Keep the current roster and existing objective terms. Add an opt-in weight of zero by default. Compare the same acquisition-matched training pairs under ordinary single CE .25 plus assignment .25, then add balance .125, then compare single .50 plus assignment .25 without balance. All three use identical scans and graph mappings per pair. Predict fewer one-sided winners in the balance arm than the first control. No transfer claim unless reversal improves on independent families and the full-slate ranking survives. Report transfer beyond measured peers separately. Distinct response strengths can be legitimate when a scan carries little evidence. Excess balancing could suppress useful physical discrimination. A huge wrong assignment has little balance loss and still needs signed training.

This record covers implementation and CPU fixtures only. Predict response gradients exactly zero under balance alone, finite results on extreme scores, a recovery for d1=9,d2=3 under a pure logit update with unchanged assignment, and no gradient at equal and opposite logits including a confident wrong assignment. Test invariance to row order, column order, per-query offsets, chunking, and the fresh-observation guard. Use the registered synthetic scorer and trainer fixtures, no real panel or model fit. Imports and two tiny backward passes need ~4 CPU-s and .5 GiB. Based on 36054 and 36543 expect 6–17 CPU-s (.005 CPU-h), .8 GiB anonymous, 0 GPU-s, cpujob 3G/2 CPUs/48s. Balance adds an elementwise reduction over two logits per measurement, with no extra Forward call on top of an active matched arm.

### 2026-12-11 · Fixture read and training-support forecast

36594 passed 34/34 exchange and training contract tests in 7.08s. Job 9s, .61 GB peak anonymous, .62 GB resident, .76 GB with file cache. A pure step on logits d1=9,d2=3 made both correct without changing the response. Balanced correct, wrong and tied examples had zero loss and gradient. The isolated balance term backpropagated into both Forward and Pairformer on synthetic graph pairs. Invalid and fresh-observation combinations failed closed.

Before judging this as a training lever, count support under the exact five historical training rosters the trainer would generate with this feature enabled. No previous record located for `eligible_pairs` or `exchange_roster`. Use the training-only SHA-bound fold-1 shards and the six scan metadata columns consumed by ExchangePool. Report answer keys in both original train lists, then the stricter condition of each answer retaining the same formula, metric key and graph row in both. The binary auxiliary calls always present both original drawings by construction. That is a different measure. Predict at least 50 disjoint acquisition-matched pairs in the first epoch and fewer than half retaining both answer drawings in both original slates. One streamed pass over 382 MiB training shards plus frozen input digests, no model call. Minimum ~4 CPU-s and .6 GiB including torch and one shard, expect 7–17 CPU-s, 1.3 GiB peak RSS, cpujob 3G/2 CPUs/48s. Reuse the 36594 test budget for fixture checks. No validation or protected roster access.

### 2026-12-11 · Training-only support

36625 passed 38/38 [tests](../../tests/test_v33_exchange.py) including the training contract and changed-key, formula and drawing controls. Peak .64 GB anonymous. 36630 ran [the counter](../../scripts/v33/exchange_support.py) as `CUDA_VISIBLE_DEVICES='' python -m scripts.v33.exchange_support` on the registered training shards only. The process used 5.42 CPU-s, 1.05 GiB peak RSS, .62 GB peak anonymous. No checkpoint, development or reserved data was loaded.

| Training roster | Binary pairs | Both keys in both original slates | Both exact drawings in both | Exactly one cross-listed drawing |
|---|---:|---:|---:|---:|
| 1 | 323 | 40 | 29 | 36 |
| 2 | 322 | 40 | 27 | 35 |
| 3 | 322 | 40 | 28 | 38 |
| 4 | 325 | 39 | 28 | 37 |
| 5 | 321 | 40 | 29 | 34 |
| Distinct owner pairs | 403 | 51 | 37 | 43 |

The 5,355 positive training owners supply 9,906 eligible scans of 4,088 owners. Across the five simulated rosters 685 owners have a match. All binary auxiliary calls use the same two graph rows on both scans. Only 37/403 distinct pairs (9.18%) also preserve both exact drawings under the original K128 selection. Both forecasts held. A measured benefit on the binary comparison would require a separate transfer read on the original lists.

None of the historical shards provides scan-library metadata. The packed library identifier has a single level. Formula, adduct, charge, recorded energy, instrument ID and domain are matched as represented. Physical library provenance remains unverified. The [shared acquisition export](../../scripts/v33/training_slates.py) carries source labels for a future source-controlled trial. The current fresh-observation mode rejects exchange inputs because they lack its required feature bundle.

[The trainer](../../scripts/v33/train_joint_v33.py) accepts `--w-exchange-balance 0.125` alongside `--w-exchange-single 0.25 --w-exchange 0.25`. The [loss](../../src/casmi/v33/exchange.py) reports balance and mean absolute intercept on those updates. At eight training owners per update, 325 × 8 / 5355 < 1. Thus even with an auxiliary batch cap of four, each due pair would trigger its own four-instance Forward call. The five rosters add 1,613 small calls across 3,350 hypothetical updates. This is a launch cost of turning on any matched training. Once active, adding balance reuses the same logits. Larger grouped updates would change optimizer cadence and require a separate comparison. Neither a trained gain nor a runtime estimate was measured.
