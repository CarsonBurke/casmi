---
date: 2026-12-11
line: v33
arm: paired-exchange
status: completed
topics: training-recipe, forward-model, shortcut-leakage, neural-ranker
result: "28 synthetic tests passed (36054), including zero identical-scan margin within 1e-6 and a trainer update on one matched pair plus one verified miss. No real-data fit."
---

## 2026-12-11: paired-exchange (v33)

Does reciprocal supervision of two measured same-formula isomers improve the physical judge beyond seeing both single-query decisions? [Joint factorial](2026-12-11_v33_joint-forward-pairformer-factorial.md) proposed a signed exchange. [Molecular inference §4.4](../molecular-inference-2026-12-11.md) points out that a positive sum can coexist with a losing side. The [V4 census](2026-11-29_ideate-system_v4-reciprocal-isomer-census.md) found only 14/1,713 W1 errors with the specific measured, acquisition-matched rival. The relevant claim is transfer to rivals without an exact measured reference.

**Controls.** Keep standard training intact. From training shards only, match one measured scan per owner on the exact positive candidate formula, acquisition source as represented by the packed library, instrument, domain, charge, adduct and recorded positive collision-energy program. Reject aliased identities and reused scans. Match both query spectra against the same two measured structures, with random structure order independent of query order. Withhold targets, references, catalogue features and candidate mass extras from this extra model call. Score the live physical logits. Compare standard training, plus equal-weight mean single-direction CE (weight 0.25), and the same examples and CE plus exchange (weight 0.25). The auxiliary denominators are two measured candidates. Ordinary full-list training and evaluation keep the regular slates. No claim that every formula mate is a positional isomer.

**Predictions before implementation.** Pure exchange cancels additive query and structure offsets exactly in real arithmetic. Synthetic gradients should sum to zero by row and column within 1e-6. Identical spectra should yield zero exchange margin and swapping one axis should reverse the sign. A one-sided win must remain visible in the two-direction diagnostic. Expect a positive effect on matched assignment with lower confidence in transfer (P=.6 for a positive change in same-formula MRR versus matched CE on fresh development families). Reject the transfer claim if both-correct fraction increases only on measured mates, or final full-slate MRR regresses. Use family-clustered paired intervals for that future comparison. Nothing here draws on confirmation.

**Scope and cost.** Registering implementation and synthetic falsification tests only in `src/casmi/v33/exchange.py`, `scripts/v33/train_joint_v33.py` and `tests/test_v33_exchange.py`. Minimum CPU work is importing the trainer and one tiny differentiable 2×2 model pass, about 4 CPU-s and 0.45 GiB anonymous including PyTorch. Predict 7–16 CPU-s (under .005 CPU-h), 0.8 GiB peak, 0 GPU-s via cpujob with 2 CPUs and 3 GiB cap. No fit or panel access. A future fit needs the training-only support count and a real profile for a separate cost registration.

### 2026-12-11 · Synthetic verification and joint falsification

Job 36043 passed 19 arithmetic and matching fixtures. Both live-gradient fixtures exposed the missing detached discovery boundary introduced in the concurrent sparse discovery change. After its owner restored the boundary, 36048 passed all 21 including a partial-accumulation trainer epoch spanning two shards. The two jobs ran 6 s each and peaked at 0.58 and 0.56 GiB anonymous. Add a same-scan intervention on the real small model and a third, absent owner bound by the outside-supervision receipt. Predict one positive pair, one audited miss, independent finite nonzero losses and a zero identical-scan margin within 1e-6. Minimum remains one tiny forward/backward plus PyTorch imports. Repeat with the dedicated outside fixtures, 10–20 CPU-s under .006 CPU-h, 0.8 GiB expected anonymous, 3 GiB cap and 0 GPU-s.

### 2026-12-11 · Joint path verified

36054 passed all 22 exchange and six outside tests in 7 s wall at 0.61 GiB peak anonymous, 0 GPU-s. The identical-scan intervention yielded zero margin within 1e-6. With three SHA-bound synthetic shards, the trainer updated on one pair and one verified miss. The miss contributed to outside training and the split audit. The saved checkpoint included the missing owner's key, outside head and the three positive losses. Pure exchange produced nonzero gradients in Forward and Pairformer. No production acquisition or reserved evaluation rows were opened.

Enable matched single-query control with `--w-exchange-single 0.25`, then add `--w-exchange 0.25` on the same roster. Both default to zero. The training sampler visits an owner at most once per epoch and distributes the shuffled roster across optimizer updates in proportion to processed bags. At each active update the loss averages the pairs due there, independently of gradient accumulation and `--exchange-batch-pairs` (default four). Sparse support can leave updates unchanged. Inspect the printed roster counts and the epoch's `exchange` report of support, single CE, assignment CE, margin and the three decision outcomes. The packed library ID can collapse acquisition sources. Exact collision-energy matching excludes unrecorded programs. Real coverage, incremental training cost and transfer remain unknown.

### 2026-12-11 · Whole-scan receipt

After the reach audit began rejecting truncated acquisitions, the previous CLI fixture requested one slot for two scans and 36099 correctly refused it. Updated the fixture to supply both slots. In 36112 all 100 tests in the integration run passed including the exchange CLI and a separate rejection test for scan truncation. Peak anonymous memory was 0.63 GiB.
