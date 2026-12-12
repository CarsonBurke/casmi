---
date: 2026-12-11
line: v33
arm: source-odds
status: completed
result: "63/63 CPU fixtures passed including 10 source checks. Live and OOF scores agree exactly for normal and cleared priors. Physical gradient change 0. No trained comparison."
topics: architecture, neural-ranker, catalogue-prior, c3-absent-truth, shortcut-leakage
code: src/casmi/v33/source_odds.py, src/casmi/v33/bilateral_pairformer.py
---

## 2026-12-11: source-odds (v33)

### 2026-12-11 · Design and predictions

Transfer [source-conditional ranking](../ideas/route-conditional-ranking.md) to the actual dual-stream v33 readout. [V32](2026-12-11_v32_c2-decomp-and-c3-arbitration.md) found excess generated distractor wins and a −.0059 loss from a linear arbiter. [Repaired proposal support](2026-12-11_posterior_owner-quarantine.md) gained .04437 on masked cases vs its matched control, with member −.00261. [The cumulative comparison](2026-12-11_posterior_leaderboard.md) found no simultaneous overall winner across 40 choices and 16/39 reversals after prior removal. Neither study used v33's full physical scores.

Under the source_odds flag only, factor rank probabilities conditional on a supported truth into learned source odds and conditional key probabilities. For each source take its strongest physical logit as the baseline. Add the log of the spectral posterior expectation of exp(u) within the source, where u is a learned support adjustment. Its only inputs are the generated flag, direct C1 similarities and matched count, generated-route evidence, relative detached physical scores, unexplained peaks and precursor survival. Retain all 11 catalogue channels for conditional ranking within the catalogue. Remove the rival prior channels on generated keys too. The original Stream B residual, physical logit and u rank keys within source. Normalize this sum by its own source log partition before applying source odds. This preserves support adjustments within each source and avoids a mechanical source bonus from the number of catalogue priors. The adjustment starts at zero. The original disabled path must preserve checkpoint keys and arithmetic. The separate outside head still handles global misses.

Test exact or numerical equality for prior and padding perturbations, representative replication at fixed physical inputs, live and OOF grading, generated order, physical gradients, source-only cases, all-padding and singletons. Verify nonzero direct proposal and conditional gradients. Expect only conditional catalogue odds to respond to explicit prior clearing, and no source-odds change when uniformly repeating the physical support of a source. No assumption that duplicating rows before Pairformer attention leaves physical evidence unchanged. The softmax factorization describes untempered logits. Prediction for a future matched comparison is uncertain masked improvement with a risk to member ordering. The mechanism needs separate prospective scoring on unmodified and cleared inputs.

Fixtures only. Via cpujob 2 CPUs and 3 GiB cap, 0 GPU, no production inputs. Minimal one tiny forward, OOF and backward per branch plus scalar oracles, about .1 CPU-s and single-digit MiB of tensors. Expect 4–14 CPU-s including torch imports, 1.2 GiB RSS with graph tracing, 40s limit for startup variance. No training or evaluation jobs in this implementation read.

### 2026-12-11 · Fixture result

Job 36142 passed 63/63 over tests/test_v33_source_odds.py, test_bilateral_pairformer_v33.py, test_v33_outside.py, test_joint_forward_pairformer_v33.py and test_joint_bags_and_panel_eval.py. Measured .67 GB peak anon, .68 GB resident. Tests used 11.17 CPU-s beyond imports, including .20 CPU-s and 40 MiB on the ten new cases. The CPU BF16 joint fixture warned about unfused RMSNorm dispatch. Ruff checks passed. In 36136 a singleton fixture assumed a raw score equal to the physical logit. With a learned source update a singleton carries unit normalized probability and its raw logit includes that update. The corrected oracle evaluates the update explicitly.

Use `--source-odds` with the existing dual-stream v33 settings. Require a complete 24-channel tensor, generated column 0, NP likeness column 1, and the full 1 through 11 prior clear set. The flag defaults off. The existing outside prediction remains separate. New parameters live in stream_b.source. The learned adjustment uses physical gaps within source and against the whole slate, channels 0, 12–14 and 18–22, four unexplained-peak statistics and precursor survival. The catalogue count and density fields at 16 and 17 remain outside the source adjustment. Generated rows cannot receive even the relative prior channels of database rivals. The normalized source partitions set the score offset, bypassing mean centering of the context residual only in the new mode. Cross-source probabilities refer to an ordinary softmax of valid, untempered total logits.

At fixed physical inputs, changing explicit priors changed catalogue order scores, leaving generated logits bit-identical and both source log masses equal within 5e−7 absolute plus 1e−6 relative tolerance. Uniformly replicating either source preserved both masses. Direct gradients of source log odds with respect to every catalogue prior stayed below 1e−6 in absolute value. At least one C1 and one generated proposal derivative exceeded 1e−4 in magnitude. Direct differentiation of contextual logits touched no physical parameters, and physical gradients from the joint listwise objective remained bit-identical across prior removal. Live and OOF contextual scores matched bitwise with full and cleared inputs. CPU graph capture used the eager backend. GPU behavior, changes to physical evidence when proposals change, and actual ranking gains remain unmeasured.
