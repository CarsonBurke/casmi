---
date: 2026-12-11
line: v33
arm: outside-mass
status: completed
topics: training-recipe, neural-ranker, retrieval-recall, shortcut-leakage
result: "36044 passed six synthetic outside tests, 36054 passed all 28 combined with exchange, including an optimizer update on two measured owners plus one verified miss. No real-data fit."
---

## 2026-12-11 · Learning to recognize missing answers from live spectra

[Prior fixed-vector study](2026-12-11_posterior_rival-attention.md) measured .07928 vs .09198 prevalence Brier on an initial implementation. It cannot establish a ranking benefit. [Open support](../ideas/open-support-key-posterior.md) proposes mass on undiscovered answers. Train the same answer event on full live slates using measured scans, posterior-weighted physical states, the average rival, unexplained intensity and uncertainty. This directly trains on real failed retrievals. No context, answer labels, source priors or order in the head. Preserve the conditional distribution of the ranker during inference. A global shift of all candidate scores must leave the outside probability unchanged.

Compare intended standard full-slate training with identical candidates and w_outside 0 and 1, plus a no-representation-gradient control. At 1 the event loss plus conditional list loss has the log likelihood of the observed present identity or the event "miss". Retain the registered auxiliary losses separately. Predict lower held development Brier than fixed training prevalence and a slate-size-only predictor. Require measured replay of all members, all masked cases and every source stratum with paired family intervals before any claim about search, C3 order or rank improvements. Preexisting source sheets and controls are adaptive. No use of reserved folds.

First verify gradients (isolation, sign and finite), padding, normalization, permutation, missing targets, canonical candidate identities, order and split custody by synthetic tests. CPU floor a handful of toy forward/backward passes, estimated 3–10 CPU-s at 0.8 GiB RSS including imports, 4G cap, two threads, 65s, 0 GPU. Separately register a real matched run after full policy inputs exist. A bag with no proposals has outside probability 1 by construction. Only nonempty slates train this head.

### 2026-12-11 · Implementation and falsification tests

36044 completed six fixtures, .54 GiB anon, 5 s wall. 36054 passed 28 combined with [paired exchange](2026-12-11_v33_paired-exchange.md), .61 GiB anon, 7 s wall, no GPU. The training script verified the canonical event against a checksum-bound manifest, added the missing identity to the split audit, retained positive outside loss and saved the head after a real optimizer step. Changing the label and prior context with fixed observations left the head output exactly unchanged. Permuting candidates, shifting every physical logit and appending invalid slots left the conditional law unchanged within FP32 precision. The detached control zeroed head gradients into the physical representation. These fixtures establish wiring and isolation. They cannot measure generalization.

Use the full training recipe with `--reach-manifest DIR/reach_manifest.json --w-outside 1`. Add `--detach-outside` for the representation control. Width must cover the largest supplied slate so the event has its intended meaning. The zero-weight baseline can use the same manifest checks. Real predictions require all nonempty proposals at validation. Report prevalence, mean prediction, Brier and NLL, distinguishing actual retrieval misses from subset interventions. No effect on the pinned live or frozen runs.
