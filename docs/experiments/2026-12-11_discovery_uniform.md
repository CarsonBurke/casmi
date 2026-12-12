---
date: 2026-12-11
line: discovery
arm: uniform
status: completed
result: "37801 matched 30,676 changed slots. Whole-library 839 RR .765858→.780973, simultaneous Δ[+.00265,+.02758]. Versus Direct −.000204 [−.00338,+.00355]."
topics: writer, generation, likelihood-q, shortcut-leakage, eval-protocol
code: scripts/discovery/uniform.py
scratch: data/tmp/discovery_uniform_20261211/
---

## 2026-12-11 · One spelling convention for every origin

[37753](2026-12-11_discovery_density-grade.md) had native spelling RR@25 .02409 for members and .69831 for masked cases on 839 exposed development owners. The formula-only prior by itself scored .72552 on masked NP. The traditional [independent n-gram](2026-12-11_discovery_leader-channel.md) likewise lost most of its whole-library score from the prior. A compact key can be represented by one native search spelling or a writer sample selected in part for its high probability. Uppercase single and double bonds, aromatic notation, explicit hydrogens, ring numbering, starting atom and traversal are different events for a sequence model. A cue that identifies a data source can flip the sign of a fitted weight across libraries. [37740](2026-12-11_discovery_density-collisions.md) found zero full-length token collisions in the supported slots, which cannot rule this out. Records search found no prior identical V5 scorer on this set with source-blind traversals matched at every slot.

### Predictions committed before constructing the new score stream

Use the same .85 member / .15 masked weighting, family purges, 839 primary and full 845 sensitivity, no independent panel access. These are subjective point predictions made after the original grade and before the intervention. Any unsupported answer scores zero in the standalone read. Keep every candidate in the combined fit. For standalone use summed native conditional log probability, including EOS. For the combined fit append the matched spelling prior and native-minus-prior terms to Direct, using the exact transforms from 37753. Estimate the whole-library grade before looking at the ordinary folds.

| Quantity on 839 | Prediction | Probability of stated event | What would change the interpretation |
|---|---:|---|---|
| Member standalone RR, uniform | .420 | 75% above .15 | Below .15 rejects spelling as my primary explanation for the member collapse on this intervention if at least 90% of member answers are representable and their traversal actually changes. |
| Masked standalone RR, uniform | .600 | 75% below .698 | At or above .698 would argue against a large selection benefit to the original writer spelling. |
| Masked NP formula-only RR, uniform | .260 | 80% below .50 | A value above .50 would point to more than serialization, including chemistry and selection effects. |
| Whole-library combined RR, uniform | .784 | 57% above .781177 | A loss of .008 or worse argues against simple exposure-normalized fusion. |
| Whole-library masked combined RR, uniform | .622 | 60% above .60521 | A decline keeps separate conditional ranking and discovery odds the priority. |
| Whole-library combined gain over matched original | +.017 | 75% positive | A gap near zero means the held-library failure survives the traversal change. |

Each direction above is about this one intervention. Under 90% member answer coverage, or nearly identical inputs, the standalone prediction is still scored and its mechanistic test is compromised. No decision threshold is fitted to the result. The score on an arbitrary single drawing still does not integrate probability over the metric key.

### Protocol

Hold the original 37736 opaque roster, nominations, formula, evidence and crop rules fixed. Use the separate source-neutral token projection only on positions supported by both arms at the same composition. No label, source rank or score in construction. Unchanged tokens share the exact 37744 scores. Changed pairs are re-read side by side with the same attention memory, padding width and arithmetic. Report the range of drift vs the original fused BF16 scores to expose shape sensitivity. Preserve target lengths separately. No new generation, membership input, unlabeled test, external data, reserve or leaderboard. Give a signed pair to the independent judge before any outcome read.

### Compute

Reuse the verified 126.6 MB of transient evidence from 37736 rather than running retrieval again. Synthetic CPU fixtures via cpujob 3G 2 CPUs 38s, expected 3–9 CPU-s and .85 GiB RSS vs 2 CPU-s/.4 GiB imports. CPU pairing and validation, 3G 2 CPUs 42s, 2–9 CPU-s and .85 GiB vs ~1 CPU-s/.25 GiB read floor. Up to 2 × 34,454 × 3 sequences including controls at ~55 targets each. Estimate useful GPU work 4–10s for direct weighted matrix operations, 8–26s incl BF16 attention from 37744, 2.2 GiB process RSS (1.4 GiB below page cache), 3.2 GiB reserved VRAM. Use 1 CPU, 3G host, 5G VRAM and 52s limit via mlq and gpuscope. Total CPU allowance .016 CPU-h. Record the actual amount after the pair projection.

### 2026-12-11 · Controls before scoring

37785 passed six synthetic tests, 3.14s, .51 GB anonymous. Each spelling matched a separate teacher log-softmax including EOS at three batch sizes. Unavailable keys and unchanged serializations stayed matched, tampered files and incorrect common support were rejected. The [reciprocal study](2026-12-11_discovery_reciprocal.md) uses the same already-loaded model and acquisitions immediately after publishing this issue. The shared lease has its own predeclared 58s cap. No change to any prediction.

### 2026-12-11 · Signed preparation

37799 fixed the matched traversal issue 53218449d80f3296637284a33324d8b7b86b1bbc20427af7bb83fbd42eafcbec after checking every label and bond. 37800 verified both preparations and registered 34,452 joint slots, 30,676 changed, 3,776 reusable. Across 2,801 owner-formula rows, 22 blocks and 331 reads per arm yield 9,979,467 target tokens from 10,929,108 positions. 1.689 process CPU-s, .780 GiB peak RSS. 37794 passed the nine joint and cross-assignment tests in 4.05s with .51 GB anonymous. The shared issue uses scripts.discovery.reciprocal --sha with this projection and the stated 58s cap.

### 2026-12-11 · Issue and test of the spelling prediction

37801 published [f5fac7d7](../../data/tmp/discovery_uniform_20261211/receipt.json). Decoder 17.647s, 9,979,467 useful targets, 1.81 GiB peak allocated, 4.53 GiB reserved, exceeding the 3.2 GiB prediction. BF16 replay on changed inputs shifted the same original string by as much as 4.149, 2.765 and 2.678 nats across P, F and N respectively, RMS .297, .258 and .256. Compare within each read. The joint lease including the reciprocal study used 22.205 process CPU-s, 2.018 GiB peak RSS, 1.314 GiB anonymous. The three GPU log windows touching it, including start and end, averaged 319 W with 4.38 GiB maximum sampled board memory.

[37804](2026-12-11_discovery_uniform-grade.md) changed 543/604 member answer traversals (.899 of all, .954 of retained). This missed the .90 all-member diagnostic threshold by a single answer. Masked formula-only preference for a generated decoy over a catalogue decoy fell from .9947 to .5070. Full writer standalone moved .02410→.17264 on members and .70304→.23713 masked. I overestimated both [point forecasts](2026-12-11_discovery_prediction-check.md). The joint whole-library deficit against Direct disappeared but the new result was indistinguishable from equality. A different traversal changes the event a generative model is trained to predict. Next [canonical control](2026-12-11_discovery_canonical.md) tests the training convention on exactly those drawn graphs.
