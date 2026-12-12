---
date: 2026-12-11
line: discovery
arm: canonical
status: completed
result: "37818 scored 34,452 matched slots. 37820 held-library RR 839 owners .781896 vs Direct .781177, Δ+.000720 [−.002031,+.003571]. Canonical writer alone .36929 members and .62808 masked."
topics: writer, generation, likelihood-q, shortcut-leakage, eval-protocol
code: scripts/discovery/canonical.py
scratch: data/tmp/discovery_canonical_20261211/
---

## 2026-12-11 · Does the canonical spelling used in training recover the signal?

The [uniform control](2026-12-11_discovery_uniform-grade.md) moved member standalone RR from .024 to .173 and masked from .703 to .237. The training sampler in src/casmi/aligned/wdata.py gives the first spelling at least half of training probability when canonical is present. The first spelling from aligned/pack.py is a canonical representation of the training graph. Try the same convention on the drawn graph, holding charges, hydrogens and bonds fixed. This isolates a learned preference for traversal. The training graph itself may still differ through upstream standardization. Records search for canonical, traversal, likelihood found the prior leader-channel and reciprocal studies and no matched three-way read.

### Predictions before scoring

On the same 839 development owners with family purges, whole-library exclusion and .85 member / .15 masked weights. N is summed log probability under the full writer, P the formula-only writer, both including EOS. Combined means Direct plus P and N−P, fitted as in 37753. Unsupported slots remain in Direct and abstain in standalone scoring. No clean holdout, no leaderboard fit and no promotion.

| Target | Point | Event | Probability |
|---|---:|---|---:|
| Canonical N member RR | .373 | > .25 | .80 |
| Canonical N masked RR | .533 | > .40 | .80 |
| Canonical P masked NP RR | .302 | < .50 | .75 |
| Canonical combined RR | .786 | > .781177 | .62 |
| Canonical combined masked RR | .626 | > .60521 | .65 |
| Canonical combined minus paired uniform | +.005 | > 0 | .62 |

If canonical improves both standalone values over uniform by .12 but adds at most .005 over Direct, measure the incremental evidence on close same-formula rivals with a joint conditional objective. If both fail to rebound by .12, stop prioritizing single spellings and move to a graph or multi-traversal objective. A mixed result calls for separating source selection from traversal.

### Protocol and cost

Sign the independent as-drawn projection and verify owner, slot, formula, token boundaries and one common support for all three arms. Reuse 37744 only for unchanged triples. Evaluate each distinct spelling within a changed triple once, in the same batch, width and context as its controls. Expose drift vs 37744 and 37801. Transfer only a signed triple to the external judge of the development run, before reading any outcome. No source, labels or ranks for the issuer.

Synthetic CPU tests via cpujob 3G 2 CPUs 39s, 3–10 CPU-s (.003 CPU-h) .85 GiB RSS vs 2 CPU-s/.4 GiB import floor. CPU input validation 3G 2 CPUs 42s, 2–8 CPU-s <1.4 GiB vs 1 CPU-s/.4 GiB. GPU 13–17M useful target tokens estimated from 37801 (9,979,467 in 17.65s). Predict 20–34s including load vs 6–11s dense arithmetic and transfers, .012 CPU-h, process RSS 2.25 GiB, anonymous 1.4 GiB vs minimum about 1.4 GiB mapped and 1.8 GiB VRAM. Use mlq with gpuscope, 3G host 6G VRAM 1 CPU 63s.

### 2026-12-11 · Before the real issue

37814 passed all five fixtures in 3.59 s with .50 GB peak anonymous. Three batch layouts matched separate dense CPU log-softmax values at 1e−5, including all three patterns of duplicate pairs, independently unavailable sequences, zero reads on all-identical rows and tampering checks. The [independent grader](2026-12-11_discovery_canonical-grade.md) passed its own 15 fixtures in 37812. No change to the predictions.

### 2026-12-11 · Signed validation before issue

37816 projection 44ee1236fed54db675e4eae754cc4a018eb9b7e3309b271d47539bbf0aa07e43. 37817 verified 34,452 on triple support, 3,427 reused, 19,365 two distinct and 11,660 three. Canonical differs at 14,657 vs original, 28,377 vs uniform. 73,710 sequences at 2,803 distinct owner and formula groups for 11,983,686 targets in 13,026,243 padded positions. Fewer than estimated due to duplicate savings. Cost 1.836 CPU-s, .804 GiB peak RSS, .43 GB anonymous. Use the original cap and announced judge 4c70a445, issuer b647d1bc. No outcome read.

### 2026-12-11 · Issue 37818 and grade 37820

[Receipt](../../data/tmp/discovery_canonical_20261211/receipt.json) ca167e72a6cd71b6d768377784df023a71e19a33be02e142debab4f47b22949a. Scoring 20.700s, setup .924s, process 22.836 CPU-s and 2.044 GiB peak RSS, scope 1.342 GiB peak anonymous. Allocated 1.61 GiB, reserved 3.57 GiB VRAM. GPU-log windows with-active-process average 335.0 W (358.3, 508.9, 137.7) including partial windows, 4.22 GiB peak sample. The admission-only window had 12.3 W. Within changed rows, RMS re-batching drift for P/F/N against 37744 original was .373/.323/.315 nats, and against 37801 uniform .306/.275/.280. All policy contrasts use the three-way replay.

[37820](2026-12-11_discovery_canonical-grade.md) found .369286 on members and .628077 masked for canonical full writer N, up .196733 and .393195 from the paired uniform traversal. The formula-only prior scored .37840 on masked NP. The joint price .781896 improved .000720 over Direct, pointwise [−.002031,+.003571], simultaneous [−.004145,+.005584], and .000216 over matched uniform. Masked joint .603057 lost .002149. All 218 supported masked answers already had canonical spellings, versus 10/561 members. That asymmetry arises before grading.

The registered .12 standalone rebound and ≤.005 incremental gain condition holds. A separate native-only augmentation adds .004642 [+.000861,+.009015] but its simultaneous interval [−.002531,+.011815] includes zero. The transforms of N and of P and N−P differ, so comparing these readers is not a linear test of the content of P. The two-spelling mixture barely changed the fitted sum-lift score. Proceed from sequence log probability to direct supervision against the same-formula rivals produced by search, including the standalone N evidence as a control. No release.
