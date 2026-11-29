---
date: 2026-11-28
line: ideate-prior
arm: key-union
status: completed
result: "Registry OR across metric-key drawings adds +.00046 [−.00033,.00172] W1, −.00056 H1 and −.00102 native NP500. Direct W1 truth-offset oracle +.00336 [.00098,.00635], +.00142–.00192 after absence."
topics: catalogue-prior, popularity, dev-panels
---

## 2026-11-28 · Aggregate registry evidence across drawings of the scored identity

The [broad source tilt](2026-11-28_ideate-prior_registry-transfer.md) changes rank as a function of source metadata attached to the best archive drawing. The served metric collapses multiple drawings, so a favourable piece of registry evidence may sit on another admitted representation of the same key. Compare source aggregation by normalized key with the exact already scored drawing. The [catalogue variant nomination result](2026-11-25_iso-rag_catalogue-variant-nomination.md) measures missing support added by catalogue variants. Here every drawing and key is in the old scored shelf. This diagnostic cannot increase reach.

Within each signed W1/H1/NP500 native shortlist, reserve the incumbent-best drawing, formula and score per key. Compare a fourfold six-registry correction using that drawing to the otherwise identical correction using the OR of its flags across all admitted same-formula drawings of the same key. Also compare the max of drawing-level capped composite popularity to best drawing wherever all four counts are supplied. Never sum counts across representations. Use a cap of two curated sources, as in the earlier correction. On NP500 the key projection covers exact truths and resolved rivals, and should be interpreted as a lower coverage estimate for alias collisions. Existing shared-key map remains frozen for this comparison.

Use native best-representative priors as controls. On every reached owner with changed prior scores among the formula keys, use the original-order truth promotion to its earliest formula slot to bound potential. Report exact-key conflict counts, the count of changed truth scores, and all-query net MRR when applying the otherwise identical registry adjustment. Report W1 C1/C2 and the separate simulated C3 result. Sensitive source changes that tag previously masked truth rows are possible near aliases and must be treated as a diagnostic, never deployed from such gains.

**Before scoring.** Expect <1% of W1/H1 queries to contain registry flags that differ enough across native drawings to change a live top-25 order (P=.65), and the perfect W1 bound <+.01 after absence sensitivity (P=.75). Expect that gains on unmasked W1 C3 are particularly nonportable. If net gain is small or depends mainly on recovering own catalogue membership in simulated C3, park this use of alias aggregation. A better normalized identity prior would need primary independent indexed observations and a genuine unseen cohort.

Expected 8–30 CPU-s, analytic floor ~5 s for the projected native drawings and an OR per key. Peak anon .8–1.6 GB, floor .4, priority 2 and two CPUs/2.5 GiB. No fits, GPU or H2.

### Before reducing the targeted rescue bound

The first read finds more top-25 movement than expected. Its broad coverage bound also counts changes to a far-down rival that cannot help the truth. An OR/maximum correction only raises individual candidate offsets, so a truth with unchanged offset cannot improve relative to the same best-drawing-prior control. Reuse the already published per-owner decisions and price earliest-slot promotion only when the truth's own source or popularity cue changes. This is a sharper upper bound for this intervention, granting perfect placement and no damage. I expect it below .01 on W1 and H1. Read both native and .20–.27 zero-transfer sensitivity. No reprojection or model call is needed, under 1 CPU-s for the per-owner projection and bootstrap.

### 2026-11-28 · Read

W1 has 17,716 per-query keys with multiple archived drawings in their incumbent formula. The capped registry cue differs on 262 keys and the capped popularity composite on 1,156. H1 has 3,220 aliases, 54 registry changes and 162 popularity changes. NP500's partial alias projection has 2,655 aliases and 57 changed registry cues. Registry union changes a top-25 order on 45 W1 owners (2.63%), 12 H1 (7.79%) and 16 NP500 (3.2%). The <1% order-impact prediction missed.

Relative to using the same correction on just the native representative, union moves W1 +.00046 [−.00033,+.00172], H1 −.00056 and native NP500 −.00102. Max popularity moves +.00016 W1 and −.00029 H1. A coarse W1 coverage oracle based on any affected candidate in the truth's formula is +.06377. That initial capacity prediction missed. It includes cases where raising an unrelated low-ranked row cannot improve the truth. The targeted bound gives +.00336 [+.00098,+.00635] W1 with +.00142–.00192 after absence sensitivity, and zero H1 and NP500. It compares with the best-drawing registry correction. Eleven W1 truths acquired a higher capped registry cue and three a higher capped popularity cue. The popularity oracle is +.00076. Most useful tagged truth mass is simulated C3 after registry aggregation. The refined rescue prediction held.

Failure locus: inputs. The normalized metric key preserves evidence assigned to alternate representations, but new favourable truth cues are scarce. A large number of altered ranks does not imply room for gains, and genuine absences have no alternate exact catalogue drawing to supply the missing metadata.

Job 29905 used 5.85 scoped CPU-s and 1.63 GB anon. The sharper bound reused its per-owner outputs without reranking (under six wall seconds including imports). No fit or GPU.

[Replay code](../../data/tmp/ideate_prior_20261128/key_union.py) · [Replay receipt](../../data/tmp/ideate_prior_20261128/key-union.json) · [Targeted bound](../../data/tmp/ideate_prior_20261128/key-union-bound.json)
