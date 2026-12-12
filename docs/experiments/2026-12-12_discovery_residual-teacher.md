---
date: 2026-12-12
line: discovery
arm: residual-teacher
status: completed
result: "41812/13/23 held intact .64441→.81753 recovered .27062→.43627. Removing weak matches .80692/.42109. Training complement .81026/.42263."
topics: training-recipe, neural-ranker, inverse
code: scripts/discovery/residual_teacher.py
scratch: data/tmp/discovery_residual_teacher_20261212/
---

## 2026-12-12: residual-teacher (discovery)

Search cross-fit triad found [donor-mask](../ideas/donor-mask.md). [41740](2026-12-12_discovery_atom-repriced.md) improves intact .64441→.84147 and withdrawn .27062→.44498. [41773](2026-12-12_discovery_atom-mixedtriad.md) increases to .84568/.46016 yet applying to an incumbent costs .00608 W1. Give the second network a first pass strong enough to make similar errors. Two independent K2 paired event teachers, same 23 real rivals, 12 fixed epochs each. Train on one family half of 67,741 training observations, score every intact, control and withdrawn observation of the other half plus one matched half of validation. No checkpoint choice and no validation gradients. Re-estimate the marginal on included training families only. Family-disjoint promise applies to these readers, with common upstream OOF prices and retrieval unchanged. The first reader can use all responses. A separate output masks physical support below 1% relative abundance, keeping learned embeddings. Use view zero throughout issuance. Predict .814 intact and .39 withdrawn on 4,411 validation (including controls), .80 and .39 out of partition on train. Predict small NLL advantage for keeping weak observations. Each assignment validated against the same examples; never use target to determine family split.
Fixtures 3G host 2 CPUs 34s .003 CPU-h ~1 GiB RSS vs .55 imports. First production fold 96 steps and high water on training, all validation widths example only, from 41740 and 41788, expect ~14 GPU-s .005 CPU-h 3 GiB RSS 2.1 anon vs setup 7s incl shared inputs and ~1s warm updates, 6G host 16 device 2 CPUs 56s. Full estimate follows.

41809 family/alias trap passes (.51 GiB anon). 41810 measured fold zero profile train 34,058 receive 35,938. L24/32 339/183 at 9.93/11.98ms. 97 steps in 2.56s plus setup and one issuance batch each width 10.13s overall, 10.59 CPU-s, 2.91 GiB RSS 2.13 anon 12.65 device. Minimum per fold 12 ×5.8s plus setup 7.3s and ~6s issuance. Estimate each 87 GPU-s .025 CPU-h, 3 GiB RSS, 6G host 16 device 2 CPUs 133s limit. 2 folds combined .050 CPU-h 174 GPU-s. Grade both together 5G 2 CPUs 47s .004 CPU-h ~1.8 GiB RSS vs 3s import and ~1 GiB for signed menus and labels. No challenge submission from these teachers.

### 2026-12-12 · First-pass prices

[41823](../../data/tmp/discovery_residual_teacher_20261212/grade.json) grade 4ac7d64a. Conditional initial, updated, updated with weak physical matches removed. The same fixed view underlies both updates. Counts are interventions including repeated owners.

| Set | N | RR | NLL |
|---|---:|---|---|
| Held intact | 3537 | .64441 .81753 .80692 | 1.694 .944 1.002 |
| Held recovered | 456 | .27062 .43627 .42109 | 3.343 2.745 2.804 |
| Held control | 418 | .65673 .81148 .81577 | 1.683 .928 .949 |
| Held overall | 4411 | .60694 .77755 .76788 | 1.863 1.128 1.184 |
| Training intact | 54441 | .64598 .81026 .79819 | 1.691 .977 1.035 |
| Training recovered | 6942 | .27498 .42263 .41105 | 3.334 2.838 2.883 |
| Training control | 6358 | .65671 .82098 .80945 | 1.655 .920 .981 |
| Training overall | 67741 | .60897 .77154 .75957 | 1.856 1.163 1.219 |

41812/13 pins 6e52e0be and 2a2c7839. Elapsed 81.99/82.77s incl 4.78/4.32 issuance. 82.26/82.62 CPU-s 2.87/2.75 GiB RSS 2.13/2.05 anon 12.65/12.73 device. 41823 .42 CPU-s 1.27 GiB RSS .49 anon. Only the full reader scores feed [apprentice](2026-12-12_discovery_atom-apprentice.md).
