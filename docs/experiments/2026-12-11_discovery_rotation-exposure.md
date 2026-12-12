---
date: 2026-12-11
line: discovery
arm: rotation-exposure
status: completed
result: "38245 TRAIN. Exact negatives 309 fixed, 5,003 rotated. No fitting key or family overlap. Eligible never-exposed 9,723 account for 68.8% and 81.5% of rotation gains, Δ+.01253 [.00507,.01999] catalogue, +.01480 [.00788,.02173] pair."
topics: inverse, training-recipe, metric-key, shortcut-leakage, eval-protocol
code: scripts/discovery/rotation_exposure.py
---

## 2026-12-11 · Can sampling a future answer as a negative affect the comparison?

A search for negative occurrence, catalogue negatives with receiver, and isomer exposure turned up [the writer on 79 small graphs](2026-12-11_discovery_inverse-writer.md), [the supplied-formula evaluation](2026-12-11_discovery_refit-model-catalogue.md) and [the rotation](2026-12-11_discovery_rotation-support.md). None compared exact draw counts and grade changes over all 18,038 receiver owners. Distinguish the catalogue containing an answer from including that drawing in a denominator for an unrelated fitting spectrum. Neither requires access to a receiver's answer labels during training. Also separately verify that no fitting owner, label or family is a receiver owner, label or family.

**Prospective diagnostic before checking the 38206 roster against answers or seeing the rotating grade.** Reconstruct the 24×32 selector and derive actual inclusion counts per catalogue representative in units of epochs and fitting-query comparisons. Require signed physical ordinal and schedule digests. Cross-check that every exposed receiver representative belongs to its own composition. Use only the already adjudicated compact counts from [the matched rotation grade](2026-12-11_discovery_rotation-grade.md), after both fixed and rotating issuance. No new scoring, dense tapes, protected data, fitting or threshold changes. Predict 450–1,350 exact negative rows in the fixed sample and 3,500–7,500 cumulatively in rotation. Predict no positive supervision leaks. Keep all misses. A repeated catalogue negative could be penalized against a cluster of other owners or could teach useful discrimination.

Partition all receivers into catalogue misses, present with no same-formula training negatives, eligible never sampled, newly sampled in rotation and sampled in the fixed draw. Compare each rotating model to its own fixed control with family-clustered intervals. Expect the largest positive gain where rotation reduces the pressure on the answer from 24 exposures to one or two. Repeat-contact counts are descriptive. A greater per-owner delta among the original negative sample does not establish a cause, since those tend to be smaller slates. The primary exposure contrast compares the incrementally sampled cohort to never selected with formula inclusion probabilities accounted for. Conditional on missing the initial k draw of N possible, p = (min(24k,N) − k)/(N − k). Include only 0 < p < 1, weight selected cases by 1−p and the rest by p, and subtract the two weighted changes. Forecast a nonpositive contrast between −.03 and .00 in both arms, with no claim of attribution to one sampled row. Compare the analogous initial-versus-rest contrast for 0 < k/N < 1. Use 4,096 family draws and simultaneous intervals across both arms, all nonempty cells and the two exposure contrasts. The common fitted weights and competition between sampled alternatives allow interference between queries. Preserve the distinction between observed differences and an intervention.

CPU admission only. Fixtures cpujob 1 CPU/3 GiB, 29s, 2–5 CPU-s (.0014 CPU-h) and .8 GiB RSS vs .5 CPU-s/.3 GiB import floor. Exact read 2 CPUs/5 GiB 59s, 9–22 CPU-s (.0062 CPU-h), 4.3 GiB mapped RSS peak and 1.15 GiB anonymous vs ~7.5 CPU-s and 3.91 GiB mapped RSS to reproduce teacher-only exclusions from 38206. Keep no new per-owner data. Log aggregate counts and receipt references in this record.

## 2026-12-11 · Synthetic schedule correction

38243 fixture guard rejected a malformed tiny schedule that inserted one row twice per epoch and counted 47 contacts in 24 epochs. Replace the duplicated slot with the terminal sentinel in the synthetic case. The real 38214 schedule already passed exhaustive uniqueness checks, so no schedule or method change. Repeat synthetic checks under same budget.

## 2026-12-12 · Exact contacts after both grades

[38245](../../scripts/discovery/rotation_exposure.py) verified grade SHA-256 `9b8033f2e94e316d5ad26a84d610c7377f05fa234181e365e50f396b7f80e6ae` from 38232 and compact count SHA-256 `18ea01200ecdfd84a5c6b51083ab3eb195315fd575261808a22ed96bb01be418`. All four original means agree within 1e−12. This diagnostic was declared before viewing the rotation grade. The lead subsequently sent the overall gain with the grade pin. The measured subgroups were still unknown at that point.

No receiver owner, target key or target family appeared as a fitting positive. The catalogue contained 17,592 of 18,038 answers. Exact physical representative as a denominator negative on a different fitting query occurred on 309 receiver targets in fixed draws, below my forecast of at least 450. With rotation 5,003 were sampled, including every original one. The equivalent number of fitting query–target appearances was 45,936 and 51,260 respectively. Those counts are the number of times a target was included in its formula-specific denominator, irrespective of the eventual gradient size. In 3,918 of the rotating contacts the target was sampled in only one epoch. Seven were present in all 24. No receiver keys entered sampling.

| Receiver stratum | N | Families | Median eligible rivals | Catalogue fixed → rotated | Pair fixed → rotated |
| --- | ---: | ---: | ---: | ---: | ---: |
| No representative | 446 | 407 | — | 0 → 0 | 0 → 0 |
| Present, no eligible training group | 2,866 | 2,102 | — | .51232 → .51838 | .51506 → .51678 |
| Eligible and never sampled | 9,723 | 6,513 | 6,136 | .52703 → .53956 | .52906 → .54387 |
| Added to negatives on rotation | 4,694 | 3,360 | 1,135 | .58501 → .59221 | .59151 → .59507 |
| Previously sampled negative | 309 | 284 | 529 | .62634 → .63960 | .61958 → .65525 |

| Paired RR@25 delta or contrast | Catalogue | Pair |
| --- | ---: | ---: |
| All owners | +.00981 [.00435,.01528] | +.00979 [.00482,.01476] |
| Missing | 0 | 0 |
| No eligible group | +.00606 [−.00687,.01899] | +.00173 [−.01040,.01385] |
| Eligible and never sampled | +.01253 [.00507,.01999] | +.01480 [.00788,.02173] |
| Newly sampled | +.00719 [−.00329,.01768] | +.00356 [−.00623,.01336] |
| Previously sampled | +.01326 [−.02006,.04657] | +.03566 [.00255,.06878] |
| New minus never, overlap weights | −.00077 [−.01863,.01709] | −.01263 [−.02888,.00362] |
| Previously sampled minus others, overlap weights | +.01005 [−.02619,.04628] | +.03190 [−.00452,.06832] |

The intervals use one maximum absolute standardized deviation over all 16 displayed contrasts in 4,096 paired family bootstrap draws. Families can occur in several strata, so the same resampled composition of families is used across all ratios. The newly sampled overlap comparison retains 3,145 exposed and 9,723 unexposed cases with nonzero weights totalling 1,727.4 and 1,725.5. The initial draw comparison retains 302 selected and 14,417 others, total weight 269.1 and 274.7. The data remain compatible with both weak and material negative pressure on newly sampled targets. The larger improvements among the previously sampled cases are imprecise even after balancing.

The eligible never-sampled subset alone contributes .00675 and .00798 absolute overall RR, 68.8% and 81.5% of the net gain. Including the group without eligible alternatives raises the share to 78.6% and 84.3%. Rotation therefore improved decisions on a large population whose exact answers were absent from the sampled training supports. These results concern physical rows in this task. They cannot exclude learning shared substructures, predict leaderboard quality, or identify independent gains in the presence of shared fitted weights.

38244 passed 3/3 fixtures including the compact-to-physical address conversion, overlap weights and rejection of mismatched formulas. 38245 took 8.21 CPU-s and 16 wall seconds, 3.62 GiB process peak RSS, .51 GiB sampled anonymous and 4.75 GiB peak with page cache. No GPU or persistent data. Reproduce under `scripts/host/cpujob --mem 5G --threads 2 --name rotation-exposure --time-limit 59s -- env CUDA_VISIBLE_DEVICES='' POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -u -m scripts.discovery.rotation_exposure` while the signed input releases exist. No model checkpoint or score tape needed.
