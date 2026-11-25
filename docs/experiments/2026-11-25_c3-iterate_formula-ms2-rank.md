---
date: 2026-11-25
line: c3-iterate
arm: formula-ms2-rank
status: completed
result: "Matched complement vs foreign gains +14.1 pp z_np and +18.3 pp z_other at five. Full-right: 127/204 and 369/534, below the gate."
topics: formula-adduct, spectrum-density, c3-absent-truth, eval-protocol
code: scripts/editsearch/c3_formula_rank.py
scratch: data/tmp/c3_formula_rank_20261125
---

## 2026-11-25 · Formula ranking on matched native menus

The [formula diagnosis](2026-11-25_c3-iterate_formula-failures.md) found formula absence in 309 of 399 misses for the guarded selector. The [native formula census](2026-11-25_c3-iterate_open-catalogue.md) has 189/204 and 495/534 true formulas inside the 10 ppm menu. The [open-lattice result](2026-11-25_c3-iterate_formula-decomposition.md) shows broader physical availability. Start with the compact native menu to establish discrimination at feasible cost. The prior [peak-grounding read](2026-11-24_gems-pl_peak-grounding.md) ranked the true formula strictly ahead of all open rivals in 26/361 cases using uncorrected explained share.

Freeze 35,755 distinct native plus signed variant formula pairs on exactly 738 recorded clean-z query bags. The 10 ppm precursor rank minimizes recorded median mass residual. The raw arm ranks top-40 square-root-intensity fragment match share, with precursor residual ties. The density arm models each measured fragment with a .75 signal and .25 noise mixture. The signal marginalizes normal mass kernels of 6 ppm with a .0005 Da floor over allowed fragment formulas in each nominal mass bin, giving each allowed composition equal weight within the bin. Mix proton and retained-carrier channels equally when distinct. The complement arm further enforces atom balance to the recorded precursor ion and RDBE ≥−1 for the inferred neutral complement. The same observed ion contributes once. Permit common higher P/S valences. Fuse normalized log fragment evidence with a 5 ppm precursor likelihood at eight effective peaks and average acquired scan evidence per bag. All settings are analytic and frozen without fit. This is a local composition model and does not yet impose a multi-peak fragmentation tree. [Fragmentation-tree precedent](https://arxiv.org/abs/1412.1929)

Permute raw peak arrays only, assigning scans one to one within pool, recorded adduct, acquisition domain and resolution, with at most 2% relative precursor m/z disagreement. Veto shared key, scaffold or registered acquisition-copy component across whole mate bags. Keep recipient precursor metadata fixed and apply the same smaller precursor fragment cutoff in both matched arms. Compare the right and permuted arms on exactly the paired physical scans. Report full-right separately. No competing formula or label is changed by the permutation. Recorded precursor values can include theoretical metadata in some public libraries.

Predict a ≥10 point Recall@5 lift over precursor-only in each panel, and ≥5 points paired right over foreign in each matched panel. Aim for ≥80% top-five recall on each before broader formula menus. Report top 1/3/5/10, coverage and family-bootstrap paired intervals. No held key, formula, source counts or query identity enters the score.

Minimum work is projection of 2,282 physical spectra and 35,755 formula/readout pairs, 81.8 million heavy combinations and bounded peak projections, approximately 15 CPU-s and .45 GiB anonymous floor. Forecast 50–240 CPU-s, 2–3.5 GiB anonymous and 50–160 wall s including compilation and copy receipt checks. Use four CPUs, 5 GiB, and zero VRAM through cpujob.

### 2026-11-25 · Negative-ion nominal bins

CPU 26156 stopped before writing scores. The nominal histogram omitted the signed carrier hydrogen at its interval endpoints. With deprotonation, the upper difference-array write could pass the nominal mass bound. Include the signed hydrogen in the nominal ion origin and verify the upper and lower occupied bins in a deprotonation fixture. Keep the same analysis and predictions on retry. The failed attempt used the copy and precursor ledgers and opened no formula labels. Reuse the original four-CPU and 5 GiB plan.

### 2026-11-25 · Density and complement results

CPU 26158 evaluated all 35,755 native hypotheses on 2,282 physical scans. The permutation matched 210/355 z_np scans in 149 bags and 1,742/1,927 z_other scans in 504 bags. Median relative precursor gaps in the used pairs were .40% and .25%. On matched bags, the right complement score beats the foreign score at top five by +14.1 percentage points for z_np [4.0, 24.6] and +18.3 points for z_other [13.6, 23.4], with 95% family-bootstrap intervals.

| Arm | z_np @1 | z_np @3 | z_np @5 | z_other @1 | z_other @3 | z_other @5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guarded incumbent | 105 | 105 | 105 | 234 | 234 | 234 |
| Full-native precursor only | 63 | 99 | 114 | 133 | 221 | 293 |
| Raw peak coverage | 43 | 70 | 89 | 43 | 115 | 201 |
| Density normalized plus precursor | 76 | 114 | 128 | 145 | 292 | 369 |
| Complement balance plus precursor | 77 | 116 | 127 | 145 | 283 | 369 |

The full-right top-five gain over precursor only is +6.4 points for z_np [−1.8, 15.1] and +14.2 for z_other [9.8, 18.9]. Complement compatibility alone adds no top-five gain over density normalization. The better standalone method still trails the narrow guarded selector at top one, and top five misses the ≥80% gate in both panels. The matched falsifier isolates fragment information within a fixed formula menu. It does not compare the two menu priors.

Scoring and signed prep took 9.57 scoped CPU-s, with .95 GiB sampled anonymous peak. The test, scoring and late-read wrapper used 26.80 CPU-s and 20.17 wall s. GPU and VRAM were zero. [Sealed score tape](../../data/tmp/c3_formula_rank_20261125/stage/stage.json) · [Formula read](../../data/tmp/c3_formula_rank_20261125/read/read.json)
