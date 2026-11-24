---
date: 2026-11-15
line: omni-s
arm: omni-emission-as-a-marked-poisson-process-build-1
status: legacy
result: omni Poisson emission loses to kinetics: sel@9000 .660 vs .703, paired -.0435 +- .0093; step 1.23x slower; first reading of comp as per spectrum was wrong
topics: omni, forward-model
moved_from: ABLATIONS.md line 13256 at b2b89c7b
---
## 2026-11-15: omni emission as a marked Poisson process, build 1 (agent omni-s; jobs 20789, 20791, 20792; `runs/omni/ladder/emission-{poisson,kinetics}-9k/`; predictions `runs/omni/ladder/emission-poisson.bench.predictions.json`, `emission-9k.predictions.json`; scratch `data/tmp/poisson_20261115/`)

> Record carried over from branch `omni-s` (b03dc03) on 2026-11-20. The `casmi.forward.poisson` code and
> `--emission poisson` flag live only on that branch; they were not merged into `main`.


`casmi.forward.poisson` replaces the kinetics emission's per-peak match likelihood with a marked point process. Item
shares are merged over items that make the same ion and split into isotopes. Each ion is observed with probability
P = sigmoid((mu - v_cut) / s), where the mark is v = log(w / w_max), mu = 0.5 log p + beta and v_cut = v_min (the
truncation MLE). Noise is a rate in log(pmz / 500), with a uniform m/z times a von Mises in the fractional mass, and
truncated-exponential marks. The base peak, and every peak of a flat spectrum, has its mark integrated out.
- **Bugs found before the run, with causes:**
  - Compiled and CPU results differed by 0.12 nats per spectrum. Triton's fp32 division is not correctly rounded, so
    w / w_max of the maximum can come out below 1 and the spectrum lost its base peak. The base peak is now chosen by
    `w == w_max`, first by position, and a test pins it.
  - Proton- and carrier-column items that make the same ion were not merged. They are now merged through formula-level
    keys, with the representative taken from the carrier group, whose sub-rows hold that ion's exact centroid.
  - The link is made only to a valid carrier partner. Without that, formate's water loss gave 0.15 nats on aspirin.
  - A learned floor on v_cut went degenerate and was replaced by v_min.
  - `s1_subset` dropped per-cell fields.
- **Result at 9000 steps, same schedule and read cells (phase_b 0; reads at 3000, 6000 and 9000):**

  | | Poisson | kinetics |
  |---|---|---|
  | sel at 3000 / 6000 / 9000 | .635 / .655 / .660 | .679 / .698 / .703 |
  | median step | 37.5 ms | 30.6 ms |
  | total | 561 s | 613 s |
  | peak VRAM | 5.45 GiB | 6.02 GiB |

  - Paired Poisson minus kinetics at 9000: all -.0435 +- .0093 (e180 -.0418 +- .0137, other -.0452 +- .0126);
    generated -.0181 +- .0057; slice -.0407 +- .0091. Equal wall time gives the same picture.
  - The step is 1.23x slower than kinetics on the same code. An earlier "about 1.0x" was measured against the older
    emission-mle step (37.3 ms) and was wrong.
- **Diagnostics at 9000:**
  - Explained intensity share: truth .759, slice .672, generated .659, window .385.
  - comp, the expected observed-ion count per observed peak, is summed over a query's spectra (about 3.4 per query).
    Its mean is 2.90 per query, about .85 per spectrum, and it rises from 2.78 at 3000. Its sd is 1.19; the score's
    is 3.73.
  - sel from the score alone is .660, from the observed-peak term .545 and from comp alone .062.
  - s = exp(log_detect) is .45-.6, so the mark model is not too broad. Ranking by explained share gives sel .323, and
    adding it to the score lowers sel. Neither the broad-s hypothesis nor a peak-weighting hypothesis is supported.
- **Reading, as first made (wrong):** I read comp as per spectrum, so the model seemed to expect about three
  observable ions for every observed peak. With no rate intercept, the expected count can be calibrated only by
  moving every mu, so mu would carry both the intensities and the count. Build 2 tested this.

