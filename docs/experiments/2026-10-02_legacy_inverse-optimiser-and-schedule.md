---
date: 2026-10-02
line: legacy
arm: inverse-optimiser-and-schedule
status: completed
result: inverse v2 val MRR: NorMuon lr .005 0.567 (vs Muon .508, +recipe .544, NorMuon .02 .562); 7 epochs 0.568 at 58% compute, peak dropout no gain; plateaus epoch 8-9; headline 0.518 -> 0.545 (paired +0.027, 90% .015-.039)
topics: inverse, training-recipe
moved_from: ABLATIONS.md line 2519 at b2b89c7b
---
### Inverse optimiser and schedule (v2, 2026-10-02)

Best EMA isomer MRR by epoch (v2 validation, 900 molecules):

| epoch | v2 (Muon) | + recipe | + recipe + NorMuon |
|---|---|---|---|
| 4 | 0.480 | 0.515 | 0.537 |
| 9 | 0.505 | 0.546 | **0.562** |
| 13 | 0.508 | 0.544 | 0.556 |

* **NorMuon** (Polar Express, neuron-wise normalisation, cautious decay) leads at every epoch from
  the second on, by about 0.016 at the peak. It is now the inverse default; plain Muon was dropped from
  the comparisons. Its 40-epoch run was stopped after epoch 13.
* **Every run plateaus by epoch 8–9.** After that, validation MRR stays flat while training loss falls
  another 5–10x and validation CE rises by about 0.9. The model memorises: each training molecule has
  only a few spectra and returns every epoch. Training was set to 12 epochs, then 7 (below).
* **The Muon learning rate was too high.** Plain Muon at `muon_lr` 0.005 (run stopped at epoch 8)
  beat 0.02 at every epoch it reached: EMA 0.561 against 0.531 at epoch 7, and raw 0.519 against 0.471
  at epoch 8. The gap between raw and EMA weights shrank. That puts it level with NorMuon at 0.02, so
  NorMuon at 0.005 is now the default for both the inverse and the forward model. The forward model
  has not been tested at that setting yet. Decoupled decay is lr-scaled, so it is 4x weaker per step
  at 0.005.
* Peak dropout (drop each of the top-128 peaks with probability p, keeping the base peak) is the
  first augmentation against the memorisation. It also shortens spectra, so batches need fewer rows:
  at p = 0.2 the static budget falls from 189 to 175 rows (−7 %). The bench (11141) measured 30.2 ms
  per step. That is not comparable with the 28.0 ms above, which predates the transformer recipe
  (QK norm, ReLU²), so the speed gain is only the row count's.

* **12 epochs, NorMuon at 0.005** (`v2_e12_mlr005`, 11145): best EMA isomer MRR **0.567** at epoch 7,
  against 0.562 for NorMuon at 0.02. It then falls to 0.549 at epoch 12 while CE rises from 1.97 to 2.25,
  even as the cosine schedule brings the lr down. The memorisation sets the peak, not the schedule.

* **Peak dropout 0.2** (`v2_e12_pd02`, 11148): best EMA MRR 0.566 at epoch 5, a tie with no dropout
  (0.567). It removes most of the late decline (0.564 against 0.549 at epoch 12) but does not raise
  the peak, which is what ships. The 0.4 run was cancelled. Next, a 7-epoch run: at epoch 7 the 12-epoch
  schedule's lr is still high, so its peak understates a schedule that anneals by then.
* **7 epochs** (`v2_e7`, 11179): best isomer MRR **0.568** at the last epoch, with raw and EMA weights
  equal. That matches the 12-epoch peak (0.567) at 58 % of the compute, and validation CE stays near its
  minimum (1.95–1.99). Training is now 7 epochs.
* **Headline with the 7-epoch model** (11180–11181; ranker retrained on its scores): **0.545**
  (90 % interval 0.524–0.567), against 0.518 for the v2 baseline. The gain is in `pub` C2 (0.600 → 0.655),
  the isomer discrimination the inverse model drives. `np` C2 dips (0.812 → 0.767), but on 17 effective
  queries. C1 and C3 are unchanged. Paired difference +0.027 (90 % interval 0.015–0.039; 11182). This
  is the first pipeline submission.

