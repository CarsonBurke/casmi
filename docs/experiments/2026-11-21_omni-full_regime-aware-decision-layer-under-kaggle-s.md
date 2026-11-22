---
date: 2026-11-21
line: omni-full
arm: regime-aware-decision-layer-under-kaggle-s
status: completed
result: regime-aware decision layer under kaggle's absent-share posterior (mean .281): S2o-lm Ge +.001 [-.004,+.006] (C1 -.040, C3 +.019); stage2_q Ge +.006 [+.001,+.011]; at board weights +.003-.004, CIs include 0; not ship-worthy
topics: decision-layer-2q, prior-shift, board-probes
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26124 at b2b89c7b
---
### 2026-11-21 · omni-full: regime-aware decision layer under kaggle's population posterior · note

Regime: strict HELD_EXCLUDE, bench v3 dev, as in the decision-layer results entry. That entry used a stand-in population (beta, mean .198); this reruns it on kaggle's posterior of the absent share.
- Kaggle's `population/posterior.json` (two reads) carries quantiles only: q05 .122, q50 .273, q95 .469, mean .282. I fitted beta(4.781, 12.227) to them on the .01 grid: quantiles .1225/.2724/.4697, mean .2811. The fit is in `readout/regime/kaggle_two_reads.json`; outputs are in `readout/regime/kaggle_two_reads/`.
- Same code, folds and gate (`scripts/omni/regime.py --posterior`). Mix at the posterior's mean, .281.

| base | variant | mix | C1 | C2 | C3 | np | e180 | pub | worst regret (all / central 90%) |
|---|---|---|---|---|---|---|---|---|---|
| S2o-lm | v2-point | +.001 [-.004, +.006] | -.040 | +.007 | +.019 | +.005 | +.002 | +.006 | .005 / .005 |
| S2o-lm | Ge (v2-int) | +.001 [-.004, +.006] | -.040 | +.008 | +.019 | +.003 | +.002 | +.006 | .005 / .005 |
| stage2_q | v2-point | +.005 [-.001, +.010] | -.044 | +.014 | +.025 | +.015 | +.007 | +.009 | .001 / .001 |
| stage2_q | Ge (v2-int) | +.006 [+.001, +.011] | -.030 | +.012 | +.021 | +.015 | +.006 | +.010 | .000 / .000 |

- Against the stand-in: S2o-lm's Ge moves from +.0007 to +.0011, and stage2_q's from +.0042 to +.0061. The higher absent share favours the layer's C3 side, and it is still paid for with C1 (-.03 to -.04).
- The worst regret on S2o-lm rises from .003 to .005 overall and from .001 to .005 inside the central 90%. Two causes: the layer is now tuned at .281, so the low shares regret more (.005 at .10). And kaggle's central interval (.125-.465) now covers the read at .40, where the share-tuned layer gains .009 against Ge's .004. Reads exist at shares .10-.40 only.
- The shuffle control (+.032 on S2o-lm) and the class ceiling (+.065) are unchanged in kind.
- **Tied variant and the board's pools** (added once kaggle's final posterior landed: `two_reads_tied`, a .202 [.128, .302]; beta(11.859, 45.274) fitted the same way, `readout/regime/kaggle_two_reads_tied.json`). Kaggle asks for untied and tied as the bracket.
  - At bench's pool composition (as above): S2o-lm Ge +.002 [-.003, +.006], C1 -.026, C2 +.009, C3 +.016; stage2_q Ge +.004 [-.001, +.009].
  - The mixes above weight pools by bench's query counts (e180 1,000, np 250, pub 1,500). Re-weighted to the posterior's pool weights (np .43, pub .43, e180 .14 within each class; `regime_board.py`, same per-query arrays, stratified bootstrap), S2o-lm Ge reads:

| population | S2o-lm Ge | stage2_q Ge | S2o-lm shuffle | S2o-lm oracle |
|---|---|---|---|---|
| stand-in (.198) | +.002 [-.005, +.008] | +.008 [+.001, +.014] | +.031 | +.085 |
| untied (.281) | +.003 [-.004, +.010] | +.011 [+.004, +.018] | +.041 | +.098 |
| tied (.208) | +.004 [-.001, +.010] | +.009 [+.002, +.015] | +.035 | +.087 |

  - At board weights, S2o-lm's Ge sits at the registered ±.003 edge, with every interval including zero. The g's were cross-fitted at bench's mix, not the board's, so a board-weighted fit could move it by a few thousandths; I have not run one.
- The decision stands: not ship-worthy. On S2o-lm, the strongest readout and the layer's base, Ge is within ±.003 of zero under kaggle's posterior as well. On stage2_q, the incumbent stage 2, it clears zero (+.006 [+.001, +.011]), but that only brings stage2_q to about where S2o-lm already sits without a layer (S2o-lm - stage2_q +.007 [-.001, +.015] at the stand-in's mix; that pair was not reread at .281). Kaggle ships S2o. S2o-nbL is the candidate twin.

