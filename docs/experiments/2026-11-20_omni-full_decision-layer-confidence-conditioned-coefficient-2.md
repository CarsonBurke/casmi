---
date: 2026-11-20
line: omni-full
arm: decision-layer-confidence-conditioned-coefficient-2
status: legacy
result: confidence-conditioned g on S2o-lm: K=2 +.0020 [-.003,+.007], K=4 +.0021, C1 -.024 to -.029, missed the +.005 bar so stopped; per-channel kind AUC on failed queries only .54-.70 (c2 q .70 F vs U)
topics: decision-layer-2q, omni
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25619 at b2b89c7b
---
### 2026-11-20 · omni-full: decision layer · confidence-conditioned coefficient and kind evidence on failures · results

Regime: strict HELD_EXCLUDE, bench v3 dev, stand-in population at .198, paired 95% intervals. Scripts: `data/tmp/omnifull_20261120/{gate_bins,failed_auc,failed_lm}.py`; outputs in `readout/regime/probe/`.

**Confidence-conditioned g.** Bin edges and per-bin g are chosen on training folds only. K = 1 reproduces Ge-pt exactly.

| base | K=1 | K=2 | K=4 |
|---|---|---|---|
| S2o-lm | +.0007 [-.005, +.005] | +.0020 [-.003, +.007]; C1 -.029 | +.0021 [-.003, +.006]; C1 -.024 |
| stage2_q | +.0036 [-.002, +.009] | +.0011 [-.003, +.005]; C1 -.024 | +.0062 [+.003, +.010]; C1 -.010 |

- Against the pre-registration:
  - S2o-lm K=2 hit (+.000 to +.006); stage2_q K=2 miss (+.001 against +.003 to +.009);
  - C1 cost shrinks to -.010 to -.025: S2o-lm miss (-.029), stage2_q hit;
  - K=4 within .002 of K=2: S2o-lm hit, stage2_q miss;
  - no arm closes a third of the shuffle gap: hit.
- stage2_q K=4 is the only interval above 0. It is one of four configurations, its K=2 neighbour reads +.001, and its per-fold g's flip between 0 and .2 in the same bin. I read it as selection noise, not a gain.
- Decision (lead's time box: stop unless S2o-lm clears +.005): stopped.

**Kind evidence on the base's failed queries** (S2o-lm; stage2_q within .01). Each channel's contrast is the best value among rows of the truth's kind minus the best among rows of the other kind, scored as AUC on labelled queries that have rows of both kinds. Failed means base RR < 1.

| contrast | failed | solved |
|---|---|---|
| R vs F (366 failed, 44 R) | fwd_ll .67 [.59, .74], omni_total .65, fwd_readout .64, c2_q .62, omni_ll .60, joint_max / ana_max .58 | .86-.96 |
| F vs U (700 failed, 340 F) | c2_q .70 [.67, .74], omni_total / fwd_ll .60, fwd_readout / omni_ll .59, joint_max / ana_max .54 | .67-.90 |
| R vs F by the query's best library LLR (libmatch) | .63 [.56, .71] | .91 [.89, .94] |

- On failed C1, the truth's library LLR has median .45 (solved 2.96), and the truth is the best library row in 50% of queries (solved 87%).
- On failed C2 with library rows, the best library LLR has median .05 (solved -3.15).
- So C1 fails where reference agreement itself fails: the true reference matches weakly and decoys match about as well. The readout is not overriding a correct libmatch signal.
- No libmatch session is live; its reader is merged into omni-full.
- lm_llr is non-zero only on library rows (27,321 of 28,620, against 89 rows of the other kinds). omni_r_list is constant within almost every query and carries no kind contrast.

**Reading.**
- Every existing channel's kind signal on the failures is AUC .54-.70. The gate's .72-.75 is about what they jointly carry.
- Nothing already computed separates kinds on the queries where it would pay. New evidence would have to be a new measurement, not a re-weighting of F0, omni or libmatch outputs.

**Host cost.** CPU only, 0 GPU. The cgroup watcher polled a path that did not exist, so peak and CPU were not captured. The jobs ran under a 2 GB cap without hitting it; wall time was not measured.

