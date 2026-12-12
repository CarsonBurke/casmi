---
date: 2026-12-12
line: discovery
arm: analog-hurdle
status: completed
result: "39620 mean source gap −4.107 of −3.792 logits for 41 suppressed H winners. Among 31 physical contrasts, K1 one-H separates listed from completion winners in history and natural, none clear for H."
topics: generation, inverse, architecture, eval-protocol, dev-panels
code: scripts/discovery/analog_memory_hurdle.py
scratch: data/tmp/discovery_analog_raw_20261212/retention/
---

## 2026-12-12: What prevents correct novel winners from crossing the source boundary?

The search for source prior found [39445](2026-12-12_discovery_rel-raw-k2.md) and searches for the writers found [39503](2026-12-12_discovery_rel-raw-shift.md) and [39487](2026-12-12_discovery_analog-retention.md). [39576 and 39579](2026-12-12_discovery_analog-exchange.md) issued candidate-local physical fields. Equal source mass alone could not restore most suppressed completion winners and 41 masked H firsts all failed against the catalogue. Split those same losses into the source share, access to the right formula given the source, per-structure uniform mass and departure from uniformity, before and after the physical increment. This is a fixed-position accounting identity. Do not intervene, optimize or export per-example estimates.

Condition on reaching one exact physical position in either the generated source (historical masked, NP, E180, natural) or catalogue source (strict indexed controls), and the opposing source having a competitor with the same formula. Compare final same-formula best opponent against the true candidate. Report all retained, all first within their own full source and firsts suppressed by same-formula competition. For z the live logit, S the source log partition, F the matched source-formula log partition, and K the number of matched rivals including this one, write z = S + (F−S) − log K + (z−F+log K). Take differences for all four terms. Relate the directional margin of each separate H assignment channel, carrier, and direct versus neutral-loss support to the same labels without embedding outcomes in any inference path. For true within-source firsts, compare the average writer advantage on masked positives to writer advantage on listed controls with a same-formula competitor. Simultaneous 95% family-bootstrap bands over physical fields within a role, source and group. Directional, conditioned contrast only. Reuse of exposed outcomes invalidates confirmatory interpretations.

Predict the source partition alone accounts for >3 logits of disadvantage on suppressed H winners and access to the formula <.5 logit in mean absolute difference. Predict that within-source overconcentration, beyond choice count, accounts for ≥.5 logit more. Predict that at least one calibrated physical witness shows directional writer advantage on masked positives relative to listed controls, with a lower simultaneous band above 0. Do not generalize to the board.

CPU only. One CPU 3 GiB 34s for factorization fixture, .002 CPU-h .8 GiB RSS vs .0006 CPU-h and .5 GiB framework. Two CPUs 4 GiB 54s for both signed sector decompositions, .004 CPU-h 1.8 GiB RSS and 1.1 GiB anonymous vs .0015 CPU-h and .7 GiB framework plus .4 GiB projected slices. No training or extra labels.

### 2026-12-12: 39615 and 39620

39615 passed two checks at .49 GiB anon. [39620 postgrade](../../data/tmp/discovery_analog_raw_20261212/retention/hurdle.json) 66c1b32026ed7583d4d07945041215d7b5bb8e063f24d04ca72115c640a0da3f, 4.48 CPU-s, 1.18 GiB RSS and .70 GiB sampled anonymous. Reproduced both signed credit tables exactly.

| Suppressed writer firsts | Count | Pre-physical source | Formula | −log K | Concentration | Physical increment | Final |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical completion | 22 | −4.582 | −.016 | +.213 | −.592 | +.230 | −4.746 |
| Historical exchange | 41 | −4.107 | +.013 | −.041 | +.412 | −.071 | −3.792 |
| NP exchange | 19 | −4.301 | +.029 | −.109 | +.849 | −.099 | −3.631 |
| E180 exchange | 22 | −3.940 | +.000 | +.019 | +.035 | −.046 | −3.932 |
| Natural completion | 2 | −4.111 | .000 | .000 | −1.855 | +2.133 | −3.832 |
| Natural exchange | 1 | −4.782 | .000 | .000 | +.229 | +2.994 | −1.560 |

The exchange source gap exceeds 3 logits and the mean absolute conditional formula gap is .014. The forecast of within-source overconcentration failed. Concentration *favors* these proposed winners before physical correction. Their total source gap after correction remains −3.861 and conditional concentration falls to +.109. As [39445](2026-12-12_discovery_rel-raw-k2.md) found, a common source offset has expensive side effects.

Compare writer minus strongest same-formula catalogue evidence in true writer firsts and in strict listed firsts, always selecting the strongest member of either source by actual final prices. On historical completion 30 vs 223 owners, the mean margin difference is K1 +.0481 [.0135,.0828], K1 one-H +.0453 [.0107,.0800], combined +.0795 [.0244,.1346], both direct and loss +.0736 [.0226,.1245]. Natural completion 6 vs 863, K1 +.0734 [.0069,.1399], K1 one-H +.0624 [.0179,.1070]. Historical exchange 41 vs 233, K1 +.0070, K1 one-H +.0075, no field's band excludes zero. Only one natural exchange winner. Simultaneous 95% family intervals over 31 physical contrasts in each cohort, 4,096 draws with both classes represented. Historical completion includes the eight answers that already won and E180 constitutes 26 of the 30 writer firsts. The selection conditions, low counts and adaptive use preclude causal or board conclusions. These are local diagnostic measurements and the channel definitions were sent to the source calibration line before this assessment.
