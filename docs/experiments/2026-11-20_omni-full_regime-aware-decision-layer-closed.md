---
date: 2026-11-20
line: omni-full
arm: regime-aware-decision-layer-closed
status: legacy
result: regime-aware decision layer closed: existing channels carry no more kind information on failed queries (per-channel AUC .54-.70, library LLR .63, gate .72-.75); confidence-conditioned g did not clear +.005; shuffle control +.028-.032, oracle +.073-.076
topics: decision-layer-2q, omni, prior-shift
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25658 at b2b89c7b
---
### 2026-11-20 · omni-full: regime-aware decision layer · closed

Regime: strict HELD_EXCLUDE, bench v3 dev.

The line is closed with the lead's agreement:
- On the queries where the readout fails, the existing channels hold no more kind information than they already supply (per-channel AUC .54-.70, library LLR .63). The gate's .72-.75 is what they carry jointly, and it is consumed overconfidently.
- The confidence-conditioned coefficient did not clear +.005 on S2o-lm.
- The regime layer's value (shuffle control +.028 to +.032, oracle +.073 to +.076) needs a new measurement that is informative on those failures. It is not reachable by modelling the current outputs.
- `scripts/omni/regime.py` stays as the evaluation harness. It will be rerun once with the board's posterior (`--posterior`) when kaggle's lands.

