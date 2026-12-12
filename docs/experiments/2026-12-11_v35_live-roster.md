---
date: 2026-12-11
line: v35
arm: live-roster
status: completed
result: "37605 passed 22 synthetic checks through the V35 handoff and local CSV. A retained rank-27 shared drawing reached first place, exact cutoff ties matched and K=43 failed before reader scoring. No real replay or grade."
topics: release, kaggle-serving, eval-protocol
code: scripts/v35/live_roster.py, tests/test_v35_live_roster.py, tests/test_v35_roster_emission.py
---

## 2026-12-11: live-roster (v35)

### 2026-12-11 · Prediction before synthetic checks

[Live inverse](2026-12-11_discovery_live-inverse.md) 37571 retains search
rank 27 if shared with the writer. Its convenience ranked output clips at 25.
[Live bridge](2026-12-11_v35_live-bridge.md) 37525 consumes full supplied
slates and ordered incumbent logits. [Live stage](2026-12-11_v35_live-stage.md)
covers packaging separately. Test the missing handoff on generated fixtures
with supplied interfaces only. No assets, fitted models, data, grades or release.

Predict one inverse query per first-seen owner, every retained key and exact
winning drawing bound to a caller-authenticated store row before reader scoring,
full float64 Direct logits and one final rank cutoff. Require exact CSV order
against independently enumerated expected rows including ties and a retained
candidate below rank 25. Fail before reader scoring on conflicting bindings and
K above 42. Require explicit fallback for missing, short or unsupported owners.
Never use fallback rows as scoring evidence.

Each of two independent synthetic cpujob suites (handoff and emission) gets
2 CPUs, 3G cap, 35s wall limit, .003 CPU-h upper and 0 GPU-s. Minimum per
suite is one import and one tiny synthetic pass, 1.5 CPU-s and .3 GiB RSS.
Predict 2–9 CPU-s and .9 GiB RSS per suite including adversarial cases.

### 2026-12-11 · Results on generated inputs

* 37601 passed the three independent [emission checks](../../tests/test_v35_roster_emission.py).
  3.279 CPU-s, .908 GiB peak RSS and .49 GB sampled anonymous. The synthetic
  challenger put the shared search rank 27 first. The CSV used OCC, the
  winning primary spelling, even though the writer offered CCO. The exact
  last paid drawing matched both when the challengers tied and when they
  disagreed within a Direct tie at ranks 24–26.
* 37605 passed all 19 [handoff checks](../../tests/test_v35_live_roster.py)
  and reran all three emission checks on the final source in the same process.
  4.224 CPU-s, .899 GiB peak RSS and .47 GB sampled anonymous. Four interleaved
  acquisitions made four encoding calls through LiveInverse with a synthetic
  scorer. RawReader packing, LiveReader scheduling and ranking preserved
  first-seen order and the supplied float64 logits. The check used synthetic
  block scores. Malformed rows, conflicting drawing mappings, unsupported
  molecules and a 43-way search tie failed before the reader. A public slots
  frame can be edited without changing the scored spelling for issuance.

Use [live_roster.score](../../scripts/v35/live_roster.py) with the complete
v32 primary callback and fitted interfaces from the live inverse and reader
contracts. Supply a verified literal-to-row mapping for the matching store
generation. For a growing ServeMolCache use `use_heavy_3cut=False` as in
RawReader, ensure all requested drawings in `rows_of`, return `smi_to_row`
and pass the `cache.view` callable. Conflicts are checked internally. Proving
that a consistent row permutation is the correct generation depends on the
external store binding.

Call `roster.write_submission(path, required_ids, fallback_ids=...)` with
every missing, short and unsupported owner named. No-offer queries require
the missing-owner policy. An entirely empty roster fails. Slots with zero
accepted scans after packing retain Direct order. The no-peak emission
fixture supplies an observation directly. Real LiveWriter rejects empty raw
peak arrays before producing an observation and those errors propagate.
Source SHA-256 `0a2e11fc87cc932470812b81be242b03cf01079f9d38c3e0e4f65b4b76cfd57c`.
These tests do not establish the external primary search and log_L_E
producer, model identities, staged closure, replay parity or score transfer.
