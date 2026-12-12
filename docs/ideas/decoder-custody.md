---
idea: decoder-custody
title: Test generative evidence under verified owner and acquisition exclusion
status: open
since: 2026-12-11
pitch: Trace each writer through its initialization, training populations, conditioning seeds and acquisition history before valuing its output.
topics: eval-protocol, writer, generation, shortcut-leakage
---

# Test generative evidence under verified owner and acquisition exclusion

## Claim

Value a generated candidate only under the conditions that produced it. A pure writer route, a second writer rediscovering a catalogue-free candidate and an edit never proposed by the writer are three different observations. Trace each candidate to its upstream owners, acquisitions and selected checkpoints. A conditional comparison among alternatives produced independently of the answer can identify what a discovery means under true novelty. Carry the resulting exclusion and provenance guarantees through the whole served search.

## Attempts

### 2026-12-11: Compare frozen pathway effects by upstream eligibility

The [decoder audit](../experiments/2026-12-11_posterior_decoder-custody.md) found 63 synthetic source overlaps after canonicalization despite zero raw key matches. Five affect masked owners. The matched G minus control gain on masked cases with those removed is +.04307 [.02325,.06482] over 233 questions. Among the remaining 188 supported truths, 82 exclusive decoder hits do not change RR, 34 mixed-route hits gain .06216 and 72 other generated truths gain .11004. Original pair and proposal traces are absent, so exposure eligibility is the limit of this retrospective comparison.

Failure locus: data
