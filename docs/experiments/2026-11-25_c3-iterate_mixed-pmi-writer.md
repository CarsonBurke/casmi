---
date: 2026-11-25
line: c3-iterate
arm: mixed-pmi-writer
status: planned
result: unknown
topics: c3-absent-truth, writer, training-recipe, shortcut-leakage, eval-protocol
code: scripts/editsearch/c3_parent_writer_run.sh, src/casmi/aligned/wtrain.py
scratch: data/tmp/c3_mixed_pmi_writer_20261125/
---

## 2026-11-25 · Paired fresh parent conditioning

Require both copy-closed native PMI prompt tapes and the exact
[recipient-complement release](2026-11-25_c3-iterate_pmi-retriever.md). The parent fit uses the same
16,628 measured fit bags and 2,376 local held-owner bags. The common blind EMA may initialize
all three measured, DB and mixed arms because its fit and formula-only owner population withheld
all recipients and their registered copy closure, with no synthetic teacher or S1 labels. The
initializer's checkpoint digest, release and copy binding must equal the scoring ancestor of
both prompt tapes. Apply fresh identical four-slot context weights, the same slot dropout,
a fresh optimizer and batch stream, and 6,000 fixed updates in two 3,000-update slices. The
readout has no S1 selection. The initial study implements native per-bag reconstruction and
token/formula parent context. The [contract](../c3-mixed-parent-writer.md) describes further
atom-local and listwise objectives outside this comparison.

Mixed is the first actual fit profile. Use the same 512-wide model and halve the original
measured writer's bucket rows to fit the four parent memories beside shared workloads. Zero
formula-only and synthetic rows enter fine-tuning. Reuse calibrated native CUDA graphs, and
take the same 6,000th-update EMA for each. Forecast roughly 350–950 active GPU-s per
3,000 updates (floor 300), plus 50–260 s prewarm and finalization, 10–14 GiB whole-process device
and 5–6.4 GiB host anon. Start at 17.5 GiB VRAM and 8 GiB host, four CPUs, priority 2, 24-minute
per-slice cap. Advance only after a completed slice reaches at least 80% duty, and use
measured peaks times 1.25 rounded up to .25 GiB for subsequent declarations. The
dispatcher waits for immutable fit, held, and release receipts from the existing retriever task.

Compare fixed 96-attempt Reach@25 and Reach@96 across every genuine clean-z query after sealing
each arm's draws. Report 204 z_np and 534 z_other, exact key and chemical validity, copied-parent
rates and supported formula strata. No claim on verifier-ranked deployment follows from reach
alone. Predict mixed may add 0–10 z_np keys at 96 attempts relative to the stronger single-source
arm, and require at least seven net and no more than five lost z_other keys as registered in the
contract. Permuted context and verifier rescoring require their separately costed held reads.

## 2026-11-25 · Fixed clean-z decode and late read dispatch

CPU admission verifies all three final EMAs against their completed native run states, complete
prompt rosters and the identical fit/rank/initializer release. Predict 5–40 CPU-s and .6–2 GiB
peak anon, floor 4 CPU-s and .5 GiB, with four CPUs, 4 GiB and five minutes. Decode 70,848 raw
attempts per arm, including the one zero-readable-spectrum query on the common empty evidence
input. Use measured, DB, and mixed contexts with all four slots available and the same per-query
random stream. The model output reuses the cached query encoding during decode.

Forecast 70–260 active GPU-s and 120–650 lease s per arm, with a floor of 62 GPU-s and 3.5 GiB
whole-process device. Use initial device 7.5 GiB, host cap 6 GiB, three CPUs, priority 2 and a
15-minute cap. Rescale subsequent admissions from actual peaks times 1.25; require the previous
decode's measured duty cycle to reach 80%. Deduplicate and classify the three frozen tapes on CPU
before opening truth keys. Estimate 40–300 CPU-s and .9–3.3 GiB peak anon, floor 32 CPU-s and .6 GiB.
Use four CPUs, 5 GiB and 12 minutes. The independent late read over the complete 738-query
denominator uses 1–20 CPU-s, .4–1.2 GiB, four CPUs, 3 GiB and three minutes.

The `c3-mixed-pmi-writer-after-retriever.service` dispatcher is active with training and
evaluation snapshot `ecf9c4293480`. It waits for the immutable paired tapes to come from the
retriever producer. CPU job 25953 passed 38 focused runtime, gate, lineage and held-reader tests.

## 2026-11-25 · Replace queued parents after the full-copy rebuild

The [recipient audit](2026-11-25_c3-iterate_pmi-retriever.md) found seven removed recipients
and one updated acquisition list. The rebuilt parent fit uses 16,622 measured fit bags
and 2,375 selection bags. It preserves the separately sealed 738-query clean-z denominator.
Keep the original recipes, attempt budgets and three matched lanes. The previous watcher
was stopped before any prompt tape or model fit released. The active
`c3-mixed-pmi-writer-after-full-copy.service` waits on the rebuilt PMI producer for 25994
and writes under `data/tmp/c3_mixed_pmi_writer_20261125/full-copy/`.
