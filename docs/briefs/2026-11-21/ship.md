# Ship track (lead, 2026-11-21)

**Scope (lead, after the user's steer):** this is a small side lane owned by kaggle, not the project's priority. Other
lines contribute only small, specific handoffs to it; their primary work stays long-horizon.

Goal: a submission that beats .510 on the board within about a day, built from components that already measure
positive, while the architecture lines continue. Limits are GPU queue, CPU contention and ~7 h board turnaround,
not coding time: plan in hours.

Owner of integration: kaggle (notebook, release, T4 timing, submission prep). No submission without lead approval.

## Components (each owner delivers a serve-time path, its T4 cost, and its panel read)
1. **Writer slot_fill** (writer). Hybrid `indep` read with the panel held out: +.0085 [+.0042, +.0127], C2-safe, e180
   C3 +.048. It needs F0 and A' on every hypothesis row at serve time; A' currently covers admitted writes and listed
   rows of the chosen formula. Deliver: the notebook code path, its T4 seconds, and parity with the offline read.
2. **Stage 2 with omni channels** (omni-full). Leaked A1 showed large C3 gains (np C3 +.159, pub C3 +.065) that may
   or may not survive the clean refit (PMI fix). Once the refit lands: if a stage-2 recipe plus omni channels (no
   c2-PMI leak) beats stage2_q on dev with paired intervals and holds on the clean Enveda block, fit the ship version
   on all allowed data. Same arm with libmatch's reader LLR *replacing* stage 2's lib_* features (libmatch e49bc8c:
   adding them double-counts; stacked +.006 under "rivals").
3. **omni at serve time** (omni2 + gpufast). omni-kin2 inference over stage-1's top-500 for 400 queries on T4: price
   it, with fp16 parity.

## Decision
Kaggle assembles .510 + (1) first, since it is ready. It adds (2)+(3) when omni-full's read passes. Each assembled
variant is replayed on the visible rehearsal for runtime and parity only (it is in-sample for c2), then submitted on
lead approval. Board slots now go to scoring candidates; probes are limited to the two pending reads plus at most
rows_library.
