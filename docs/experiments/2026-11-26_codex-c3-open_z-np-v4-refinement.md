---
date: 2026-11-26
line: codex-c3-open
arm: z-np-v4-refinement
status: completed
result: "Matched v4_24k empty/self-parent/donor-core gives 26/24/27 raw exact and 19/18/19 proposal Top-25 at 512 draws on 204 z_np. Core adds one raw key, with .03792 MRR vs .03832 empty."
topics: c3-absent-truth, writer, generation, analogs
---

## Prediction and scope

Extend the guarded [12k matched rounds](2026-11-25_c3-iterate_matched-rounds.md) to the actual v4_24k checkpoint. Hold the first 256 archival v4 measured-library draws common. Spend 256 fresh draws per active bag in both arms using the same 3 measured analog slots and common RNG. In the fourth slot, compare empty with the highest-likelihood valid, spellable first-round proposal. The parent contributes graph tokens only. The peak alignment and measured peak encoder are identical. Supply the same observed formula across the arms and keep the 204th bag as a fixed miss. Freeze parent selection and both tapes before reading exact keys. Measure incremental exact keys over the shared first round, parent re-emission and frozen proposal Top-25. Compare raw support to the 25/204 historical v4 portfolio as a contextual reference. Predict at most two additional hits over the matched empty slot and require four net gains to advance the mechanism.

The paired computation requires two rounds of 203 × 256 steps plus two context encodes per query. Both lanes have the same 51,968 fresh attempts and 8,366,848 model positions at the fixed cap per lane. Reuse first-round draws and the conditioned graph workspace. Cost from live W1 is approximately 500 attempts/GPU-s before fixed overhead. Expect 180–285 GPU-s including cold setup, 9 GiB reserved VRAM, and <3 GiB anon. Use at most a 300-s GPU lease subject to the global 900-s cap after W1 and the actual z_np K5 timings. CPU prep and late read need one pass over relevant unique spellings and exact keys only after the frozen tapes. Estimate under .12 CPU-h and 1.5 GiB anon.


## 2026-11-26 · Held exact read

The active 203 bags share the authoritative acquisition rows and the first 256 draws. The remaining signed bag is left in every denominator. Formula is supplied in both arms. CPU 26808 sealed 202 candidate parents from those first draws before opening target keys. The fourth slot receives those graph tokens and a DB-seed slot tag with no measured alignment. Both arms retain the first three measured analogs and the same peak encoder. The paired arms generate an additional 256 each with common random streams. The grouped-cross sampler precasts decoder weights and keeps the measured peak weights in context encoding.

| Second-round context | Exact key anywhere | Proposal Top-25 | Proposal MRR@25 | Bags with selected parent's canonical drawing in round two |
| --- | ---: | ---: | ---: | ---: |
| Empty fourth slot | 26/204 | 19/204 | .03832 | 165 |
| Writer-selected parent | 24/204 | 18/204 | .03786 | 173 |

Relative to empty, the parent gains zero new exact keys and drops two. The empty control is within one exact hit of the separate historical mixed portfolio's 25. The two controls use different proposal streams, so this one-hit difference describes observed support only. Parent re-emission increases as reach falls. This constrains graph-token feedback using a writer-picked parent, a frozen checkpoint and one extra round. It leaves separate learned state transitions and other parent selectors open. Proposal ranks aggregate distinct spellings by canonical drawing and use the historical raw proposal-score convention without an independent verifier.

The two arms offer identical caps of 103,936 attempts and 16,733,696 decode positions across both rounds per arm. Round two uses 3,284,130 and 3,281,086 actual-or-charged token positions with unfinished draws charged at cap. GPU 26812 used 173.79 scoped seconds, 2.21 GiB torch reserved and 2.20 GiB host anon. CPU 26826 used 25.66 CPU-s and .21 GiB anon for the late truth read.

[Matched refinement driver](../../data/tmp/c3_open_20261126/z_refine/refine_matched.py) · [Frozen parents](../../data/tmp/c3_open_20261126/z_refine/stage/stage.json) · [Matched decode receipt](../../data/tmp/c3_open_20261126/z_refine/decode/decode.json) · [Exact read](../../data/tmp/c3_open_20261126/z_refine/read.json)

## 2026-11-26 · Donor-core extension registered before decoding

Reuse the same 256-draw prefix and the exact round-two empty control. Fill its fourth slot with the first spellable aglycone Murcko scaffold from the guarded measured analog list whose heavy elements fit the supplied formula. Encode the core's own formula and zero alignment, keeping the same graph-only slot tag, measured encoder, random stream and 256 fresh draws. The existing cached structure annotation supplies the cores. The hypothesis is that a spectrally matched conserved core contributes new drawings beyond writer-selected self-conditioning. Expect zero to three new exact keys and require four net gains at the same cap. This isolated branch consumes 51,968 new attempts and at most 8,366,848 positions. From grouped sampling, forecast 42–90 GPU-s with a 105-s lease and <4 GiB VRAM, within the combined 900-s budget. CPU preparation and read need at most .02 CPU-h and 1 GiB anon.

### Exact donor-core read

CPU 26829 sealed a vetted core on every one of the 203 active bags. GPU 26830 used 36.88 scoped seconds, 2.07 GiB torch reserved, and 2.06 GiB host anon. CPU 26834 applied the same canonical-drawing ranking and late exact-key read as the matched continuation. The core arm reaches 27/204 against 26/204 for the empty control, with one new key and zero losses. Both issue 19/204 in proposal Top-25. Core MRR@25 .03791945 trails the empty .03831699 by .00039754. At the same allowed quota, round two used 3,284,961 actual-or-charged token positions for cores and 3,284,130 for empty. The raw gain misses the four-key threshold and does not improve proposal ranking.

Across W1, blind z_np draws, matched refinement and this extension, all GPU attempt durations sum to 817.071 seconds. This includes startup and the intentionally stopped blind front attempt whose completed token tape was retained.

[Core source-selection receipt](../../data/tmp/c3_open_20261126/z_refine/core-stage/stage.json) · [Core decode receipt](../../data/tmp/c3_open_20261126/z_refine/core-decode/decode.json) · [Exact core read](../../data/tmp/c3_open_20261126/z_refine/core-read.json)
