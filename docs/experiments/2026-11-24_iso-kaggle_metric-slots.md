---
date: 2026-11-24
line: iso-kaggle
arm: metric-slots
status: completed
topics: kaggle-serving, metric-key, shortlist
code: kaggle/overlay_s2o/src/casmi/submit.py, src/casmi/isoformer/kaggle_serve.py
result: "All 16 real visible queries followed an independently checked synthetic key order, including seven formerly skipped for aliases. All 5,929 non-nominated drawing scores matched across the 8,000-row roster. Thirteen focused tests passed."
---

## 2026-11-24: metric-slots (iso-kaggle)

The [visible-16 guarded overlay](2026-11-24_iso-kaggle_union128-overlay.md) routes seven of sixteen queries around the optional reranker because one or more nominated metric keys have multiple drawings. A physical-only permutation can leave another drawing in the original slot, overriding the model at submission dedupe. Give one slot to each nominated metric key at its best incumbent drawing, reassign those slots in the scored order, and expose the exact drawings scored by the model. Lower the redundant drawings below the Stage 2 shortlist's distinct keys. Preserve the incumbent decision where tied scores make a slot ambiguous.

## 2026-11-24 · CPU qualifications

Check fallback ledger, foreign alias refusal, exact chosen drawing order, key reuse across variants, tied-slot fallback and baseline shadow behavior. The focused suite over the touched frozen overlay and shortlist tests should cost 45–75 s wall, 43–70 CPU-s, 1.2–1.8 GiB peak RSS, 0 GiB VRAM and 0% GPU busy. The lower bound is 36 CPU-s and .65 GiB from child process startup and short array checks. Use a 3 GiB cap and two CPUs via `cpujob`.

Run a label-free ordinal witness on the archived visible-16 shortlist. Use reverse nomination order as declared synthetic scores, with the fixed real incumbent scores and physical metric aliases. Require the independently computed key order for all reassignable queries and exact incumbent scores on non-nominated keys. Forecast 5–28 wall s, 6–35 CPU-s and .9–1.7 GiB RSS, 0 VRAM and 0% GPU busy. The lower bound is 4 CPU-s and .6 GiB for imports and the indexed structural identity scans. The unit checks and this witness assess ordering infrastructure without a leaderboard or model read.

## 2026-11-24 · Result

CPU 25392 passed all 13 focused tests in 49.08 pytest s, using 50.47 wall s, 47.93 CPU-s, 1.31 GiB RSS and 885 MemoryHigh events. CPU 25394 reproduced the expected pre-writer key order on 16/16 queries, including all seven with aliases among the nominees. The 5,929 drawing scores outside those metric groups match exactly. It used 6.07 wall s, 5.57 CPU-s, .55 GiB RSS and zero MemoryHigh. Both reserved 0 GiB VRAM and ran at 0% GPU busy. [Ordinal witness](../../data/tmp/iso_kaggle_20261124/metric-slots-profile.json)

Moving redundant drawings below the distinct keys can admit additional keys to `top_answers`' 100-physical-row window. The writer also reads physical scores and ranks before deduplication. Qualification of the resulting submission and writer behavior belongs to the clean-checkpoint replay.

## 2026-11-24 · Lift and final aggregation review

Apply the reordering to the already lifted Stage 2 slots. This keeps the alias floor out of the lift computed over all queries. Include a fixture whose demoted drawing starts at the global minimum. Rerun the seven frozen overlay cases through `cpujob` with the original 3 GiB / two-CPU cap. Forecast 45–70 wall s, 41–68 CPU-s, 1.2–1.8 GiB RSS, zero VRAM and 0% busy, with a 36 CPU-s and .65 GiB lower bound. The ordinal witness covers pre-writer slots. The frozen final dedupe uses an earlier tautomer-key convention, so end-to-end identity and writer behavior still need the clean-checkpoint replay.

The independent review checked all 18 alias groups on visible-16. Each collapsed to one key under both the frozen and current conventions. CPU 25399 passed seven final overlay cases in 46.07 pytest s, including the global-minimum alias. The attempt used 47.44 wall s, 41.77 CPU-s, 1.16 GiB RSS and zero MemoryHigh. It reserved zero VRAM.
