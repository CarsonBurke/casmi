---
date: 2026-11-28
line: np-denovo
arm: prefix-decode
status: running
result: unknown
topics: writer, generation, speed, eval-protocol
scratch: data/tmp/np_denovo_20261128
---

## 2026-11-28 · Decode and issue successive budget prefixes

Job 29359 queued 1,495 s and spent 661 s in scope before timing out
with two z_np routes missing. The completed W1 budgets took 30.1, 57.4,
111.2 and 226.4 s at 64, 128, 256 and 512 draws. It peaked at 2.35 GiB
anonymous and 3.41 GiB process VRAM and reported 86.5% GPU busy over its
lease. The partial token tapes lack a signed decode manifest.

Draw and encode each formula route once at 512 total samples per bag.
Take successive per-route prefixes at 64/128/256/512 on the same draw
stream. Time each additional round block through host readback and charge
the common preparation, cross-KV projection, and query gathering once to
each prefix. The clean baseline and NP arm share this timing method,
formula routes and W1/z_np tapes. Chemistry keeps exact key results
across the successive frontiers and charges their cumulative wall time.
The smaller budgets can change individual samples compared with the
separately seeded old smaller runs. Their count, formulas, grammar and
proposal ranking policy stay fixed. Keep truth keys sealed during
decoding and issuance.

The decode floor is 613 active bags times 512 attempts or 313,856
attempts, 64-bit matched input and formula verification, one
spectrum/context encode per route, then autoregressive token updates and
host transfer. The old run did 588,480 scheduled attempts. Estimate
350–410 GPU-wall seconds plus 30–55 s for setup, capture, tape write and
proof, with peak anon 2.4–2.7 GiB and device 3.4–3.8 GiB. Reserve 3.5 GiB
host, 4.25 GiB VRAM, four CPUs (old peak 3.6), and a 540 s attempt cap.
Both runs use width eight with 32 queries per grouped KV workspace.

For CPU issuance, the lower bound is the adaptive top-48 unique-key
frontiers and required native prefixes, certifying each distinct spelling
once per panel. Only 313,856 raw attempts need to be read. Expect 400–1,800
CPU-s at measured generated-key costs of 13–30 ms on reached unique
spellings and 120–520 wall seconds on four CPUs. Expect 1.4–2.4 GiB
anonymous including four chemistry workers. Reserve four CPUs,
3.25 GiB host, zero VRAM and a 12-minute attempt cap. Report queue wait,
decode, issuance and launch-to-blind-output wall time separately.
