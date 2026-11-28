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

## 2026-11-28 · Test grouped width under shared GPU load

Job 29438 waited 367.3 s. Warming the first width-eight graph took
3.1 s. The first 128 W1 queries for its 320-draw route took 138.9 s,
versus 41.7 s in the previous width-eight run. At inspection the card
reported 99% busy. A process sample attributed 14% SM activity to the
decode and 56% and 28% to two concurrent processes. Width-eight replay
could not meet the 30-minute read under that load. Cancelled before a
complete route. Preserved the stage log and physical prompt maps.

Measure warm width 8 and 32 in ABBA order on 128 evenly spaced native
W1 prompts, four query batches of 32, and 64 draws per prompt for each
of four legs. Per budget, bill an entire last draw block and use just
the requested prefix of its outputs. Formula hypotheses, grammar and
generation policy are common. Profile both widths in one scope and reuse
each capture across adjacent legs. Report each leg's preparation, capture
and warm sampling times. Floor: 32,768 requested draws plus the warm
capture reads. Under the observed contention, width eight projects ~28
s per leg and width 32 projects 12–22 s. Expect 100–200 s total plus
cold width-32 capture. A width-32 self-KV buffer adds about 1.90 GiB
over the observed width-eight 3.41 GiB process peak. The loop closes
the old-width workspace before opening another. Reserve 3.5 GiB host,
6.25 GiB VRAM, four CPUs and a 6-minute attempt cap.
