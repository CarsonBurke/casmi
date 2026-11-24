---
date: 2026-11-12
line: legacy
arm: why-v6-misses-truths-and-reach-v7-near-seeds
status: legacy
result: v6 misses .149 of owners within 300 rows (no one-exchange world structure .042, vocabulary .040, seed not selected .029, novelty .026); 64 near seeds lift made .851 -> .874 (3000: .881); reach v7 = 64 near, 300 rows
topics: generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10990 at b2b89c7b
---
### Why v6 misses truths, and reach v7 near seeds (2026-11-12, agent architect-decode; jobs 19921/19923; `data/tmp/onemiss_20261112/predictions.md`)

Owners whose truth v6 does not generate within 300 rows (.149 of 45,056 parts_c owners), first cause that holds: no
world structure one exchange away .042; only partners nearer than r (novelty) .026; an allowed partner not among the
seeds .029; the truth's substituent outside the vocabulary (>= 5 world cores) .040; scored but the list filled first
.012. The vocabulary tail is 3,009 substituents for 1,794 owners (<= 2 each), with a ceiling of <= .027 even at
threshold 2, so it is not changed. Seeding all 64 near structures of the existing pool (v6: 16), measured on each
owner's real list: within 300 rows .851 -> .874 (32 near: .864; held-out owners .853 -> .879), within 3000 .881;
losses on made owners ~.002 (2-3 events); CPU per query .010 -> .043 mean (.006 -> .009 median), which includes
~1.2 seeds per query built by RDKit (69,019 world NPs lack stored cuts). Decision: reach v7 = 64 near, 300 rows,
after storing the 69k structures' seed graphs. Costs missed (cut timing on the wrong sample; a fork deadlock fixed
with forkserver).

