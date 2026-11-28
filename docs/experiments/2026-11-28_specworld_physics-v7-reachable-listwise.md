---
date: 2026-11-28
line: specworld
arm: physics-v7-reachable-listwise
status: planned
result: unknown
---

## 2026-11-28: physics-v7-reachable-listwise (specworld)


The [pass-11 diagnostic](2026-11-28_specworld_physics-v6-structure-spread.md)
found nonzero same-formula signal with low relative spread and weak
top-rival rejection. Test one joint treatment. Mix the full normalized
count lattice with a graph-specific normalized route over connected
cut origins, H-transfer and water-loss pathways and valid carriers.
The denominator includes all cut-origin compositions. A graph
infeasible composition retains its full-lattice escape probability.
Use one acquisition-conditioned mixture before the isotope and noise
likelihood. Add listwise supervision on the same forward likelihood
for one signed acquisition per eligible fit owner and up to three
archived hard same-formula rivals. Preserve all 1,601,698 positive
acquisitions and their V4 embargo. Use the copy- and formula-disjoint
probe. Compare held W1 same-formula margins, all registered ranking
lanes, SwapGuard, and the identical H1 K512 slate when released.

Predict a larger truth-to-best-rival gap and W1 same-formula MRR gain
of at least .05, while keeping mass support beyond native cuts. The
two concurrent changes form one fit and do not isolate causal effects.

For staging, the positive companion reads 15.09 GB of existing exact
tiles and traverses 1.21B live likelihood nodes once. The minimum is
one physical node lookup plus graph-cached finite-support construction.
Budget 350–1,400 CPU-s and 2–3.5 GiB anon for the positive companion.
The listwise staging floor is one deduplicated matching trie per
selected scan and formula plus graph-specific feasibility lookups for
up to 354,516 candidate acquisitions. Budget 180–700 CPU-s and
2–3.5 GiB anon. Both run with four CPU slots, 5 GiB caps and no GPU.
GPU budget and exact tape sizes follow the measured staging work.

The probe reuses the native signed selection graph tape for precisely
the 63 independent owners and 167 physical acquisitions, plus up to
three approved formula rivals per owner. This adds at most 668 small
graph–scan evaluations. Budget 10–30 CPU-s, 1 GiB anon and no GPU for
probe staging. Stream the archive by existing file identities.

Profile the full signed positive and rank shapes at 12 repeats of the
median live geometry tile in each compiled bucket. This is a throughput
read and changes neither the training denominator nor endpoint. Based
on v6's 256 CUDA-s pass floor, the extra rank evaluations should add
roughly one-fifth of live graph/candidate work. Expect 25–55 CUDA-s for
the profile, plus 40–230 s for compiling and capturing both objectives.
Set 10 GiB device, 7 GiB scope/8 GiB mlq host, four CPUs, 360 s
admitted wall. The memory floor is the largest candidate/peak tile
plus one static replay allocation per captured shape and two reusable
pinned transfers, comparable to the old 7.25 GiB reserve.

The held companion traverses the archived five right/permuted lanes
with 1,750,180 physical candidate scans. It reuses their signed spectra,
drawing ordinals, packed graph arrays and existing matched count tries.
Budget 180–450 CPU-s, 1.5–3 GiB anon and no GPU, with four CPU slots
and a 5 GiB cap.

### Staging and fixed objective

CPU 28855 built a .602 GB companion for all 812 positive tiles in
530.63 CPU-s and 1.56 GiB peak anon. CPU 28857 admits exactly 88,629 rank
targets and 353,423 total instances in 924 tiles. Geometry and feasibility
pass scopes sum to 396.63 CPU-s with 2.30 GiB peak anon. Repeated formula
matches reuse the per-worker scan/formula cache. The signed independent
probe includes 167 target acquisitions and 635 candidate instances.
The listwise objective ranks the unblended log likelihood times 4 and
has weight .25. Interleave separate packed batches of the two loss
terms to retain every positive and bound peak device geometry. Start
from the signed pass-11 EMA with fresh AdamW at 2e-4, train the full
model, and select on independent truth NLL + .25 listwise CE with
.003 minimum improvement and two stale passes.

Reuse the exact H1 K512 evaluated lattice tape and original drawing
bridge. Its 576,125 pairs add one sparse cut-companion lookup per
live node. Budget 45–220 CPU-s and 1.5–3 GiB anon with four CPU slots
and a 4 GiB cap. The eventual score scope is the same 38,814 offers
and has a measured v6 cold replay anchor of 129 s and 1.7 GiB device
peak. It is an external read of the same fit.

Profile 28863 reached six cold objective/bucket compiles after about
280 s of admitted execution, with normal replay between them. Extend
its lease to 570 s to finish measuring the remaining four shapes.
This extension applies to cold compilation and does not change the
per-epoch throughput gate or the number of training fits.

Cancelled profile 28863 after eight shape compiles when host memory
pressure crossed 63% under its cap. It had reached 7.7 GiB resident,
6.6 GiB anon and more than 63,000 memory-high events. Replace the second
full-size pageable allocation with direct decode-and-copy into the
extended layout. Prewarm both training lanes before any capture and
release eager allocator pages after each warmed shape. Use one
prefetch worker per lane and two Inductor compilation workers. Warm
compiler entries from 28863 are reusable. Budget 25–55 s useful device
work, up to five minutes for remaining cold cache and capture, 8 GiB
scope/9 GiB mlq host from measured peak, 10 GiB device and four CPUs.
