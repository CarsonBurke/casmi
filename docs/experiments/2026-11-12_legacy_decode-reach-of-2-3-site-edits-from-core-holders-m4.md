---
date: 2026-11-12
line: legacy
arm: decode-reach-of-2-3-site-edits-from-core-holders-m4
status: legacy
result: 2-3-site edits from core holders add only .022-.076 of M4 reach@3000 (loose .335 / strict .238); no k-site generator extension; v6 build on certificate-v1 made truth .850 in 1,003 s at 8 workers; serving 0.008-0.012 CPU-s/query
topics: generation, speed
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10959 at b2b89c7b
---
### Decode reach of 2-3-site edits from core holders, M4 (2026-11-12, agent architect-decode; job 19890; `data/tmp/decode_20261112/predictions.md`, `out/kcount.parquet`)

Small 2-3-site edits (vocabulary of 48, <= 4 heavy atoms, rates from mmp_20261109) from structures holding the
truth's core, M4 (185): reach @3000 loose .335 / strict .238 (holders from analogs), .330 / .259 (store core
lookup); the 2-3-site share of it is .022-.076, and on the multi-site class (one-edit cause absent, held core >=
1/2: 24 loose / 35 strict) .000-.086 @3000. Single-site routes give almost all reach (holder place by best k:
k=1 median 2-5, k=2 53-602, k=3 686-3,285). Counted exactly (no enumeration; fixtures), 134 CPU-s for 185 truths
(est <= 250, min ~60). Decision: no k-site extension of the generator (at most ~.05 x .09 of hidden weight, ranked
deep). Straggler cause of 19875 (cancelled): per-truth blow-ups on a 124-atom macrolide and a 64-drawing
lipopeptide, fixed by exact memoisation (20-191 s -> 1-10 s, outputs identical).

Full v6 build on certificate-v1 (2026-11-12, jobs 19899/19900; sealed 18:31 at `data/decoys/reach/splits`): 274,194
owners, 72.86M rows, 24.72M decoy rows; truth made .850, 0 lists cut short, database share .027, 0 claimed twice,
masks dropped .010; parts 0-10 equal to parts_c row for row (16.7M). 1,003 s wall at 8 workers (pred 25-32 min);
owner work 1.23 CPU-h measured, total <= 2.2 CPU-h (tautomer digests of 1.21M store rows untimed); peak RSS 6.7 GiB
main, worker peak unmeasured (RUSAGE_CHILDREN misses forkserver workers). Serving (`reach.serve`, stored seeds, pack `identity` + tautomer-digest store
`skeletons/identities_v1`, 1.58M rows, 28 MB): 0.008-0.012 CPU-s/query mean, p95 .014-.020, max .37-.59 (RDKit
tautomers of rows the store lacks), vs 0.057 before the switch; without the store .015-.017. Tautomer-only matches
are 3.2 % of owner-list / 2.0 % of decoy-list database hits, so the canonical-tautomer branch stays.

