---
date: 2026-11-27
line: specworld
arm: substructure-v4-source
status: planned
result: unknown
topics: architecture, neural-ranker, retrieval-recall
code: scripts/specworld/substructure_source.py
scratch: data/tmp/specworld_substructure_v4_20261127/source/
---

## 2026-11-27 · Fit source offsets on the V4 embargoed internal calibration lane

The [frozen v3 posterior](2026-11-27_specworld_substructure-v3-families.md) reached .822 NP500 true-formula R@128 versus .960 legacy retention. Test how much explicit COCONUT/LOTUS and curated membership close the gap on the same 8,261,601 drawings without altering the spectrum tower.

The signed V4 training manifest explicitly embargoed the IsoRAG internal selection/calibration identity and copy universe, yielding a genuine base-unseen source calibration rather than a re-use of the spectrum fit owners. Use the 358 internal calibration queries and their signed primary formula-random candidate slates, joining only catalogue rows and mapping truth placeholders through the signed isomer anchors. Preregister that non-catalogue truths and no-choice slates carry no conditional likelihood. Require V4-admitted physical library donors, same adduct, top eight, leave self and copy-disjoint, for the calibration query law. The frozen base uses all 8,192 bits and the existing learned analog transfer.

Fit conditional softmax with one fixed spectrum logit coefficient and the three SpecWorld source features, is_db, COCONUT-or-LOTUS, and log1p of COCONUT/LOTUS/HMDB/ChEBI/LIPID-MAPS/NPAtlas membership count. All eligible calibration and evaluated candidates are database rows, so is_db is constant and its coefficient is fixed to zero as the unidentifiable gauge. Apply a .005 squared-coefficient penalty to the two identifiable terms. Curated membership and base score are never input to the spectrum-only SwapGuard path. No PubChem SID counts, no H2 reads.

Compare the unchanged frozen spectrum law and additive source-adjusted law side-by-side on W1, donor-disjoint W1, NP500 and H1, including legacy fixed-list reach and incremental prune recoveries. Predict the largest gain on NP500. Source calibration samples a signed primary roster and evaluates on whole slices, so score calibration under candidate sampling and shifts in source prevalence remain empirical.

The calibration replay needs 358 spectrum encodes (under 1 TFLOP) and roughly 22k cached drawings. CPU prep and the three-coefficient fit are separate from one GPU encoding lease. The whole-slice read reuses the v3 staged Morgan/atom-pair CSR and 8,192-bit held weights. It reads about 5.55 GB of existing feature indices/packed data with an additional bounded source-key lookup in each formula. The v3 CPU read was 42 s scoped, 1.11 GiB anon. Expect 45–80 CPU-s, under 2 GiB anon, declare 3G host with two CPUs and a three-minute limit.

Prepare the signed small calibration inputs outside GPU admission. The upper bound is 358 × 3 × 64 query peaks, up to 1,432 archived analog slots and about 22 MB of cached candidate fingerprints. Opening V4 signatures and physical spectra metadata plus sparse CSR payload pages can dominate. Allow 3G host, two CPUs and 2 min for CPU prep. The encoder is a two-tile frozen model read at B192, with a 2.5 GiB device and 3G host declaration and a 3 min compile-inclusive limit.
