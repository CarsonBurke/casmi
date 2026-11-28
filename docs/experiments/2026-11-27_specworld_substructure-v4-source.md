---
date: 2026-11-27
line: specworld
arm: substructure-v4-source
status: completed
result: Signed source offsets lift W1 R@128 .71784 to .77485 and W1 disjoint .66900 to .71921, both above legacy. NP500 .822 to .852 and H1 .77273 to .77922 remain below legacy. W1 prune 86/111.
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

## 2026-11-27 · Frozen fit and held result

The V4-embargoed internal reserve contained 358 primary owners. Exactly 353 had catalogue truths and 352 had at least one signed physical catalogue rival. The signed reference intersected V4 donor membership and the reserve-copy veto, required the same adduct, and yielded 1,212 usable slots on 332 of the 353 encodes. The final choice tape had 21,861 physical drawings including the 353 catalogue truths. The source fit added no learned spectrum parameters. Frozen weights came from v3 EMA SHA-256 `83b65d3a0586fe04fe0d5102ab09aee1595198ef1626d8fa814f39f5fe3a1fbe`.

The source coefficients were 0, 13.55927 and 15.75974 in the frozen bit-logit score units. The conditional calibration NLL was 27.16451 before adjustments and 23.59890 including the penalty at the calibrated coefficients. Calibration used the signed sampled DB-only slate, so neither the absolute NLL scale nor the coefficients imply posterior calibration on the full catalogue.

| True-formula panel | Queries | Pure spectrum R@128 | With source offsets R@128 | Legacy retention | Paired delta with 95% formula bootstrap |
|---|---:|---:|---:|---:|---:|
| W1 strict | 2,736 | .71784 | .77485 | .76535 | +.05702 [.04811, .06652] |
| W1 donor-disjoint | 1,713 | .66900 | .71921 | .69060 | +.05020 [.03988, .06047] |
| NP500 | 500 | .82200 | .85200 | .96000 | +.03000 [.01600, .04600] |
| H1 | 154 | .77273 | .77922 | .81818 | +.00649 [.00000, .02000] |
| W1 legacy K128-pruned | 111 | 73/111 | 86/111 | 0/111 | +.11712 [.06250, .18018] |
| W1 legacy K128-pruned, donor-disjoint | 91 | 56/91 | 67/91 | 0/91 | — |

All 3,390 query identities, drawing counts and pure-spectrum R@128 credits matched v3. The adjusted scores recovered 158 W1 queries and lost two, with 86 gains and zero losses on W1 disjoint. The W1 donor-disjoint COCONUT-or-LOTUS truth cohort gained from .77978 to .87640 (890 queries), with identical .57949 R@128 on 780 other catalogue truths. On NP500, the source-member truth cohort gained .03561 over 337 queries, while 163 non-member truths gained .01840. The measured source offsets explain .030 of the .138 NP500 recall gap, leaving .108. H1 gained R@128 while its R@48 fell from .67532 to .65584. Legacy is the existing candidate-list retention on the frozen roster, while the posterior had the signed true formula.

CPU prep 28280 used 18 s scoped and .96 GiB anon. Frozen GPU encode 28283 used 9.3 s scoped (1.58 s in process), 1.45 GiB anon and 1.09 GiB VRAM. CPU coefficient fit plus catalogue scoring 28284 used 40 s scoped (33.88 s in process), 1.18 GiB anon and no GPU. No PubChem SID counts were read. The pure spectrum-only SwapGuard assay is recorded independently. H2 stayed sealed.

[Source calibration and held report](../../data/tmp/specworld_substructure_v4_20261127/source/eval/report.json) · [Paired provenance read](../../data/tmp/specworld_substructure_v4_20261127/source/eval/paired.json)
