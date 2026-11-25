---
date: 2026-11-24
line: gems-pl
arm: scorer-pack
status: completed
result: "CPU pack verified: 4,302 contextual rows, 1,498 contexts, 918 physical views, all 2,493 graph records available; no spectral-model scores issued."
topics: eval-protocol, data-sources, speed, formula-adduct
---

## 2026-11-24 · Shared single-acquisition scorer pack

Share one cached graph record per exact drawing, and one observed spectrum per case/adduct across open and closed variants. Keep the full candidate context for each adduct and reuse the same grounding channel. The writer score is independent of the candidate context and can reuse each physical hypothesis. IsoFormer must actually score both contexts. Mask CE, library and instrument labels in the scorer input. Only the asserted positive adduct enters the acquisition conditions, while the observed precursor stays unchanged. Candidate rows are addressed by newly projected qid and metric key. [Mass windows](2026-11-24_gems-pl_calibration-windows.md) · [Grounding](2026-11-24_gems-pl_peak-grounding.md)

**Prediction before staging.** Preflight counts 2,331 base structure/adduct hypotheses, 361 compatible truth insertions and 4,302 contextual rows after the closed control duplicates open rivals. This should bind 2,493 distinct drawings; predict no more than 2% missing chemical records. Exact rows before the spectra are read on GPU. Expected artifact below 180 MiB. CPU budget 60 s, minimum 4 s to fetch shared graph offsets, sample one acquisition per owner and write the projections; peak 1.2 GiB anon/minimum .45 GiB, two CPUs, 2.5 GiB cap, zero GPU. Five small tests expected, minimum 2 CPU-s including imports. The packed input is a calibration-only artifact.

`24934` packed all 4,302 candidate-context rows, 1,498 per-adduct contexts and 918 physical acquisition/adduct views. All 2,493 exact drawings have usable records. The built-in Omni table loader reopened the whole artifact, verified its candidate identities and 361 closed insertions, and confirmed unknown CE/library/instrument fields and a 60-peak cap. Five fixtures passed. Cold cache fill added 1,206 missing records to the shared molecule cache. Packing took 7.81 CPU-s in its scope with 0.80 GiB sampled anon and 2.38 GiB inclusive peak. The 224 MiB artifact exceeds the predicted ceiling because the native graph records include both fragment atom-mask columns and the formula vectors (47 MiB apiece), plus fragment bond and index columns. [Scorer pack receipt](../../data/tmp/gems_pl_20261124/scorer-pack-v1/manifest.json)

The pack has no scoring outputs. The geometry count and inference passes require a compatible IsoFormer revision and a calibration protocol with usable external precision evidence. A dedicated GPU pass over only these 4,302 small rows would also be dominated by startup with the current scorer. Hold the GeMS harvest until evidence can support its precision and throughput gates.
