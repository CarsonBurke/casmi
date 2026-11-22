---
date: 2026-10-26
line: legacy
arm: october-27-utc-primary-source-rows-recovered-metadata-only
status: legacy
result: primary source rows recovered (2130 pairs, 281 queries, 2411 candidate rows, 618 spectra); metadata-only edge bound impractical: 68,354,664 bound vs 23,470 actual edges on own fixture
topics: forward-model, compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6578 at b2b89c7b
---
### October 27 UTC: primary source rows recovered; metadata-only edge bound impractical

SHA-admitted original source tables yield ALL2130primarypairs/281queries (pub1505/np625),2411
candidate physicalrows and618acquisition occurrences/618uniquephysical spectra. Originalspellings
and ordering retained, no identity reweighting/cache/model use. Consumer0.332469s, child0.373146s,
231,931,904bytespeakRSS;13,123,584conservativecold-pagebytes/13,115,284logicalbytes within16MiB.
SelectionSHA47637cb0787c295e9086efeeddfda0c63e24d6aae94549145a6fff6c44021e5d.

Ownfrozen132spectra/69units fixture: metadata edgeupperbound68,354,664 vs23,470actual edges;
43singleunits' bounds exceed268160capacity; maxunitbound4,851,840/maxactual1888. No original
dataset/cache reads for this check, no neuralforward; ownbufferfullSHA verified. This constrains
boundtightness onthisfixture, not modelquality or globalmetadata impossibility. Avoided actual
metadata-only census launch; tighter source-bound ion-envelope proof is under engineering review.
Exact source/protocol/producer and physical-row receipts: `docs/history/forward-primary-source-rows-2026-10-27.json`;
fixture measurement: `docs/history/forward-edge-metadata-bound-2026-10-27.json`.


