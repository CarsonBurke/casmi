---
date: 2026-11-20
line: legacy
arm: floor-check-is-there-a-relative-intensity-floor-mismatch
status: completed
result: no train/serve floor mismatch: corpus enveda-180 has .90 of peaks below 1% of base (placeholder .91), all readers share _clean_peaks and caps; hidden-set floor unknown; no serve-time fix, no retraining
topics: spectrum-density, instrument-shift, e180
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11930 at b2b89c7b
---
### floor-check: is there a relative-intensity floor mismatch between training and served query spectra? (2026-11-20, completed; CPU only; `data/tmp/floor_20261120/NOTES.md`, `sources.json`, `kept.json`; `scripts/floor/{sources,kept}.py`, branch `floor-check`)

Question: the visible placeholder (`raw/competition/test.parquet`, 1,213 scans, 400 e180 molecules) has 92.6% of peaks
below 1% of base, and the Enveda-180 Zenodo table shows a ~1% floor (Astra, `toys_20261119/astra/challenge_blockers/floor.json`).
Do W1's components train on floored spectra and serve on unfloored ones?
Prediction (NOTES.md, before measuring): corpus enveda-180 floored near 1% (P1); per-library mix elsewhere (P2).
Observation:
- P1 false. Corpus enveda-180 (822,361 spectra; inverse, fwd-v2, c2 writer and the ranker's training queries read it):
  .90 of peaks < 1% of base, median spectrum minimum .009%; placeholder store .91 and .007%. Raw train.parquet
  enveda-180 .92. The floored table is `raw/enveda180_zenodo/enveda-180-filtered.parquet`, read only by the opt-in
  `library_build --enveda180`; the served `data/library` is corpus + 3,082 massbank_ext.
- Floors are per library: riken .04 < 1%, msdial .00, massbank .29, pluskal .50, gnps .64, mona .70, np-ex .75.
- Query (`casmi.data.test_set`) and training/library (`casmi.data.corpus`, `library_build`) spectra all pass the same
  `_clean_peaks` (finite > 0, m/z <= precursor + eps, strongest 512, no floor). Reader caps are equal at train and
  serve: inverse top-128 sqrt, fwd-v2 top-128, c2 writer top-64, analogs ms-entropy `noise_threshold=.01` on index
  and query alike.
- Sub-1% peaks inside the caps (count / sqrt-intensity share): e180 top-64 .58/.24, top-128 .71/.33; placeholder
  .59/.25 and .73/.34; np-ex .36/.16 and .48/.23.
- Cost: 116 CPU-s total. Anon peak 3.2 GB against a predicted < 0.5 GB, because the raw parquet row groups were
  gathered whole with int64 indices (a defect of the one-off script, recorded rather than repeated).
Interpretation: no train/serve preprocessing mismatch in the served path on the placeholder or np-ex-like input. A
serve-only floor would create a mismatch: it would remove ~59% of the writer's e180-like peaks. The hidden set's
detection floor is unknown. If it is floored, e180/np-ex-conditioned readers get off-distribution inputs. The robust
remedy would be a symmetric floor with retraining, at the cost of the low peaks (np-ex: 31% of sqrt intensity, Astra).
That remedy is not justified without evidence of a hidden floor.
Decision: no serve-time fix, no retraining. Step 2 (placeholder RR with a serve-time floor) not run. Not run either,
and open as a separate capacity question: what the caps cost (fwd-v2 64 vs 128 peaks; a c2 cap retrain).

