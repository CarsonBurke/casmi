---
date: 2026-11-21
line: kaggle
arm: the-s2o-nbl-bundle-on-kaggle-and-the-self-analog
status: completed
result: S2o-nbL bundle uploaded and v5 commit run pushed; self-analog precondition: every visible molecule's own reference is among its analogs at sim 1.0 (strict top for 394 of 400), which S2o-nbL withholds
topics: kaggle-serving, analogs, shortcut-leakage
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24665 at b2b89c7b
---
### 2026-11-21 · kaggle: the S2o-nbL bundle on Kaggle (lead's approval 1), and the self-analog precondition · uploads + one commit run

- Uploaded private, as staged and verified: casmi-overlay-s2o-nbl (506 files, 1 parquet), casmi-writer-c2-slotfill
  (316), casmi-t4-qualification (1,343, 13 parquet), with `--keep-tabular`. All three are ready. The Kaggle listing
  counts match the staged trees, with no `__pycache__`. casmi-assets is still present (v2 of 2026-10-02, the copy .510
  ran on; its DB differs in bytes, not rows, from the local snapshot the end-to-end runs used; see above).
- casmi-w1-writer v5 pushed 21:29 UTC from f554baf `kaggle/writer` (four datasets plus the competition, T4, internet
  off, private). The commit run answers all 400 visible molecules and runs qualification.
- Self-analog precondition (`scripts/kaggle/self_analog.py`; `search_analogs` with no exclusion on the local run's
  corpus analog index, over the converted visible 400): every molecule's own reference is among its analogs at
  similarity 1.0. It is the strict top for 394 of 400. The other 6 tie at 1.0 with another structure (own rank 2–4
  by ordinal tie-break). m_517c87: own reference top, 1.0. So S2o-nbL's withholding removes a perfect self-match
  from every visible query. That is the precondition for the drop the end-to-end run saw, not yet the explanation
  for any score: that needs the commit run's per-molecule RR against S2o's.

