---
date: 2026-11-15
line: legacy
arm: omni-r-a-check-of-its-candidate-only-part
status: legacy
result: pre-registration only: omni R candidate-only term cancels under the donor-centred objective; predicts per-candidate mean under 10% of R variance and rank change under .005 MRR; unrun
topics: omni, shortcut-leakage
moved_from: ABLATIONS.md line 13242 at b2b89c7b
---
## 2026-11-15: omni R, a check of its candidate-only part (proposed; nothing run)

R (`casmi.omni.readout`) scores a (query, candidate) cell from the candidate's (row, peak) edges. Under the
donor-centred objective (`casmi.omni.objective`) any part of R that depends on the candidate alone cancels in both
matching directions, so it gets no gradient. It is not constrained to 0, though, and it enters the raw score that
inference ranks. It starts at 0 (zero-initialised output) and moves only through parameters it shares with the
query-dependent part; weight decay bounds it.
- Check, on the +R ladder arm's evaluation cells: R's variance over queries with the candidate fixed, against its
  variance over candidates with the query fixed; and the rank change when R is replaced by R minus its per-candidate
  mean over queries.
- Prediction: the per-candidate mean is under 10 % of R's variance over candidates, and the rank change is under .005
  MRR. If it is larger, R has a structure-only term the objective cannot see (C1), and inference should rank on the
  centred R.

