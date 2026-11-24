---
date: 2026-11-19
line: legacy
arm: ms-pred-multi-ce-spectrum-weighting-on-f-s-np-ex-read
status: legacy
result: null: reweighting F's per-spectrum likelihoods by peak count on np-ex (250 queries) leaves RR@25 at .1737 (ms-pred 4/1/0 identical; best n peaks .1779, +.004)
topics: forward-model, np-chemistry
moved_from: ABLATIONS.md line 12227 at b2b89c7b
---
## 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)

Question (from the ms-pred code audit, [docs/papers/ms-pred-code-2026-11.md](docs/papers/ms-pred-code-2026-11.md) 2.6): ms-pred's retrieval weights each spectrum of a query 4 / 1 / 0 by measured peak count (>= 5 / 1-4 / 0). Does reweighting F's per-spectrum log-likelihoods by peak count change ranking? Rows: np-ex full DB windows, 250 queries, 731,838 rows, 1,752,516 instances; F f0 step 4737 per-instance LL from `data/tmp/basin_20261119/fread_npex_nolib` (no rescoring). Metric: RR@25 with expected ties, null rivals level with the truth. Script `data/tmp/ms_pred_audit_20261119/spec_weight.py`.

| weight per spectrum | RR@25 |
| equal (current sum) | .1737 |
| ms-pred 4/1/0 | .1737 (identical: every np-ex spectrum has >= 5 peaks; p10 25, median 128) |
| log1p(n peaks) | .1752 |
| sqrt(n peaks) | .1741 |
| n peaks | .1779 |

Unfitted arms with no interval; the largest move is +.004. Reading: per-spectrum weighting is not a lever on np-ex. Scope: one checkpoint, np-ex only.

