---
date: 2026-11-22
line: kaggle
arm: which-domain-token-the-served-inverse-should-read
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30588 at b2b89c7b
---
### 2026-11-22 · kaggle: which domain token the served inverse should read hidden spectra under · registered before the read

**Question** (the lead's inverse/kaggle item, after inverse2 7050ba2c): the kernel conditions every test spectrum as its
own `instrument_type`'s domain (`casmi.data.test_set` → `instrument_domain`), so Enveda's timsTOF spectra get the
timstof token. Every timsTOF training spectrum is Enveda-180's. The served inverse is W1's `runs/inverse/v3_frag`
(sha 844936b4; `domain_dropout` none, `serve_domain` own); forward v2 and omni-kin2's trunk read the same token, and the
library token is "unknown". inverse2's reads were on bench's guarded model, which is not served. Dev pub queries are
read under their own qtof/orbitrap tokens, so no dev panel reads pub chemistry the way the board serves it (Enveda
timsTOF spectra under timstof). Only np (250 queries) reads non-e180 chemistry under timstof.

**Run** (`scripts/kaggle/token_rescore.py`): v3_frag over S2o-nbL's 1,371,319 shortlist rows (inverse2's roster),
under own, qtof, orbitrap, timstof and unknown in one pass. The new `score_joint(domains=...)` shares collation and the
molecule tower across domains (CUDA parity test in the same job). The lead added "unknown" (497c29d6): an untrained row
(inverse2 22270), so it reads what "not timstof" alone is worth. The first submission (mlq 22709, snapshot 4a22f4ae,
four domains) was cancelled before it started and resubmitted with five.
- Cost: 3.37M (spectrum, candidate) pairs per domain, 16.9M in all. Scaled from the 41.5M-row pool's ~1,300 s, the
  estimate is 5–7 GPU-min. The minimum is one molecule-tower pass over the shortlist's structures plus 13.5M cross-head
  pairs.
- Peak RSS predicted at 6–10 GB (the roster, the blocks and four domains' reductions); cap 16 GB.

**Predictions**:
- Parity: "own" reproduces the stored stage-2 `inv_mean`/`inv_max` (from `data/eval_v2g/scores/inv_v3_frag.parquet`)
  to ≤ .02 absolute in every pool. A larger gap means the stored scores came from another conditioning, and nothing
  below gets read until that is explained.
- Standalone: `inv_mean` alone ranking each query's shortlist, best-of-spellings RR@25, paired by pool:

  | arm | prediction |
  |---|---|
  | np, qtof − own | +.06 [+.02, +.12] |
  | np, orbitrap − own | +.05 [+.01, +.10] |
  | e180, qtof − own | −.08 [−.14, −.03] |
  | pub, timstof − own (the board's condition for pub-like chemistry) | −.04 [−.09, .00] |
  | np, unknown − own | +.04 [.00, +.10] (v3_mined8x on npx: .253 → .364, ABLATIONS ~9718; part of qtof's gain is qtof-specific) |
  | e180, unknown − own | −.06 [−.12, −.02] |
- Integration (lab.py, only if the lead approves the fits): "replace" (timsTOF queries read under qtof) gives np +.015
  [−.01, +.04] and e180 −.010 [−.025, +.003]. "both" (own and qtof columns) gives np +.015 with e180 ≥ −.005. pub ±.005
  in each.
- Decision arithmetic: on the board's mix (e180-like .14 [.08, .23]) and k ≈ .23, a probe is worth spending only if
  the predicted board delta is ≥ .025.

