---
date: 2026-11-22
line: kaggle
arm: metric-key-against-the-scorer-s-key-on-s2o-nbl-s
status: legacy
result: unknown
parent: 2026-11-21: crosshead, a peak x atom cross readout over omni's explanations (agent crosshead; brief: the lead's crosshead brief, archscout REPORT.md §3 rank 3; design `docs/crosshead-design-2026-11-21.md`; code `src/casmi/omni/crosshead.py`; runs `runs/omni/crosshead/`; scratch `data/tmp/crosshead_20261121/`)
moved_from: ABLATIONS.md line 30628 at b2b89c7b
---
### 2026-11-22 · kaggle: metric_key against the scorer's key on S2o-nbL's answers (lead's low-priority audit, d619e16c) · CPU only

`metric_key` strips stereo before tautomer canonicalisation; the scorer (`scorer_key`) keeps it. Read on bench v3 dev
(`scripts/kaggle/scorer_key_audit.py` → `data/tmp/kaggle_20261122/scorer_key/report.json`): each query's top 5 distinct
metric keys under the lab incumbent `inc`@600 (out of fold), each key issued at its best-scored drawing. 18,056
structures keyed, 4 workers.
- Split keys: 8 of 13,745 answer keys have shortlist drawings carrying more than one scorer key.
- Lost hits: 0 of 1,929 truth hits (e180 603, np 218, pub 1,108) have an issued drawing whose scorer key differs from
  the truth SMILES's. RR lost: 0 in every pool.
- Scope: the truth drawing is the corpus's. The hidden set's own drawings are unknown, but the split rate (.06% of
  answer keys) bounds the exposure.
- **Not material. No change.**

