---
date: 2026-11-21
line: kaggle
arm: the-metric-key-self-match-fix-ported-into-the-s2o-nbl
status: completed
result: metric-key self-match fix ported to S2o-nbL-mk overlay: analogs bit-exact (0 of 1,371,319 rows differ), ranker bit-exact on 199,903 rows; own_keys serve cost 287 s on 400 queries (6.38M rows), 4 workers
topics: metric-key, kaggle-serving, speed
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24850 at b2b89c7b
---
### 2026-11-21 · kaggle: the metric-key self-match fix ported into the S2o-nbL overlay; staged parity and serve cost (lead 80b7508d via omni-full) · CPU only, nothing uploaded

**Port.** omni-full 17e8d11 + d1242f5 + d343f66 in `kaggle/overlay_s2o`. The overlay's `casmi/chem.py` is new: the
frozen v10-guided chem.py (pinned in `base.json`), plus `own_key` (stereo removed, tautomer-canonicalised, InChIKey
first block: training's metric key) and omni-full's `heavy_composition` / `heavy_skeleton`, verbatim. In
`casmi/analogs.py`, `own_keys` narrows each query's rows to those that share a heavy-atom composition, then a
skeleton, with one of the query's analogs, and keys only the survivors. Withholding compares those keys with the
corpus `key`. The frozen `metric_key`, which keeps stereo, is untouched, so release keys do not change. The corpus
and library `key` columns equal `own_key` on 3,000 of 3,000 sampled structures each, and corpus SMILES carry no stereo.
- Staged locally as `data/kaggle/casmi-overlay-s2o-nbl-mk`: `build_assets --overlay ... --s2o
  data/models/ranker_s2o_nbl_mk_omnikin2 --omni 982efda`. These are omni-full's release-fit boosters of S2o-nbL-mk
  (6c77cb7). The only differences from `casmi-overlay-s2o-nbl` are the two patched files, the boosters and the
  receipts. 240 MB.

**Expected:** bit-exact, since this is a port and the check is on the same rows.

**Staged parity** (`scripts/kaggle/nbl_parity.py`, `data/tmp/kaggle_20261121/nbl_parity/`):
- `analogs_mk` runs the staged overlay's source, copied out, in a child process with fresh caches, on all 1,371,319
  rows of W1's guided dev shortlist (`data/eval_v2g/...`; the first try read `eval_v2`'s unguided shortlist and
  failed the alignment assert).
  - anb_* equal omni-full's `anb_mk.parquet` on every row: 0 rows differ, with no null disagreements.
  - ana_* equal the frozen served values on every row.
  - 1,341 rows change ana_max under withholding, against 1,031 for the ik14 version.
- `ranker --release nbl_mk`: 400 whole dev queries (199,903 rows) give bit-exact `score_served`
  (`parity_nbl_mk_dev.parquet`). That holds for both the managed boosters and the overlay's own `ranker_s2`.

**Serve cost** of `own_keys`, the only new work. The ik14 version compared keys that were already in the table.
4 local workers:

| rows | composition (unique SMILES, s) | skeleton (unique, s) | keys (structures, s) | wall | parent RSS |
|---|---|---|---|---|---|
| dev shortlist, 2,749 queries, 1.37M rows | 1.30M, 19.6 | 414k, 28.9 | 19,982, 127.5 | 187 s | .82 GiB |
| full dev pool, 400 random queries (kernel scale), 6.38M rows | 6.03M, 92.4 | 1.56M, 121.5 | 9,970, 66.7 | 287 s | 3.95 GiB |

- The kernel withholds over the whole stage-1 pool (about 15k rows per query). The guided pass covers only the new
  rows (`ranker_scores`: `stage1_evidence(new, ...)`, about 5% more). So the 400-query hidden rerun costs about
  300 s on 4 local cores.
- On Kaggle's 4 vCPUs, assuming they are 1.5–2.5× slower (not measured), that is about 7–12 min.
- Parent RSS is the harness's whole process, including the 6.4M-row frame the kernel already holds. The increment of
  `own_keys` was not isolated.
- On the dev pool the key step costs about 25 CPU-ms a structure. Composition and skeleton are RDKit parses of every
  pool SMILES, the same parse that `fps.rows` already does. Folding them into that pass, or prefiltering on the
  pool's `formula` column, would cut most of the 214 s. The formula prefilter is not exact unless formula and SMILES
  agree on every row, so neither was done.
- The S2o-nbL-mk boosters cost the same as S2o-nbL's (184 features, 5 folds).

