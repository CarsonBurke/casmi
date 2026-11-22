---
date: 2026-11-21
line: kaggle
arm: the-omni128-fp16-gate-miss-is-a-stale-bf16-reference
status: completed
result: omni128 fp16 gate miss (-.0093 MRR@25) is a stale bf16 reference: fp32 .7854, fp16 .7854, bf16 .7881/.7947; qualification restaged with fp32 reference; not a serving regression
topics: kaggle-serving, eval-protocol
parent: 2026-11-20 — Write gate: one distribution over catalogue rows, writes and neither (proposed, predictions)
moved_from: ABLATIONS.md line 24772 at b2b89c7b
---
### 2026-11-21 · kaggle: the omni128 fp16 gate miss is a stale bf16 reference (omni2's arbiter); qualification restaged with an fp32 reference · CPU only, nothing uploaded

- omni2 (mlq 22577): the omni128 reference in casmi-t4-qualification is byte-identical to
  `data/e2s/omni/enveda-s1/scores/omni-kin2_channels.parquet` (sha 0c834f15…). That is an 11-20 17:41 read from
  before b598b23, when table reads were hard-coded bf16.
- MRR@25 on the 128 queries:

  | read | MRR@25 |
  |---|---|
  | current-code fp32 | .7854 |
  | 982efda fp16 T4 read | .7854 (identical RR on all 128 queries) |
  | omni2's fp16 | .7854–.7858 |
  | bf16 today | .7881 |
  | bf16 reference | .7947 |

  - Two bf16 reads differ by .0066 between themselves. bf16 is about 9× further from fp32 than fp16.
  - So the −.0093 in 22555 is bf16 rounding on near-ties (q85, q111). It is not a serving regression, and a .005 gate
    can only pass against an fp16 or fp32 reference.
- Restaged locally (`build_assets.py --qualification`, runner 76d7475, bench 2d4fa1f, same pins). The spec is
  `data/tmp/kaggle_20261121/qual-fp32/spec.json`, with one line changed: omni128's reference is omni2's
  `omni-kin2-fp32now_channels.parquet` (sha b9e0dcb9…; same rows, columns and schema).
  - The uploaded staging is preserved as `casmi-t4-qualification.previous-a36d808e…`. The diff against it is the
    reference, the receipts, and omni128's `pack/count.json`.
  - That count.json is a link source omni2's arbiter recounted at 20:38 UTC. It gained the count basis field;
    `edges.npz` is byte-identical.
  - The restage passed the runner's preflight. It has no `__pycache__`, and 1,343 files plus its metadata.
- Not uploaded. The v5 commit run uses the uploaded copy, so its omni128 gate is expected to miss the same way. It
  will be rescored offline against the fp32 reference from the run's T4 scores. The next approved upload carries the
  fixed reference.
- Follow-up (omni2, lead-accepted): the restage now points at the canonical
  `data/e2s/omni/enveda-s1/scores/omni-kin2-fp32now_channels.parquet` (same sha b9e0dcb9…; only the provenance
  changed).
- `stage_qualification` refuses the fault that let this gate go unexercised:
  - an omni arm's reference must declare its precision (float32/fp32/float16/fp16) in the read receipt beside it;
  - no two arms may share one reference read.
  - Checked: the old reference (no precision field) is refused; the fp32 read and omni512's fp16 reference pass.
  - f0's and inverse's gates are absolute-error envelopes built from bf16 replays, so their references are exempt.

