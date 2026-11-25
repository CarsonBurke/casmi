---
date: 2026-11-24
line: setrank
arm: iso1b-current-read
status: running
topics: neural-ranker, dev-panels, shortcut-leakage, metric-key
result: unknown
parent: 2026-11-24_setrank_current-w1-roster.md
scratch: data/tmp/setrank_20261124/
---

## 2026-11-24 · Frozen 1B on the current W1 slate

Re-score the 175,824 blind nominees from the same Omni/Kin2 EMA 2822
proposal, with the frozen Stage 1B `ema_best.pt` and
`casmi.isoformer.eval score-table --mode union-topk --max-units 4` on
gemini-lead commit `fa8d95ad`. Route only the nominated rows to their
current acquisition source, preserving global proposal order. The CPU
receipt checked that no (qid, formula) group spans sources, so each unit
has exactly its complete comparative context.

Predictions. Full finite 1B coverage on the selected physical rows.
On this shortlist, pure 1B might gain .01–.03 unweighted MRR relative
to Omni, with the heavy-mass regime responsible for a disproportionate
part. The change against the old uk64 cache combines proposal,
acquisition, and attention context; attribute no one factor from the
aggregate. This inference does not depend on the exposed writer inputs.

Compute. Minimum is one forward pass per 175,824 candidate cells, one
spectrum preparation per (qid, formula) unit and one frozen graph state
per distinct drawn row in its source. There are 2,110/2,867/52 units
and 128,855/43,841/3,128 rows on w1/w1-rest/w1-fix. Existing packed
graphs and edge counts are reused. The last 562,728-row full-context
read cost 922 s including setup, or 1.64 ms per row. Its measured peak
was 9.9 GiB VRAM and 2.9 GiB anon. A proportional upper working estimate
is approximately 300 GPU-s plus fixed source setup and new kernels.
Use one priority-2 scoped job with 12.5 GiB VRAM, 4.5 GiB host cap,
four CPUs and a 12-minute time limit. CPU splits the signed slate before
leasing. Record card busy and peak against their declarations.

Submission 24956 referenced the setrank snapshot, which lacks the
IsoFormer code. Cancelled before start. The corrected job is 24957,
gemini-lead snapshot f70cb7c23eb3 at fa8d95ad, priority 2.
The output collector verifies exact per-shard physical score support.

The CPU collector reads only the delivered score projections and
matches each one to its source proposal and the output hashes in
the nomination receipt. It binds the checkpoint and snapshot
source in the merged score receipt. Expect below .01 CPU-h and
0.8 GiB anon, under a 3 GiB cpujob cap.

CPU collector job 24985 depends on successful completion of 24957
and writes `iso1b-current/read.json` and the verified current score
parquet. At the handoff both jobs were queued, with GPU admission
waiting for VRAM. No comparative result is available yet.
