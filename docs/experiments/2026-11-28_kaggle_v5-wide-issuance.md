---
date: 2026-11-28
line: kaggle
arm: v5-wide-issuance
status: running
result: '400-query stock V5 FP16 proxy issued 6,400 novel keys in 259.94 s on RTX 5090, with 181.11 s in canonicalization and issuance. Full physical T4 timing awaits additional approval.'
topics: kaggle-serving, speed, writer, generation
scratch: data/tmp/kaggle_v8_20261128/runtime/v5-issuance
---

## 2026-11-28: v5-wide-issuance (kaggle)

Measure standalone V5 issuance on the same 400 W1 query bags used for
the wide Stage 2 timing. The incumbent proposal order is the input
for V5's blind formula slots and seed selection. The route requests
all 400 queries, with 1,084 physical acquisitions and 204,800
incumbent offers. The active-v7 checkpoint, formula table, analog
bank and simulation teacher are frozen. Issue up to 16 novel keys
per query after eight 64-draw waves, the released top-48 reduction,
canonicalization and incumbent novelty. Writer DB rescoring is
already charged in Stage 2.

The earlier physical run decoded 3 queries in 39.31 s with 16-slot
compiled batches. The observed steady slice batches took about
1–2 s for most contexts. At 25 query batches per slice, predict
250–550 s for T4 decode. Allow 90–250 s for formula, analog, seed
and canonical work. The measured 892-bag 5090 writer comparison
took 311 s for V2 decode at 32 queries per batch. Predict 140–500 s
local decode and 75–250 s other work at served width 16 and FP16.
The floor is 204,800 decoder trajectories, one measured analog
lookup per bag, one simulation per distinct admitted seed, and one
key per distinct valid drawing. Predict 4–6 GiB peak host anon and
under 10 GiB Torch reserve. Declare 8 GiB host, 12 GiB VRAM,
four CPUs and 960 s for the local FP16 proxy. The T4 path will use a
single device so full-query ordering preserves the served sample
stream. A further private Kaggle run requires quota approval.

### Full local FP16 proxy

Job 29056 issued 6,400 distinct query/key rows, 16 on every one of
the 400 queries. All 204,800 draws reached completion. The writer
call took 259.94 s and peaked at 4.381 GiB Torch reserve. The host
scope used 797.58 CPU-s and 5.126 GiB peak anonymous memory.

| Phase | Wall seconds |
| --- | ---: |
| Acquisition and analog setup | 4.34 |
| FormulaHead | 4.18 |
| Simulated seed bank | 4.93 |
| Eight decode waves | 65.02 |
| Canonicalization, novelty and issuance | 181.11 |
| Total | 259.94 |

The output digest is
`1d97fab8711b82429a0bb07b476041a85051fb21c1cefe0e55239611fd598bd7`
(176,071 bytes). The matching [Writer V5 ancestry audit](2026-11-28_ranker-union_writer-all-query.md)
keeps the released checkpoint outside strict V4 candidate admission.
This timing read uses a frozen workload selected for capacity and
never joins truth labels.

### Serving budget while awaiting physical admission

Provisionally reserve **1,000 s** for V5-only issuance on one T4.
The estimate uses the archived three-query T4 decode timings and
the full local canonicalization cost. The three-query run uses
the same padded batch width but exposes less diversity in
sequence lengths. The 1,000 s reserve plus the measured 2,172.11 s
from the dual-T4 Stage 2 benchmark gives **3,172.11 s** for the
two line items. This arithmetic prices issuance plus the fixed
original Stage 2 replay. Verification and rescoring of the new
offers still need their own measurements. Stage 1 retains its
separate archived line item of 9,796 s. The previous three approved
notebook versions are allocated. A new private benchmark awaits
additional approval.

### Physical benchmark approved and staged

The lead approved one further private dual-T4 benchmark capped at
7,200 s and requested that it include the pending H1 control if
that control had yet to start. The combined notebook shares runtime
setup across both parts. It times V5 first on one T4 to retain the
full ordered decoder random stream, then runs the H1 pair on the two
cards. The two parts have separate phase receipts. The source and
metadata are under `runtime/v5-issuance/combined/`. The private
`marvintmb/casmi-v5-wide-w1-fixture` dataset contains only the
frozen proposal and route projections (6,053,377 bytes). The benchmark
pins the released raw spectrum arrays and V5 assets by digest.

Kaggle still reported the existing H1 v3 as queued. The CLI creates
a separate version on push. Its status and notebook metadata
endpoints do not return the session ID required for cancellation.
The configured desktop was unavailable and the available browser
session could not open the private editor. The combined executable
is staged pending version-specific cancellation. A confirmed v3
start would instead unblock the approved V5-only benchmark. No
additional GPU notebook version was pushed.

### Sequential physical benchmark disposition

The lead chose to keep H1 v3 queued and run V5 separately after it
reaches a terminal state. The private V5 notebook uses its own slug,
`marvintmb/casmi-v5-wide-issuance-t4`. It has the approved 7,200 s cap
and no competition attachment. V5 uses one T4 in the dual-card
allocation to preserve the original query order and decoder stream.

A one-shot watcher under `runtime/v5-issuance/` verifies private H1
version 3 before each status read. It accepts a terminal H1 state
before attempting the single V5 push. It saves a push-attempt guard,
notebook hash, status history and both output bundles in the same
directory. The initial verified state was `QUEUED` for H1 v3.
