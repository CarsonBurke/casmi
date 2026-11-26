---
date: 2026-11-25
line: c3-iterate
arm: dpo-held
status: completed
result: "Supplied-formula z_np common verifier: real DPO 9/204 Top-25 and .02778 MRR, shuffled 7/204 and .02521, untouched 9/204 and .03227. Real DPO reduced copying from 248 to 92 and missed the MRR promotion gate."
topics: generation, writer, c3-absent-truth, shortcut-leakage, eval-protocol
code: scripts/editsearch/c3_dpo_held.py, scripts/editsearch/c3_dpo_held_run.sh
scratch: data/tmp/c3_iterate_20261125/dispatch/dpo-held
---

## 2026-11-25 · Held conversion of the completed DPO fits

The [matched supplied-formula rewrite](2026-11-25_c3-iterate_matched-rounds.md)
found 10 verifier-parent hits vs 11 writer-parent hits at Top-25.
The [preference fit](2026-11-25_c3-iterate_verifier-preference.md)
finished both DPO arms. Fit-development loss .64682 vs .70276
shuffled justifies reading the already registered held
comparison. Lower conditional likelihood after DPO leaves the
effect on generation uncertain.

Use the fixed z_np roster, including the unreadable query, and
the correct supplied formula common to all arms. Reuse the
untouched measured-only writer's sealed round-one tape.
Decode 256 attempts for each readable query in each DPO arm.
Copy that tape's physical acquisitions, measured donor slots,
empty fourth slot, per-query seed and round-one pass number.
Both 400-update endpoints must bind one frozen optimizer,
initializer, guarded fit pack, reference-score tape and full
V3 copy proof. Their configured difference is only shuffled
versus real fit reward. Use the checksum-bound last checkpoint.
Prediction is zero to six additional exact hits versus shuffle,
with uncertainty around copying and likelihood drift.

Freeze one common union of exact drawings for the same
independent Omni/cut readers. Reuse any exact drawing scores
from the sealed rewrite experiment and recompute percentile
normalization on this new union. Rank each arm with its own
256-draw proposals. Report raw support, Top-25, MRR and
paired intervals against both controls. Report exact measured
donor re-emission per attempt, unique drawn keys and nearest
donor Tanimoto. Apply the existing held promotion gate of
positive lift over original and shuffled rewards without
increasing exact donor copying. Keep this supplied-formula
comparison separate from blind formula selection.

Admission is one validation of the guarded fit and archived
tape, two terminal checkpoint hashes and a donor manifest read.
Forecast 5–30 CPU-s (floor 4), under 1.6 GiB anonymous, four
CPUs and 2,800 MiB at 80 s. Focused tests use the same resource
bounds as the previous feedback reader. For each decode, one
position per autoregressive token is the work floor. The same
untouched geometry took 221.5 lease-s and 2.07 GiB in 26398.
Forecast 100–320 lease-s and 55–120 useful GPU-s per arm, with
3,200 MiB host, 2.75 GiB VRAM and a seven-minute cap.

CPU certification reuses the round-one chemistry and resolves
each distinct new exact drawing once. Forecast .3–.8 CPU-h
(floor .22), under 4 GiB anonymous, four CPUs and 5 GiB cap
for 18 minutes. CPU geometry has one cache read per distinct
drawing and one count-pack per new physical pair. Forecast
25–160 CPU-s (floor 20) and under 4.5 GiB anonymous at 6 GiB
cap for eight minutes. The common verifier scores only new
drawings and physical pairs. Forecast 50–220 GPU-lease seconds
(floor 30 useful GPU-s), 6 GiB host, 10.3 GiB VRAM from the
8.14 GiB rewrite peak, and an eight-minute cap. The final
reader needs one signed candidate join and 2,000 paired
bootstrap replicates. Forecast 4–20 CPU-s (floor 2) and under
1.4 GiB anonymous at 2,600 MiB cap for 100 seconds.

CPU 26580 passed 18 tests in 3.19 pytest seconds with .47
GB peak anonymous. Fixtures cover exact fit parity outside
reward assignment, packed tape geometry, standalone scoring
without base draw injection and the existing rewrite guards.

CPU 26582 admitted both 400-update checkpoint digests and
the baseline tape in seven lease-s at .53 GB peak anonymous.
GPU 26585 started the real-reward DPO decode on the signed
203 readable queries. The controller binds the same measured
context and round-one seed policy for the shuffled arm and
prepares the common score union only after both tapes seal.
[Admission](../../data/tmp/c3_iterate_20261125/dispatch/dpo-held/admission/admission.json).

## 2026-11-25 · Matched tapes sealed

GPU 26585 and 26588 each issued all 51,968 attempts across
the same 203 readable queries. EOS completed in 51,954 real
DPO draws and 51,967 shuffled DPO draws, against 51,968 in the
untouched tape. At the same query and attempt index, 1,621
real and 3,052 shuffled token sequences match the untouched
tape exactly. The acquisitions, measured slot counts and
seed policy are shared. Neither check uses held labels.
The runs took 101 and 107 lease-s at 2.1 GiB device peak and
1.9 GiB anonymous each. Lease activity was 54% and 48%.
[Real tape](../../data/tmp/c3_iterate_20261125/dispatch/dpo-held/dpo/draws.json),
[shuffled tape](../../data/tmp/c3_iterate_20261125/dispatch/dpo-held/dpo-shuffle/draws.json).

CPU 26589 can reuse 21,343 exact canonical drawings from the
untouched ledger and has 35,093 additional drawings to resolve
through the shared metric-key cache. A signed-read fixture
checks both held contrasts with a truth exclusive to one arm.

## 2026-11-25 · Chemistry and verifier geometry sealed

The signed chemistry audit covers all 155,904 attempts and
56,593 distinct query drawings across the three arms. Valid
attempts meet the supplied formula and resolve to a canonical
drawing and exact metric key. Nearest-donor means are over
unique query keys with measured context, using Morgan Tanimoto.

| Arm | Formula-valid attempts | Unique query keys | Exact measured donor copies | Mean nearest donor similarity |
|---|---:|---:|---:|---:|
| Untouched | 28,496 | 21,349 | 248 | .21149 |
| Real DPO | 23,684 | 17,994 | 92 | .21422 |
| Shuffled DPO | 27,954 | 20,285 | 256 | .21024 |

CPU 26589 took 425 wall seconds, 1,663 CPU-s and 2.59 GiB
peak anonymous. CPU 26590 staged 58,230 physical scan pairs
for 34,168 drawings in 24 wall seconds and 3.87 GiB peak
anonymous. The other 22,425 drawings reuse scores certified
against the same independent reader and acquisition roster.
GPU 26591 is queued behind protected training 26581.
[Chemistry ledger](../../data/tmp/c3_iterate_20261125/dispatch/dpo-held/ledger/draws.json),
[verifier stage](../../data/tmp/c3_iterate_20261125/dispatch/dpo-held/stage/stage.json).

While the fixed verifier waits for admission, read the
registered raw-support endpoint from the sealed attempts.
Verify the same roster and truth manifest, then exact-join on
query and metric key. Use the full 204-query denominator.
Prediction remains zero to six more raw hits than shuffle.
This endpoint requires one projection of each small parquet
file and one exact join. Forecast less than 3 CPU-s and
0.3 GiB resident. The submitted verifier and final scoring
protocol stay fixed.

Raw exact support is **9/204 real DPO, 7/204 shuffled and
10/204 untouched**. Real DPO covers both of the two queries
it gains over shuffle without a loss. Against untouched it
gains one and loses two. The exact-key join is on all 256
attempts per readable query, with the unreadable query still
in the denominator. The independent Top-25 and MRR endpoints
remain pending.

## 2026-11-25 · Common verifier and held decision

GPU 26591 sealed independent Omni and cut scores for all
56,593 drawings, including 34,168 fresh drawings. CPU 26593
normalized the common union, ranked each arm's proposals and
read the full signed 204-query roster.

| Arm | Exact support | Top-25 | MRR@25 |
|---|---:|---:|---:|
| Untouched | 10/204 | 9/204 | .03227 |
| Real DPO | 9/204 | 9/204 | .02778 |
| Shuffled DPO | 7/204 | 7/204 | .02521 |

Real DPO gained two Top-25 hits against shuffle and lost none.
Its MRR delta was +.00257 (paired 95% CI [−.00724, +.01237]).
Against untouched it gained one hit and lost one. Its MRR
delta was −.00449 [−.01389, +.00369]. The eight truths both
real DPO and untouched generated contribute −.00531 of that
delta. Four keep rank 1 and four move down. The candidate
pools differ even for shared truths, so this is a change in
relative rank under the frozen verifier.

Exact measured donor re-emission per attempt fell from .477%
untouched and .493% shuffled to .177% real DPO. Formula-valid
yield fell from 54.83% and 53.79% to 45.57%, respectively.
The fit clears the copy criterion and misses the requirement
for positive held MRR versus both controls. Keep the untouched
writer for this supplied-formula lane.

GPU scoring took 119 lease-s at 7.9 GiB device peak, 4.0 GiB
peak anonymous and 8% lease activity. The CPU read took five
seconds at .61 GiB peak anonymous. This read uses supplied
formulas and a fixed draw budget on z_np.
[Common scores](../../data/tmp/c3_iterate_20261125/dispatch/dpo-held/scores/scores.json),
[held result](../../data/tmp/c3_iterate_20261125/dispatch/dpo-held/read/read.json).
