# Guarded c2 writer refit

The proposed arm fits ws0 from fresh weights, then c0 and c2 from its own
guarded phase endpoints. It keeps 12,000 + 3,000 + 3,000 updates, ws0's
30,000-update cosine schedule, and natural-product mixture parameters of
0, .50, and .85. The ws0 synthetic population is a fixed uniform draw
of 2,358,885 structurally eligible guarded rows, matching the size of the
historical time-limited subset. Each handoff exports the endpoint EMA
weights.
The recipient starts a new optimizer, EMA, and native batch cursor.
Selection uses the native S1 objective on the guarded canonical drawings.
The runner records both the selected weights and the fixed training endpoint.
Historical commands and measurements are in mlq jobs 20929, 20933, 20936,
21046 and 21050.

The fit uses the joint Enveda/NP series guard and the active WFSR/Tübingen
v2 key, measured-neighbour, and copy guard. WFSR/Tübingen formulas help
identify matching keys. The separate external Zenodo embargo removes
matching normalized keys and formulas. The guards apply to measured
spectra, acquisition donors, templates, prior rows, and selection draws.
The fit keeps the archived prior spelling rows and writer vocabulary.
The sparse synthetic store requires a terminal forward checkpoint with
the same signed guard, trained from scratch and selected on validation
likelihood.

CPU preparation reuses the source's normalized metric keys and the shared
literal-keyed Murcko cache. The sampled writer stream determines a union
of synthetic drawing and acquisition requests before forward inference.
The plan records training rows and the additional requests needed for
graph warmup and loader prefetch. Equal adduct, precursor, and complete
collision-energy vectors on a drawing share one forward result. Each
condition slot keeps its original template and Gumbel draws. A requested
missing leading ion invalidates the projection. Both pack views read the
same ion buffers.

The original-prior mask is checkpointed before S1 candidate classification
uses the shared key-cache lock. A separate audit binds the planned F graph
rows to their native drawing literals. For original prior rows that still
match the archived mined drawing, the guarded writer spelling certifies
the same molecule after stereo removal. Changed representatives and
appended rows receive exact drawing checks before the simulator can open
the worklist.

## Code and evidence

`data/tmp/bench_20261120/refit/writer/` contains CPU receipts and compact
writer staging. `census-v1.json` is a 14.72 CPU-s count under the joint
series and Zenodo guards before the WFSR/Tübingen addition and exact
candidate scaffold classification. It found 1,674,880 measured fit scans,
780 S1 queries, and 1,814,377 distinct planned synthetic prior rows
including warmup and prefetch. That row count is 21.65% of the historical
8.38M-row `synth2` store. The stage reported 1.02 GiB anonymous memory.

`census-v2.json` applies the signed WFSR/Tübingen v2 guard. It found
1,616,690 measured fit scans, 752 potentially legal S1 queries, 2,352
bag-count queries, and 47,293 normalized-key or Zenodo-formula prior
vetoes. The native two-worker schedule requests 1,810,777 distinct
drawings including warmup and prefetch before scaffold filtering. The
count used 12.93 CPU-s and 0.90 GiB peak anonymous memory.

`scaffold-price-v2/manifest.json` reads every 64th native prior row. Of
108,641 multicycle candidates, the shared 2-core test ruled out 13,296
and the literal-keyed cache served 94,835 exact scaffold lookups. The
sample found 2,068 held cores and resolved every lookup. It used 50.95
CPU-s and 1.80 GiB peak anonymous memory. The main variable parsing work
scales to about 0.40 CPU-h. The signed plan was priced at 0.52–0.80 CPU-h
and under 3 GiB peak anonymous memory, with two workers at nice 19 and
CPUWeight 10. `prepare-runtime-v2/` freezes the source of that plan.

The first full scaffold scan ended in `SIGSEGV` after publishing reusable
cache blocks. The system capture reported `SEGV_MAPERR` with an unsymbolized
instruction address. The retry at `prepared-v2-r2/` checks graph ordinals,
CSR ranges, and bond endpoints against the opened mmap snapshot. It uses
the exact literal fallback whenever a live append or malformed pointer
cannot be read from the snapshot. A regression appends an index row after
opening the maps and verifies that it takes the fallback. The retry saves
each block's veto and counts before starting the next block.

`prepared-v2-r2/manifest.json` sealed the full 219 MiB plan. The retry
processed 6,955,220 multicycle rows, discharged 859,051 through the
packed graph screen, and made 6,064,511 exact literal lookups. It found
132,913 held-core matches and resolved every lookup. The final mask
vetoes 180,206 prior rows. The guarded S1 read has 751 queries and
45,898 rows. The condition and template pools have 776,699 and 801,959
donors, respectively. The retry used 753.30 CPU-s and 1.75 GiB peak
anonymous memory. Systemd recorded 744.39 CPU-s for the earlier failed
attempt. The retry completed without a faulthandler event.

The fit visits 1,797,580 distinct drawings and 3,085,672 full F input
conditions. Including graph warmup and worker prefetch, the plan has
1,803,401 drawings and 3,096,216 F requests. It coalesces 221,095
condition slots with identical inputs on the same drawing. This is
21.5% of archival `synth2` drawings and 18.5% of its F conditions. The
expected shared ion arrays need 1.11 GiB at 64 float32 m/z and float16
log-probability values per request.

The native drawing audit checked 863 changed or appended representatives
against the exact guard. One database representative matched a protected
scaffold. Its appended prior row's guarded canonical spelling passed
exact identity and scaffold checks, matched the native formula, and had
usable fragments. `graph-guard.json` seals that single replacement and
binds `graph-overrides.npy` to the original worklist coordinates. The
drawing and condition counts are unchanged. The completed audit used
65.37 CPU-s and 0.59 GiB peak anonymous memory. The replacement used
18.31 CPU-s and 0.77 GiB. The audit can read complete, consistent hits
from immutable key-cache parts before taking the write lock. It falls
back to the native locked reader if any requested key is missing or the
parts or values disagree.

The simulation consumer reopened the actual signed worklist, checked the
replacement against its original physical position, and matched the
writer's guard to `guarded-forward-wfsr-tuebingen-v2`. It reached the
terminal F checkpoint gate. The CPU cache, rank-guard and writer test
selection passed all 35 tests.

`cpu-probe-v3/` is the provisional real-model proof under the same earlier
guard. The small, freshly initialized writer took one gradient update on
real measured and prior rows, scored eight candidates on two real S1
queries, saved its guarded selection and resume state, and reproduced the
second packed batch byte for byte after restore. Loss was 41.51 with a
gradient norm of 16.07. The run used 69.6 CPU-s and 1.57 GiB peak anonymous
memory. The proof covered measured and formula-only branches. The clean
ion simulator and production fit remain gated on the final receipts.

`cpu-probe-v4/manifest.json` repeats the CPU proof under the active guard.
A fresh writer took one real measured and prior update, read eight S1
candidates, wrote the selected and resume checkpoints, and restored a
byte-identical next batch at cursor one. Loss was 38.35 and gradient norm
15.18. The run used 70.55 CPU-s and 0.96 GiB peak anonymous memory.

- [Native stream census](../../scripts/bench/refit_writer.py)
- [Signed CPU preparation](../../scripts/bench/refit_writer_prepare.py)
- [CPU update and durable resume](../../scripts/bench/refit_writer_probe.py)
- [Clean F binding and sparse simulation](../../scripts/bench/refit_writer_synth.py)
- [Fit phases and weight-only handoff](../../scripts/bench/refit_writer_run.py)

## Cost

The historical TensorBoard windows accounted for 38.70 minutes during
18,000 updates, including 3.95 minutes of measured loader waits. The
remaining 34.75 minutes are a host-side resident-training proxy. The
historical mlq leases were 52.0 minutes.

At 209.5 dense BF16 FP32-accumulate TFLOP/s, the historical padded shapes
have a 19.42-minute arithmetic floor. Measured and synthetic dense
operations account for 7.16 minutes each, formula-only dense operations
for 3.50, attention for .66, and NorMuon for .92. Selection and traffic
are additional. Across the archived bucket mix, one pass over the staged
input wire transfers roughly 65 GB. The FP32 EMA alone reads and writes
roughly 7.65 TB over the fit, about 4.3 seconds at 1,792 GB/s. Splitting
off the formula-only single-key cross-attention
removes about .91 floor minutes of padded KV and attention work. Keeping
only the real causal decoder prefix and the unmasked encoder memory offers
a larger exact optimization. Both optimizations require measured parity
and improvement before altering the archived writer objective path.

The historical synthetic forward store used 526 active GPU-s over 8.38M
drawings and 1,986 leased seconds. Scaling by the final distinct drawing
and condition counts brackets the active projection at 1.6–1.9 minutes
for one teacher. A 220,000-drawing part at the old feed rate requires about
79–107 seconds of two-worker host time and 13–15 seconds of active GPU,
plus setup. Host preparation and persistent compiled shapes dominate the
opportunity to close that gap. Production compute awaits the terminal
shared F receipt and a costed simulation plan.

## Two-fold writer price

The current `data/roster/v1` training roster has 307,509 bags, 252,232
owner keys and 1,833,686 physical scans. Its owners cover 1,652,397 of the
1,652,403 fit scans in the active guarded F plan. The union of both
recipient folds would leave at most six fit scans from three owners in that
plan, before any extra scaffold, formula, or copy vetoes. These counts use
the published roster before reconciling the whole-source overlay. Use
role-matched fold F fits or an independent teacher certified against both
recipient sets.

| Two-fold writer schedules | Padded arithmetic floor | Resident training proxy | Writer lease estimate |
|---|---:|---:|---:|
| 12,000 + 3,000 + 3,000 per fold | 38.84 min | 69.5 min | About 104 min |
| 6,000 + 1,500 + 1,500 per fold | 19.42 min | 34.75 min | About 55–70 min |

The reduced replay under the prepared common guard visits 1,111,360 fit
drawings and 1,871,823 full F conditions. It requests 1,130,869 drawings
and 1,906,116 distinct conditions including reserve. True fold counts
depend on recipient exclusions and the resulting condition donor pools.
The common-guard anchors across two folds are 3.61M drawings and 6.19M
F conditions at the full schedule, or 2.26M and 3.81M at the reduced
schedule.

The historical rate projects about 3.2–3.8 active synthetic GPU minutes
across two teachers at the full schedule and 2.0–2.4 reduced. At the
current two-worker feed and fixed setup, budget about 14–28 leased minutes
per fold full and 9–18 reduced. These figures price synthesis separately
from training F or issuing OOF writes. Eligible fold views can share
physical inputs. Ion buffers depend on each fold's F weights, legal
drawings and acquisitions.

Two full 8,160-update F fits add about 4.08 minutes of matrix floor,
16.6 resident minutes and 46–60 leased minutes at the archive-based
rate. Two half-length fits add about 2.04 floor, 8.3 resident and 29–40
leased minutes. These training prices apply when an already matched OOF F
checkpoint is unavailable.
