---
date: 2026-11-28
line: makefast-eval
arm: c2-identity
status: completed
result: "On 739 fixed W1 C3 owners the bridge cut assay wall 955 to 472 s and slot identity 423.74 to 31.99 s. Both issued tapes byte-equal. Slot F0 deltas max 3.81e-6 nat, so strict full-frame parity failed."
topics: speed, metric-key, kaggle-serving
---

## 2026-11-28 — C2 slot-fill identity replay

The NP500-right frozen slot-fill manifest measures 1,078.89 s in slot deduplication,
including a fresh metric-key pass over 84,004 distinct drawings. F0 takes 450.35 s
for 1,800,012 candidate–scan pairs. This profile isolates the identity work using
the original candidate tapes. See the [existing exact key gate](2026-11-21_maint_cpufast-key-gate-merged.md)
and the [NP500 release replay](2026-11-28_kaggle_active-v8-v7fix-slotfill-append.md).

### Prediction and protocol

Use the lowest 12 query IDs from the signed NP500-right replay. Reconstruct an
identity workload from their prewriter top 500 and kept writer hypotheses.
This preserves real drawing/formula distributions but uses prewriter scores as
positions for the shortlist and cannot restore dropped writer hypotheses.
Compare kept-row order, exact contents and dropped identities across implementations
on these same inputs, preserving the frozen skeleton law.

Predict over 80% of baseline active worker samples in RDKit metric-key calls.
The minimum chemistry work at a warm metric-key cache is a cheap skeleton check
per distinct drawing and indexed retrieval of the keys that can affect a slot.
Predict 0.03 CPU-h and no GPU for baseline plus verification on this slice.
Input projection and both lookup tables are expected under 300 MiB anonymous
plus the parent and up to four RDKit processes, about 1.3 GiB anon in total.

### Expanded identity profile

The first 12 owners supply 1,444 shared-skeleton drawings. They time a
low-cost stratum relative to the archived full replay, so add a systematic
96-owner sample across sorted query IDs. Run the frozen implementation with
`py-spy` and compare to two passes that map the existing project cache in
separate processes. Predict 25–220 s baseline and 5–200 s first reuse depending
on the cache coverage and tail chemistry, with warm time under 15 s. The
archived 84,004-key demand gives an upper planning bound of about 0.24 CPU-h
per lane at 96/500 scale. The warm work floor is 0.003 CPU-h for the sanitised
skeleton checks and file-index lookups. Predict 1.8 GiB peak anon against a
1.0 GiB minimum for parent, workers, and joined input/output columns. No GPU.

The 96-owner frozen `py-spy` attempt 29450 reached its 250 s cap.
Add a matched 24-owner systematic sample on one admitted four-CPU process
group. Read frozen baseline, frozen with the cache adapter on first reuse,
then frozen with the adapter again. Require byte-identical kept and dropped
Parquet tapes. Both sides run the frozen skeleton and slot selection. The
adapter forks the current cache reader only for its metric-key phase.
Estimate 0.12 CPU-h and up to 155 s total if the shared store has new keys.
The warm floor is about 5 CPU-s for skeletons plus startup/IPCs. Predict
1.8 GiB peak anon against a 1.0 GiB minimum, and no GPU.

Profile 256 systematic draws from the 96-owner kept tape directly through
one frozen `serve._keys` worker to attribute native calls without
forkserver sampling overhead. The archived cost implies about 13 CPU-s,
with a 40 s limit for the tautomer tail. Use one core and 0 GPU-s.
Predict .55 GiB peak anon versus a .20 GiB minimum for the interpreter and
the current molecule.

### Result

| Fixed workload | Frozen | Shared keys, first pass | Shared keys, repeat |
|---|---:|---:|---:|
| 12 owners, 6,600 rows | 2.15 s | 4.08 s | |
| 96 owners, 52,562 rows | >250 s | 230.98 s | 7.63 s |
| 24 owners, 13,199 rows | 74.82 s | 2.02 s | 2.00 s |

The 12-owner output pair was byte-identical. The store did not yet
hold every needed value, so initialization and appending mattered on this
small sample. The 96-owner first and repeated cache outputs were
byte-identical, with 15,879 key requests and 1.3 GiB peak anon across both.
The frozen 96-owner run timed out before writing outputs.

The 24-owner tape is a subset of the warmed 96-owner tape. The two
adapter passes retained 12,374 rows and dropped the same 825 identities
as the frozen control. Both output pairs were byte-identical. The
complete A/B/B job peaked at 1.3 GiB anon. These are stage timings from
one paired lease with two warmed cache measurements. The full 500-query
release and its speed gate remain open.

The frozen worker computed 256 real SMILES in 6.70 s. The `py-spy`
trace put 249/259 samples inside `metric_key`, including 247 on the
line that invokes tautomer canonicalization and InChI. Reusing the
store eliminates that work where an earlier stage has keyed the literal.
The store uses original spelling because canonical respelling has not
been proven exact when RDKit enumeration reaches its limit. The frozen
adapter preserves the original skeleton and issuance policies and routes
only the stereo-stripping metric-key callback to the current cache.

[Benchmark](../../data/tmp/makefast_eval_20261128/profile_identity.py) ·
[Worker profile](../../data/tmp/makefast_eval_20261128/key-worker.raw) ·
[Paired kept tape](../../data/tmp/makefast_eval_20261128/paired-warm.kept.parquet) ·
[Paired dropped tape](../../data/tmp/makefast_eval_20261128/paired-warm.dropped.parquet) ·
mlq 29444, 29447, 29450, 29454, 29464, 29471.

### 2026-11-28 — Bridge receipt

The library context now yields the adapter SHA-256, shared store generation,
delegated call count, hit and miss counts, and elapsed time across delegated
calls. Counts come from the actual lookup of distinct original spellings,
including cached empty keys. They classify what was present when the lookup ran.
Elapsed time includes the child process and Arrow transfer. The same receipt
can be inserted under `metric_key_bridge` in the assay's `scores.json`.

The receipt test confirms three misses on the first visit and three hits on the
second, including one invalid drawing. The unrelated scorer-key callback stays
with the original implementation. The 739-owner W1 C3 adoption read is mlq
29478. It launched against the original adapter and records its writer wall
time in the assay receipt.

The W1 adoption check binds the baseline and bridge to the same signed plan,
writer overlay and issuer. Compare the signed base and append slots and
issued lists as frames. Matching values in the same row order are the gate.
The verification reads at most two 390k-row slot tables at once. The
expected cost is under 20 CPU-s, no GPU-s and 0.9 GiB peak anonymous memory
against a 0.3 GiB minimum for the tables.

### 2026-11-28 — Full frozen W1 C3 replay

mlq 29478 completed the 739-owner signed assay against 29417. Both
replays bind the same plan, writer overlay, frozen issuer and writer inputs.
Assay wall fell from 955 to 472 s by the recorded scope timestamps.
Writer wall fell from 921.62 to 458.31 s, and slot identity from 423.74 to
31.99 s for 82,616 distinct key requests in the bridge arm. CPU fell from
2,770 to 1,065 s. Peak anonymous memory was 9.97 and 9.75 GiB respectively.

Both issued lists are byte-identical. Both 390,143-row slot tables agree
exactly in row order and every field other than F0. The F0 inputs in those
tables and the finite masks agree. Of 390,142 finite F0 values, 9,829
differ, with maximum absolute delta 3.81e-6 nat and P99 4.77e-7 nat.
The strict frame-equality adoption gate failed. This full run used the
original adapter. The updated receipt was separately exercised through the
proposed frozen launcher on three cold and repeated drawings.

[W1 verification](../../data/tmp/makefast_eval_20261128/w1-bridge-verification.json) ·
[F0 deltas](../../data/tmp/makefast_eval_20261128/w1-bridge-f0-delta.json) ·
[Receipt probe](../../data/tmp/makefast_eval_20261128/bridge-receipt-proposal/probe-receipt.json).
