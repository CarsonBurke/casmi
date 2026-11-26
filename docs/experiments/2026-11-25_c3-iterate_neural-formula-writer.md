---
date: 2026-11-25
line: c3-iterate
arm: neural-formula-writer
status: completed
result: "Fitted-K5 writer yields 5 and 27 new Top-25 keys over direct on full z_np and z_other, zero drops. Equal-budget precursor comparison adds only one net key across both pools and misses the three-key gate."
topics: formula-adduct, writer, c3-absent-truth, eval-protocol
code: scripts/editsearch/c3_neural_writer.py
scratch: data/tmp/c3_neural_portfolio_20261125
---

## 2026-11-25 · Equal-budget blind writer formula conditioning

The [blind retrieval slate](2026-11-25_c3-iterate_neural-formula-catalogue.md)
fixes the fitted formula producer across both clean-z pools. The
[matched rounds](2026-11-25_c3-iterate_matched-rounds.md) use the correct
corpus formula in the prompt. Their reach estimates conversion with a correct
formula supplied. Compare 250 actual draws per issued query against 250
under the precursor-only formula. Give each of five formula ranks 50 draws,
round-robin any spare quanta among shorter menus, and share identical
formula draws between arms. Keep missing menus and unreadable queries in
the full denominator. Record all requested draws, including failures.
Use the same V3 copy-closed measured donor slots and peak vectors in both
arms, with no catalogue or issued C3 structures in measured context.
Recompute candidate-conditioned subformula, residual and isotope evidence
with the writer's native lossless annotator for each requested formula.

First seal CPU prompt input, even while the writer is queued. One exact
annotation per distinct query and formula is the floor. Expect 3,500–4,400
annotations, 15–90 CPU-s including cold kernel load (floor 6 CPU-s on the
existing cached acquisition rows), and 0.8–1.5 GiB anonymous memory (floor
0.52 GiB) with four CPUs and 2.8 GiB reserved. Save one annotation per
unique prompt, keeping contact geometry shared at decode between the arms.

For GPU scoring, require the writer's fully admitted 12k release and
identical V3 copy proof. Batch six distinct formula prompts at width 50,
with compact cross-attention KV and one fixed decoder CUDA graph shape.
Approximately 320,000 possible draws bound token work to 51.52 million
positions. Expect 52–210 useful GPU-s and 3–5.8 GiB peak VRAM from the
earlier width-256 single-bag read. The resource floor is measured token
throughput times the actual generated positions plus one encoder read per
prompt. Predict the shared prompts remove at least 20,000 duplicate
draws and device busy at steady state reaches 80%. Budget graph capture
separately and require the real-path profile before enabling a serve
policy. Count raw unique exact keys, hits outside the frozen direct
mass-window union, and captures on queries where the old formula was
wrong. Append up to 24 writer nominees to an identical K104 direct
prefix in both arms, then run the same comparative scorer on each
complete bag. Predict +3 to +12 exact raw keys over precursor-only
conditioning. Require at least +3 exact top-25 keys after the common
verifier to claim positive structure conversion.


### 2026-11-25 · Prompt tape and dependent launch

CPU 26313 completed the annotation and copy-closed context pack in
9.51 scoped CPU-s and .83 GiB peak anonymous. The sealed schedule has
3,816 distinct prompts and 330,800 attempts, of which 28,200 serve
both arms. The two arms can each issue on 700 of the same bags
(185 z_np and 515 z_other). An additional 36 bags have a fitted menu
and lack a precursor-only formula. Report both the full intervention
and the 700-bag paired intersection. The 133 MB lossless prompt pack
uses a shared decode shape of 300 concurrent samples.
[Prompt receipt](../../data/tmp/c3_neural_portfolio_20261125/prompts/prompts.json).

The release-triggered runner waits without a compute lease until job
25966 succeeds and the writer owner signs the release. It verifies the
identical V3 closure in the admitted fit and measured context before
loading any writer weights. Reserve 4.3 GiB host and 7.25 GiB VRAM for
the 13-minute decode bound. CPU certification has up to 330,800
attempts and one chemistry check per distinct spelling and formula
request. Forecast 120–550 CPU-s (floor 80) and 1.1–2.2 GiB anonymous
(floor .8), with four CPUs, 3.5 GiB cap and six-minute limit. The late
raw read needs one pass over the two ledgers, 5–30 CPU-s (floor 3),
less than 1.2 GiB anon and four CPUs at 2.4 GiB cap.

The user service `c3-neural-writer-after-25966.service` is active with
snapshot `b7af46797d02`. It dispatches the matched raw conversion read.
The native scorer accepts its exact mixed candidate ledger once the
writer output is available.

### 2026-11-25 · Signed 12,000-step release admitted

Writer job 25966 completed and the producer selected its step-12,000
checkpoint. CPU 26383 admitted the signed release. The existing
controller launched GPU 26384 on the unchanged 3,816 prompt and 330,800
attempt schedule. The raw draw verdict remains pending.
[Writer release](../../data/tmp/writer_analog_20261124/runs/analog_v2_clean/writer_release.json).

GPU 26384 is still issuing kernels near its declared wall cap. Three
per-process samples report 29% SM activity and 1.94 GiB resident VRAM
while the host runs another GPU lease. The decoder seals the entire
tape atomically and cannot restart from a partial in-memory result.
Extend this in-flight attempt once to 18 leased minutes to preserve
the samples already computed. Keep its prompt, RNG, attempts and
reservations fixed. Measure runtime and busy separately at completion.

### 2026-11-25 · Timeout and checkpointed retry prediction

GPU 26384 was terminated at 1,080 leased seconds. Its process
entered graph capture after about 22 seconds and was still issuing
kernels near the cap. Peak was 2.0 GiB VRAM and 2.4 GB anonymous host
memory. No partial draw artifact was available, so this attempt
establishes neither reach nor the original busy prediction.

Keep the canonical ordered 637 prompt waves and 1,105 padded decoder
rounds. Preserve each wave's exact RNG seed, tail padding, repeats,
sample width, GPU model, checkpoint, and attention implementation.
Seal complete runs of at most 40 padded rounds, then pass at most
five blocks to one GPU job, about six leases in total. Resume only
missing blocks after validating their source and array digests. Each
checkpoint uses one pass over its newly produced samples. CPU
assembly will reject gaps, overlap, changed schedules or payloads
before publishing the canonical tape. Predict identical planned
coverage and retained completed blocks under interruption. No
sample from another formula or release can fill a slot.

The useful work floor is still 1,105 rounds, each of up to seven
23-token replays, plus one writer encoding per wave. Forecast
200–520 leased seconds for up to 200 rounds including 15–35 seconds
of packed I/O and initial capture on a warm cache; reserve a
10-minute cap, 3,200 MiB host and 2.5 GiB VRAM from the measured
peaks. The first lease measures block cadence on the actual held
schedule. Report observed process busy independently. CPU assembly
requires one sequential pass through approximately 55 MB of draws,
forecast 1–5 CPU-s (floor .4), under .5 GiB anon (floor .055), and
runs at 1,500 MiB cap during a 75-second lease. Keep the previous
paired prediction and read criteria unchanged.

### 2026-11-25 · Q64 full attempt and exact tail continuation

After Q64 qualification, GPU 26467 used the frozen
`f042154ec833` snapshot and the same signed 12k release,
geometry and matched 330,800-attempt budget. The full job
hit its five-minute shared-lease cap. It sealed blocks 0
and 1, covering quanta [0, 5,100) and 255,000 attempts.
Its 300.2 s lease had 42.2% process activity, 10.17 GiB
process VRAM, 2.20 GiB peak anonymous and 306.0 CPU-s.
Contemporaneous process samples showed other leases using
the card. The 159.38 s profile projection did not transfer
to the contended full lease.

Resume only block 2 under the same snapshot and profile.
It covers the remaining 1,516 quanta, 75,800 attempts
in 24 single-repeat waves. Do not reissue the first two
blocks or change their RNG draws. The warm measured floor
for 24 waves is about 25 GPU-s. Forecast 36–115 leased
seconds including graph capture and shared-card variation,
with 3 minutes, 12.75 GiB VRAM and 3,400 MiB host. CPU
assembly and the held read keep their registered limits
and run only after the complete tape is sealed.

GPU 26492 is the tail lease. Both preceding block receipts
and the 42 MB of stored arrays passed digest and span
checks before submission.

### 2026-11-25 · Complete tape and certification budget correction

GPU 26492 verified both prior checkpoint digests and sealed
the remaining 75,800 attempts in 111 lease-s at about
10.2 GiB process VRAM and .31 process activity. The two GPU
leases totaled about 411 s under contention. CPU 26494
combined all three exact spans into the complete signed
330,800-attempt tape. Assembly used six lease-s and .63 GB
peak anonymous.

CPU certification 26495 is still computing exact metric keys
in all four workers near its original six-minute cap. The
earlier estimate undercounted tautomer enumeration in
`classify_smiles`. The guarded round-one comparison needed
298 lease-s to certify 51,968 z_np attempts at the same
concurrency. Roughly scaling that observed read puts an upper
planning estimate near 32 CPU-worker wall minutes for the
larger mixed cohort, with a lower per-draw cost expected
from z_other. Budget 10–28 leased minutes and extend this
in-flight CPU read once to 32 minutes. Keep the existing
memory cap and CPU grant. This preserves completed
certification work with identical inputs and labelling.
[Complete tape receipt](../../data/tmp/c3_neural_portfolio_20261125/tape/draws.json).

### 2026-11-25 · Exact raw and nomination conversion

CPU 26495 certified the complete tape in 738 lease-s with
3.22 GB peak anonymous. Its two arms contain 359,000 ledger
attempt rows, including the 28,200 common attempts copied
into both arms, and 33,924 distinct query/arm nominations.
A token-only audit of the issued GPU tape found 329,537
finite, complete eligible prefixes and 303,976 globally
distinct formula and token-prefix combinations. The
within-request caches already cover nearly all duplicate
spellings (.05% further global savings). Exact chemistry
for distinct proposed spellings is the main CPU cost.

CPU 26523 opened the held labels after the candidate ledger
was sealed. Every count below is exact metric-key and formula
agreement on a query. Outside-direct counts exclude keys
found by any frozen direct lane. The equal-budget overlap is
185 z_np and 515 z_other queries.

| Panel | Raw fitted / precursor | Outside-direct raw fitted / precursor | Outside-direct nominated fitted / precursor |
| --- | ---: | ---: | ---: |
| z_np paired | 7 / 6 | 5 / 5 | 5 / 4 |
| z_other paired | 44 / 41 | 44 / 41 | 27 / 27 |
| z_np full | 8 / 6 | 6 / 5 | 5 / 4 |
| z_other full | 44 / 41 | 44 / 41 | 27 / 27 |

On paired z_other, fitted raw gains and losses were 23 and 20.
Twenty-three fitted novel captures occur on queries whose
precursor-only formula was wrong. On paired z_np one novel
capture occurs on such a query. The bound nomination budget
absorbs the net z_other raw lift. The primary Top-25 gate is
still pending the common mixed-slate verifier.
[Writer ledger](../../data/tmp/c3_neural_portfolio_20261125/writer/ledger.json)
· [Paired raw read](../../data/tmp/c3_neural_portfolio_20261125/writer-read/read.json).

### 2026-11-25 · Writer conversion endpoint

The [common mixed verifier](2026-11-25_c3-iterate_neural-formula-scorer.md)
placed all 32 new fitted-K5 writer nominees in Top-25,
with zero drops versus direct. Relative to matched precursor
decoding, fitted-K5 adds one net exact z_np hit and no net
z_other hit, below the preregistered three-hit threshold.
The remaining losses are upstream of comparative ranking,
from generation and the fixed nomination limit.
