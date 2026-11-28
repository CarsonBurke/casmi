---
date: 2026-11-28
line: kaggle
arm: active-v8-v7fix-slotfill-append
status: running
result: 'Frozen slot-fill append held H1 at .48523 on 154 owners. W1 disjoint C3 .59790→.59989, +.00198 [−.00587,+.01013] on 739 owners; C3 gain gate failed. NP500 relative guard pending.'
topics: kaggle-serving, writer, neural-ranker, eval-protocol
parent: 2026-11-28_kaggle_active-v8-v7fix-append.md
scratch: data/tmp/kaggle_v8_20261128/v7fix-slotfill-append
---

## 2026-11-28: active-v8-v7fix-slotfill-append (kaggle)

The lead authorized a parent-relative release gate for an
additive change to public .518 v7-fix. The earlier
no-provenance substitute passed the absolute guard but lost
W1, H1 and NP500. A capped-prior refit failed both its
absolute guard and held transfer. Those measurements used
different ranker recipes. Measure the released v7-fix
policy itself on the same acquisitions as each treatment.
The public result anchors the parent choice. It does not
measure the frozen parent's own permutation sensitivity.

Freeze the released 184-feature Stage-2 boosters, original
C2 checkpoint and 512 draws, interleave, A′, F0 and final
slot-fill coefficients. Issue clean Writer K16 separately.
Deduplicate against the full native pool and the original
C2 writes by exact metric key, preserving existing
drawings. Append the remaining keys as written hypotheses
at the input to the final slot refill. Assign each one a
unique release position below every original answer row.
The unchanged refill can move them into hypothesis slots,
while the incumbent's catalogue member slots stay fixed.

Read the appended drawings with native C2 for conditional
and formula-only likelihood, native A′ and native F0.
Use each drawing's issued formula and the same physical
acquisition bags. The new rows have no C2 sampled mass or
rank within C2's draw pool. Set those existing inputs null
and use the frozen design's existing missing-value behavior.
The design converts missing sampled-gap and log-rank values
to zero, the values a top C2 sample would receive. Novel
rows therefore have a different sampling-evidence pattern
from the C2 training rows. This is part of the treatment
to measure in the paired guard and held reads.
Do not change C2's draw list, counts or insert budget.
Recompute the frozen query-relative slot-fill design on the
union. This makes the treatment a new proposal source with
the old ranker and old native placements.

Measure both arms on 500 right and 500 official permutation
bags. Define the perm MRR@25 delta and the difference of
median per-query Spearman correlations on common finite
candidate keys in the parent's active shortlist support.
Hold that support fixed before comparing slot refill.
Use the same family bootstrap draws for parent and append.
The relative noise allowance is the upper half-width of
the parent-only 95% bootstrap interval for each statistic.
Require the paired delta's upper 95% endpoint to stay
within that allowance. Report support and usable owners
as well as each arm's native-support rho. No shared
treatment or calibration data may change the parent.

Require paired H1 and NP500 right lower 95% bounds ≥ −.01
and a positive paired W1 C3 lower bound. Freeze the same
published ranker and placement path across those reads.
H1 is the first transfer because its complete prewriter
pool and C2 likelihood tape already exist. The archived
writer did not finish, so produce the matched complete
baseline and share only its unchanged work with the append.
The .5272 H1 baseline from the earlier experiment is
prewriter. It is a source parity check for this test.
H2 stays sealed.

Use one GPU process with original H1 acquisition order.
The storage floor is one read of the 2.69M-row frozen pool
and one native C2 decode of 154 × 512 attempts. Reuse the
original shortlist evidence if all source identities and
row keys are verified. A′ and F0 read the native placement
rows and only the new exact spellings once. The observed
archived replay had finished 64 H1 decode queries at the
1,801 s end-to-end cap, after about 1,451 s of prewriter
work. Predict 600–1,250 wall-s for this writer-only pass,
including 200–550 active GPU-s and the complete held
writer baseline. Expect 7–12 GiB peak anonymous and
up to 15 GiB Torch reserve. Reserve four CPUs, 15 GiB host,
16 GiB device, and a 1,550 s lease. Prepare the already
bound H1 clean input in 8–35 CPU-s with four CPUs and
4 GiB host.

The lead authorized one private full-path dual-T4 rehearsal
up to 18,000 s after all relative and held gates clear.
It is benchmark-only and must never attach to a submission.
Compare its visible output to the same full-roster local
replay. The issuance-only benchmark remains separate.

First check the frozen slot refill on the archived 16-case
visible fixture. Reconstruct its pre-refill scores from the
retained raw slot table and the original answer rows. An
empty append must recover the archived final answer table
exactly. This is a deterministic parity check on retained
inputs, with no new model inference. Use two CPUs and a
2 GiB cap. Expect under 8 CPU-s.

CPU job 29217 reproduced all 254,203 archived native
answer rows, including the ordering and scores for 8,565
slot-refill rows across the 16 visible cases, bit for bit.
[Frozen refill parity](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/visible-slotfill-parity.json)

### Complete H1 transfer

Job 29219 completed the native writer path on all 154 H1
owners and 1,997 scans. The append retained 1,756 of 1,841
clean offers after checking C2 writes. C2 and A′ each
scored 1,751, and F0 scored all 1,756. The writer and
refill took 714 s on the RTX 5090. The pass through the
archived final answer reader finished at 797 s including
input validation. Peak anonymous memory was 8.05 GiB
and measured VRAM was 4.6 GiB.

Job 29221 paired the issued lists across 143 H1 families.
MRR@25 was .485231 in both arms. All 154 owners had the
same reciprocal rank, so the paired delta and CI were
.00000 [.00000,.00000]. The H1 lower bound clears −.01.
The issued SMILES lists changed for 112 owners, and one
had a different first answer. Clean spellings occupied
441 top-25 positions across 102 owners. Their presence
did not move an H1 truth at cutoff or above it.
[H1 manifest](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1/paired/manifest.json)
[H1 serving receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/h1/scores/manifest.json)

### Signed NP500 prewriter replay

Prepare an isolated reflink of the archived v7-fix
runtime and cache. Bind 500 right and 500 permuted bags
to the official NP500 raw scan order without truth
columns. The permutation maps to 376 distinct physical
right bags. Score stage 1, Forward, Omni and stage 2
once on the 500 right bags. Reuse those physical-bag
candidate blocks for the permuted owners, preserving
row order and recomputing the lane-wide shortlist lift
and Omni coverage. Run the native C2 writer independently
in each view to preserve its sequential draws.

The prewriter work floor is one full pass for the 500
physical source bags, up to 250,000 Stage-2 rows and
one read per candidate–scan pair. Reuse the pinned
database, entropy index and historical structure cache.
Budget 2,300–5,000 wall-s, 7,000–20,000 CPU-s and
800–2,200 active GPU-s for the prewriter. The estimate
scales the 154-owner H1 path by shortlist count and
the average 7.1 scans per NP500 right bag versus 13.0
on H1. Reserve four CPUs, 17 GiB host, 12 GiB device
and a 6,200 s lease. Prepare the isolated reflink in
under 12 CPU-s with 2 GiB host. The writer and paired
read will use the completed prewriter receipts.
[NP500 acquisition receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-blind/manifest.json)

Job 29223 stopped before inference because the asset
verifier expected the packaged cache lock to share an
inode with the isolated replay's lock. The archived seed
Parquet is immutable and stayed pinned. The replay needs
its own mutable lock. The verifier now checks both
properties. Job 29224 accepted the mounts and nominated
2,307,240 rows for all 500 right bags.

After the prewriter seals, plan one CPU projection to the
permuted owners and one whole-pool novelty filter per
lane. The projection reads each candidate block once
and writes the permuted blocks with their recalculated
native lift. Expect 25–150 CPU-s and under 9 GiB for
the projection. Reserve four CPUs and 11 GiB. For each
novelty filter, expect 100–450 CPU-s and up to 5 GiB,
with work bounded by the candidate formulas that can
alias a clean offer. Reserve four CPUs and 7 GiB.

Each blinded lane needs one native stock C2 invocation,
up to 250,000 shortlist likelihoods, 256,000 stock draws,
and one A′ and F0 read of the native hypotheses and the
new clean drawings. Both treatment lists share the native
work in that lane. The two lanes retain their own old
sequential draw streams. From the H1 model and CPU
coverage, expect 1,200–2,700 wall-s, 3,800–9,500 CPU-s
and 350–900 active GPU-s per lane. Reserve four CPUs,
15 GiB host, 9 GiB device and a 3,550 s lease per lane.
The paired read canonicalizes issued keys and shared
active keys once for the comparison. Expect 120–420 CPU-s,
up to 4 GiB and a four-CPU 6 GiB lease.

### W1 C3 transfer preparation

Use all 739 donor-disjoint C3 owners and their signed
W1 acquisition bags, with archived clean K16 proposals.
Bind the entire historical guided candidate pool and
Stage-1 ordering. Reproduce top-500 membership and the
released booster scores on the archived Stage-2 inputs
before applying v7-fix's shortlist lift. The complete
tail is needed to resolve novelty. This is the frozen
release ranker on archival W1 inputs. A fresh full live
W1 rerun would also reconstruct the input features.

Use one stock C2 invocation over this C3 roster, with
the same draw stream in both arms. The full 2,750-owner
board forecast needs acquisition and clean issuance
coverage beyond this signed cohort. Retain the empty
historical bag if it belongs to the evaluated cohort.

The preparation floor is a scan of candidate and
score tapes, one join on the ranked coordinates, and
metric keys only where a clean offer can overlap the
full native pool. Read each column once where possible.
Expect 80–250 CPU-s, 30–110 wall-s and up to 10 GiB
for one C3 shard. Reserve four CPUs and 12 GiB.

Job 29225 stopped at the roster assertion. The missing
archive owner, qid 910, is C2. All 739 C3 owners have
native rows. Job 29226 then sealed 1,808 scans,
10,948,659 native candidate rows and 369,149 exact
Stage-2 rows. Of 11,805 clean offers, 1,708 matched
the native shortlist and another 368 matched its tail.
The writer will see 9,729 remaining offers before C2
deduplication. Preparation consumed 299 CPU-s.
[W1 C3 input receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/w1-c3/plan.json)

For scoring, keep all C3 queries in one writer invocation.
The floor is one pass over the native ranking, 378,368
stock C2 draws, and one native reader pass for each
retained drawing. One frozen overlay issuance pass per
arm replaces the redundant writer-source issuance used
in the H1 harness. The C3 slate has 4.8 times H1's
owner count but fewer scans. Estimate 1,800–3,200 wall-s,
6,000–12,000 CPU-s, and 550–1,350 active GPU-s. Reserve
four CPUs, 17 GiB host, 8 GiB device and a 4,200 s lease.
Use a separate reflink of the H1 frozen runtime and caches.

Job 29229 stopped at CLI path validation before inference.
Convert CLI values to paths before checking the seal.
Job 29230 then started the frozen writer on the same input.
The paired W1 read will canonicalize the union of the two
issued top-25 lists once, using the physical replay cache.
The work floor is the two list reads and one lookup per
distinct spelling. Expect 30–200 CPU-s and at most 2 GiB.
Reserve four CPUs and 4 GiB.

### Blind NP500 prewriter result

The blind NP500 prewriter completed all four stages in
5,215 s on the RTX 5090. Stage 1 took 2,986 s and guided
ranking finished at 4,658 s. Stage 2 took 556 s and
retained 249,305 candidates across 500 owners. Forward
took 293 s. Omni left 96 candidates unscored and read
every owner. Peak anonymous memory was 12.5 GiB and
VRAM reached 15.2 GiB, exceeding the 12 GiB declaration.
CPU job 29248 projected the sealed full candidate blocks
to the 500 official permuted owners in 2 s, using
2.73 GiB anonymous memory. The right and permutation
lanes both passed the native Omni coverage checks.
[Right prewriter receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-ranked-right/manifest.json)
[Permutation prewriter receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-ranked-perm/manifest.json)

The blind whole-pool filter retained 6,574 right offers
and 6,636 permutation offers before C2 deduplication.
Preparation consumed 378 and 101 CPU-s respectively.
Writer jobs 29254 and 29323 score the two views in
independent processes. The measured right C2 dedup had
4.62 GiB anonymous memory with four CPU workers busy.
That left room to admit the permutation view while
right dedup ran. Both use the same frozen source and
the isolated, lock-protected structure caches.
[Right writer inputs](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-right/plan.json)
[Permutation writer inputs](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-perm/plan.json)

The right writer passed the initial wall-time estimate
during exact-key chemistry. The scorer reached the final
answer reader with complete paired answer tables at
about 2,830 s. The reader had 81 of 98 base key batches
remaining at roughly 6 s per recent batch. Allow for that
tail, the append's additional keys, and the output seal by
extending job 29254's local lease from 3,550 to 3,900 s.
The job's output contract and compute inputs are identical.

Both native writer views decoded and issued all 500
owners. The right and permutation arms retained 6,053
and 6,082 clean hypotheses after C2 deduplication.
C2 and A′ read 6,045 and 6,072 respectively, and F0 read
all of them. Through frozen answer issuance, the runs
took 3,566 s and 2,614 s, with 12,326 and 8,709 CPU-s
and 8.16 and 8.31 GiB peak anonymous memory. The
permutation answer reader reused keys from the right
view in the shared structure cache. The timings include
that cache ordering and overlapping execution.
[Right score receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-right/scores/scores.json)
[Permutation score receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/np500-perm/scores/scores.json)

### Full W1 forecast acquisition binding

Project only query IDs, bag IDs and ordered scan indices
from the 2,750-row W1 registry. The lists matched all
6,759 scan assignments in the independent archived
acquisition binding. The W1 C3 replay is an archived-input
transfer result. The full forecast needs fresh clean issue
on the complete deployment-sized lanes because the
Writer stream advances across queries. For a fresh native
prewriter read, mask all W1 held scans and their acquisition
copies in both library lookup paths. W1 spectra address the
training corpus by row index. An unmasked library could
give a query its own spectrum as a donor.
[Full W1 acquisition receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/w1-full-acquisition/manifest.json)

### W1 C3 frozen placement result

Job 29230 scored the complete 739-owner archived C3
roster in one stock C2 invocation, with no coverage
fallback. Of 9,729 whole-pool-novel offers, 8,039
survived native C2 deduplication. C2 and A′ each scored
8,021, and F0 scored all 8,039. The paired writer and
refill took 1,358 s before frozen Stage-2 answer
issuance. Measured peak anonymous memory was 9.8 GiB.

Job 29231 paired the issued lists across 677 families.
MRR@25 rose from .59790 to .59989, a paired effect
of +.00198 [−.00587,+.01013]. It missed the positive
lower-bound gate. The append put 20 new truth keys
into the final lists. The proposal contribution was
+.01144, and shared-key ordering contributed −.00946.
Shared ranks improved on one owner and fell on 58.
Top-25 truth coverage went from 606 to 620, and
top-1 hits went from 359 to 357. The native hypotheses
can move when the same relative scorer sees more
drawings. The extra reach in this run largely went
into replacing or demoting other useful hypotheses.

This result conditions on the archived W1 guided pool
and released Stage-2 booster. It does not use H2 or
extrapolate the 739 C3 results to the 2,750-owner
forecast. The full-release T4 and submission gates
remain closed. The independently requested blind
NP500 relative guard is still running.
[W1 paired result](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/w1-c3/paired/manifest.json)
[W1 serving receipt](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/w1-c3/shard-000/scores/manifest.json)

As a post hoc sensitivity, renormalize the frozen chemistry
weights within this measured C3 cohort. The host-median
weights retain 400 owners in 380 families and give
−.00736 [−.03289,+.00960]. The visible-placeholder
weights retain 394 owners and give −.00239
[−.02066,+.01190]. On the host-median weights, the
proposal contribution is +.00897 and shared ordering
is −.01633. These estimates condition on C3 and its
observed support.
[Conditional chemistry diagnostic](../../data/tmp/kaggle_v8_20261128/v7fix-slotfill-append/w1-c3/conditional-c3-chemistry.json)

### Revised pooled catalogue and W1 issued-class read

The lead now asks for the 654-query paired H1 plus blind NP500
right read, with pooled point delta at least −.005 and pooled
95% lower bound at least −.01, alongside the parent-relative
SwapGuard. Use the frozen final slot-fill arm and its paired H1
tape. The earlier H1 −.00686 result belongs to the Stage-2-only
append, which uses a different placement seam. Resample families
within panels, preserving the 154:500 owner weights.

Issue both lists for every owner in the signed 1,713-query
W1 donor-disjoint archive. Use ordered shards of up to 400
owners. Native C2 initializes its stock draw stream separately
in each shard, shared by the parent and append. Retain the one
missing archive owner as a miss in both arms. Report MRR@25 by
class from the issued answers. This uses the signed archival
native input geometry and clean offer tape.

The prep floor is the complete native ranking scan and one
exact novelty join per shard. The C3 prep used about 300 CPU-s
for 10.95M rows. Allow 650–1,100 CPU-s overall and under 12 GiB
peak anonymous memory with four CPUs. Use a 600 s prep lease.
Each of the first four scorer shards uses one stock C2 decode
over 400 × 512 draws and reads stock and retained clean
hypotheses with the same native readers. Reserve 17 GiB host
and 8 GiB device per shard. Based on the archived C3 replay,
allow 1,000–2,500 wall-s per 400-owner shard and a 3,300 s
lease. For the final shorter shard, allow 400–1,150 wall-s
and a 1,700 s lease with the same memory cap.

The previously sealed final-slot C3 lists already answer the
issued C3 comparison. Cancel the all-class preparation before
execution and reuse its C3 receipt. The revised preparation
covers 974 C1/C2 owners, with 973 physical scores and the
same known zero pair. The C1/C2 shards contain up to 400
owners. Preserve each shard's native order in both arms.
The C3 read has its own stock draw stream. Expect 350–850
CPU-s for preparation under the same memory and wall caps.
The writer needs two full 400-owner lanes and a 173-owner
lane with a 2,150 s lease. This reports paired class
performance on the signed held archive.
