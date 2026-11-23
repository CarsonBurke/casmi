---
date: 2026-11-20
line: bench
arm: full-peak-enveda-leave-series-out-development
status: unknown
result: unknown
parent: One native frozen F execution path
---
### Full-peak Enveda leave-series-out development (2026-11-20)

**Selection prediction.** Freeze an outcome-blind Enveda-180 catalogue
panel with native eV support and one owner per held Murcko series and
formula. Retain the original competition-release peaks. Use deposited
adducts and all eligible acquisitions, preferring a panel near 79%
protonated scans and median about 230 peaks. Use the existing
structure-derived NP score where available to characterize or
enrich chemistry independently of catalogue annotations. Expect
enough distinct eligible scaffolds for at least 1,800 families and
an ideal MDE about .02 with paired SD at most .30. Export owner
membership and the key/formula/series vetoes before incumbent scoring.

The census and exclusion build need only the narrow corpus/release
metadata, existing scaffold and NP annotation stores, and registered
copy and catalogue witness arrays. Predict 3–15 CPU-s, <.75 GiB peak
anon, zero GPU before sparse/processed-copy follow-up. The minimum
is one pass over these IDs and the few selection columns.

**Freeze.** Ordinary owner-hash sampling oversampled broad scaffolds.
It selected 32,864 measured series members and their 12,035 formulas.
Ordering by scaffold hash first limits that size bias. The resulting
freeze has 2,000 exact cyclic Murcko scaffolds and query formulas,
8,434 native timsTOF scans, 79.002% protonated and a median 238
declared release peaks. Expanding the 2,000 measured series to all
member formulas vetoes 118,309 corpus keys and 559,857 of the
1,863,357 c2 fit scans. The selected catalogue representatives carry
zero NP annotations. This is a synthetic chemistry slice.
Archive count and exclusion build used 3.17 CPU-s and .845 GiB
peak anon, above the .75 GiB forecast. The temporary full
acquisition metadata join and file-array imports dominate the build.
[Exact exclusion manifest](data/bench/enveda-series/v1/manifest.json)

**Input and copy audit prediction.** Project the 8,434 exact source
ordinals to confirm full release peaks. Close same-count sparse
copies by reading the existing pair ledger at n≥1 and verify query
and scan parity. Use shared structural NP score for the selected
truth spellings if absent. Expect few positive NP-score owners.
Estimate 5–25 CPU-s, zero GPU, <1 GiB anon. Minimum is one selected
raw parquet projection (about 45 MiB retained ragged peaks), one
sparse-component pass over saved edges, and missing NP scores for
at most 2,000 structures. The ranker stays out of this read.

**Input and copy result.** Read all 2,869,550 deposited peaks and
validated every peak count. All 2,000 bags and 8,434 spectra convert
through the serving importer. Reading the saved ledger at n≥1 adds
607 reference veto rows. RDKit NP score is above zero on 16/2,000
owners, with median −1.602. Selection used acquisition and hash
metadata. The synthetic cohort alone has little natural-product
support. The build took 19.16 CPU-s and 2.12 GiB peak anon, exceeding
the predicted peak. Replace the eager nested parquet projection with
the existing bounded physical-row reader. Predict byte parity for
the blind file, 10–26 CPU-s, <1 GiB peak anon and zero GPU for that
path with the NP value cache warm.

**Standalone prior prediction.** Score the complete truth-formula
IsomerStore windows with PubChem popularity and with NP-membership
priority added, collapsing each metric identity at its best drawing.
There are 5,367,968 drawings and 5,355,519 identities, with median
1,409.5 identities per query. Expect weak catalogue prior RR given
the synthetic-cohort selection and no NP-annotated representatives.
This is a conditional roster diagnostic. Run no learned scorer and
no retrieval with the known answer inserted. The minimum is one
narrow DB feature projection and one pass over the existing identity
ordinals, followed by paired RR. Estimate 8–25 CPU-s, <1 GiB anon,
zero GPU, with the guarded novelty/weight read priced separately.

**Processed copy prediction.** Audit all 8,438 served reference
acquisitions of the frozen owners, including the four outside their
query bags, against references retained by the sparse copy guard.
There are 82,228,863 same-mode comparisons in the ±1.5 Da precursor
index. Look for containment of the entire smaller list at ≥8 peaks
within 1 mDa, with paired intensity cosine ≥.99 as in the registered
processed-copy audit. Expect zero or few cross-label witnesses.
Use the mmap peak store and indexed streaming with four Numba workers.
The minimum is a single metadata/index pass and a few comparisons
per precursor-window member, with exact peak work only for surviving
pairs. Predict 15–90 CPU-s and <.35 GiB peak anon, zero GPU.

**Chemistry-control census prediction.** Find natural-product-like
measured owners by structural NP score or COCONUT/LOTUS annotation,
then require an exact catalogue witness, a retained intact high-res
acquisition and disjoint development formulas and scaffolds. Prefer
timsTOF and QTOF from the eligible records. Expect little new native
timsTOF natural-product support after the old panel embargo. Measure
formula and scaffold counts before choosing the number of bags. The
minimum is a narrow metadata and ordinal projection. Predict 2–8
CPU-s, <.75 GiB peak anon and zero GPU, without model or prior scoring.

The initial chemistry census found 24 timsTOF, 7,972 QTOF,
4,005 Orbitrap and 91 ion-trap FT owners after the embargo. Every
eligible positive was already NP-annotated. This would preserve the
truth-membership shortcut on an unrestricted roster. Freeze by
positive RDKit NP score independently of annotation. Compute missing
values once for measured catalogue owners eligible on the acquisition
criteria, then choose up to 2,000 cyclic scaffold/formula groups
with timsTOF first and QTOF second. Report catalogue membership as
an outcome and retain its unannotated stratum. The source-independent
screen includes the synthetic acquisition population as eligible.
Expect 70–220 CPU-s, <2.1 GiB anon with four workers, zero GPU. The
minimum is one cached literal lookup and NP scoring only of missing
eligible structures.

**Chemistry guard and read.** Hold all measured members of each
selected NP scaffold and all owners with a selected query formula.
Applying the extra formula veto to every non-target scaffold member
would remove 932,307 of 1,863,357 c2 training scans jointly with the
Enveda arm. Keep that count as collateral evidence. The selected
targets, their formulas and scaffold siblings remain excluded under
the narrower measured guard. Run the same full same-formula static
prior RR and the same lossless release-input binding. Expect higher
prior RR for NP-annotated truths, wider formula windows, and a
nontrivial unannotated stratum. Predict 10–45 CPU-s per projection
including list decoding, <1.5 GiB anon and zero GPU. No candidate
feature examples or rosters are selected by the prior result.

**Bulk shared metric keys.** Prepare the full archived C2 W1-formula
physical rows, exact literal-cache hits and sparse catalogue keys.
One narrow pool/cache projection and exact sparse heap projection are
the preparation minimum, about 30–70 CPU-s and ~1 GiB anon including
DuckDB buffers. Predict 60–150 CPU-s, 1.2–2 GiB peak anon and no GPU.
Price the fill from the resulting missing count at 51.61 CPU-s per
7,930 stock jemalloc keys. At 8.29M misses the service floor is
14.99 CPU-h. Predict 15–17 CPU-h end to end, .8–1.1 GiB peak anon,
8 dynamic workers and 32 rows per task inside 65,536-row commits.
Project sorted physical row IDs and exact keys after fill. Predict
60–150 CPU-s and 1.2–2 GiB anon for the projection. All scratch
and spill live under the experiment's data directory.

Exact preparation found 12,108,031 physical rows and 10,488,310
distinct literal drawings. There were 2,204,744 literal hits and
97,530 existing sparse keys, leaving 8,186,036 misses. Preparation
used 71.39 CPU-s, .894 GiB peak anon, and 4.02 GiB process RSS
including file mappings. The exact key service floor is 14.80
CPU-h. Budget 10,000 wall-s for the measured 8-worker rate plus
signing and variance. Run the stock jemalloc fill in a bounded
low-priority CPU scope so it reserves no managed GPU lease.
[Exact worklist receipt](data/tmp/bench_20261120/key_fill/plan/binding.json)

**Weight and novelty prediction.** Reuse the exact r2/2048 anchor
fingerprints to measure distances to retained measured wpack2 owners
and masked serving-library owners. Freeze the published obscurity
weights from the latter and static truth popularity. Collapse
held–held ≥.9 analog neighbours into uncertainty clusters. Expect
unequal effective sample sizes across arms, especially within the
annotated NP stratum. Minimum is one projected index pass and
bounded exact packed-bit comparisons against surviving distinct
owners. Predict 25–120 CPU-s with four threads, <.75 GiB anon and
zero GPU. Report ideal and weight/cluster-adjusted paired MDE at
assumed SD .25–.30 before any model result.

**Combined training veto.** Lead chose key, scaffold and
reference-scan exclusions across both arms without a formula veto.
Recompute directly from selected scaffolds, corpus identities and
the n≥1 copy components. Report exact c2 measured collateral and
the ten largest direct scaffold contributions. The minimum is one
manifest and ordinal join plus the saved edge closure. Predict
2–8 CPU-s, <.65 GiB anon and zero GPU. Closed processed-copy
witnesses from the earlier guard remain applicable. Re-audit the
additional retained reference records separately if needed.

**Guard result and revision.** Exact core overlap plus copy exclusions
removed 239,449 of 1,863,357 c2 measured scans. Benzene alone removed
58,661, or 24.5% of the veto and 3.15% of the training pool. Keep
both panel rosters frozen. Replace broad core membership with exact
Morgan r2/2048 bit Tanimoto ≥.70 to any held truth across both arms.
Add a held scaffold only when it has at least two rings, at most 50
measured keys, and covers a measured key missed by the similarity
rule. Include the known reference-scan copy and processed witnesses.
Report constructor counts and exact before/after nearest-neighbour
distances. Compute the informative before distance with exact held
truth keys removed and report raw direct exposure separately.

Do this on the existing 274,194 corpus anchor fingerprints and
4,000 targets, without fitting or rescoring. The guard's central
work is a bounded-popcount check over at most 1.097B owner–target
pairs. The two nearest-neighbour profiles can reuse the same input
arrays. Predict 90–300 CPU-s, four workers, <1 GiB anon and zero GPU.
Expect post-veto similarity strictly below .70 and a sharper
reduction in collateral from generic cores.

**Revised reference audit.** The v2 guard leaves 1,660,614
eligible reference rows. Re-run the same processed-copy rule on
149,957,918 Enveda and 185,593,888 NP precursor-window pairs
sequentially. Minimum is the indexed metadata pass and 335,551,806
filter decisions, with early peak rejections. Predict 45–95 and
55–120 CPU-s, respectively, <.35 GiB anon each, four workers,
zero GPU. Expect few new Enveda matches and more opportunities
in the QTOF public-library portion. Use signed additive vetoes.

**Roster binding.** Export each fixed full catalogue window as
a half-open range of existing isomer-store row ordinals. Retain
physical and metric-identity extents, signed catalogue generation,
and the blind-input/key mapping. The minimum is 4,000 indexed
formula lookups. Predict <3 CPU-s, <.35 GiB anon and zero GPU.
Range output holds no copied graphs, peaks or score arrays.

**Historical full-roster pack.** Once the 125 cache-fill waves
finish, project the exact physical row/key sidecar and build the
separate archive pack from it. Approximately 266 MB of new
candidate arrays are required. The key sidecar and raw spectra
are hard links. The 1/256 literal-hash probe found 17,331
catalogue graph pointers, 2,613 additional canonical pointers
and 21,128 usable legacy graph records for every remaining
sampled drawing. Predict 100–280 CPU-s and 1.4–2.2 GiB peak anon
for packing, zero GPU. The measured pointer-only floor scaled
from the archived lookup is about 100 CPU-s. Scope all three
jobs separately. Preserve the already issued .510 benchmark.

**Incumbent replay price.** Count exact W1 catalogue mass-window
rows and row–scan requests on both panels from their blinded serving
inputs, without materializing the pool. Count the shortlist upper
bound and the extra full-formula forward and c2 requests. Expect
over 100M base candidate–scan pairs across both arms, with writer
generation and ranker inputs extra. The CPU minimum is a single
narrow mass-column projection and vector binary searches. Predict
4–20 CPU-s, <.4 GiB anon and zero GPU. Production `.510`-equivalent
ranking is approved for up to 60 leased GPU-min, in slices at most
15 minutes. Price from real stage evidence before exceeding that
limit, with the Enveda arm first.

The blind catalogue projection found 79,795,316 Enveda and
70,196,464 NP catalogue–scan pairs before edits. The complete
shortlists request at most 11,936,500 candidate–scan pairs.
Full-formula windows request 36,520,497 pairs before reuse.
The two shortlist writer policies request 2,048,000 trajectories.
Scaling verified native stage rates prices both shortlist chains
at about 105–180 GPU-min. The lead approved 180 GPU-min total,
15-minute maximum slices, Enveda first and no full-formula F.
[Blind cardinalities](data/tmp/bench_20261120/incumbent_price/report.json)

For the first 128 Enveda bags, prepare release-native masses,
reference-masked catalogue candidates and base edits before leasing.
Warm only requested rows in the registered inverse stores. Estimate
2–6 CPU-min, 1–3 GiB scoped anon, eight workers, zero GPU. The
minimum is one projected DB search, one native product enumeration
and missing-only inverse store entries. Next price inverse from
the actual candidate–scan count at 6–9 µs/pair plus the archived
startup variance. Compare archived step rates within each phase.

**Physical-role correction.** The earlier c2 collateral and
measured novelty summaries joined writer-pack `spec_id` to a
column with the same name that held a release ID. The writer
pack uses physical corpus ordinals. The guard tables and
serving copy witnesses already included those ordinals and
remain bound. Re-audit the stored masks and historical role-1
ownership, plus nearest Morgan similarity before and after,
using the registered ordinal mapping. Predict 55–105 CPU-s,
<.75 GiB anon, four threads, zero GPU. Reuse the existing
fingerprints and compare only surviving distinct owners.

**Masked native analogues.** The frozen released corpus prefix
matches the serving metadata and peak payload. The signed
reference input removes 253,499 of 2,184,776 released rows before
retrieval and top-k analogues and takes 12.37 CPU-s to bind.
Reuse the existing entropy index for all 8,434 Enveda acquisitions
in one pass. Its per-query search, pre-top-k row veto and CPU
table emission are the minimum. Forecast 450–1,050 CPU-s, ≤8 workers,
<1.5 GiB anon excluding memory-mapped index pages and zero GPU.
Consume the same signed analogue table from every Enveda tranche.

The completed analogue scan supplies 50,000 retained `(qid, mol_id)`
hits on all 2,000 Enveda bags, with no vetoed reference row. It
used 2,120.84 CPU-s, 396 wall-s and .904 GiB peak anon. The
scan-only extrapolation missed the upper CPU forecast by about
2× because the positive Enveda acquisitions are much denser
than the archived comparison. Profile by query peak workload
before widening the pilot. [Signed analogue data](data/tmp/bench_20261120/incumbent/enveda-series/analog-hits/manifest.json)

The first 128 Enveda bags produced 1,608,519 physical candidates,
1,581,519 distinct spellings and 6,982,401 candidate–scan pairs.
Preparation and cache warming used 489.11 CPU-s and 3.92 GiB
peak anon, above forecast. A random hash-cache lookup during
the tail incurred over 25 GB of actual file reads across the
CPU process. Bind candidate-order cache ordinals outside the
lease using sorted hash searches, and consume those exact
ordinals during inverse scoring. Project 20–90 CPU-s for the
already warm binding, <1.5 GiB anon, zero GPU. The first
production inverse slice has a 159-s cap from the exact
pair count, fixed startup and variance.

The sorted cache binding resolved all 1.61M row pointers in
16.32 CPU-s and 1.40 GiB anon. First GPU job 22261 timed out
after 160.73 leased seconds before completing a block. Its
compiler cache was empty and the log ended at a Triton
startup warning. The first run could not separate startup
compilation from batch preparation. Reuse the
archived native compiler products in an isolated writable cache,
limit concurrent compiler workers, and time host receipt and
CUDA completion for each block. Predict 90–200 leased seconds
for the same full tranche, including archived block overhead
at the lower acquisitions per candidate. Cap at 220 seconds
and stop on a repeated cold-block failure.

Warmed job 22264 used another 220.71 GPU-s and reached 98 of
200 blocks. The first took 27.71 s for host input and 12.62 s
for device work and compilation. Ready blocks of about 35k
pairs then took .27–.35 s, near the archived rate. Producer
waits reached 2.56 s in the logged sample, followed by a
stall after block 98. Stop GPU submissions on this path.
The lead capped bench at eight workers total and nice 10.
Key fill is paused at 23 of 125 signed waves.
The paused scope persisted 1,507,328 previously unresolved
drawings, including one keyless value, in 11,642.76 CPU-s.
That is 7.72 ms per persisted drawing including the interrupted
wave. The projected native floor was about 6.51 ms per drawing.
The paused scope's peak including file cache was 1.9 GiB.
The wave receipts remain the restart boundary.

**Prepare native inverse batches on CPU.** Keep the same
candidate order, batch boundaries and exact spectral feature
arrays. Before leasing, run the real 200-block Enveda tranche
in six dynamically scheduled workers with memory-mapped graph
and fingerprint records. Measure each block before and after
its write so the slow host operation can be located. Pair
evidence alone requires 13.16 GB at 65 cross queries and 29
bytes per pair/query. Tower batch buffers add to that transient
size. The computational minimum is one native graph/tower and
fragment preparation per block. Predict 100–450 CPU-s,
14–27 GB transient disk, 1.8–3.5 GiB peak anon and zero GPU.
Delete payloads once the corresponding outputs and scope receipt
are secure. The next GPU slice reads the exact host payloads
sequentially without fragment or graph workers.

The full CPU staging run prepared all 200 blocks with exact
candidate–scan count, 397.09 scoped CPU-s, 145 wall-s inside
the stage and 3.71 GiB scoped anon. Its 25.06 GB of payloads
consist of native tower buffers and pair evidence. Block 98
prepared in 3.68 s on CPU. This localizes the earlier GPU
lease loss to online production or handoff; the evidence
does not isolate the process that held the handoff. Seal
the original stage's files before the first GPU read. This
requires one sequential 25.06 GB scan (18–45 projected CPU-s,
<1 GiB anon) and one mmap deserialization check. Future
stage builders record each block digest as it is produced.
A single CPU pass signed the 200 leaves and opened blocks 0,
98 and 199 with the same mmap reader, taking 20.98 CPU-s and
.293 GiB scoped anon. The older payload's native NumPy integer
chunk counts remain readable. New pack producers save Python
integer counts and verify the source-cache generation in each
worker. MLQ job 22272 is the first staged inverse replay.
A producer-free inverse pass is projected at 70–135 leased
seconds, with a 159-s maximum on this exact tranche. The
budget includes both earlier failed leases.

The staged inverse read finished at **131.514 leased GPU-s**
for the same 6,982,401 pairs. The 200 synchronized blocks took
108.95 s, with 5.05 s waiting for host receipt and a .443-s
median block. The median archived native inverse block had the
same 8,075 physical rows, 106k–119k pairs and a .605–.667-s
runtime across its four slices. Enveda's median has about 35k
pairs, so the shared molecule tower makes raw per-pair rate an
incomplete comparison. It is within the staged lease prediction.
The GPU phase used 68.13 CPU-s and 2.10 GiB scoped anon. Total
charged inverse leases including both early failures are 512.94 s.
The controller removed the staged payload after saving the scores
and receipt. [Signed inverse stage](data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/inverse-base/complete.json)

The first Enveda guide stage finished in 1,200.92 CPU-s and
3.94 GiB scoped anon. It kept 1,723,065 rows, including 114,546
newly guided rows and 493,643 new candidate–scan pairs. The
base-feature pass, base LightGBMs and guided generation took
93.82, 33.40 and 240.59 wall-s, respectively. The guided cache
binding used 122.47 CPU-s. Batch staging wrote 1.80 GB across
15 blocks in 45.61 CPU-s and 4.09 GiB scoped anon. Project a
56-second maximum for GPU job 22276 from the measured workload.
[Signed guide stage](data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/guide/complete.json)

The first tranche contains 550 native acquisitions. Its forward
shortlist has at most 275,000 acquisition–drawing pairs. Allow
123 GPU-s for native forward, peak readout and stage-two ranking.
The native c2 policy reads up to 64,000 shortlist drawings and
requests up to 65,536 sampled trajectories. Allow 233 GPU-s with
the native decode shape. The work floors are the shortlisted
forward pairs and peak readout, and one c2 scoring or sampling
pass per declared drawing or trajectory. Predict under 5 GiB
scoped anon for forward plus ranking and 3 GiB for the writer.

The guided inverse read took 26.261 leased GPU-s, including
10.19 s across 15 timed blocks. Stage one shortlisted 64,000
rows in 283.24 CPU-s and 2.05 GiB scoped anon. GPU job 22277
then spent 124.44 leased seconds without publishing F scores.
Its loader workers started about 58 s into the lease. The
scope spent 115.59 CPU-s and peaked at 12.1 GiB including
file cache. Keep the 123-s GPU cap and stage the released
forward item layout and batches in a CPU scope before retry.
Its minimum is one native collation per requested shortlisted
acquisition–drawing pair plus writing the model buffers.
Predict 110–350 CPU-s, 3–6 GiB anon and 2–16 GB transient disk.
Forward reduction, native peak readout and LightGBM inputs
use the same frozen rows. No full-formula forward read.

CPU forward staging finished in 156.41 CPU-s and .834 GiB
scoped anon. It wrote 88 native batches totalling 8.08 GB for
274,795 candidate–scan pairs and 63,961 usable rows. The GPU
consumer retains the frozen batch shapes and peak-offset layout.
Start the NP analogue search alongside this GPU phase. Its
minimum is 15,439 native acquisition searches against the
same signed masked entropy index and one top-k projection per
bag. Predict 900–3,200 CPU-s with six workers and <1.5 GiB anon.
The range allows for denser peak tails than the NP median suggests.

Separately prepare the peak-readout row joins on CPU from the
native F densities. This needs one 64,000-row label and offset
join. Predict 1–8 CPU-s and <.7 GiB anon. Its GPU phase has a
67-s cap for the native peak reductions and readout. Replay the
stage-two LightGBM ensemble in a separate CPU scope, with a
5–40 CPU-s budget and <1.5 GiB anon.

Stage c2 canonical spellings, teacher batches and predicted-formula
generation evidence on CPU. Use the exact native bucket plan and
retain q and q_prior in the same read. Generated-drawing teacher
inputs follow sampling because their identities are first available
from the raw token draws. The minimum is one canonical token plan
per requested drawing, plus one evidence annotation per native
formula hypothesis. Predict 35–260 CPU-s and <2.5 GiB anon for the
shortlist pack and 30–180 CPU-s and <2.5 GiB for sampled keying and
its teacher pack. Enveda uses two workers while NP uses six. Give the
shortlist teacher, sampler and generated reread separate signed leases.
Their caps are 55 s plus .7 s per staged teacher batch, 60 s plus .85 s
per eligible decode, and 45 s plus 1.5 ms per readable written row.
All three are checked against the shared ledger.

Staged forward job 22282 published all 64,000 rows and its
signed peak arrays after 103.65 s in native forward. Staged
batch receipt waits totalled 2.35 s. It used 21.32 CPU-s and
1.37 GiB scoped anon. MLQ charged 134.950 s and returned a
timeout during stage closeout. The signed result verifies and
the controller resumes from it. H1's archived combined forward
and rank stage occupied 126 scoped wall-s, with more acquisitions
per owner. Future F caps also include the staged batch count.

NP masked analogues published 49,950 hits in 2,914.41 CPU-s
and .705 GiB scoped anon. Stage the first NP tranche alongside
the remaining Enveda phases. Its blind read has 128 owners,
606 scans and 1,171,492 catalogue rows before edits, for
5,669,334 catalogue–scan pairs. The minimum is one native
retrieval, one pass over uncached product records and one
collation of each actual inverse batch. Predict 240–620 CPU-s
for retrieval, 14–180 for cache binding and 180–470 for packing
with the new I/O path. Peak anon should stay below 4.5 GiB.
Use no more than six NP workers while Enveda uses two.

NP preparation kept 1,416,944 physical rows and 6,812,581
candidate–scan pairs in 119.68 CPU-s. The bound cache ordinals
took 193.81 CPU-s. The 176 native inverse batches used 291.06
CPU-s and reached 4.56 GiB scoped anon, storing 23.33 GB until
the first NP inverse read. Stage NP base library and analogue
evidence as independent CPU work, in the original candidate
order. The minimum is one masked evidence calculation per row.
Predict 90–350 CPU-s on six workers and <2.8 GiB scoped anon.

NP base CPU evidence covered all 1,416,944 rows in 108.66
CPU-s and 1.42 GiB scoped anon. The staged Enveda controller
uses two workers while its next GPU lease is queued. Resume
the native key fill with two low-weight workers from the 23
signed wave boundary. The 6,678,708 remaining requests cost
about 51,600 CPU-s at the durable observed rate. The measured
native floor projects to about 43,500 CPU-s. Expect <1.4 GiB
anon and preserve the same signed native routine and cache.

The Enveda readout row map took 4.70 CPU-s and .520 GiB anon.
The peak readout used 9.618 leased GPU-s, with 1.97 s inside
the native scoring call for 63,961 usable rows. The stage-two
LightGBMs and roster validation took 10.11 CPU-s. Canonical c2
staging requested 62,679 rows, retained 62,605 readable rows,
and wrote 124 native teacher buffers (85.86 MB) and 128 eligible
generation hypotheses in 26.19 CPU-s and .946 GiB scoped anon.
The prepared teacher and decoder are independent GPU leases.

The lead's updated job protocol requires real CPU preflight through
the final write and immediate raw GPU output. Hold queued writer
leases. On one real Enveda bag, retain four actual stage-two rows
and use eight native eager CPU sampling trajectories. Run spelling,
teacher buffers, raw nll, CPU aggregation, generation keying and
the native issuer on the same checkpoint. The staging paths and
schemas are shared with production. CPU validation uses reduced
slots and eager native model calls. Predict 8–120 CPU-s, <1.6 GiB
anon and zero GPU. After sampling, persist the native token IDs,
scores and completion flags before the CPU keying phase.

The real writer preflight passed on Enveda qid 3. It wrote raw
two-column likelihoods for four shortlist drawings, sampled eight
CPU trajectories, scored seven written structures, ran the native
issuer, and exercised the catalogue writer with the old numeric ID join. It
used 11.88 CPU-s and 4.56 GiB anon, which exceeded the memory
forecast. The CPU path uses eager attention with an explicit
query-axis broadcast of the native one-dimensional mask. The first
eager attempt needed that CPU-only adjustment. CPU preflight verifies
the real I/O and post-processing path. CUDA graph behavior is
measured in the capped production leases.

The numeric join paired two different query orderings. Native serving
tables use the row number in the blinded input, while membership,
catalogue windows and weights have their own panel IDs. The production
join now verifies `molecule_id` one-to-one. The real audit moved
1,478 of 2,000 Enveda IDs and 1,997 of 2,000 NP IDs. The replacement
CPU fixture ran the full writer path on native query 35 in 13.85 CPU-s
and 1.283 GiB scoped anon. It wrote four shortlist reads, used eight
decode trajectories, read six sampled rows, and issued nine slots.
Projection emitted two exact physical drawing matches for panel
query 34. A separate run through the frozen W1 issuer and current
truth-formula evaluation wrote the paired results on the same bag
in 8.69 CPU-s and .741 GiB anon. The fixture validates identity and
issue order, using a reduced candidate list.

Before admitting the NP inverse GPU slice, exercise its packed
reader and native reductions on two real NP candidate drawings
and their full query bag in an eager CPU scope. The final write
must round-trip both keys and finite joint scores. Predict 6–35
CPU-s and <2.2 GiB anon with one compute thread and zero GPU.

NP inverse preflight passed on two real qid 0 drawings and
all four of its acquisition scans. The packed input and native
inverse reductions wrote finite scores and preserved both keys.
It used 5.08 CPU-s and .743 GiB scoped anon. Before the next
full forward lease, test two supported real Enveda drawings
through native forward density output, peak-readout input and
the complete stage-two LightGBM write. Use a reduced forward
batch cap on CPU. Predict 5–40 CPU-s and <2.3 GiB scoped anon.

The forward fixture passed on two qid 0 drawings and ten
candidate–scan pairs. Native forward density, peak readout and
final LightGBM outputs preserved both keys and finite scores.
The CPU test used 5.66 CPU-s and .646 GiB scoped anon. Its
single real batch occupies 1.41 MB. Both writer GPU jobs were
released after the real CPU issue and catalogue writes passed.

For remaining forward leases, stage peak descriptors and offsets
with the batch input. Write native densities and raw F scores on
the GPU job and link the CPU layout into the readout input after
the density write. Repeat the two-real-drawing CPU path through
the final rank write to verify the split. Predict 4–20 CPU-s.
The real CPU path took 5.13 CPU-s and .679 GiB scoped anon.
The final lightGBM, native forward, and peak readout tables were
bit-identical to the unsplit fixture.

The signed forward-v2 historical sampler replay contains all 2,000
Enveda held owners and all 8,438 of their eligible Enveda-180 scans.
The masked replay measures frozen deployment behavior. The lead
approved staged guard-clean W1 fitting before c2, with the frozen
panel replay first in GPU priority. The planning band is 55–73
leased GPU-min and 5–15 CPU-h for an inverse-driven first comparison,
85–115 GPU-min and 7–21 CPU-h through full W1, before held-panel
replay. The legacy c2 chain starts from random ws0 initialization
on Enveda-containing data and has no clean ancestor. Clean c2
would add 88–114 leased GPU-min and 4–7 CPU-h with shared clean F.
It is deferred. [Itemized budget](docs/bench.md#guard-clean-incumbent-price) ·
[Forward sampler evidence](data/tmp/toys_20261119/astra/challenge_native_sim/v2_exposure/training/RESULT.md)

The clean rank donor reference retains 1,913,882 analogue and
1,829,781 direct-library spectra of the 2,184,776 released rows.
The prediction was under 20 CPU-s, with one reference-mask pass and
the historical C1 copy check as the minimum. It took 14.09 CPU-s
and .627 GiB scoped anon. For the new inverse score interface, the
real CPU fixture plans and packs two historical NP donor drawings,
runs current W1-compatible weights and writes the exact native scores
through the final evidence publication. The full static inference
shape took 53.29 CPU-s and 8.05 GiB anon for two pairs. Reduce the
CPU-only fixture shape to the input scale. The reduced native pack
and read took 13.60 CPU-s combined with a sampled anon peak of
1.28 GiB. The two direct-library and analogue rows took 3.50 CPU-s
after the separate hit search. Both full and reduced fixtures used
old weights as an I/O check. [Reference receipt](data/tmp/bench_20261120/refit/reference/manifest.json) ·
[Reduced fixture evidence](data/tmp/bench_20261120/refit/preflight/scores/manifest.json)

The first Enveda replay tranche signed 128 bags and all 3,200
issued slots. All-formula RR@25 is .86517 guided stage one,
.95573 stage two, .96094 c2 fused and .96094 issued. On the
truth-formula shortlist, the truth is present for all 128 bags,
F readout is .92062 and c2 q is .89719. Stage two retains 99 of
100 correct stage-one heads. This is a frozen exposure diagnostic.
The accepted stages took 416.482 leased GPU-s, of which 12.931
were the generated-only writer read. The final issuer took 35.33
CPU-s, metric comparison 48.25, and physical projection 1.04.
The signed catalogue table includes 11,180 exact drawing matches
from 78,295 native writer-scored rows. Join on the panel qid and
`isomer_row`; the replay's native qids are mapped through
`molecule_id`. [Outcome receipt](data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/compare/complete.json) ·
[Writer score binding](data/tmp/bench_20261120/incumbent/enveda-series/00000-00128/catalogue-q/complete.json)

The clean ranker donor freeze keeps 1,455 bags and 3,288 scans.
The historical base pool has candidates for 1,454 donor bags.
The signed five-fold donor map was written in 1.96 CPU-s with
.414 GiB scoped anon. Search the guarded serving reference once
for donor analogues. The measured NP pilot used 4.81 CPU-s per
scan. Predict 3–5 CPU-h and under 1.4 GiB on two workers at
3,288 scans. The minimum is one masked comparison against the
indexed reference windows of each eligible donor spectrum.
[Donor freeze](data/tmp/bench_20261120/refit/rank/freeze/manifest.json)
The donor search completed with 36,200 hits in 547.53 CPU-s
and .630 GiB scoped anon, well below the NP-based forecast.
[Donor analogue result](data/tmp/bench_20261120/refit/rank/donor-analogs/manifest.json)

The signed Enveda exposure pilot publication preserves the 128
native IDs and their exact catalogue windows, with per-query
weights and 2,000 chemical-cluster bootstrap draws. The unweighted
stage-two minus stage-one contrast is +.09056 [95% CI .05442,
.13067]. Fused c2 minus stage two is +.00521 [−.01172, .02474].
Obscurity-weighted ESS is 2.51 clusters in this native prefix.
Publication took .541 CPU-s and .080 GiB scoped anon. The lead
capped frozen exposed replay at one tranche per arm.
[Pilot publication](data/bench/enveda-series/incumbent-pilot-v1/manifest.json)

The clean inverse input leaves 247,579 usable training owners and
1,706,691 scans for 6,769 planned updates. The separate confirmation
formula embargo applies to both fit and selection candidates. The
signed specific-scaffold pass classified 1,624,002 reachable
unmeasured multicycle drawings and found 27,137 veto matches.
The second inverse preparation used 341.03 CPU-s and 1.318 GiB
scoped anon. Its CPU fixture ran a real update over two guarded
fit scans, selected on 23 validation candidate draws, wrote best
and last state and restored the next batch cursor. It took 34.51
CPU-s and 2.153 GiB anon with reduced batch dimensions.
[Inverse guard input](data/tmp/bench_20261120/refit/inverse-prepared-v2/manifest.json) ·
[Inverse checkpoint proof](data/tmp/bench_20261120/refit/preflight/inverse-train-v2/manifest.json)

The forward split keeps 1,713,893 training and 14,814 selection
scans. The native CPU checkpoint proof exercised two separate
updates and resumed between them. The staged F donor proof used
11 physical rows from five real bags. The seven raw peak and score
files were byte-identical to live collation, and the final five-fold
readout preserved one unsupported row. The proof took 6.86 CPU-s,
.857 GiB anon and 245,857 packed bytes. The held-panel CPU proof
ran the non-forward ranker, issuer and metric write on four real
drawings in 10.87 CPU-s and .785 GiB anon.
[Forward fit proof](data/tmp/bench_20261120/guarded-forward-cpu-proof-v1/proof.json) ·
[Forward donor proof](data/tmp/bench_20261120/guarded-forward-donors-staged-cpu-proof/proof.json)

Stage one clean donor inverse part of up to 4M candidate–scan
pairs while the GPU review runs. Expect 180–430 CPU-s, below
3.8 GiB scoped anon and about 13–17 GB packed scratch on two
workers. The minimum is one bound fingerprint and graph lookup
per distinct drawing, one native collation per candidate–scan
pair, and one masked library/analogue feature write per row.
The CPU-only stage publishes its packed receipt without leasing
the GPU.

The guarded donor base keeps 18,527,745 rows in 1,454 bags,
or 41,916,052 candidate–acquisition pairs. Structure vetoes
remove 769,063 rows, followed by 15 library-only rows. The
four-worker build used .576 CPU-h and reached 9.82 GiB scoped
anon. This exceeded the 4–7 GiB estimate during bulk graph
and drawing joins. A future rebuild can bound those intermediates
by streaming the candidate mask in physical row blocks. The
measured-neighbour radius is verified on the registered measured
universe. Morgan distance is unverified on 18,522,287 retained
outside rows, which still underwent exact identity and scaffold
checks. [Guarded donor base](data/tmp/bench_20261120/refit/rank/base/manifest.json)

GpuFast measured 183.60–188.06 ms per resident inverse update
under the guarded batch shape. At 6,769 updates this sets a
21-minute resident floor before validation, graph setup, host
handoff and durable writes. Evaluating only the final condition
query reached 170.46 ms, around 19.2 resident GPU-min. It retains
all valid keys and values, and the condition token still uses the
same attention, residual and MLP functions. The shape change moves
floating-point reductions and dropout draws. Several complete-block
joint scores exceeded the exploratory numerical parity tolerance.
Use the equivalent computation for the fresh inverse fit, with
baseline reductions for the scorer. The isolated v3 runtime reuses
the v2 data and recipe signatures and passed a real CPU update,
selection and resume in 23.65 CPU-s and 2.228 GiB scoped anon.
The original baseline lease was canceled before start. The first
optimized fit slice measures loader, graph setup and validation
against the resident floor. [Source change](data/tmp/gpufast_20261120/inverse-final-query.patch) ·
[Optimized real CPU proof](data/tmp/bench_20261120/refit/preflight/inverse-train-v3/manifest.json)

The first guarded donor part carries 1,787,427 candidates and
4M pairs. It used 216.96 CPU-s for inverse staging and 9.53
CPU-s for masked features. Peak anon was 2.717 GiB in the pack,
and shared files accounted for most of its cgroup peak. Native
payloads occupied 21.81 GB, above the initial storage forecast.
[Staged pack](data/tmp/bench_20261120/refit/batch-work/base/packs/0000/manifest.json) ·
[Masked features](data/tmp/bench_20261120/refit/batch-work/base/reference-scores/0000/manifest.json)

Stage the next two bounded donor parts while the inverse fit
awaits admission. Reuse the first part's signed plan and skip
its existing payloads. Predict 330–620 CPU-s in two workers,
under 3.8 GiB anon, and 36–48 GB additional scratch. The native
floor is one collation of each physical candidate–scan pair.

The guarded forward matched timing was 60.58–61.17 ms per
native resident update. Hoisting FiLM gave 60.84 ms inside
control variation. Keep the native version and the preset
shared persistent Inductor/Triton directories. Its cold
33.39 s cache preparation became 20.66–23.37 s on reuse.
The main GEMM estimate is about 15 ms per update, with measured
pin-to-device copy of 5.6 ms and other pair and fragment kernels.
[Forward trace](data/tmp/gpufast_20261120/forward-baseline-trace.txt)

The end-state OOF planning census reused the high-resolution
corpus metadata, joint guard and IsomerStore offsets. One
count-only CPU scope took 3.77 CPU-s and .645 GiB anon.
The guarded cohort has 252,260 owners, 404,694
owner–collection–instrument–polarity bags and 1,835,762 scans.
Complete truth-formula reps give 1.728B bag/drawing rows and
6.665B candidate–scan pairs at a nine-scan cap. The cross-fit
proposal separates this dense read from 2,000 donor bags
and charges F and c2 fitting as well as inference.
[Census receipt](data/tmp/bench_20261120/oof-plan/census.json) ·
[Itemized cross-fit proposal](docs/bench-crossfit.md)

**Bound panels and corrected results.** Both frozen 2,000-owner
rosters carry exact physical catalogue slices. Static prior
reads used 11.88 CPU-s on Enveda and 4.01 CPU-s on NP. Enveda
PubChem/NP-membership/NP-first RR@25 is .00571/.00892/.00516
on 5,355,519 identities, median 1,409.5. NP is
.41555/.28311/.47524 on 2,248,402 identities, median 166.5.
Scores condition on the correct formula and expected ties. Of
the 2,000 positive NP-score truths, 616 have no NP DB flag.
Input conversion preserves all 15,439 chemistry scans and
the blind file retains 3,928,332 release peaks. The bounded
Enveda projection reproduced the original bytes at 15.24 CPU-s
and 1.036 GiB peak anon. Chemistry took 21.64 CPU-s and .954 GiB.

The measured-role correction verifies every corpus ordinal, release
ID and owner. The old exact-scaffold guard removed 301,887 of
1,863,357 writer fit scans. Its largest core was benzene with
66,294 removed, followed by flavone 9,995, indole 7,560 and the
steroid core 6,289. The v2 base removes 172,810. Processed audits
added 322 reference acquisitions, of which 76 are fit rows.
The extra fingerprint pass corrected 51 rejected-anchor or
library-tail owners and adds 392 fit rows. The final joint veto
is **173,278 fit scans (9.30%)**. The earlier same-name ID joins
are superseded. Median nearest-other measured similarity shifts
.636→.597 on Enveda and .646→.542 on NP. After-veto maxima
are below .70 on both. The corrected audit used 42.62 CPU-s and
.383 GiB peak anon. Effective cluster n at obscurity 1 is
77.8 on Enveda and 804.9 on NP, with .079–.095 and .025–.030
MDE at paired SD .25–.30. Unweighted clustered MDE is
.016–.019 on both. [Exact guard and weight receipt](data/bench/series-guard/weights-v3/report.json)

The two processed audits applied the registered containment
criterion to 149.96M and 185.59M potential pairs. They used
57.54 and 46.74 CPU-s with .225 and .296 GiB peak anon.
All 1,291 observed edges reproduce under the older registered
overlap comparator. These are verified processed matches under
the declared tolerance, with unknown acquisition provenance.
[Enveda overlay](data/bench/enveda-series/processed-guard-v2/manifest.json) ·
[Chemistry overlay](data/bench/np-series/processed-guard-v2/manifest.json)

