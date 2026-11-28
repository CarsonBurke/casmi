---
date: 2026-11-28
line: ranker-union
arm: specreader-hard-negatives
status: completed
result: "Sealed 11,190,696 deduplicated V7, Writer V5 and graph-edit negatives for 240,400 V4 owners across four routes. No empty owner slates. Independent consumer admitted all folds."
topics: shortlist, metric-key, training-recipe, writer, editsearch-guided
scratch: data/tmp/ranker_union_20261128/specreader-hard-negatives/
---

## 2026-11-28: specreader-hard-negatives (ranker-union)

Build one negative roster over all 240,400 signed V4 family/copy
owners for SpecReader A, B and C. Keep every owner in the
packed offset table, even when it has no admitted rivals.
Deduplicate by (qid, metric key) and carry all source flags.
All sources exclude exact truth keys and the V4 blocked keys.
Catalogue and graph-edit negatives use the owner's measured
formula as a training-only conditioning input. No H2 read.

The earlier [K40 experiment](2026-11-28_ranker-union_matched-formula-stack.md)
used a three-formula posterior allocation. A formula filter
on that table cannot recover the matched-formula frontier.
Predict near 40 V7 negatives for formula-rich owners and
fewer for small or absent formula buckets. Stage one formula
per owner from the four existing signed V7 fits. The lower
bound is one local spectrum encoding and one formula-side
score per candidate/owner pair. Earlier three-formula
fold-0 encoding took about 75 s including a wrong-spectrum
lane. Predict 25–65 GPU wall seconds per fold for one right
formula plus packing, ≤2 GiB anon and ≤1.5 GiB VRAM.
Profile actual exact catalogue top-32 and sampled tail on
a real signed partition before pricing full materialization.

The graph-edit path walks up to three valid moves once
per structure and resolves one exact key per distinct novel
drawing. The 128-owner timing had 381 proposals and .093 s
proposal CPU plus .636 s exact-key CPU. Predict 350–750
CPU-s and 3–4 GiB peak anon per fold. Start fold 0 with
8 workers and a 5 GiB cap, then use the measured floor for
subsequent folds. Predict 2–3 distinct admitted edits per
owner on average.

Writer V5 has no existing V4 offers. Profile 512 evenly spaced
fold-0 owners with 16 draws under the known training formula.
The decode floor is one batched autoregressive pass over
8,192 sequences. Predict 3–10 GPU-s active plus capture,
4 GiB host and 8 GiB device caps, 150 s admission, two CPUs.
CPU resolution parses and computes the exact key once per
novel canonical drawing. Predict 20–120 CPU-s, up to 2.5 GiB
peak anon, four CPUs, 3.75 GiB cap and 100 s admission.
Use the measured yield and cost before launching full folds.

Initial assembly of one source on fold 0 reads up to 61k
owners and about 183k negatives if only the edit source is
ready. The floor is one projected source read and one
negative table write. Predict 5–25 CPU-s and below 1 GiB
anonymous. The combined fold uses up to 3.1M input rows
and retains original SMILES for the first source by
catalogue, Writer, then graph edit. Predict 50–200 CPU-s,
under 3.5 GiB anon and 5 GiB cap for that full fold.

### 2026-11-28 · Admission

The host caps ordinary cpujob submissions at four workers.
Use four for graph edit fold 0 with a 5 GiB cap and 390 s
lease. The CPU work prediction is unchanged.

Fold-0 V7 job 29274 sealed all 60,941 single-formula
lanes in 20 scoped seconds with 1.61 GiB peak anonymous
and .682 GiB allocated device memory. It reused the
existing byte-verified raw adduct vocabulary receipt after
29268 encountered stale ctime. The remaining three folds
have comparable owner counts. Use the same 3 GiB job cap,
2 GiB GPU declaration, and two CPUs per fold, with 80 s
scoped allowance for observed launch and compilation spread.

For the V7 catalogue pass, group slope rows by exact formula
and use the resident packed Morgan counts. Rank the exact
unblocked, non-truth head of 32 metric keys. For the sampled
eight, draw from V7's physical identity-winner tail through
rank 512, rejecting exact duplicates and blocked keys and
refilling from that tail. This avoids resolving 512 chemical
keys for every owner. The cold exact top-32 prefix and
at most eight accepted tail keys are the useful key work;
extra proposals are needed only to reject protected keys
and duplicates. The initial fold's CPU job uses 4 CPUs
and 7 GiB cap. Measure the first four formula batches
and stop with resumable part receipts if the profile
exceeds 250 scoped seconds or 6 GiB anonymous.

Writer V5 profile 29277 decoded 8,192 complete sequences on
512/512 owners in 17.60 cold seconds with 5.16 GiB reserved
device and 2.14 GiB peak anon. Warm decode is near 5 ms per
owner. Resolver 29280 admitted 2,223 exact-key negatives
on 475/512 owners in 15.86 s wall, 43.79 CPU-s, and
2.72 GiB peak anon. Estimate 260k fold-0 negatives,
330–680 s GPU wall including encoding and ~1.4 CPU-h
for exact-key resolution. The four-fold dose is about
22–45 GPU-min and 5.7 CPU-h using this path. The decode
floor for fold 0 is 305 GPU seconds from measured steady
draw cost. Exact resolution is once per distinct repr,
with refills only for owners below the source cap.
Use two decode CPUs, 3.5 GiB scoped host and 7 GiB device
caps, 850 s scoped allowance. Resolve on four CPU workers
with 5 GiB cap and 2,000 s allowance. The raw fold tape
is projected at 164 MiB before resolution.

All four one-formula V7 slope tapes sealed in 16–20 scoped
seconds each on jobs 29274 and 29282–29284. Their owner
counts are 60,941/59,370/61,107/58,982. The first actual
formula batch of 29285 used 62.07 s for 30.80M
drawing/owner pairs and 169,669 admitted candidates.
13.47 s scored the pairs and 48.28 s resolved 142,769
distinct key probes. Fold 0 has 304.99M physical terms.
Allow 800–1,400 s per complete catalogue fold on four CPUs
and 7 GiB cap pending second-profile peak and throughput.

Graph-edit cost pass 29267 used 240.38 s, 949.15 CPU-s
and .819 GiB peak anon for 182,325 admitted rows. It starts
from the V4 corpus representative drawing. The final
source starts from the exact packed positive drawing
bound by the same V4 corpus manifest. On 256 paired owners,
the two starting drawings gave the same number of proposals
but shared 274 of 768 literal products. Keep the first
pass as a cost measurement and use the exact positive
drawing for all four final folds. Forecast 230–280 s on
four CPUs for cold folds and allow 390 s per fold.

### 2026-11-28 · Writer raw-store bridge

The signed WriterPack mapping has no eligible stored spectra
for 169 V4 owners, distributed 61/37/39/32 across the four
routes. All 169 have supported V4 formulas and 312 verified
physical acquisition rows in the raw corpus store. Bridge
only these exact rows using the same Writer checkpoint and
draw count. The compute floor is 2,704 decoded sequences.
Predict 18–32 scoped seconds including capture, 5.2 GiB
device reserve and 2.2 GiB anonymous. Use the established
two-CPU Writer GPU admission. Merge the supplemental raw
token pieces into the normal resolver before exact-key
admission. Existing supported-owner samples remain pinned.

### 2026-11-28 · Fold-0 edit source

Exact-positive job 29279 published 182,343 negatives over
60,910 of 60,941 owners. Depths 1/2/3 contribute
60,794/60,802/60,747. The V4 embargo rejected 52 offers.
The run used 166.01 s, 657.56 CPU-s and .790 GiB peak anon.
Job 29295 projected this source into the common packed
schema in .21 s with all owners retained, including the 31
without edits. The three SpecReader sessions received
`stages/edits/fold-0/` and its manifest.

### 2026-11-28 · Graph edits across all routes

Jobs 29279 and 29305–29307 sealed 182,343/177,767/182,969/
176,527 admitted rows from exact packed positives, 719,606
total across 240,315 routed owners. The source rejected
140 blocked exact keys. Four folds used 806.01 scoped wall
seconds and 3,155.71 CPU-s with up to .856 GiB anon.
All three arms received `edits-exact/fold-{0,1,2,3}/`.

### 2026-11-28 · First catalogue fold

The 29285 profile and 29296 resume sealed 2,400,686 distinct
negatives on 60,889 of 60,941 fold-0 owners. A full 40 was
available for 59,278 owners. No rank gaps, duplicate keys
or sampled physical ranks above 512 were observed. The
fold scored 304,986,953 drawing/owner terms in 11 complete
parts. Total scoped wall was 1,088.73 s, CPU 1,800.88 s,
peak anon 3.23 GiB. The three arms received the signed source
at `v7/fold0/` on publication.

### 2026-11-28 · Writer decode and bridge

Writer fold-0 GPU job 29288 issued 974,080 attempts and
973,954 complete samples on 60,880 packed recipients.
It used 413.83 scoped seconds, including 68.28 of evidence
encoding and 343.47 of graph decode, 4.93 GiB reserved
device and 1.99 GiB peak anon. Raw supplement job 29309
completed 2,704/2,704 draws for all 169 exact V4 owners,
without donor context for those rows. It used 13.92 wall
seconds and 4.32 GiB device reserve. The bridge joins all
61 fold-0 supplementary owners without regenerating the
original 60,880 tape rows. The exact-key resolver groups
four verified token parts before cache lookup and release.

Fold-0 Writer resolver 29326 read all 60,941 decoded owners,
checked 967,418 draws and admitted 280,918 unique negatives
on 57,892 owners. It used 734.12 scoped seconds, 2,562.44
CPU-s and 2.99 GiB peak anon. The three arms received the
signed `writer/fold-0/` source and its timing.

The catalogue-only shared pack 29316 used 8.26 s and
1.65 GiB measured peak anon on two CPUs. Assembling the
complete fold changes only a small source join and hash
aggregation. Reduce combined pack declarations from four
CPUs to two and keep the 5 GiB cap. The Writer-only stage
uses one CPU and a 2 GiB cap.

### 2026-11-28 · Cold catalogue lease correction

Fold-1 parts 0 and 1 sealed 254,186 negatives on 6,383
owners with offers, at 58.77M physical terms. They took
352.41 and 281.33 seconds. Score kernels ran for 28.62 s
and exact key lookup and computation for 604.33 s.
Fold 0 benefited from an earlier full Top3 K40 nomination
in the shared key cache. Out-of-fold ranks and sample law
are unchanged. Price the remaining folds from the observed
94.7 ms key time per owner and .487 microseconds score
time per drawing/owner term, plus 25% allowance.
Leases for 29297–29299 are 7,300/7,500/7,250 s at the
same four CPUs and 7 GiB cap. The key cache reindexed
automatically as new exact keys accrued.

### 2026-11-28 · Combined fold 0

Job 29329 sealed `packed/fold-0/` with 2,836,988
deduplicated negatives over all 60,941 owners, zero empty
slates, and 26,959 cross-source duplicates collapsed in the
pack. Assembly used 6.77 scoped seconds and 1.83 GiB
peak anon. Independent Arm A admission 29363 passed
the full schema, manifest, offsets, per-source bit counts,
and truth-key/embargo checks against the emitted pack.
Its manifest SHA-256 is
`ac29d67c76877aabe59758fa49a18b426794b5e8ababaffe20585ea2a541274a`.
All three arms and the lead have the combined path.

Fold-1, fold-2 and fold-3 V7 source jobs are 29297, 29367
and 29368. The last two replacements only removed the
artificial fold-to-fold queue dependency. The prior queued
jobs never started. The controller admitted the jobs under
the same caps and priority. Among physical winners
probed in fold-1's first two parts, only roughly 7–9% were
on fold 0's final catalogue tape.

All Writer token tapes sealed, with scoped base decode
times 413.83/566.59/681.77/403.96 s, plus 13.92 s for the
shared raw-acquisition supplement. Contention extended
fold 2's per-chunk decode time. Writer exact admission is
separate from these times.

### 2026-11-28 · Writer across all routes

The four Writer source partitions are sealed at
`writer/fold-{0,1,2,3}/`. They admitted 280,918/276,543/
284,327/273,386 unique negatives across 57,892/56,724/
58,475/56,207 owners. All 240,400 owners were decoded.
Of 3,846,400 attempts, 3,845,894 completed. All four
exact-key resolvers used 2,642.23 summed scoped seconds
and 9,393.20 CPU-s, at up to 3.03 GiB peak anon. Four
GPU base decodes plus the shared raw supplement used
2,080.06 scoped seconds and up to 4.93 GiB device reserve.
The elapsed interval from first base decode to last
resolver finish was 3,713 s, including admissions,
contention, and overlapping jobs. All three arms received
the Writer path when the fourth receipt sealed.

The source implementations and fold-0 record merged at
`4de27140`. The final focused suite (29386) passed 24 tests.

### 2026-11-28 · V7 catalogue across all routes

| Fold | Catalogue negatives | Owners with catalogue negatives | Physical drawing/owner terms | Scoped wall s |
|---|---:|---:|---:|---:|
| 0 | 2,400,686 | 60,889 | 304,986,953 | 1,088.73 |
| 1 | 2,337,694 | 59,338 | 286,644,000 | 3,125.16 |
| 2 | 2,402,092 | 61,081 | 292,305,455 | 2,936.85 |
| 3 | 2,318,128 | 58,931 | 287,007,355 | 2,975.63 |

The four V7 sources account for 9,458,600 negatives on
240,239 owners. Every routed owner's formula exists in
the catalogue. The 161 owners with no eligible catalogue
negative retain their owner rows. Total source wall across
the overlapping leases is 10,126.37 s, with 29,028.34
CPU-s and up to 3.62 GiB peak anon. Each negative carries
its exact isomer drawing row and the separate dense and
physical ranks. All three arms received the complete
`v7/fold{0,1,2,3}/` paths after the seal.

### 2026-11-28 · Complete shared pack

| Fold | Owners | Distinct negatives | Empty slates | Pack wall s |
|---|---:|---:|---:|---:|
| 0 | 60,941 | 2,836,988 | 0 | 6.77 |
| 1 | 59,370 | 2,766,408 | 0 | 6.10 |
| 2 | 61,107 | 2,842,736 | 0 | 5.74 |
| 3 | 58,982 | 2,744,564 | 0 | 5.21 |
| Total | 240,400 | 11,190,696 | 0 | 23.82 |

The three sources have 11,293,380 rows before the final
key union. Packing collapsed 102,684 duplicates across
sources and kept their source bits on the chosen drawing.
Build elapsed from the first edit cost run to root seal
was 7,119 s, including profiles, queue waits and
overlapping work. V7 elapsed from its first catalogue profile
to its last source seal was 5,955 s including queue, Writer
elapsed was 3,713 s, and exact graph edits used 806 scoped
seconds. A higher-priority exclusive reservation delayed
the last joins. The lead held that reservation while an
external lease drained. The five remaining pack, seal and
consumer jobs ran at their original priority 2.

The root `packed/manifest.json` binds all four immutable
fold partitions. Each partition contains
`{negatives.parquet,owners.parquet,manifest.json}`.
Root SHA-256 is
`5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63`.
All three SpecReader arms received that release path and
digest. Independent Arm A admission in job 29373 opened
all four partitions and checked exact owner/offset parity,
candidate key deduplication, source-bit counts, retained
formulas, blocked and truth keys, and file signatures.
The independent V7 audit also checked dense ranks and
sampled physical ranks. H2 stayed sealed.
