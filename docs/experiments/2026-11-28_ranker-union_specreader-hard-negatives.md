---
date: 2026-11-28
line: ranker-union
arm: specreader-hard-negatives
status: running
result: unknown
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
