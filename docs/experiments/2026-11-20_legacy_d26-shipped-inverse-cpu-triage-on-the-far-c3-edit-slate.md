---
date: 2026-11-20
line: legacy
arm: d26-shipped-inverse-cpu-triage-on-the-far-c3-edit-slate
status: legacy
result: CPU triage of 21 far C3 truths among 128 edits: shipped inverse joint puts 14 in top 25 (5 in top 5), F0 puts 18 (10-11 in top 5); proposal triage only, no issuance result
topics: inverse, editsearch-guided, ranker-gbdt
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18421 at b2b89c7b
---
### D26 · Shipped inverse CPU triage on the far C3 edit slate (2026-11-20)

D24 contains 21 exact truth keys by 128 novel edits across the 96 far
C3 development misses. Score those 21 bags only, with 128 edits and
the actual .510 top-25 drawings per bag, or 3,213 query/drawing pairs.
The remaining 75 queries have zero ranking credit at this cap.
Use the shipped W1 inverse v3_frag checkpoint (SHA 844936b4…), its
normal unseen acquisition conditioning, and unchanged score_joint.
Run CPU FP32, six Torch threads, and compare joint_mean with the
already cached accepted same-runtime D25 F0 on the identical
drawings. Match the physical incumbent drawing hashes before joining
F0 and treat absolute F0 differences below .006 nat as ties.

Both scorers read all 21 truths. Joint puts 14 in the top 25 and five
in the top five. F0 puts 18 in the top 25 and 10–11 in the top five,
depending on its tie interval. These counts use the same candidate
sets, with 96 as the development denominator. The cut depends on
edit reach, so it measures proposal triage without a .510 issuance
or displacement result.

The first CPU attempt hit Torch's fullgraph assertion with
TORCH_COMPILE_DISABLE. The retry reused the newly cached graph and
fingerprint records and applied the public force_eager stance in
the caller. It used 131.13 scoped CPU-s, about 41 s wall, 9.42 GiB
process RSS and 8.33 GiB anonymous. Runtime was within the wall
forecast and CPU use below the forecast. Peak memory exceeded the
6.0 GiB RSS and 5.5 GiB anonymous estimates. The inherited
4096-pair FP32 head gathers about .50 GiB in graph states per
call before projections and attention, and the graph encoder
retains its 1024 by 136 token shape. The aggregate peak does not
separate those activations from allocator retention. No pipefast
source changed, GPU lease was submitted, or sealed data was read.
[Predictions](data/tmp/denovo_joint_triage_20261120/PREDICTIONS.md) ·
[CPU score results](data/tmp/denovo_joint_triage_20261120/result.json).

