---
date: 2026-11-20
line: legacy
arm: mixed-f-qualification-with-independently-encoded-fragment
status: legacy
result: mixed F split (BF16 encoders, FP32 head) misses the .006 nat accuracy gate (p99 .007044, max .021153 on 43,076 views); cost 8.73 s vs BF16 8.81 s; q split fails at 2.387x vs 1.5x guard
topics: speed, forward-model, kaggle-serving
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 19969 at b2b89c7b
---
### Mixed F qualification with independently encoded fragment states

Use the same eight small real wires and 43,076-view projection from
21961. Compare BF16 F, BF16 graph/fragment states with an IEEE FP32
likelihood head, and end-to-end FP32. Check cross-device error on the
eight wires, plus per-view and complete-bag error and sampled truth
ranks on the larger CUDA panel. All CUDA arms use the same shaped
wire and CUDA graphs, with eager model operations captured into
each graph. Their matched event intervals price mixed arithmetic;
the existing compiled serving package has a separate receipt.

Predict 6–18 CPU-s for the small fixture and projection versus
5 minimum, 1.4 GiB scoped anon versus .4 minimum, no GPU. CUDA
predict 22–65 wall-s, 16–37 GPU-s measured service versus 12 s
packed service, .018 CPU-h versus .008 minimum, 3 GiB scoped anon
versus .4 and 7 GiB device versus 3.6 for three live graph arenas.
Lease 95 s with the allocator override.

#### Qualification results and decision

22204 evaluated the mixed q split on 19 exact paths. Within-device
teacher-versus-step maxima were 2.92e-5 nat on CPU and 4.09e-5 on
CUDA. The compiled q172005 width-eight prefill and width-512 suffix
agree with dense scoring to 7.15e-6 nat in the prefix and 9.54e-7
on the whole path, using the same BF16 memory.

Independent BF16 encoding left a CPU–CUDA step-score gap of
.03093/.11406/.11487 nats at p50/p99/max. Seventeen of 19 paths
exceeded .006, including q172005 at .03336 nat. The unmasked teacher
also exceeded .006 on 17 paths, with .11486 maximum. Across five
warm 512 × 162 CUDA sampling replays per arm, median device service
was .44382 s for BF16 and 1.05948 s for mixed, **2.387×** against
the 1.5× guard. Peak allocated device memory was 1.72 and 2.94 GiB.
The wrapper used 49 wall-s, 61 CPU-s and 2.2 GiB scoped anonymous.
The split misses both independent-device and throughput gates.

22205 found a .002477-nat maximum mixed F CPU–CUDA difference on
the eight real views. In the full 43,076-view CUDA panel, the mixed
head's absolute difference from strict FP32 was .001117/.007044/
.021153 nat at p50/p99/max, with 822 views above .006. Complete
bags had .001864/.023216/.091432 nat at the same quantiles, with
2,671 above .006. Compared with full FP32, the mixed head changed
478 candidate positions and four first candidates within the
sampled complete roster. One of 740 matched truth–rival margins
changed sign at qid 141460. The BF16 graph-captured comparison had
zero such truth–rival sign changes versus FP32 on this panel.

Matched CUDA graph event sums for the same steady F batches were
8.81 s BF16, 8.73 s mixed and 10.53 s full FP32. The mixed ratio
was .99× on this graph-captured eager comparison, which prices
the arithmetic without a serving-archive comparison. The wrapper
used 43 wall-s, 58 CPU-s, 3.0 GiB scoped anonymous and 3.23 GiB
peak allocated device. The F split meets the cost guard here and
misses the .006 accuracy gate on the representative panel.

Both served paths retain their current precision and score stores,
so no served rank changed. The F rank counts above describe the
sampled complete roster under the candidate arithmetic.

[Mixed q CPU](data/tmp/decoder_mixed_20261120/cpu.json) ·
[Mixed q CUDA and 512-draw cost](data/tmp/decoder_mixed_20261120/cuda.json) ·
[F small CPU fixtures](data/tmp/decoder_mixed_20261120/f-cpu.json) ·
[F matched CUDA and bag ranks](data/tmp/decoder_mixed_20261120/f-cuda.json) ·
[q benchmark](data/tmp/decoder_mixed_20261120/q_mixed.py) ·
[F benchmark](data/tmp/decoder_mixed_20261120/f_mixed.py)

