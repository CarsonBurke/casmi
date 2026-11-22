---
date: 2026-11-20
line: legacy
arm: d17-per-position-localization-and-common-fp32-reference
status: legacy
result: q172005 tape: BF16 chosen-logit gap appears at position 8, cumulative CPU gap -.135164 -> -.00001928 nat under common FP32 reference; serving BF16 law unchanged
topics: inverse, likelihood-q
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 17152 at b2b89c7b
---
### D17 · Per-position localization and common FP32 reference (2026-11-20)

Restricted the follow-up to the 44-token q172005 tape from the .4445-nat
CUDA comparison. The T-D tape and D1 spelling are byte-identical. Both
CPU decoder paths use the same BF16-encoded spectrum memory and formula
mask. The first five vocabulary logit vectors agree in BF16. At scored
position 6 (`O`), a legal rival differs by .125 logit and the chosen
token's probability is unchanged at recorded precision. Position 8
(`N`) is the first chosen-logit and chosen-logp difference. Teacher and
cached chosen logits are 38.25 and 38.00, and their logp values are
−.001829 and −.002348. At position 10 (`C`), the first material gap,
chosen logits are 36.25 and 36.00 and logp values are −1.141063 and
−1.317777. The decoder's logits differ before masking or probability
reduction, on identical position and remaining-atom schedules.

The new common FP32 reference disables ambient autocast before projecting
KV from the shared encoder memory and keeps both decoder reads in FP32.
On this exact CPU trajectory it reduces the cumulative gap from −.135164
to −.00001928 nat, with maximum per-token gap .00001669. The unit test
exercises the guarded path inside a BF16 caller and checks formula counts,
output dtype and full-versus-step per-token scores. The existing test
also shows half-nat amplification from BF16 logit rounding before an FP32
reduction. This fixes the comparison in the reference reader. The
serving CUDA BF16 path retains its original numerical law and needs a
separate paired parity and throughput gate before adopting a new one.
No population tape run was initiated. Exact-path agreement is the gate
to clear before using a replacement reader for a population result.

The sealed single-path read took 3.84 scoped CPU-s, 1.079 GiB RSS and
.598 GiB anonymous, zero GPU.
[Per-position trace](data/tmp/denovo_precision_20261120/positions.tsv) ·
[Scope and path totals](data/tmp/denovo_precision_20261120/positions.json).

