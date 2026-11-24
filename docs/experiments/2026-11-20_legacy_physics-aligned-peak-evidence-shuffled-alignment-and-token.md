---
date: 2026-11-20
line: legacy
arm: physics-aligned-peak-evidence-shuffled-alignment-and-token
status: legacy
result: 61 controls RR@25: aligned .25898, rotated-alignment .25937, token-only .22067; aligned minus rotation -.00040 [-.02240,+.01587], minus token-only +.03830 [+.00233,+.07339]; alignment not attributed
topics: forward-model, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20179 at b2b89c7b
---
### Physics · Aligned peak evidence, shuffled alignment, and token-only controls

Same writer-free Judge, 128 frozen synthetic fit lists and 122 guarded
measured fit lists. Compare the pooled fragment channel, its
equal-parameter within-scan rotation, and a token-only Judge with the
same-width channel input zeroed. Use four epochs per fit stage and the
same 82 updates per arm. Control formulas are disjoint from both fit
stages.

On all 61 readable controls, expected RR@25 was .25898 aligned, .25937
rotated, and .22067 token-only. The aligned change was −.00040 versus
rotation (paired 95% interval [−.02240, +.01587]) and +.03830 versus
token-only ([+.00233, +.07339]). Top-1 was 3, 4, and 3 respectively.
All-64 RR, assigning zero to the three unreadable owners, was .24684,
.24722, and .21033. The physical channel improved rank versus the
lexical-only control. The aggregate ranking read did not attribute
that improvement to correct peak alignment.

On control pairs below .5 Tanimoto, aligned/sham/token truth-win
fractions were .864/.814/.559 for 59 catalogue rivals, .700/.600/.467
for 30 oracle-seeded generated rivals, .644/.607/.511 for 219 c2
writes, and .640/.623/.526 for 114 c5 writes. Generated rivals at
.5–.7 and ≥.7 went against alignment by .130 (23 pairs) and .125
(8). These are descriptive fixed-control pair comparisons with half
credit for ties. The far-cell effects did not produce an overall
RR or top-1 advantage over rotation. Scaling the tested alignment
recipe needs an independent ranking gate.

Fit and scoring took 58.93 scoped CPU-s, .786 GiB anonymous and
1.438 GiB process RSS on CPU FP32, with no GPU. The two RR reads used
.057 CPU-s and at most .054 GiB anonymous. The origin/Tanimoto read
used 1.081 CPU-s and .170 GiB anonymous and filled 752 missing exact
drawn fingerprints in the existing Morgan cache.
[Fit receipt](data/tmp/physics_20261119/alignment_first/fit_cpu/usage.json) ·
[Aligned versus rotation](data/tmp/physics_20261119/alignment_first/vs_independent_fragment_sham/control_rr.json) ·
[Aligned versus token-only](data/tmp/physics_20261119/alignment_first/vs_independent_token_only/control_rr.json) ·
[Origin and Tanimoto bands](data/tmp/physics_20261119/alignment_first/bands/origin_bands.tsv).

