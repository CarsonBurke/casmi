---
date: 2026-11-20
line: legacy
arm: physics-pooled-versus-candidate-axis-judge-on-independent
status: legacy
result: 61 controls: pooled RR@25 .25079 vs candidate-axis .24292, delta -.00787 [-.01614,-.00013]; all-64 .23903 vs .23153; pooled favored; also final D11 release of 1,520 frozen F scores
topics: neural-ranker, forward-model
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20138 at b2b89c7b
---
### Physics · Pooled versus candidate-axis Judge on independent controls

The first paired fit used 128 complete literal-spelled synth2 lists for
four epochs, then 122 guarded measured fit lists for four epochs. The
writer-free Judge, token bytes, fragment edges, parameter count, optimizer
settings, initialization, list boundaries and batch order match across
arms. The axial arm combines learned peak-column peer context and
smoothed within-pool support weighting. It used neither writer
likelihoods nor source-provenance features.

On 61 complete, formula-disjoint controls, pooled RR@25 was .25079 and
axial RR@25 .24292 (delta −.00787, paired 95% bootstrap interval
[−.01614, −.00013]). Axial won seven lists, tied 33, and lost 21; both
were first on two. All-64 accounting with three physically unreadable
owners at zero gave .23903 versus .23153 (delta −.00750, interval
[−.01551, +.00010]). All-owner Enveda and other deltas were −.00946 and
−.00554. The sign was opposite the positive prediction. This favors
the pooled arm for this small protocol and leaves separate attention
and rarity effects unresolved.

The fit used CPU FP32 and unfused AdamW for both arms while the GPU
queue was blocked. The paired fit and score used 56.53 scoped CPU-s
(.01570 CPU-h), .819 GiB peak anonymous and 1.462 GiB process RSS,
with no GPU. Measured training took 12.827 s pooled and 12.830 s
axial. Job 22006 was canceled before starting. The control read used
.033 CPU-s and .054 GiB anonymous.
[Fit receipt](data/tmp/physics_20261119/axial_first/fit_cpu/usage.json) ·
[Paired control metrics](data/tmp/physics_20261119/axial_first/control_read/control_rr.json).

#### Final guarded D11 release

Denovo's donor-eligibility correction removed seven unselected scan
matches. The selected pair, drawing and request files are byte-identical
to those underlying the score table. The release independently checked
both protected key sets (10,435 in union), 135,714 embargoed physical
scans, D10 formula and scan disjointness, and exact equality of all 1,520
finite score keys. It hardlinks the original frozen CPU FP32 likelihoods
and publishes a new receipt, using .053 CPU-s and .061 GiB peak
anonymous. No inference was repeated.
[Final guarded receipt](data/tmp/physics_20261119/d11_f_teacher_guarded/receipt.json).

