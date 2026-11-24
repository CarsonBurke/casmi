---
date: 2026-11-20
line: legacy
arm: physics-candidate-graph-only-control-for-the-pooled-fragment
status: legacy
result: 61 controls RR@25: graph-only .22557, token-only .22067, aligned .25898, rotated .25937; graph-only minus token +.00489 [-.00012,+.01177], minus aligned -.03341 [-.06874,+.00371]; recovers about 13% of aligned gain
topics: neural-ranker, forward-model
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 20386 at b2b89c7b
---
### Physics · Candidate-graph-only control for the pooled fragment channel

The molecule-only channel projects means of fragment chemistry and
log fragment counts in four cut-depth bins. It reads all registered
fragments for each exact drawing, with no observed m/z, intensity,
scan-count, provenance or generator likelihood inputs. It refits the
same writer-free listwise Judge on the same 128 synthetic and 122
measured lists, vocabulary, 82 update partitions and 61 readable
controls as the frozen aligned, rotated and token-only arms. It uses
the same channel output width. The graph summary projection differs
from the sparse peak-channel architecture.

Expected RR@25 on 61 controls was .22557 graph-only, .22067
token-only, .25898 aligned, and .25937 rotated. Graph-only minus token
was +.00489 (paired 95% interval [−.00012,+.01177], 8/48/5
wins/ties/losses), below the +.01–.04 prediction. Graph-only minus
aligned was −.03341 ([−.06874,+.00371]), and graph-only minus
rotated was −.03381 ([−.07885,+.00829]). Three top-1 truths for
graph-only, token-only and aligned; four for rotated. All-64
graph/token/aligned/rotated RR was .21499/.21033/.24684/.24722.
The tested graph summary recovers about 13% of the aligned channel's
point gain. Together with the rotation result, this favors retaining
observed-peak-dependent evidence for the residual Judge, while
leaving the value of exact peak alignment unresolved.

With Tanimoto below .5, aligned minus graph-only truth-win differences
were +.123 for 219 c2 writes, +.114 for 114 c5 writes, +.288 for 59
catalogue rivals, and +.233 for 30 generated rivals. For c2 writes
at .5–.7 and ≥.7 the differences were +.046 and −.056 (196 and 72
pairs). Pair cells are descriptive. The independent lists and
fit cannot measure .510 residual uplift.

The fit built 216-float summaries for 2,890 unique exact drawings and
ran in 3.87 scope CPU-s, .511 GiB anonymous and 1.116 GiB RSS, zero
GPU. The measured anon peak included 6.99 GiB of cgroup file pages
from randomly reading large registered maps with default readahead.
The builder now advises random access for the fragment, graph and
overflow maps. Its cold file-page reduction remains unmeasured.
The three paired RR reads used .064 CPU-s combined and the origin
and Tanimoto read used .163 CPU-s.
[Fit and scope](data/tmp/physics_20261119/molecule_first/fit_cpu/usage.json) ·
[Versus token-only](data/tmp/physics_20261119/molecule_first/vs_independent_token_only/control_rr.json) ·
[Versus aligned](data/tmp/physics_20261119/molecule_first/vs_independent_fragment/control_rr.json) ·
[Versus rotation](data/tmp/physics_20261119/molecule_first/vs_independent_fragment_sham/control_rr.json) ·
[Origin × Tanimoto](data/tmp/physics_20261119/molecule_first/bands/origin_bands.tsv).

