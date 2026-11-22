---
date: 2026-11-20
line: legacy
arm: fwd-v2-physical-cosine-on-the-same-64-issued-510-lists
status: completed
result: 64 issued .510 lists uniform RR@25: fwd-v2 .22100, f0 .17692, W1 .57441, .510 .66288; fwd-v2 minus release -.44188 [-.55582,-.32865]; missed .45 gate and expansion stopped
topics: forward-model, neural-ranker
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 18358 at b2b89c7b
---
### Fwd-v2 physical cosine on the same 64 issued .510 lists (2026-11-20, complete)

Fwd-v2 produced all 85,302 candidate/condition laws and 91,832 candidate/scan comparisons. Uniform first64 RR@25 was .22100 versus f0 .17692, W1 .57441 and .510 .66288. The paired change against the release was −.44188 [−.55582,−.32865] by formula resampling. Four bags improved, 44 worsened and 16 tied. Fwd-v2 exceeded f0 by .04408 [−.03445,+.11883]. On 47 query/near-rival-clean bags, v2 scored .23176 and the release .64130. At the 2,586 comparable near rivals absent from the measured training corpus, false-over-true comparisons fell from 500 for f0 to 158 for v2; the release had ten. Larger competitive fields, acquisitions and exposure differ from the 160 measured-reference panels. The .45 uniform-RR threshold to expand was missed. The project stopped the other 2,686 predictions. The successful slice took 81.14 leased seconds (14.61 seconds native GPU-facing), and total leased time including two failed pre-scoring starts was 193.44 seconds. [Common-roster results and gate](data/tmp/toys_20261119/astra/challenge_native_sim/binding/RESULT.md) · [Signed paired rewards](data/tmp/toys_20261119/astra/challenge_native_sim/binding/joint_f0-v2_64/)

