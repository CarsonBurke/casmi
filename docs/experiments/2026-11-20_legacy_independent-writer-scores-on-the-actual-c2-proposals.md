---
date: 2026-11-20
line: legacy
arm: independent-writer-scores-on-the-actual-c2-proposals
status: completed
result: A-prime replacing c2 in F+.1q placement: +.0906 [.0602,.1256] native judge but still -.0652 [-.0836,-.0481] vs issued .510; single-promotion A-prime +.00108 [-.00165,+.00460] native, +.00813 uniform
topics: decision-layer-2q, likelihood-q, generation
parent: 2026-11-19: ms-pred multi-CE spectrum weighting on F's np-ex read (CPU, 1 s; null)
moved_from: ABLATIONS.md line 13174 at b2b89c7b
---
### Independent writer scores on the actual c2 proposals (2026-11-20, completed)

A′ scored the same canonical physical drawings and the same naturally acquired native bags as c2 on all 1,098,864 requested query/drawing pairs. Exactly 1,097,904 have finite scores under both writers. Across 144 production-method controls the maximum discrepancy from native compiled scoring was .00000763 nat. The accepted GPU decoder kernels used 44.16 seconds; compilation, input handling and controls brought accepted scoped wall time to 145.64 + 54.02 seconds.

Replacing c2 with A′ in the fixed F + .1q placement of the same writes gained .0906 [.0602,.1256] on the native judge, while still losing .0652 [−.0836,−.0481] against issued .510. IQR-rescaling the readers retained .0836 [.0572,.1146] of cross-scorer advantage. The interaction between scorer and false-rival origin was +8.16 nats [7.25,9.15] at matched query and Tanimoto band among 1,604 judged queries. Requiring both rival origins to be absent from both writers’ structure-prior and synthetic pools gives +7.66 [6.67,8.75], or +7.64 [6.65,8.72] after excluding measured-training rivals as well. F + A′ won .1074 on incumbent truths and gave up .1142 on 65 judged write-only truths relative to F + c2. Single-CE bags still benefited. These compare two scorers on c2-selected candidates, with shared f0 synthetic training lineage. They do not independently randomize which writer supplied the candidates. [Scores and binding](data/eval_lists/v1/q_aprime_step15000/binding.json) · [Scoring and exposure](data/tmp/toys_20261119/astra/challenge_f0_placement/cross_writer/scoring/RESULT.md) · [Rival-origin and issued outcomes](data/tmp/toys_20261119/astra/challenge_f0_placement/cross_writer/evaluation/RESULT.md)

The predeclared A′ single-promotion secondary versus .510 gained .00108 [−.00165,+.00460] native and .00813 [.00569,.01083] uniformly. All 71 improving targets were C3 and outside both writers’ eligible structure/synthetic pools. NP lost .00246, public gained .00416, e180 gained .01674. The prefit central public score weighting gained .01220, while feasible fourfold weights at the same 24 scores allow −.00458 to +.03713. Both evidenced gates remain below a credible positive native result. The exact one-promotion oracle against .510 has +.02131 native available, or +.00836 with first rank locked. [Alternate gating results and oracle](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/APRIME.md) · [Historical score weighting](data/tmp/toys_20261119/astra/challenge_f0_placement/policy/public_transport/aprime_result.json)

