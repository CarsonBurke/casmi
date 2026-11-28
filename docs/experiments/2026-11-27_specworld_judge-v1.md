---
date: 2026-11-27
line: specworld
arm: judge-v1
status: running
result: unknown
topics: architecture, neural-ranker, shortcut-leakage, eval-protocol, speed
---

## 2026-11-27 · SpecWorld ComplexJudge

The [frozen design](../specworld-design.md) moves Stage 2 off archived pointwise
scores. The [frontier autopsy](2026-11-26_codex-frontier-autopsy_frozen-frontier.md)
found 117 same-formula cases among 120 shared Top-5 misses, with much more
unexplained TIC than other matched pairs. The [centered Stage 2 graph refit](2026-11-27_stage2-v6_consensus-tcv8b.md)
found a W1 K128 lift and failed NP500 SwapGuard. `casmi.records find 'SpecWorld'`
and `find 'unexplained TIC'` identify those scopes and the [operator audit](2026-11-26_codex-multistep-tic_frontier-residue.md).

### Prediction and decision

Stage 3A reads peak and analog context with physics-conditioned atom queries.
Within formula, compare independent peak support, the best rival's total
explained mass, and the minimum rival unexplained TIC. Stage 3B tests exact
membership of full WL hash tuples and estimates both directed motif readouts
before taking their difference. Expect the largest gains on reachable
same-formula shared misses. Compare an independently locked Stage-3A-only
read to the complete judge on the exact same bags. The decisive metrics are
MRR@25 and paired family intervals on W1 disjoint, NP500 and H1; on NP500 the
raw limits are perm <= .095 and median rho <= .15. The 117-query subset is
diagnostic and remains outside model selection. The wrong-spectrum difference
penalty reduces pair preference; the numerical gate is an empirical test.

Training deletes the DB truth roles in 30% of bags, keeping any generated truth
role. One marginal softmax trains the pure-spectrum scores and the absent
class. The three optional source coefficients are calibrated on an independently
held V4 split, against frozen spectrum scores. This phase does not read the
sealed H2 path or use NIST, PubChem SIDs or external model weights.

### Component profile

Before joint trunks and a V4-signed generated fit roster, profile the isolated
d128 model on the existing V4 physics adapter and its signed matched wrong
acquisitions. This path uses only V4 catalogue rivals and provides no conclusion
about DB+Gen training or the hard gates. Use B=4, K=16 and 20 measured updates
after five warm updates. Estimated work is 10–25 GFLOP/update (both views, adjoints
and exact motif lookup). The arithmetic floor is about .11–.28 ms/update at
90 TFLOP/s, with chemistry reads, projection and optimizer overhead expected to
raise the observed update time to 15–80 ms. Host anon prediction 4 GiB (minimum
about 2 GiB for the active V4 reader/roles and resident runtime), VRAM prediction
2 GiB (minimum about 0.5 GiB for fixed optimizer/context and live activation
tiles). Use priority 2, four CPUs, 6G host and 4 GiB VRAM through gpuscope.
