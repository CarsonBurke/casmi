---
date: 2026-11-09
line: legacy
arm: lb-forensics-probe-population-and-a3-w1-mechanisms
status: completed
result: LB forensics: A3 < W1 real at ~2.3 SD, best-supported share -.01..-.02 from env prior (e180 C2 -.017 +/-.007) plus non-transferring simulated C3; fixes: e180 in ranker training, drop clearing and env; RFX2 +.053 +/-.009 on e180 C2
topics: shortcut-leakage, prior-shift, popularity
moved_from: ABLATIONS.md line 9127 at b2b89c7b
---
## 2026-11-09: LB forensics — probe population and A3 - W1 mechanisms (completed analysis, CPU only)

Details: [lb-forensics](docs/history/lb-forensics-2026-11-09.md). Scripts are in `scripts/lb_forensics/` and outputs in
`data/tmp/lb_forensics_20261109/`. The public split's paired SD is about .013, so single LB differences below .025 are noise.

- **Population.** NP-last ranks non-members by popularity, so obscure PubChem-only truths score ~0 under it, exactly as
  e180 C2 truths do offline. Its .010 therefore caps *popular* non-members at about .05 (95%: .07-.08). It does not
  mean that almost every truth is an NP member.
  - Members .30-.68. Reachable no-DB truths .04-.17 (2 SE: 0 possible).
  - The rest is obscure, synthetic-like non-members, as in e180. The visible test molecules are all enveda-180.
  - This contradicts `NON_NP_SHARE` .22 popular clearing: cleared truths keep NP structure (env_ratio +0.8..+1.1 vs
    e180 -0.89). It also contradicts `TRAIN_POOLS` np/pub only, whose "e180 costs .024" was measured on a headline
    that weights e180 at 0.
- **Calibrated judge.** Stratum mixture on the simplex.
  - Effective dof ~4, pinned by the 4 probes; the weights are invariant to the system error tau.
  - LOO RMSE .025 vs LB_MIX .030/.037. Without P6 it is .024 vs .023; leave-family-out .046 vs .041.
  - It predicts A3 > W1. It is a veto for stratum regressions above .05 only, not a gate.
  - No probe-consistent mixture of eval cells gives W1 - A3 above +.015 (LB +.029).
- **Mechanism.** Exact per-query RR split by the kind of rival that moves past the truth (`mechanism_decomp.py`).
  - The env prior costs e180 C2 -.017 +- .007. All of it comes from guided-generated products that are more
    NP-typical than the synthetic truth. On pub C1 it lifts NP members over library truths (-.011).
  - Its offline gain is eval C3 (+.02..+.05) on deleted NP-DB truths.
  - mined8x + A3 stage 1 help e180 C2 (+.004..+.032) and cost C1 / np C2 (-.01..-.05, small cells).
  - Near-duplicate library leakage: not supported (C2 RR flat in truth library coverage above .6).
  - Serving-path audit: A3/P6 served `data/corpus`, identical to W1. Untested: T4 fp16 and the 5-fold-mean readout.
- **Reading of the LB result.** A3 < W1 is real at about 2.3 SD; the size of the gap is not resolved.
  - The best supported share is -.01..-.02, from the env prior plus non-transferring simulated-C3 gains.
  - The rest is within noise. The strata reproducing W1 > A3 > P6 are e180 x C2, PubChem-only and low NP-likeness.
- **Fixes implied.**
  1. Put e180 into ranker training and retire popular clearing.
  2. Ship without env unless it is retrained with (1).
  3. Train with a C3 share near the probe-implied reachable share, not .39, or use the label-shift adaptation.
  4. fp16 and fold-mean parity checks.
  - RFX2, trained with e180, is +.053 +- .009 on e180 C2. It was pre-registered at .461 [.42, .50] and predicted > A3.

