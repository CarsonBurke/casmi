---
date: 2026-10-24
line: legacy
arm: october24-env-s-increment-given-mined8x-is-about-zero-at-the
status: legacy
result: env's increment given mined8x is about zero at the judge (A2 ~ A3 -.0005 judge; Cenv-C judge +.0005 [-.0063,+.0069]); closed on cached data, A3 carried unchanged
topics: catalogue-prior, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6079 at b2b89c7b
---
### October24: env's increment given mined8x is about zero at the judge; closed on cached data, no run (exploratory)

Status: cached analysis plus an independent red-team; no queue use. Packet `data/tmp/env_increment_20261024/` (README).
Question: does env add anything given mined8x (A3 against the cancelled A2), and is there a cheaper screen than A2's bag8?

- Noise floor, measured on Cenv − C (env given v3_frag):
  - Offline: headline +0.0072, se 0.0046; e180 +0.0056, se 0.0097; np +0.0228, se 0.0078; pub +0.0021, se 0.0055.
  - Judge: +0.0005 [−0.0063, +0.0069], se 0.0041 (about 0.0034 query sampling, 0.0023 test composition). The
    re-implementation reproduces judge_a3.json exactly.
  - Matched env-toggle single fits (`guided/s2.log` vs `v10_iso/bag_env.log`): +0.0059 ± 0.0029 headline.
  - Matched A3 − C fits: judge sd 0.0019, e180 sd 0.0106.
- What a short run can resolve (inferred, assuming A2 fits are as noisy as A3's):
  - One matched fit detects only |env × mined8x interaction| ≥ about 0.006 headline or 0.004 judge; two fits, about
    0.0045 / 0.003. Neither resolves e180.
  - A fold-slice screen (one of the 5 fold boosters) is dominated. Matching needs 4 threads, the same wall time as a
    full fit, and it carries √5 the query noise.
  - Even the full A2 bag could show env passing (+0.005 judge) only if the interaction were about 9× env's judged
    effect given frag. That is a question of the prior, not of noise.
- Interaction, cached:
  - The per-query covariance of (Cenv − C) and (A3 − Cenv) is −0.0052 (se 0.0008), about −0.0047 beyond shared bag
    noise. It sits on e180 (−0.0069) and pub (−0.0039), not np.
  - Read as interaction, env given mined8x is about 0.67× env given frag: headline +0.005, judge +0.0003. It is not
    separable from env and mined8x helping different queries.
  - Env's judged effect is +0.0026 on queries where mined8x raises the truth in stage 1, and −0.0026 where the
    truth's stage-1 rank is unchanged.
  - Red-team prior: |interaction| ≥ 0.0045 judge has about 5–10 % probability, more likely negative.
- Additivity point estimate: A2 ≈ A3 − (Cenv − C), giving judge +0.0129 and headline +0.0171 against C. The expected
  A2 − A3 is about −0.0005 judge, inside the judge's model error.
- Decision (value-of-information, not acceptance):
  - Carry A3 unchanged. Knowing A2 exactly is worth about 0.0006 expected judge, one fit about 0.0003.
  - Only a strongly negative fit result would change the action. If a run is wanted, the one-sided rule is in the
    README.
  - Dropping env would forgo np, its strongest and most test-like pool (+0.023 offline), where the covariance is ~0.
- Tooling: `matched.py` (validated exactly against halfbag.json and the gate on A3 − C) and `env_fit.sh K` (one
  bounded matched fit into `fits/A2`, not queued).
- Next, judgement: build A3 as the judge-cleared submission candidate under the plan's final-submission rule
  (judge +0.013 against C; nothing submitted since October 8).
  - Missing artifacts: the unguided stage-1 seed picker refit on v3_mined8x (P1 stage 02b, about 15 CPU-min, never
    run); A3's production stage-2 boosters (one fit with `--model-out`, as `v10_g/fit.sh`, with env, about 10
    CPU-min); and the overlay packaging.
  - The test-time guided pool is the untested residual.

