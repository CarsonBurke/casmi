---
date: 2026-11-11
line: legacy
arm: e2s-s0-exact-log-z
status: legacy
result: exact log Z adds only +.010 pub all (+-.003), e180 +.034, np -.004; near64 .510 -> .524, no >=.05 jump; ~80% of deficit to fwd_readout already vs fwd_ll, so it lies in the likelihood
topics: neural-ranker, forward-model
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10762 at b2b89c7b
---
### E2S s0, exact log Z (2026-11-11; agent e2s-build; jobs 19755/19756/19757; `data/tmp/e2s_20261109/s0/gap_exact/`)

s0 rescored with Z summed over each query formula's whole subformula space (`casmi.e2s.exactscore`; no token
draw), at fixed weights. Paired against sampled Z: validation e180 .712 -> .734, other .249 -> .260, near64
(truth in store) .510 -> .524. Training molecules: near64 e180 .793 -> .811, other .625 -> .639; the
train-validation gap is unchanged. Evaluation: pub all +.010 +- .003, e180 +.034 +- .009, np -.004 +- .006.
Predicted near64 jump of >= .05 did not happen. On identical A3 rows (all / near64): pub s0-exact .140/.374,
fwd_ll .280/.576, fwd_readout .332/.616; np .042/.197, .164/.414, .246/.488; e180 .388/.746, .695/.878,
.767/.901. No-proton (245 q) database rivals .220 vs fwd_ll .472. Exact Z is worth +.01 to +.03 and closes
about 5 % of the deficit; about 80 % of the deficit to fwd_readout is already present against fwd_ll (plain
fwd-v2 likelihood), so it lies in the likelihood, not in the listwise head. Note: the two sampled tables
compared were the same draw. Cost of exact Z: 165-534 GPU-s per 2.7-8.3M rows.
Reading (reasoned, not separated yet): s0 trains only the per-query candidate softmax, with no per-peak
likelihood term, whereas fwd-v2 trains maximum likelihood on every peak over each candidate's own enumerated
bond-cut fragments; and s0's subformulas reach the structure only through 16 slot vectors, not through the
atoms and bonds that form them.

