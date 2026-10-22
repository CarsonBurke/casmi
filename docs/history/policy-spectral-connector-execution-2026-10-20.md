# Within-policy connector execution, October 20

MLQ14220 admitted queued/zero attempts, normal priority0, max_parallel_runs1/max_attempts1,
scheduler900s, external GNU group SIGKILL890s. This is the new policy-consistent scientific
comparison defined in the [frozen protocol](policy-spectral-connector-2026-10-20.md), not a reset
of original14095. All original failure receipts/gates remain closed. No scientific outcome exists
at queue admission.

Packet: `data/tmp/connector_followthrough_20261020_v1/`; actual handoff `execution/queued-job.json`.
Runtime232f820543c87213bdbb7ac4ae07952016c19d027c9c8fccf093a61dcd547eec;
request846527f9ff0e2451bb8e35588cdc4c07594f0ea4dfe86a6ef34db6ea10252cb9;
spec8bf939a92fa2b67a35a6ff8400d3e37fd11cc0dc241775b9f115609741bc3a60;
launcher76af05af59b4bee93841f2451568099abc6a99b6ecc4c2fab0f1ddd33fd85562.

Independent method/source and runtime reviewers approved the actual frozen packet and intended
queue command. Root125 focused CPU tests passed8.93s; consumer/tests Ruff clean. Root and runtime
reviewer each exercised frozen launcher→one-use synthetic authority→actual consumer --qualify-only;
full source/data reconstruction and recursive14112/14179 audits passed with zero model calls in
91.436/104.772CPU wall-seconds. These are preparation costs outside the model lease, not model
throughput; the900s actual lease repeats mandatory reconstruction and counts it. Runtime qualification
exceeded the100s prospective phase allowance, which is an accounting estimate, not an individual
resettable cap. Total900s remains unchanged. All60 original dirty-file hashes matched before submit.

The shared GPU had other repositories' active leases; only this authorized normal-priority job was
submitted. No shared queue policy, running job, held work, checkpoint, original source packet or
stopped B1/sampling/full-chain workload was changed.

## Completed comparison and decision

MLQ14220/attempt11380 succeeded once, exit0,374.251s by scheduler timestamps, under unchanged
900/890s caps. Consumer receipt366.066s excludes later bundle publication/process shutdown;
supervisor373.568s and final phase368.688s are different scopes. Startup107.767s, all22 inverse
exports admitted135.047s, exact zero-offset memory160.027s and BOTH actual first backwards
admitted255.425s. All first-step connector gradients were present and finite; only output.weight
and output.bias were nonzero, as expected from zero output initialization. Generator gradients0;
its parameter digests matched before/after the complete task. All initial connector parameter
hashes matched14179; all22 inverse feature audits exactly matched14095 BEFORE generator policy.

Both arms completed all12 epochs/192 updates,384 total. Selection chose epoch4 for both using only
the128 selection identities/equal-K4 target token NLL. Direct selected NLL.4811774, pooled.4858553;
training losses continued down through epoch12 while later selection losses increased. These
curves do not identify a unique failure mechanism. All68040 held scores/2802240 active predictions
completed; pooled genuine/swap memory and string scores were exactly identical (max difference0).

Root and independent numerical/method reviewers each passed the actual frozen consumer's complete
CPU audit: recursive14112/14179 source/native-byte replay, exact case/view/first-EOS arithmetic,
selection epochs, checkpoints, feature hashes, parameter/gradient admissions and readout. Independent
raw-score aggregation reproduced the primary results. Complete bundle SHA
3a58c57cad19fc40336f96d19be41b242ddd78af17c4b36caa3893f626df46d6.

| Role,128 queries each | Direct−pooled mean margin | Positive direct−pooled | Genuine−swapped mean margin | Direct−U mean margin | Direct rescues/losses | Pooled−U mean margin | Pooled rescues/losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | +.280035 | 66 | +.258596 | −1.946858 | 2/7 | −2.226893 | 5/13 |
| Selection | −.214807 | 63 | +.302565 | −1.458381 | 7/15 | −1.243574 | 9/17 |
| Evaluation | +.058571 | 67 | +.332088 | −1.581143 | 6/9 | −1.639714 | 8/12 |

**The evaluation mechanism forecast failed ALL three components:** mean direct−pooled missed1nat
by.941429;67 positives missed72 by5; genuine−swap missed1nat by.667912. The separate practical gate
also failed both components: mean direct−U−1.581143 and rescues−losses−3. All held roles fail both
gates. Do not substitute selection/development or a favorable subset for the fixed evaluation.

Evaluation direct−pooled median+.128522 with heterogeneous effects: q1399−8.855393 versus q1305
+6.477532. Genuine−swap was positive78/128 and≥1nat28/128, ranging q1349−3.507738 to q1384+5.130078.
These observations allow modest input dependence; they do not satisfy the forecast or establish
population chemical localization.64 mutual donor pairs include33 sign-discordant direct−pooled
pairs and30 positive pair means;32 shared formula groups further limit independence. Full per-query
magnitudes, identities, library/domain cells, donor pairs, threshold indicators and rival exposures
are in execution/scores/readout.json and the original plan. Evaluation remains entirely128peak
Enveda180/timsTOF; no broader acquisition/generalization or MRR result.

The loss and margin readouts disagree in a scientifically useful way. Evaluation truth raw token
NLL improved by.042568 direct/.039314 pooled versusU. Constrained truth support rose1.531210 direct
and1.438530 pooled, but best-wrong support rose3.112353/3.078245; their differences produce the
negative margins above. Direct−pooled truth support+.092680 and wrongmax+.034109 leave only
+.058571 net. Genuine−swap truth support+.158496 and wrongmax−.173592 produce+.332088 net.
Thus improving target likelihood did not improve this fixed-rival discrimination task.

**Decision October20: do not adopt either head or continue this unchanged likelihood-training
recipe.** The forecast is falsified for this fixed protocol/population. This does not establish
absence of useful information in peak states, a universal objective failure or a globally optimal
architecture. The comparison uses one frozen inverse/generator pair, one connector/objective/exposure
and selected conditional C1 population. A future discrimination-aligned connector would need a new
prospective design with held-identity-safe negative selection and the same genuine/swap controls;
these results do not authorize calling it effective. No further fit, sampling, full-chain or
production change follows. Original14081 failed rescue gate remains failed.

Selection and end readout both used the factorized route, but their candidate batch/padding contexts
differ. Final−selector target NLL was−.000184756 direct/−.000170455 pooled, reported descriptively;
no full/factorized/cache/backward equivalence is claimed. Direct's absolute context discrepancy
(.000184756) exceeds the epoch5−epoch4 selection gap(.000150128). This flags close-checkpoint
sensitivity; it does not establish that another batching context would select a different epoch.
Keep the prospective epoch4 selection, with no outcome-driven reselection. Descriptive equal-formula
weights across all32 groups give direct−pooled+.10526 and genuine−swap+.28212; neither replaces
the fixed query-weighted endpoint. The new within-policy U is not archived originalU. The successful14179 initialization contract remains an engineering result.

Evidence: packet reviews/result-numerical.json and reviews/result-method.json; terminal scheduler,
stdout/stderr and child-exit receipt in execution/; root-result-audit.json and descriptive-summary.json
hold compact provenance and decomposition. All60 protected original dirty-file hashes match after
execution. No queue setting, held work, original checkpoint/source/result packet, B1 or production
artifact was changed. The sole attempt and unused525.749s allocation are closed.
