---
date: 2026-10-19
line: legacy
arm: zero-offset-numerical-mismatch-reproduced-probes-perturb
status: completed
result: zero-offset numerical mismatch reproduced: head memories differ from U in 163839/163840 values (max abs .031), probes perturb outputs (U max .087), no stage localised; boundary qualification fails
topics: compute-infra, generation
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 5782 at b2b89c7b
---
### 2026-10-19: zero-offset numerical mismatch reproduced; probes perturb outputs

MLQ14112/attempt11281 succeeded once203.851s, consumer199.122s, under300/290s standalone cap.
Allfour original feature hashes and advanced-indexed inputs match. Both unchanged head memories
finiteFP32/masks/dtypesmatchU, but163839/163840valuesdiffer, maxabsolute.03125215/RMS.00355494;
direct and pooled are bitwiseequal to each other. Probed residuals finitezero and all corresponding
stages equal acrossroutes, but EVERYownprobe final differs (Umax.08694661, headmax.08855584).
Preregisteredboundaryqualification thereforefails; NOoriginalstage localized. Root and two native
independentCPUaudits pass bundle76f605ad...83e3b13. Scientificconnectorforecasts remainUNTESTED,
14095failedgate/cap unchanged. Source-backed nextproposal is ONEdistinct cast-preservingcompiler
policy package, same savedinputs/initialparams, threeencodercalls/noinverse/census/fits,120/110s
prospectivelyreviewed beforeadmission; reportnewUchanges, nolibdevice/castuniquecauseclaim.
[Actual numerical result](docs/history/connector-zero-offset-diagnostic-2026-10-19.md#completed-numerical-result).

