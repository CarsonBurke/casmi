---
date: 2026-10-26
line: legacy
arm: october26-per-acquisition-forward-metadata-weighting-stopped
status: legacy
result: per-acquisition forward metadata weighting STOPPED: far-tail reduction 1.305-1.324% (90% env -.481 to +3.052%, needs >=10%); sampled-list RR delta -.000448..+.000120; NP +.00798, PUB -.00289..-.00215
topics: forward-model, spectrum-density
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6395 at b2b89c7b
---
### October26: per-acquisition forward metadata weighting STOPPED (MLQ15084/15085, conditional sampled lists)

Recovered P4 from directions_20261025/proposals_evidence.md. On1,413 excluded-identity C2/C3 truth-present queries with up to80 frozen uniform same-formula rivals, compiledBF16 forward-v2 grouped-batch export produced290,702 acquisition occurrences (7 unsupported from5 invalid rivals). All127,266 supported candidates' exported sums match productionLL/score/mean-explained bitwise. Perquery metadata weights were five-fold truth-identity cross-fitted, fixed linear-softmax/ridge.01, equal-query logistic loss, no tuning.

Primary weighted far-tail reduction1.305–1.324%,90% paired identity-bootstrap envelope−.481% to+3.052%;required≥10% and positive lower bound, soSTOP. Sampled-list expected-tieRR delta−.000448..+.000120,90%envelope−.003543..+.003265;3definite top25rescues/5losses. NP+.00798RR,PUB−.00289..−.00215. Multiacquisition907queries:2.87%tail reduction,CI−1.37..+6.31%. Query-wide best-single-acquisition labeloracleRR.5171 versus sum.4589 shows selector headroom, not implementable gain. C1 descriptive, excluded from fitting. Allquery/pair denominators retained with conservative unknown-score/band bounds; historical repeated inspection and conditional truthpresent lists preclude pristine outer/fullchain/LB claims.

GPU15084 started22:33:17.670UTC,succeeded80.808slease/76.648sPython,5.44GBpeakCUDA. CPU15085 succeeded4.351s. Earlier15078failed startup5.348s beforemodel load (allocator ordering corrected);15080closed at numericaladmission after120.639s (.1606nat singleton/grouped discrepancy>.05;0/217materialpairflips), noqualityreadout. Distinct groupedexport resolves exact occurrence extraction with allcandidate native-tensor conservation,maxabs0,not a relaxed parity claim. GPUleases total206.795s. No source edits/holds/submissions changed. Full protocol, failures, arrays, decision and independent review:data/tmp/gpu_recovery_20261026/RESULT.md. Stop metadatarecipe; conditional acquisition modeling remains open; new forwardhardnegative evidence and lead's separate v3_set assay/repair remain distinct directions.


