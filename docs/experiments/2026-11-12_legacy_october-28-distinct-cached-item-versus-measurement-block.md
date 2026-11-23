---
date: 2026-11-12
line: legacy
arm: october-28-distinct-cached-item-versus-measurement-block
status: legacy
result: pre-registration only: v2/v3 item-allocation x noise-gate/mass-calibration hybrids on 2130 pairs; run MLQ15358 failed with no result, see 2026-11-12_legacy_november-1-failed-factor-swap-recovery-and-convex-blend.md
topics: forward-model, eval-protocol
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6732 at b2b89c7b
---
### October 28: distinct cached item versus measurement-block intervention reviewed and queued

MLQ15358queued,oneattempt/120soutercap,priority0/shared1,waitingforPG15355priority3. PGjobs,
prioritiesandholdsunchanged. No otherqueuepolicychanges orheld14787/14788release. Fourcells cross
v2/v3savedroundedconditionalitemallocation withv2/v3noisegate+masscalibration (threecheckpoint
measurement tensors). Same3cachedbuffers/2411requests/2130pairs/281queries; no neuralforward,
fit,originaldataexpansion,secondarypanel,nominationrescue orautomaticcontinuation.

Predictionbeforehybridoutcomes: itemv3/blockv2 retains>=.05563475equal-querywingain, half ofthe
observed+.1112695. Reportbothhybrids andinteraction; notanadditivecausalfraction. Bothoriginal
endpoints must firstmatch EVERY3072FP32spectrumscore bit perbuffer, thenall2411originalordered
CPUFP64sums and2130pairdecisions. Anyfailure isUNASSESSED; no tolerancewaiver/retry.

Budget:105sINT/110shardstop/115scleanup inside120sMLQ,8GiBobservedCPU/4GiBallocatedGPU/128MiB
ownedoutput. Conservativehash+mappedbinarylogicalcharge1,930,160,080bytes<2GiB; not measured
physicalpage-faultI/O. Forecast30–60swall isprospective,notaguarantee. Nine runner andtwofinisher
stdlibchecks plusRuffpass. Independentdesign/code/manifestreviewcaught andfixed missingtransitive
fragments.py binding beforelaunch; actualimportedroutes andpositiveFX/nativeInductor evidence are
mandatory. No payload/GPU executionduringpreparation; originalprimarynominationstaysfailed.

[Exact frozen source, protocol, budgets, review and submission](docs/history/forward-measurement-swap-2026-10-28.json).

Freshread-onlyKaggle APIs and localassetchecks stillfindnoA13/A3/v13listedentry; literalA13identity
remainsunverified. A3productionstage2boosters/overlay/validationbuildreceiptsabsent,14787heldand
14788dependent. Intendedownnotebookomittedfromlist/directstatusdenied,inaccessiblenotproofglobal
absence. No upload/inference/release wasperformed. [Actualreceipt](docs/history/kaggle-a13-status-2026-10-28.json).

