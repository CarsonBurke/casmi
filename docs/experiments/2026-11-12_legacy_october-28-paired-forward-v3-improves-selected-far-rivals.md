---
date: 2026-11-12
line: legacy
arm: october-28-paired-forward-v3-improves-selected-far-rivals
status: legacy
result: v3 vs v2 on 2130 selected A3-lost far pairs: pair-win .370 -> .464 (+.094), equal-query win +.1113 [+.0726,+.1499] but frozen nomination bar .55 FAILS; cached partial-list RR .394 -> .476
topics: forward-model, neural-ranker
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6691 at b2b89c7b
---
### October 28: paired forward v3 improves selected far rivals; nomination stops, cached partial ranking improves

MLQ15327/12221 SUCCEEDED exit0:107.415slease,106.858185ssupervisor/106.739547schild.
All2130fixed A3-lost farpairs/281queries/2411requests are scored in both arms,3actualbatches,
5136acquisitionoccurrences. Pair-win v2.369953→v3.464319 (+.094366),367rescues/166regressions,
622bothwin/975bothlose/no exactties. Equal-query win .363557→.474827, delta+.1112695;
107queries improve,45worsen,129unchanged. Paired-querySE.0235133, descriptive90%normal interval
[+.072594,+.149945]; selection/checkpoint/training uncertainty is not represented. Forecast+.02
and v3pairwin.391 were too low. Frozen nomination FAILS: .464319<.55, despite delta>=.03.
No secondary/full-pool scoring, nomination or adoption follows; old numerical failures stay failed.

Independent small-receipt/source audit verifies all4compiled invocations,zero graphbreaks,FX0/2,
exact2uniquecompilerprograms,source/runtimepins,unchangedmodelstates and exactacquisitionorder.
Reviewed producer enforces all-six native output repeats and first-buffer qualification/full parity;
independent review did not reread .pt/.npy payloads or rerun that GPU evidence. ObservedtreeRSS
5,048,238,080bytes; ownoutput2,374,996,827bytes. Waitedleader CPU86.058141user+8.582059system,
supervisorCPU15.588767s separately. GPUpeak and per-arm latency were not measured. Prior15225
5.240s remains charged; combinedactual112.655s, below original660sallowance.

New cheap cached experiment: exact scored primary partiallists (2–62candidates,median5), same
storedtruthgraph and no insertedtruth/newcandidate/query. Untruncated expectedRR .393821→.476294
(+.082473); partialtop1 42/281→71/281 (44rescues/15losses). This is NOTMRR@25 or full-listMRR.
PubC3 is strongest:81queries/533pairs,partialRR+.143977,16top1rescues/2losses,pair-win.579737.
PubC2 remainsweak:108queries/846pairs,partialRR+.045784,pair-win.353428. Both np/pub point
estimates improve, but NPtop1's +2/65 descriptive90%interval crosseszero. All2130pairs arefar
(a<.4); no near-rival inference. Dropping10mostfavorablequeries leaves+.078475 equal-querywin,
a label-selected concentration check, not a deployment estimate. Prediction>=120improvedqueries
missed(107); prediction positivepartialRR/top1 inbothpools passed only aspointestimates.

Cost: one9,941,854byte SHA-verified originalpairfile read under16MiBcap, onlymetadata decoded;
.639sextraction/.094sstdlibarithmetic. No fit/neuralrun/resampling or otheroriginaldata scans.
Independent recomputation verifiesallwins/queryreadouts. Decision: selectedcheckpoint nomination
closed; conditionalfragment-relative discrimination is now a useful componentresearch bet, with
measurementcalibration and stage2transfer unresolved. Nextdistinctmechanismtest crosses saved
itemallocation withnoise/masscalibration on the samebuffers, <=120snormal/shared1 MLQ, noNNforward,
subject to exactendpointbyteparity beforehybrids. This cannot reopen the oldnomination gate.

Evidence: `data/tmp/forward_primary_result_20261028/{admission-review,paired_diagnostic}/`;
[bound result/current direction](docs/history/forward-primary-result-2026-10-28.json).


