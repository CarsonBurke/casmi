---
date: 2026-10-26
line: legacy
arm: october26-forward-fragment-assay-closed-at-cached-control
status: legacy
result: forward-fragment assay closed at control admission: 23/2130 discordant pairs = 1.0798% exceeds 1.0% (primary pair-win drift .000469 passes .005); v3_set arm never ran, no architecture or MRR verdict
topics: forward-model, eval-protocol, compute-infra
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6430 at b2b89c7b
---
### October26: forward-fragment assay CLOSED at cached-control admission; arm unrun

ActualGPU15094/attempt12041 started22:44:46.889UTC. Full127271-row control (127266supported)
finished nativeBF16compiled in51.602s; v3_set neverran. Frozen primary pairwin drift.000469
passes.005, but23/2130discord=1.0798% exceeds1.0%, so closed before treatment.11gains/12losses
over19queries, maximum flipped cached/fresh rawmargins.08753/.04847nats; querymean delta−.003139.
No tolerance relaxation, arm retry, architecture verdict or MRR claim.

Initial15089failed beforemodel script because rootwrapper assumed absent/usr/bin/time. Its.589s
lease/evidence is preserved. Reviewed startup-only standard-library wrapper15094 had899s cap,
keeping aggregate maximum under original900s; actual59.991+.589=60.580s. GPUpeak5.444GB; waited
child CPU93.879user+64.915system seconds, maxchildRSS8159212KiB, not summed-worker memory.
All145currentbindings/selectedspectra stillmatch. Criticalsources match originalP1; changedbatch
geometry is plausible but unlocalized. Historical802pair jitter had0flips versus7fresh, so no
claim that knownjitter alone explains this. Completecontrol/table/independentreview retained.

Usefulalternative CPUcensus:12,759,721minedrows,10,760,104training-owner sameformulabeforekey
exclusions;263236owners/1914339spectra,0validation spectra. Only32groups hadkeyexclusioncensus;
1964heldout-keyrows need exclusion. Sourcepermissions unresolved; unwitnessedcache rows are not
missing. Currentforwardtrainer hasNLLonly, no ready mined-negative/two-sided objective. Full
mining cost was previously understated (~1.4M); newsource-qualified trainingview/loss is next,
not an unqualifiedGPUfit. Census1.725s/65.63MBprojectedreads/4threads/0modelsorcachebuilds.

[Actual receipts and blocker](docs/history/forward-fragment-assay-2026-10-26.md);
`data/tmp/gpu_ablation_20261026/failure-analysis.json`, `failure-review.json`, `negative-census/`.
A3holds14787/14788 and closedDiffMS untouched. RA2 CPUselftest correction15090 passed separately
undermaintenance ownership; no repair bag orGPU continuation implied.

