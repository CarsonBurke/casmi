# Forward fragment-attention checkpoint assay, October 26

**Closed at control admission; treatment unrun.** Job15089 failed before the model script because
its outer wrapper assumed `/usr/bin/time` existed. That startup consumed0.589 seconds. A reviewed
startup-only amendment substituted standard-library child resource accounting, preserved all old
files, and shortened the replacement cap to899 seconds (aggregate maximum899.589<=900).

Job **15094**, attempt12041, actually started at **2026-10-26 22:44:46.889 UTC**. It completed the
full127,271-row forward-v2 control (127,266 supported), nativeBF16 compiled, in51.602 model-stage
seconds. It then failed the fixed cached-rank admission before loading/scoring v3_set. There is no
fragment-attention scientific result, and this does not falsify that architecture.

Measured lease59.991 seconds; both leases total60.580 seconds. NativeCUDA allocation peaked at
5.444GB (decimal). Waited-child accounting records93.879 user+64.915 system CPU seconds, maximum
child RSS8,159,212KiB (not simultaneous summed-worker memory). CPU affinity was eight, workers and
threads four, compiler two. No A3 hold, dependent job, queue policy, training or Kaggle action changed.

The question is whether the historical forward-v3_set checkpoint improves hard-rival discrimination
that its tied likelihood validation never measured. Baseline: forward-v2 best step 5180. Treatment:
forward-v3_set best step 5772, two fragment-relation attention layers. The old run was autoculled
at step 6216 and cost about 4.7 times as much per training step. This is a selected-recipe checkpoint
comparison, not a matched-step architecture intervention, and is distinct from inverse alternatives.

Main's model lacks the trained fragment-layer configuration. The packet therefore freezes the
archived W1-compatible source that supports it. Metadata-only strict checkpoint loading admits both
models with no missing/unexpected tensors (140/140 and 166/166), with CUDA uninitialized. The task
never drops unknown configuration fields or reconstructs an architecture from guesses.

The full pre-existing assay contains 125,684 pairs, 127,271 candidate/query rows, 1,587 queries and
3,620 spectra. One stored truth representative/tautomer and up to 80 sampled same-formula rivals are
retained exactly. No new candidates or truth insertion. The primary is the 2,130 complete-case far
pairs lost by saved A3, over 281 queries. It includes 158 C1, 1,091 C2 and 881 C3 pairs; class strata
are predeclared and no pristine holdout/generalization claim follows. Primary losses were already
inspected, and the checkpoints were historically selected on their own development criteria.

Scores are summed forward log likelihoods, with half credit for exact pair ties. Primary readouts
are equal-query and pair-weighted truth-win rates, plus NP/Pub/class strata. Fresh v2 must first
have primary pair-win drift <=0.005 and outcome discordance <=0.01 against cached v2. This is an
operational rank admission, not bitwise numerical equality. Report per-spectrum likelihood changes.
No tolerance is selected after outcomes and failure stops before treatment scoring.

Nominate new evidence only if all three frozen gates pass:

- Primary equal-query win improvement >=0.03.
- Treatment primary pair-win rate >=0.55.
- Near-isomer pair-win delta conservative lower bound >=−0.01.

The prospective point forecast is +0.02 equal-query win, treatment pair win about 0.391 against
cached 0.370892; qualification probability 5–10%. The high-value gate is ambitious relative to that
prior. Failure stops or parks this checkpoint comparison; success does not authorize a ranker fit,
new training or adoption. Full-chain/MRR value remains a separate question.

There are five preknown unsupported rival structures. Both score tables must reproduce exactly
those keys, with no new missing rows. All primary rows are supported. All 125,684 secondary pairs
remain in denominators, with unconditional win/delta bounds rather than a supported-only headline.
The common molecule cache already contains every key: cache preflight took 0.96 seconds with zero
featurizations. The selected-spectrum witness binds 378,809 peaks, CE/offsets, positional metadata
and adducts; it does not claim a full multi-GB store hash.

Both models use the same archived compiled native-BF16 scorer. Four workers/threads, compiler two
and an eight-logical-CPU affinity cap bound host work; aggregate CPU and maximum RSS are recorded
by /usr/bin/time separately from wall time. Minimum free VRAM is 22 GiB before model loading.
Prediction: 240–720 seconds including setup; uncertainty is compilation and fragment-layer cost.
No CPU neural or precision/eager fallback, rebuilding the cache, panel reduction or retry.

Exact local source/data/protocol/review and submitted argv: `data/tmp/gpu_ablation_20261026/`.
`protocol.json`, `manifest.json`, `review.json`, CPU preflights, `submission-seal.json`, `submission.json`
and `job.json` preserve admission. Model outputs, if complete, will be `control.parquet`, `arm.parquet`,
`paired-results.parquet` and `result.json`; `terminal.json`, `guard-terminal.json` and `resources.txt`
record failures and costs. Class readout code was sealed before model start.

## Actual gate failure and independent diagnosis

The cached primary pair-win rate was0.370892; fresh pair-mean shift is−0.000469, within its drift
limit0.005. But23/2,130 primary pair outcomes differ (1.079812%), over the fixed1.0% discordance
limit. Nineteen queries contribute;12 cached wins become losses and11 cached losses become wins.
Equal-query win change is−0.003139. Largest absolute flipped margins are0.087534nats cached and
0.048466fresh. The numerical gate remains failed; no tolerance is widened or old assay retried.

All145 current input/source bindings and the selected-spectrum witness still match. Critical
forward source bytes match the original P1 scorer, including default library conditioning. Original
cached scores came from two larger candidate passes; this assay recomputed data-dependent batch
shape and packing on its smaller union. Compiled-BF16/batch dependence is plausible, not uniquely
localized. Historical stored A/B jitter has zero flips on802 shared primary pairs; fresh scoring has
seven there, so it would overstate the evidence to call this proven ordinary historical jitter.
The complete control table is retained as a distinct producer record, not silently substituted for
old cached scientific baselines.

Exact actual evidence: `failure-analysis.json`, `failure-review.json`, `control-parity.json`,
`control-receipt.json`, `scheduler-terminal-v2.json`, `resources-v2.json`, `terminal.json`,
`guard-terminal-v2.json`. Initial startup evidence remains in `failed_startup_15089/`. Both independent
reviews cover their exact sources and actual failure; the treatment file does not exist.

## Completed alternative: bounded forward-negative readiness census

A separate CPU census took1.725 seconds at four threads, reading65.63MB projected compressed data
under a128MiB bound, without models, jobs or featurization. The mined table has12,759,721 rows,
not the earlier rough1.4M-row cost assumption. Of these,10,760,104 are same-formula rows owned by
260,773 eligible training owners, **before** key exclusions. Original forward eligibility reconstructs
263,236 owners/1,914,339 spectra with zero validation spectra retained.

The inspected first32 row groups contain3,926,080 key rows and1,964 held-out-key rows needing
exclusion. These are partial literal-key counts, not a full approved training view or canonical-equivalent
exclusion qualification. In the two-group spelling
witness,542 candidate rows are positively known usable through the existing assay cache;206,024
are **unwitnessed**, not known absent. The full cache index was not scanned and no cache coverage
estimate follows. Mined rows carry no source flags; allowed-source permission was not inferred.

Current forward training minimizes `−spec_ll`; its ranking manifest selects evaluation checkpoints,
not a mined-negative/two-sided objective. The stronger next direction is source/exclusion-qualified
real same-formula discrimination with likelihood anchoring. It needs a real training view and loss
implementation, rather than blindly scoring12.76M rows or repeating the failed architecture assay.
Evidence and physical-row/projection ledger: `negative-census/{report.json,bindings.json,census.py}`.
No new mining/training job is qualified by these counts. Existing research authority for genuinely
qualified new experiments remains distinct from this closed trial.

The adjacent JSON receipt binds source, actual scheduler/resource/failure records and independent
CPU reviews. The failed cached-control gate is an operational prerequisite failure, not a
scientific rejection of fragment attention. Ordinary qualified research authority remains; no
unqualified new fit, retry or A3 release follows from this record.
