# Forward fragment-attention checkpoint assay, October 26

Actual job **15089** is queued, priority 0, one shared lease, one attempt and 900-second wall limit.
No model scores exist at this receipt. Its independent group guard interrupts at 880 seconds and
kills at 890; outer resource/termination receipts preserve failures and incomplete outputs.
No A3 hold, dependent job, queue policy, training run or Kaggle submission was changed.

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
