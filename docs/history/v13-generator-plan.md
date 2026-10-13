# v13 plan: a learned generator for novel compounds (2026-10-10)

W1 (0.484, first on the public LB) proposes class-3 candidates by fixed one-edit rules from database seeds
(`casmi.generate`). Its posterior loss budget is dominated by structures no system of ours proposes: Z 0.296 of
the test, plus C3 absent 0.036. The question this plan answers is whether a learned generator that reaches
beyond one edit can recover part of that mass, and how to build it.

## Why reopen generation (the v10 decision was conditioned on an unrepresentative eval)

v10 (W8, `ABLATIONS.md` "W8: generation beyond one edit, not built") declined generation work because 77 % of
the eval's C3 weight is already in the pool, so ranking was the larger loss there. That holds for the eval, but
the eval's C3 is known structures held out with their relatives kept. Measured against what newly reported
natural products look like (`data/tmp/v13/novelty/`):

- **Time split.** LOTUS structures first reported 2020 or later (every reference dated from its DOI; 3,174 in
  the structure DB), against the 463,314 COCONUT/LOTUS structures not in that set, Morgan r2 Tanimoto to the
  nearest one:

  | set | n | q10 | q25 | median | q75 | >= 0.7 | nearest one edit's mass away |
  |---|---|---|---|---|---|---|---|
  | recent NPs (2020+) | 3,174 | 0.44 | 0.54 | **0.675** | 0.79 | **0.44** | **0.36** |
  | eval np C3 | 97 | 0.66 | 0.77 | 0.81 | 0.87 | 0.87 | 0.59 |
  | eval pub C3 | 585 | 0.52 | 0.67 | 0.81 | 0.90 | 0.72 | 0.47 |

- Our generator's recall by nearest-seed similarity (`docs/history/design-before-2026-10-09.md`) is 0.20 below
  0.5, 0.31 at 0.5-0.6, 0.53 at 0.6-0.7, 0.72 at 0.7-0.8. Applied to the recent distribution, the edit
  generator's reach on genuinely novel NPs is about half of what the eval suggests.
- W0 (database-free products first, 0.074 against 0.135 predicted) is consistent with this: the hidden C3 is
  further from known structures than the eval's, so one-edit products rarely hit. It is evidence against the
  edit generator's reach, not against a learned one.
- The formula is not the obstacle: the truth's formula is W1's top-ranked formula for 97-99 % of queries of
  every pool and class (`formula_rank.py`), so a generator conditioned on the top one to three formulas loses
  about 1-3 %.

The ceiling is large (Z 0.296), the realistic gain is uncertain: published de novo top-10 on MassSpecGym
(formula known) is 1-22 %, with seed-conditioned methods far higher when the seed is close (FOAM 31.5 % top-10
at nearest-seed Tanimoto 0.4-0.6). Those use weaker conditioning than we have: our contrastive inverse model
plus a shortlist of retrieved relatives.

## Benchmarks (built before the model, fixed before any result)

- **B1, hard C3 with spectra.** The eval's np and pub C3 queries (682). Each truth's knowledge is pruned to a
  cap drawn so that its nearest remaining structure matches the time split's nearest-neighbour distribution
  (quantile matching of the truth's own nearest-known similarity onto the recent one): every structure with
  Tanimoto to the truth at or above the cap is removed from seeds, retrieved relatives, the generator's
  training set and (for the end-to-end measure) the candidate pool. The edit generator is re-run under the same
  pruning as the baseline. Metrics: truth (metric key) among generated candidates at 32/128/512, and its rank
  after rescoring.
- **B2, time split without spectra.** The 3,174 recent NPs, held out of training and of retrieval. Condition
  is the inverse model's molecule embedding with noise calibrated to how far spectrum embeddings sit from
  their truth's (validation spectra). Measures reach on genuine novelty; its conditioning is simulated, so it
  bounds rather than predicts B1.
- Headline effect only through the posterior judge (`data/tmp/v12/judge.sh`), with the hard-C3 recalibration
  of the posterior noted as an open item: the posterior's C3/Z split is fitted with the eval's C3 behaviour.

## Model: one generator for editing and de novo

An encoder-decoder transformer that writes SMILES conditioned on:

- **the shared embedding** e (512-d) of the inverse model `runs/inverse/v3_frag` (cos(f(S), g(M)) is the
  retrieval score): f(S) at inference, the molecule tower's g(M) plus calibrated noise in training. This
  decouples training from the scarce spectra: every allowed molecule (COCONUT, LOTUS, PubChem) is a training
  example. Expanded to a few prefix tokens.
- **the formula** (element counts, as tokens) and precursor mass;
- **retrieved relatives**: up to k structures, each its SMILES tokens plus its retrieval score, encoded by a
  shared encoder the decoder cross-attends to (a copy path). In training they are retrieved by the noisy e
  among the corpus minus the target, under a novelty cap sampled from the time split's distribution, and with
  probability p none are given. Close relatives make it an editor; none makes it de novo; the same weights do
  both and learn when to copy.

Decoding: formula-constrained (heavy-atom counts can never exceed the formula's; a sequence ends only when they
are met; exact formula including H checked at the end), sampled and beamed to N unique valid structures per
(query, formula). Training: next-token cross-entropy with randomized SMILES; bf16, compiled, 25-minute
resumable sessions through mlq.

Integration: products become pool rows with their own provenance (generator log-probability, beam rank,
nearest-relative similarity) and are scored by the existing stack (inverse, forward, analogs, stage 2).

## Order and gates

1. Benchmarks B1/B2 and the baseline edit generator's numbers on them.
2. Embedding table: g(M) for the training corpus; noise calibration from validation spectra.
3. Generator v1 trained; report B2 recall, B1 recall, exact reconstruction from clean g(M) (the decodability
   diagnostic: if low, the embedding is the bottleneck and the condition becomes the spectrum encoder's token
   states, trained end-to-end on library spectra).
4. Gate to integration: B1 recall@512 clearly above the edit generator's on the same pruned knowledge.
5. Integration, stage-2 refit, posterior judge; ABLATIONS entry.

Allowed data only: PubChem, COCONUT, LOTUS and the competition data; no third-party checkpoints.

## Takeover clarification (2026-10-11, before generator results)

The original 3,174-row time split above is superseded by the corrected DOI dating in
`data/tmp/v13/novelty/years.py`. Current `distance.parquet` contains **2,802 recent
structures**, 97 np C3 and 585 pub C3. Preserve the original observations as historical;
freeze the corrected file's hash and denominator for new experiments. The corpus has
8,383,807 rows before the new exclusion repair. No learned generator result exists yet.

Implementation now lives in `src/casmi/denovo/` in the repository root. The inherited
omni implementation was migrated without replacing shared root modules. Existing corpus row order
is retained. Before training, repair exclusions by metric key for recent and validation
identities, reject unsupported inverse graph targets (>128 atoms), and freeze the global
union of B1 similarity exclusions. Per-query retrieval/pool masks are separate from that
global weight-exposure exclusion. The frozen inverse checkpoint itself can have learned
from pruned relatives; this protocol does not claim that its upstream chemistry is C3-clean.

Calibration uses `val_spectra.npy` identities, disjoint from evaluation queries. Split
these identities by metric-key hash: half calibrate a molecule-uniform empirical residual
bootstrap, half select generator weights using real-spectrum teacher loss. Exclude both
halves from generator targets and relatives. Training condition is normalized g(M) plus
a bootstrapped f(S)-g(M) residual, with 10% clean conditions. This simulated condition is
an engineering approximation, not a bound on spectrum-conditioned accuracy. Report
measured and simulated cosine distributions and B2 separately from measured B1.

First recipe: 512-wide encoder-decoder, 4 encoder/8 decoder layers, complete 162-token
target/relative capacity, four relatives, BF16/compiled captured training, batch128,
three corpus-equivalent epochs, one deterministic recipe, 25-minute resumable sessions.
Training searches a deterministic 65,536-row bank refreshed every256 steps; exact
top64 then novelty-cap and metric-identity rejection supplies four relatives, with
20% context dropout. Evaluation searches the full permitted corpus. Record bank size,
empty-context rate and preprocessing/retrieval costs; this is explicitly an approximate
training retrieval recipe. Development loss selects EMA checkpoints; exact clean
reconstruction is diagnostic. A development plateau may stop a recipe after adequate
full exposure; it does not establish a general limit on learned generation.

Freeze correctness before any training, including cached/teacher decoder parity,
formula accounting, ancestry, mask/exclusion scope and resume state. GPU profiling,
if needed, retains the user's two-minute hard limit; preparation and correctness are
separate stages. Never turn a reduced training run into evidence.

Gate: compare all682 B1 queries at the same512-candidate budget after independent
inverse selection, with failed/unsupported queries counted. Require a positive95%
paired molecule-bootstrap lower bound for the recall difference before integration.
Then evaluate ranking, C1/C2 displacement and the posterior judge with its existing
hard-C3 calibration limitation. No leaderboard submission is justified by reconstruction
or simulated B2 alone.


## Diagnostic scheduling update (2026-10-12)

Before additional training, user requested TensorBoard-only future metrics and faster generation feedback. At33,542updates, actual-spectrum EMA teacher loss had worsened after its minimum at12,288. Preserve the maximum three-epoch recipe and checkpoints, but hold new training sessions while a read-only, known-formula, no-relative autoregressive diagnostic evaluates the immutable selected checkpoint on the full development half (428supported/436all identities). Compare measured f(S) and clean g(M) at fixed256samples+beam32, union128. This does not change outer B1/B2 lists or adoption gates, does not establish generation convergence, and cannot estimate leaderboard uplift. Future recipe/checkpoint choices use development generation/cost curves; frozen outer/full-chain evaluation is reserved for finalists. See ABLATIONS for bound source and job records.
