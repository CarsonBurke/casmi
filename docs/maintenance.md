# Engineering maintenance

## Retired code, November 21

Code for concluded studies is deleted from main rather than kept passing. Its results stay in docs/experiments/, this
directory and docs/history. Main at the commit named below still has the code; restore any of it with
`git checkout <commit> -- <path>`.

| retired | last on main | paths | why |
|---|---|---|---|
| action evidence | `ed49f405` | `src/casmi/action_evidence/`, `configs/action_evidence/`, `configs/experiments/intensity_views.json`, eleven `scripts/experiments/` scripts (action, rival normalization, intensity views, residual scores), 20 test files | The October 16-17 residual and mechanism results failed broadly ([research](research.md), priority 2). Nothing live imports it. The lineage test moved to `tests/core/test_data_lineage.py`. |
| v13 de novo | `e428be64` | `scripts/v13/`, `configs/denovo/`, 26 `src/casmi/models/denovo/` modules (the alignment study, training, evaluation, benchmark, condition factorial, likelihood diagnostic, spectral connector, serialization oracle, measured supervision, posterior, DiffMS inputs), the two October 16 generation audits in `scripts/experiments/`, 48 test files | The user stopped the v13 line (ABLATIONS, B1 STOP), and its studies are recorded. Kept, because the writer, hardneg and the `scripts/denovo` studies import them: `tokens`, `model`, `fast_decode`, `sample`, `chemistry`, `corpus`, `prepare_hash`. `scripts/denovo_compare/v13_generate.py` stayed until November 22 (below). The `random_smiles` test moved to `tests/models/test_denovo_tokens.py`. |
| concluded studies | `e1defe46` | the chimera study (`casmi.studies.chimera_*`, `fresh_evaluate`); the closed FCP scripts (`scripts/fcp/` diagnose_export_numerics, execute, freeze, quick_*, run_transfer_followup, verify_export_envelope); finished toys (`scripts/toys/` astra_bond, astra_bond_keys, panel_coverage, peptide_read, discriminate/); the `scripts/denovo` admission, crossed-bags, partial-graph, steering and value studies; one-off studies (`casmi.studies` analog_forward, assembly_*, compiled_provenance, holders, unlisted, ion_edge_bound, negative_witness, pair_translation, paired_runs, repair_selftest, sigreg_probe_loss_audit, stage1_audit; `casmi.structure.pieces`; `casmi.e2s.membership` and its two scripts; `scripts/studies/assembly_wa.py`; three `scripts/experiments` one-offs); 62 test files, including `test_submit_poe` | Each study's result is in ABLATIONS.md or docs/history, and nothing outside the deleted set refers to these files. Kept with only their tests removed: the peptide, question and relational toy scripts, `casmi.studies.compact_poe` (poe_score_replay uses it) and `casmi.e2s.kio` (fragpart uses `row_bytes`). |
| unused modules | `0a5b10f8` | `src/casmi/evalcache.py` (evaluation batches replayed from disk), `src/casmi/core/structure/features.py` (RDKit's atom and bond features recomputed in numba, a 99.72 % parity cross-check), and their tests | Nothing in main or any worktree imports either. |
| forward v4 | `5ddf0161` | `src/casmi/models/forward/v4*.py` (the grid-bin forward model: model, data, readout, trainer, budget, cache profile, packing and resume audits), `casmi.studies.v4_bin_phase_audit`, `casmi.studies.bidirectional_forward` (its only importer, a zero-training diagnostic), 9 test files | Parked, and nothing else imports it (lead decision (d), 2026-11-21). The e2s regions and isomers docstrings cite its competitor rule, which lives on in `e2s.regions.forbidden_keys`. |
| e2s flow | `90bbf420` | `src/casmi/models/e2s/` flow, data, decode, model, score, train, measure, wrongs, regions (the masked-graph flow model, its batches, trainer, scorer and rival regions); `scripts/e2s/` profile_step.py, train.sh, score.sh; `test_e2s_flow`, `test_e2s_decode` | Retired by the lead (decision (b), 2026-11-21); a future flow or diffusion design starts afresh. `held_out_keys` moved to `casmi.holdout`. Kept: `e2s.coupling` (`studies.netseed` uses `couple_pairs`), `e2s.graphs` and the kinetics modules. |
| private compile caches' last users, November 22 | `af2ecdb4` | `casmi.studies.csls` (full-shortlist CSLS) and `casmi.studies.sigreg_infonce_probe` (its only importer, the projection-head probe), `casmi.studies.set_forward` (its importer `bidirectional_forward` retired above), `scripts/denovo_compare/v13_generate.py` and `v13_run.sh`, what was left of `scripts/toys/discriminate/` (analyze, domain, outer, residuals, tanimoto, views, submit.sh), `test_set_forward`, `test_sigreg_infonce_probe` | csls, set_forward, the v13 pair and T-B's submit.sh set a private Inductor cache or a fixed compile pool (X1: one compile cache, `casmi.compile_cache`); sigreg_infonce_probe was csls's only importer, and the other T-B files are what the November 21 retirement left of that toy. Nothing on main or a branch committed to in the last three days imports or runs any of them. The CSLS and SIGReg/InfoNCE results are in docs/history (compute-efficient-redesign, codex_phase2_global_optimum), set_forward's in the November 7 experiment; the v13 line is stopped (B1 STOP); T-B's prepare, train and baselines went in `e1defe46`, and submit.sh queued into a worktree that no longer exists. |

## Current lead recovery, October 28

Replacement lead session `820159bf` recovered the prior Claude research and Codex lead/maintenance
transcripts before preparing changes. The only live CASMI peer, `dee87699`, reports no active job or
reserved files. Its incomplete inverse acquisition journal and completed extraction remain preserved;
the extraction must not be repeated. Main was `e5b32cd`, with five existing untracked files and one
worktree. Their paths, sizes and hashes are retained in
`data/tmp/forward_primary_recovery_20261028/recovery-start.json`. No oldlead request, FW16 action,
held-job release or existing-artifact replacement occurred.

The newer forward assay15225 had already failed at saved-config parsing in5.24s; prior queued-status
text was stale. No model branch was reached. A separately owned strict-envelope repair and finite
launch passed independent review. Job15327/12221 subsequently succeeded in107.415s, with unchanged
scientific gates; combined actual lease with15225 is112.655s. The primary instrument and full
denominators pass, but v3's .464319 pair-win fails the .55 nomination bar. Independent small-receipt
review verifies source/compiler/state controls; raw binary parity was enforced by the reviewed
producer and was not independently rerun. Current evidence is in the October28 ABLATIONS entries
and `data/tmp/forward_primary_result_20261028/`; the old failed attempt is retained independently.

The maintenance changes and research contracts are integrated on main. Research landed expected-tie
reporting in `6c42e85` and checkpoint split bindings/forward scheduling in `94ff34d`; the previously
reserved files are back under shared ownership. Root `*.npy` files and
`scripts/inverse_architecture/bounded_run.py` remain untracked and unclaimed. Maintenance rewrote no
frozen source tree, experiment protocol, competition cache or held job.

## Durable fits

`casmi.rank` fits and commits each fold before OOF scoring. A model directory contains `contract.json`
(inputs, configuration, code, versions, fold map and feature order), digest-bound per-fold files and
`manifest.json`, published only when all folds are present. Resume accepts the same contract and trains
only uncommitted folds; changed inputs/settings/code require another directory. Copy the whole model
directory when packaging. Legacy fold-only directories remain explicitly unverified and cannot be
adopted into a resumable fit.

- Normal fit: `python -m casmi.rank ... --model-out MODEL --out SCORES`.
- Export only: `python -m casmi.rank ... --model-out MODEL --model-only`.
- Persist OOF without optional reporting: add `--no-report`.
- Later OOF: repeat the same input/configuration command with `--out SCORES`; retained folds are reused.
- Research bag: `casmi.studies.s2_sensitivity --fits-dir FITS ...` retains `models/fitK/` before atomically
  publishing each score pair. Receipt-matching score-only fits are reused for analysis without an implicit
  refit or inference-artifact claim. Older source receipts still require a new location.

Logs distinguish wall seconds from aggregate process CPU seconds (all LightGBM threads). These are
observations, not estimates of remaining time. Fold count, thread division, negative sampling, precision,
query weights and scoring definitions are unchanged by this extraction. Current identity folds do not
reproduce old position-based frozen recipes merely because their CLI arguments match.

## Reusable scoring work

Analog indexes bind corpus bytes, mask length/content, cleaning/build implementation and dependency
versions. Builders publish isolated generations; readers retain their selected generation even if another
library mask is published. Incomplete generations are refused. Old mask-only indexes require a deliberate
future rebuild; maintenance did not rebuild live indexes. Payload sizes detect missing/truncated index
files, not arbitrary same-size corruption. Old generations are retained for active readers.

Forward candidate scoring uses the existing RDKit/featurizer/fragment-limit-bound append-only molecular
cache. Exact graph/fragment byte parity and candidate-row scattering are tested. Changed shortlists
featurize only missing exact SMILES. Frozen FCP protocol materialization still uses a standalone store;
its file-hash contract must not point at an evolving cache.

Evaluation replay retains three buffers per tensor slot, growing them when reused, rather than retaining
three buffers for every distinct batch size. EOF and error delivery honor cancellation, so an early close
does not hang waiting for the reader thread. Recorded tensor bytes and ordering are preserved.

Submission output preserves sample order and rejects duplicate/null identities and unknown query/answer
IDs before replacement. Molecules omitted during test preparation because no spectra are readable still
receive the documented fallback. Failed writes retain the previous CSV.

## Release staging

New Stage-2 development uses PoE explicitly; Stage-1 LightGBM and the Stage-2 LightGBM benchmark
remain available. `python -m casmi.poe export` converts a specified completed study fit into a portable
`poe_artifact.json` only after exact held-out score and OOF reciprocal-rank parity. It binds the feature
recipe, statistics, coefficients, input/source hashes and runtime implementation. It does not choose
a recipe or promote an experiment. Prediction reads no study data or truth labels.

For PoE releases, `kaggle/build_assets.py --stage2-backend poe --ranker-s2 ARTIFACT ...` snapshots the
artifact plus compatible source; `--readout` and `--envprior` are required when its raw feature schema
needs those producers. `--ranker-guided` stages an optional existing guided Stage-1 ensemble with the
same completion checks as the base ranker. The kernel verifies the backend and producer assets before
inference; a declared new release fails closed on pipeline errors, preserving any previous CSV.
Legacy release behavior is explicit. November 7 export/qualification jobs are recorded under
`data/tmp/poe_release_20261107/`; no Kaggle upload or submission accompanies this integration.

Base assets stage the reference library (`data/library`: structures and spectrum store) in place of the corpus,
plus the corpus adduct vocabulary that test conversion reads. Rebuild the library
(`uv run python -m casmi.data.library_build`) after any corpus rebuild. Releases declare the data files their source
reads (`requires`). An overlay is staged against its base (`--base`), and staging refuses it when neither bundle
holds those files. The kernel refuses the same at admission, which a placeholder commit run now performs. Base
assets staged before November 8 lack the library: restage them, or let the overlay carry it with `--data`.

`kaggle/build_assets.py` snapshots independent files (filesystem CoW where available), validates the
completed model ensemble, and writes `casmi-release.json` with payload hashes/sizes. Managed rankers
retain their complete directory metadata. Fold-only rankers require `--legacy-folds N` from the actual
recipe; the release records that producer provenance is unavailable. Input-tree inventory/identity guards
reject concurrent edits. Model aliases and optional overlay data cannot escape or override model paths.

The kernel requires and verifies both base and overlay manifests before installing wheels or running
source. Ambiguous input matches and missing/changed/unexpected payloads are refused. Adopting this kernel
with old uploaded datasets requires deliberately restaging the base assets and overlay first. No live
bundle, upload or Kaggle execution was performed for maintenance.

Failed staging preserves the existing release. Successful replacement retains it at a named sibling
backup. Publication uses two renames, with a brief absent-root window; an exception rolls back, while
abrupt interruption can leave the old bundle at its backup path. Backups are not automatically pruned.

### Pre-flight before every bundle

Every staged bundle passes two checks before an upload or a commit run. Both run under the kernel image's packages:
`kaggle/image-requirements.txt` pins torch 2.10.0+cu128, numpy 2.0.2, scipy 1.16.3, pyarrow 24.0.0 and numba 0.60.0
on Python 3.12.13, against the project's torch 2.14 and numpy 2.5. `scripts/kaggle/kaggle_env.sh` builds that venv at
`data/kaggle_env/venv` and syncs it back to its built package set on every call, so each run starts from the bare
image. Rebuild by editing the requirements: their hash is the venv's stamp. Re-read the image's versions from a T4
run's `environment.versions` whenever `kernel-metadata.json`'s image changes.

1. CPU, minutes: `python3 scripts/kaggle/preflight.py ASSETS OVERLAY WRITER QUALIFICATION`, with every directory the
   kernel will mount. It does three things:
   - verifies each dataset's receipts with the kernel's own `verify`;
   - imports, in each source tree the kernel runs, the import closure of what it launches there, function-level
     imports included;
   - runs the qualification's `--preflight`.

   Importing the entry modules alone is not enough. The writer's F0 load reaches `casmi.optim` only through
   `fserve`'s deferred `from casmi.one.ftrain import ...`, so it imports clean and then fails mid-run. The closure
   over-approximates: a module counts if any function in it is reachable. A deferred import read and found off every
   path the kernel runs goes in the script's `OFF_PATH`, keyed by importer, enclosing function and imported module,
   and the closure stops there. Each failure prints its import chain, which is what to read.
2. GPU, about 40 min: `scripts/kaggle/local_e2e.sh SCRATCH TEST_DIR OVERLAY [DATASETS ...]` runs the kernel on a
   small test set through mlq. Datasets mount read-only, as Kaggle's do, under a 4-CPU quota, and the kernel installs
   the assets' wheels itself. Run it from a plain shell: it queues the kernel as one GPU job and runs the receipt and
   the parity gate (PARITY=1) after the lease. E2E_SPLIT=1 also runs the kernel's setup before the lease, as a CPU job
   (`scripts/kaggle/e2e_phase.py`), at the cost of Kaggle-comparable wall time once the GPU job queues.

The S2o-nbL bundle (v5, 2026-11-22) is why both exist. It passed a local end-to-end run under the project's
packages, then lost 4 h of T4 on Kaggle, because torch 2.10's `torch.compile` has no `recompile_limit` and
`casmi.optim` called it at import. Neither check covers sm_75 compilation or full-scale time and memory; only the
T4 qualification does.

Never import from a staged tree without `PYTHONDONTWRITEBYTECODE=1` and a `NUMBA_CACHE_DIR` outside it. Python writes
`.pyc` files beside the source, and numba's `cache=True` functions create `__pycache__` there even without bytecode.
A `.pyc` there fails the kernel's `verify`. The pre-flight and `import_sweep.py` set both, and the pre-flight fails if
any new `__pycache__` appears.

## Release and coordination state

MLQ 14786 succeeded: 993.686 seconds wall from attempt timestamps, five fold files (about 12 MiB) and a
ranked table (about 724 MiB) under `data/tmp/a3_artifact_20261025/`. The earlier 88m36s aggregate CPU
sample at 689 seconds is a lower bound, not its final CPU cost. Final CPU total/peak RSS were not captured.
MLQ 14787 remains held; 14788 still depends on it. No held/cancelled user job was retried or replaced.
See that packet's `CPU_COST_REVIEW.md` and `MAINTENANCE_REVIEW.md` for necessity/cost scope.

The frozen A3 checks script swallows parity subprocess failures, and its env checker writes differences
without asserting them. They cannot certify a release as written. Preserve the frozen evidence; the
release owner must enforce the intended parity gates in an explicit amendment before execution.

During initial maintenance the research Claude session could not be reached through cagents; coordination
subsequently resumed with session `2108a9d6`. Public provider outcomes establish
that nested notifications reached its ancestor; this is already tracked in Claude Code
([canonical issue 75043](https://github.com/anthropics/claude-code/issues/75043)). No cagents daemon change
or duplicate issue was justified. For nested work, write final reports atomically with an explicit
completion status; the visible lead forwards misrouted concrete results. An interim notice is not a
completed review, and a stalled poll does not authorize replacement work.

## Verification

Initial bounded CPU suite: 1405 passed, 61 skipped in 154.37 seconds, exit 0, with two CPU threads and
CUDA hidden (`data/tmp/maintenance_20261025/tests-baseline.log`). The pytest console import failure is
fixed. The reported optimizer flake passed isolated, by module and in the initial suite; its cause remains
unverified. Its LR-scaling test now assigns identical gradients at zero weights and checks exact whole-tensor
half-step equality, isolating the intended optimizer invariant without relaxed tolerances or skips.

The two new replay regressions fail against the old implementation: retained allocation 5,981,760 bytes
against a 269,568-byte bound on the synthetic variable-size fixture, and a confirmed early-close deadlock.
The repaired implementation passes byte parity, bounded allocation and EOF/error-close checks. These
are correctness fixtures, not throughput or model-quality benchmarks.

Independent review caught and resolved concurrent analog-mask selection and overlapping ranker-fold
publication bugs. Focused MLQ correctness check 14797 passed: 88 tests in 16.85 seconds, exit 0. It was
bounded to four minutes, two CPU threads, no CUDA, one attempt and default priority. It covers actual LightGBM
bitwise reference parity, partial resume, OOF/report failure retention and scoring contracts. Subsequent
realized-jitter receipt tests also pass; they change provenance checks, not numerical draws.

Clean tracked snapshot `bb518f3` (no competition data or run artifacts supplied), MLQ 14799: **1428 passed,
119 skipped, 21 warnings in 106.30 seconds**, exit 0; attempt wall time 109.467 seconds. GPU and unavailable
historical-artifact checks are explicitly skipped; maintained unit contracts run independently of them.
The earlier clean check 14798 exposed ignored packet imports during collection. Tests now use tracked
helpers and transparent synthetic verifier packets; actual historical pins are unchanged and reject the
synthetic packet. Frozen-lineage checks remain optional integrations. Production code was not changed
for these fixture fixes.

Evidence: `data/tmp/maintenance_20261025/clean-source-final.json`, `clean-suite-job.json` and
`clean-suite-stdout.log`; source snapshots retain the tested bytes. Private pytest scratch was removed
after the successful terminal result; model/research artifacts were untouched.

Research reports the combined working tree passed its CPU suite: **1517 passed, 61 skipped, 21 warnings
in 251.19 seconds**. The summary in `data/tmp/contracts_20261025/full_suite.log` records those counts;
`finish_report.md` documents the checks and remaining coverage limits. This run had local artifacts
available and is a different scope from maintenance's clean-snapshot run. Maintenance inspected the
landed commits and confirmed its forward scoring signatures and ranker artifact module were preserved;
it did not rerun this suite or independently bind that summary to the committed source.

Next ownership: the contract files are released to shared ownership. The release owner must keep 14787
held until its exact frozen recipe/cost and mandatory parity gates are
reviewed, then deliberately restage compatible assets before adopting the new kernel. Maintenance
performed no release fit, Kaggle upload, full inference rehearsal or model-quality experiment.

## RA2 wiring selftest correction (October 26)

Failed MLQ 15039 checked every historical judge comparison against zero. Its declared predictions are
A3/A3p/R/PC and reference A3p: only A3/R/PC are the paired zero controls. The 14 historical comparisons
retain their actual values. Tracked runner `casmi.studies.repair_selftest` (`f5a1007`, since retired) checks that scope,
all five offline contrasts in both subsets/tie definitions, exact query coverage and finite per-query
plain/cleared gate wiring. It requires fresh owned workspaces for writes and preserves the original
hash-bound runner and failed evidence. Independent review and 36 synthetic unit checks passed.

MLQ 15090 passed in 34.792 seconds wall: read-only validation of retained same-mode outputs, then the
previously unexecuted swap control using stored A3/C bags and the original 2000-draw judge. Both cover
2750 queries. The original evidence hashes and all 244 frozen inputs still verify. No fit, GPU scoring,
bag/harness continuation, held-job retry or scientific readout change occurred. Swap's `R` is stored A3,
not the repair treatment; its decision text is a control artifact, not a repair adoption verdict.

Evidence: `data/tmp/repair_top_20261025/scratch/ra2_assertion_scope_20261026/` contains the assertion-scope
record, pinned runner/plan, preserved-evidence hashes, terminal job, phase logs and `result.json`.
Aggregate CPU time was not measured. Peak cgroup memory was approximately 8.98 GiB, inferred from the
legacy logger's quantized `9.19G`: that formatter uses 1000 MiB per printed G. The plan's copied `_GiB`
labels were therefore incorrect; `result.json` corrects them while retaining the original plan unchanged.
