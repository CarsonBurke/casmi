# v13 workspace organization audit (2026-10-11)

## Scope and active ownership

Main contains the maintained context and independent acquisition/fragment-pooling work. Its dirty changes
must be preserved. The generator implementation was initially developed in `.worktrees/omni`; v13 has now moved into main
through a narrow package migration, preserving main's shared modules. Data and runs are
already centralized: every secondary worktree's `data` and `runs` symlinks resolve to main's directories.
A worktree is source/environment isolation, not a separate experiment-data store.

The worktree inventory before cleanup:

| Worktree | HEAD | Dirty file entries | Dirty versions different from omni | Disk use before cache cleanup |
|---|---|---:|---:|---:|
| combined | `6a14329a411182c0ee83b0d5a324228e914bb86b` | 61 | 34 | 8.0 MB |
| speed | `7aa666462678b70a7d52304a8d54984339da16e5` | 35 | 22 | 6.9 MB |
| rankfold | `7aa666462678b70a7d52304a8d54984339da16e5` | 60 | 24 | 8.8 MB |
| omni | `7aa666462678b70a7d52304a8d54984339da16e5` | 133 | active source | 6.3 GB |

Counts are one audit snapshot, not claims about subsequent concurrent edits. Most omni disk use is its
Python environment. All older worktrees had unique source versions despite every dirty path also existing
in omni. Therefore replacing them with omni without preserving their content would lose evidence.

## Preservation and completed cleanup

Before any worktree removal, historical source was archived under
`data/organization/v13-20261011/{combined,speed,rankfold,omni}/`:

- `source/`: complete ordinary file snapshot, including tracked and untracked source, tests and docs.
- `source-manifest.json`: SHA256 and size of every copied file, original HEAD/branch, verification time,
  and original shared-data/shared-run symlink destinations.
- `staged.patch`, `unstaged.patch`: binary-capable diffs retaining the index/worktree distinction.
- `untracked.tar.gz`, `status.txt`, `manifest.json`: original untracked content, Git status and hashes.
- `cleanup.json`: exact derived cache directories removed.

Snapshots were copied, synced and compared byte-for-byte through SHA256 against each original ordinary
file: combined 104 files / 1,059,373 bytes; speed 115 / 1,169,921; rankfold 135 / 1,460,650;
omni 199 files / 2,631,429 bytes. The omni snapshot includes the v13 handoff state as historical evidence;
main is the sole active generator implementation.
Administrative `.git` pointers, disposable environments and Python/test/lint caches are omitted. Shared
`data`/`runs` symlinks are recorded rather than followed or copied into a misleading archive-relative path.
The corresponding Git branches remain available; no commits or branch refs were deleted.

Recreateable caches were removed first: 11 directories in combined, 11 in speed, 12 in rankfold.
After each final dependency check, complete source snapshots were verified again against every remaining
original ordinary file and HEAD/branch. The inactive combined, speed and rankfold worktrees were removed
first; omni was removed after its queued job dependency had been replaced. Their branches and every unique source version remain preserved. No shared
experiments, models, data or runs were removed.

## Dependency checks and removal gate

Read-only checks found no running process with a working directory inside any secondary worktree; no
live process command referenced combined/speed/rankfold. CASMI cagents live sessions all named main as their
worktree. The current mlq job inventory and user systemd service configurations did not reference those
three paths. Historical records do reference them: `ABLATIONS.md` and `docs/data_model.md` retain the
combined implementation provenance, so those source links must use the preserved snapshot after removal.

Recurring cagents automation listing returned `automation_authority` for both worker and parent.
The parent then performed a read-only query of persisted `workspace-model.sqlite3` automation definitions:
no undeleted CASMI automation references were present. No session authority or credential was changed.
This cleared the final dependency uncertainty. Removal proceeded only after archive re-verification.

Initially queued mlq job 12736 (`denovo-embed-corpus`) explicitly referenced omni's source and Python
environment, so removal waited. The root v13 coordinator was then frozen and started under
`casmi-v13-root-v1`; its journal is `data/tmp/v13/execution_root_v1`. Replacement embedding job 12756
uses the frozen root source and root Python environment. Job 12736 was cancelled before starting.
After confirming no current mlq dependency or process cwd referenced omni, all 199 source files and its
HEAD/branch were verified again and omni was removed. Main is now the sole registered Git worktree.
Main's independent acquisition and fragment-pooling processes remain active and untouched.

## Narrow migration into main

The generator's direct shared APIs are largely compatible with main:

| Dependency | Finding and migration action |
|---|---|
| `transformer` | Main has `ReLU2` and the two-argument `TransformerBlock.forward` used by v13. Omni's optional `queries` argument is not needed. |
| `training` | EMA, optimizer, LR schedule and eligibility APIs used by v13 exist in main. No wholesale replacement is required. |
| `cuda_graph` / `batchbuf` | Main provides the static batch and capture interfaces. Preserve main's staging-stream ordering fix, which omni lacks. |
| `chem` / `molgraph` | Identity, formula, packed Morgan fingerprint and graph-limit interfaces match. Preserve metric-equivalent exclusions. |
| `cache` / `generate` | Baseline's cached-value and seed/edit interfaces match. No dependency on omni-only cache extensions is required. |
| `inverse` | Main accepts all `v3_frag` config fields; its extra fragment-alternatives option defaults to zero. Its molecule-only public batching helpers are missing, although `JointBlocks._chunks` already contains equivalent packing logic. |
| `data.mined` | Absent from main. Extract the required embedding/chunking operation into `denovo/embed.py`; do not transplant mining and the full inverse scoring stack. |

Keep molecule batching in the generator package's embedding adapter, using main's `InverseShape`,
`MolBatch`, `FingerprintStore`, `GraphStore` and inverse model. This avoids overwriting current inverse,
cache, transformer or CUDA-graph work just to carry a small operation across checkouts. Bind checkpoint,
source and artifact hashes after migration; verify CPU tests and the real queued GPU recipe in main.
The parent verified 29 CPU tests passing and 7 CUDA tests skipped after root migration; the remaining
GPU validation must use the queue. Update queued commands to main only after the root package and
dependencies are complete. Retain immutable
historical snapshots and existing data/run provenance instead of moving shared artifacts.

## Recovery

All four branch refs remain: `combined`, `speed`, `rankfold`, `omni`. Original dirty contents and index
state are preserved in `data/organization/v13-20261011/<branch>/`; `source/` is directly readable and
`source-manifest.json` binds every ordinary file. `removal.json` records each completed removal.
To reconstruct an exact historical state, create a checkout from the recorded HEAD, apply `staged.patch`
to the index, apply `unstaged.patch` to the working tree, then restore `untracked.tar.gz`. Reconnect shared
`data`/`runs` using the recorded resolved paths rather than copying archived relative symlink strings.
Historical literal worktree paths in experiment records remain as original execution provenance; current
source links in `docs/data_model.md` now point at the durable archives.
