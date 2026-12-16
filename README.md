# CASMI 2026 — v13 submission (1st place)

This branch is the exact source of my selected 1st-place submission to [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra): Kaggle submission `59392985`, `v13-v8contract-cleanlib` (arm `full5_22_18_12_8_40_v8arm2`), **0.509 Private / 0.529 Public**. The architecture and key ideas are described on [`main`](https://github.com/CarsonBurke/casmi).

## Provenance

These have all been checked byte-for-byte:

- **Launcher.** The kernel `marvintmb/casmi-arm-v13-v8contract` is identical to [`kaggle/v13_v8contract/casmi_arm_v13_v8contract.py`](kaggle/v13_v8contract/casmi_arm_v13_v8contract.py). Its metadata, `kernel-metadata.json`, sits next to it.
- **Source.** This branch is commit `b232651bb`. All 624 source files that were staged into the `casmi-v13-v8contract` dataset match it exactly.
- **Kaggle inputs.** Every attached dataset is still at the version that scored, since none were updated after the submission. Each file's sha256 is listed in [`release/kaggle/`](release/kaggle). The versions and run settings are in [`release/assets.json`](release/assets.json).

Stage A runs older, frozen code that ships only inside the datasets and isn't on this branch:

- the frozen W1 ranker source (`casmi-overlay-…/src`);
- the de novo writer source and `w1.py` (`casmi-writer-…`).

That code is included in the release archives below.

> The `v13-winning-submission` tag has the same launcher but later, refactored `src/`, so it cannot rebuild this run. Use this branch.

## Inputs

| Kaggle dataset | Version | Contents | On GitHub release |
|---|---|---|---|
| `casmi-v13-v8contract` | 1 | Stage B code; Fwd4.5, Fwd5, Fwd6b, E2E-v2 and TreeCross-v3 checkpoints; decision-layer bundle | full |
| `casmi-package-v7` | 1 | E2E, Forward and TreeCross engines; FormulaHead writer; formula index | full |
| `casmi-writer-c2-slotfill-safe-nr` | 1 | De novo SMILES writer (`run`, `aprime`, `f0`) and slot-fill weights | full |
| `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix` | 1 | Frozen W1 code; inverse, forward and omni models; LightGBM rankers | everything except `data/analog_reference` (2.0 GB) |
| `casmi-assets` | 3 | Pinned wheels (RDKit, Polars, DuckDB, …) | everything except `data/db` and `data/corpus` (6.0 GB) |
| `casmi-torch-site` | 1 | torch 2.14.1+cu130 / triton 3.8.0 runtime (5.6 GB) | no |
| `casmi-isomers-morgan2` | 1 | Isomer fingerprint cache (23.6 GB, optional; computed on the fly when absent) | no |

Model weights, configs and code (about 2.5 GB) are attached to the [`submission-assets` release](https://github.com/CarsonBurke/casmi/releases/tag/submission-assets). The bulk data, which is the PubChem/COCONUT/LOTUS structure DB, the training spectra corpus, the analog reference and the runtime, stays on Kaggle.

```bash
python release/fetch.py fetch --dest inputs   # download, verify and lay out the release archives
python release/fetch.py verify --dest inputs  # check every file; prints the Kaggle command for anything missing
```

The script needs Python 3.11 or later and only uses the standard library.

## Running

The competition's hidden test set is only available during Kaggle's scoring rerun, so you can only reproduce the leaderboard score by submitting this kernel with the datasets above attached. A local run on the visible 400-query placeholder checks that the pipeline works, not the score.

- **Commit runs are stubs by default.** Unless `KAGGLE_IS_COMPETITION_RERUN=1` or `CASMI_COMMIT_STUB_ONLY=0` is set, the kernel only validates its inputs and writes a placeholder.
- **Paths.** `CASMI_INPUT` is where the inputs are, `CASMI_WORK` is where the output goes, and `CASMI_TREE` is the scratch directory (about 70 GB; the default `/tmp/casmi` is often RAM-backed). Datasets are found by their marker files, so any `CASMI_INPUT/<dataset>/` layout works.
- **Environment.** Python 3.12; a CUDA 13 driver; 2×T4 or GPUs with at least 15 GB each. The Kaggle image is pinned by digest in `kernel-metadata.json`. The launcher writes a `.pth` into the interpreter's site-packages, so use a disposable environment.
- **Pipeline.** Stage A (`w1.py`) runs the frozen W1 ranker and the de novo writer. Stage B (`scripts/v8_release/run_v8_stage.py`) runs the five physics engines and the two-arm decision layer. `submission.csv` is published only after Stage B's receipt check passes. If Stage B fails, the kernel stops instead of silently falling back to Stage A.

## Determinism

- **Writer sampling is seeded**, so the 512 SMILES sampled per query are fixed given identical logits.
- **Results won't be bit-identical.** The GPU scatter/`index_add` reductions are nondeterministic, and Stage B sets `use_deterministic_algorithms(False)`. On the same 2×T4 image, expect a few near-tie rank swaps (inferred: well under 0.002 MRR).
- **Other GPUs drift more.** On bf16-capable GPUs (Ampere and newer), Stage A picks bf16 instead of the fp16 it uses on a T4. That changes the writer's samples and W1's rankings, plausibly by 0.005–0.02. Forcing fp16 needs a small patch to `device.py` in the overlay and writer sources.

## Training provenance

The shipped checkpoints and the decision-layer bundle (`configs/v13_v8contract_cleanlib_bundle.json`, exported by `scripts/v13_gate/select_v13_v8contract_champion.py`) are the artifacts of record. Their training scripts and seeds are in git:

| Checkpoint | Script | Seed |
|---|---|---|
| Fwd4.5 | `scripts/fwd_cascade/train.py` | 2603 |
| Fwd5 | `scripts/forward_v5/train.py` | 42026 |
| Fwd6b | `scripts/forward_v6/train_v6.py` | 62027 |
| E2E-v2 | `src/casmi/isoformer/train_10x.py` | 0 |
| TreeCross-v3 | `src/casmi/treecross/train.py`, then `train_rag.py` | 42 |

The intermediate data caches and out-of-fold score tables they were trained and fitted on are not published, so they can't be retrained from this repo alone.

## License

MIT, see [LICENSE](LICENSE).
