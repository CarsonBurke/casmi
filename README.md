# CASMI 2026 — v12-Grand submission

This branch is the exact source of my highest-scoring Private LB submission to [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra): Kaggle submission `59362947`, v12-Grand + Make-Fast v3 (arm `v12_grand_5m_rf_k96_c18_mf3`), **0.520 Private / 0.515 Public**. I didn't select it as a final submission; the selected one was [`v13`](https://github.com/CarsonBurke/casmi/tree/v13) (0.509 / 0.529). The architecture and key ideas are described on [`main`](https://github.com/CarsonBurke/casmi).

## Provenance

These have all been checked byte-for-byte:

- **Source.** This branch is commit `8f0937eca`, the `git_head` recorded in the release manifest. All 615 git-tracked files staged into the `casmi-v10-release` dataset (version 6) match it exactly.
- **Launcher.** The kernel `marvintmb/casmi-arm-v10-release` came from the later commit `245b022d9`. The top commit of this branch installs it as [`kaggle/v10_release/casmi_arm_v10_release.py`](kaggle/v10_release/casmi_arm_v10_release.py), identical to what ran. Every CLI flag it passes to `scripts/v10_release/run_v10_stage.py` exists at `8f0937eca`.
- **Decision-layer bundle.** [`configs/v12_grand_bundle.json`](configs/v12_grand_bundle.json) is identical to the staged copy.
- **Kaggle inputs.** Every attached dataset is still at the version that scored. Each file's sha256 is listed in [`release/kaggle/`](release/kaggle). The versions and run settings are in [`release/assets.json`](release/assets.json).

Stage A runs older, frozen code that ships only inside the datasets and isn't on this branch:

- the frozen W1 ranker source (`casmi-overlay-…/src`);
- the de novo writer source (`casmi-writer-…/src`);
- two writer patches, `stage_a_fast/writer/src/casmi/aligned/{reach,serve}.py`, in `casmi-v10-release`.

That code is included in the release archives below.

An earlier submission with the same arm (`59359271`, 0.494 Private / 0.518 Public) used a launcher that passed `--member-rank-col`. The staged `run_v10_stage.py` doesn't accept that flag, so Stage B exited and the kernel fell back to the Stage A answer. Both of its scores match the Stage A-only `fsi-fix` submission `58840975` exactly (0.518 Public / 0.494 Private). `245b022d9` fixed the flag and added a CLI compatibility check to the commit preflight.

## Inputs

| Kaggle dataset | Version | Contents | On GitHub release |
|---|---|---|---|
| `casmi-v10-release` | 6 | Stage B code; 6 SpecUni, E2E-v2, TreeCross-v3-RAG, Fwd4.5, Fwd5, C1 PeakFormer-v3 and SpecEmbed-v2 checkpoints; bundle; `library_open_v2` | everything except `library_open_v2/` and its SpecEmbed index (3.9 GB) |
| `casmi-package-v7` | 1 | E2E backbone; FormulaHead writer-v5 and formula index; legacy engines | full |
| `casmi-writer-c2-slotfill-safe-nr` | 1 | De novo SMILES writer (`run`, `aprime`, `f0`) and slot-fill weights | full |
| `casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix` | 1 | Frozen W1 code; inverse, forward and omni models; LightGBM rankers | everything except `data/analog_reference` (2.0 GB) |
| `casmi-assets` | 3 | Pinned wheels (RDKit, Polars, DuckDB, …) | everything except `data/db` and `data/corpus` (6.0 GB) |
| `casmi-torch-site` | 1 | torch 2.14.1+cu130 / triton 3.8.0 runtime (5.6 GB) | no |
| `casmi-isomers-morgan2` | 1 | Isomer fingerprint cache (23.6 GB, optional) | no |
| `casmi-inverse-catalogue-v1` | 3 | Inverse fingerprint catalogue (106 GB, optional; computed on the fly when absent) | no |
| `casmi-compile-cache-t4x2` | 1 | Inductor/Triton cache for 2×T4 (optional; only used on an exact hardware/runtime match) | no |

Model weights, configs and code (about 3.3 GB) are attached to the [`submission-assets` release](https://github.com/CarsonBurke/casmi/releases/tag/submission-assets). The bulk data, which is the PubChem/COCONUT/LOTUS structure DB, the spectra corpus and libraries, the analog reference, the caches and the runtime, stays on Kaggle.

```bash
python release/fetch.py fetch --dest inputs   # download, verify and lay out the release archives
python release/fetch.py verify --dest inputs  # check every file; prints the Kaggle command for anything missing
```

The script needs Python 3.11 or later and only uses the standard library.

## Running

The competition's hidden test set is only available during Kaggle's scoring rerun, so you can only reproduce the leaderboard score by submitting this kernel with the datasets above attached. A local run on the visible 400-query placeholder checks that the pipeline works, not the score.

- **Commit runs are stubs.** A commit run on the visible test only validates its inputs and copies `sample_submission.csv`. The full pipeline needs `KAGGLE_IS_COMPETITION_RERUN=1`.
- **Paths.** `CASMI_INPUT` is where the inputs are, `CASMI_WORK` is where the output goes, and `CASMI_TREE` is the scratch directory (about 70 GB; the default `/tmp/casmi` is often RAM-backed). Datasets are found by their marker files, so any `CASMI_INPUT/<dataset>/` layout works.
- **Environment.** Python 3.12; a CUDA 13 driver; 2×T4 or GPUs with at least 15 GB each; a 9 h budget. The Kaggle image is pinned by digest in `kernel-metadata.json`.
- **Pipeline.** Stage A (`stage_a_fast/writer/w1.py`) runs the frozen W1 ranker and the de novo writer, and writes a base `submission.csv`. Stage B (`run_v10_stage.py`) does K=96 slate selection, FormulaHead rescue, SpecUni/E2E/TreeCross/Forward scoring and CommonKey decision, then replaces that file.
- **Stage B fails silently.** Like `59359271`, a Stage B failure, timeout or earlier fallback leaves the Stage A answer in place without an error. Check the ledger and `v10_stage_receipt.json` to confirm Stage B ran.

## Determinism

- **Writer sampling is seeded per query** (`reach.py` patch), so the 512 SMILES per query don't depend on how the queries are split across GPUs.
- **Stage B is fp16 with no sampling.** It claims bit-identical 2-shard and 1-GPU results. Stage A's inverse scoring differs only by float rounding across GPU counts.
- **Same hardware, near-identical output.** On the same 2×T4 image, the output should be identical or nearly so. That is inferred from the code; there's no reference run to compare against.
- **Other GPUs or software drift.** Different hardware or software changes the low-precision logits that feed sampling and argmax, so some SMILES will differ.

## Training provenance

The shipped checkpoints and `configs/v12_grand_bundle.json` are the artifacts of record. The bundle was fitted by `scripts/v12_grand/fit_eval_v12_grand.py` and `fit_select_v12_grand_final.py`, and exported by `export_v12_grand_champion.py`. Those scripts read intermediate out-of-fold score caches that are not published, so the bundle can't be refitted from this repo alone.

## License

MIT, see [LICENSE](LICENSE).
