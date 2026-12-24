# Provenance: v13 model parameter counts and training time

Data: `v13_models.json`. Parameter counts were taken from the `submission-assets` release checkpoints, and training times from the local mlq job-queue database, which isn't published. `scripts/docs/model_figures.py` renders `assets/params.png` and `assets/training_time.png` from this file.

## Which checkpoints v13 loads

Submission 59392985 (`marvintmb/casmi-winning-solution-v13-0-509`, formerly `marvintmb/casmi-arm-v13-v8contract`, private 0.509), launcher `kaggle/v13_v8contract/casmi_arm_v13_v8contract.py`.

- **Stage A, ranker path.** `casmi.submit --mode ranker` loads its default `data/models/*`. The overlay dataset carries its own `data/models`, so the launcher skips casmi-assets' `data/models` entirely (`own_models`). That makes casmi-assets' `inverse.pt`, `readout.pt`, `envprior.npz` and `ranker_guided/` unused. What is loaded:
  - `inverse.pt`
  - `forward.pt`
  - `readout.pt`
  - `omni/` (`ema_2822.pt`)
  - `ranker/`, `ranker_g/` and `ranker_s2/` (5 folds each)

  `combined.pt` and `critic.pt` are absent.
- **Stage A, writer path.** `w1.py` calls `casmi.aligned.serve --run run` with the header arguments `aprime=aprime` and `f0=f0/f0.pt`. That loads `run/best.pt`, `aprime/best.pt` and `f0/f0.pt`.
- **Stage B.** `casmi-v8-release.json` names `fwd45`, `fwd5` (`latent_ce`), `fwd6b`, `e2e_v2` and `tc_v3`, and sets `no_fwd40: true`.
  - `serve_v8_on_v7fix.py` keeps `enable_e2e` and `enable_tc` at their defaults, because the launcher passes neither `--no-e2e` nor `--no-tc`. So package-v7's `engines/e2e/ema_fixed.pt` and `engines/treecross/ema_fixed.pt` are scored live.
  - `model_bundle.json` blends them as `e2e_score`, `e2e_v2_score`, `tc_rag`, `tc_v3_norag` and `fwd_v13_family`. That last one is 0.325·Fwd5 + 0.325·Fwd6b + 0.35·Fwd4.5.
  - Both E2E engines load `engines/e2e_backbone/ema_5176.pt` as their base Omni (`load_scoring_models`, `isoformer/eval.py`). Each then copies its own fine-tuned trunk overlay (`backbone_state`) over it.
  - `run_v8_stage.py` torch.loads package-v7's `engines/forward/ema_fixed.pt` (Forward-v4.0) only for `state["config"]`. With `--no-fwd40` its weights are never used, so it is listed under `excluded_not_loaded`.
  - `omni.count` reads only `ema_5176`'s config and adducts, via `network_config`, which never reads the weights.
- **Not loaded at all.** In package-v7: `writer_v4`, `writer_v5`, `core_decorator`, `verifier_omni`, `router/*`, `writer/teacher`, `stage2_v5/model.txt` and `placement-v7`. Also not loaded: casmi-assets' models.

All files came from GitHub release `submission-assets`, fetched with `release/fetch.py`. Every file checked here matched its `release/kaggle/*.tsv` sha256 and size; `count.py` asserts this. Local copies were not used for counts.

## Parameter counts

- **Method.** Elements were counted over every tensor in the weight group each loader reads:
  - `model` for most checkpoints; `weights` for the forward cascade models; `folds` for readout.
  - `model` + `backbone_state` for the E2E files.
- **What is excluded.** Optimizer state is excluded; none of these files contain any. Every file holds exactly one weight set, either EMA or best, and that is the set that is loaded.
- **Buffers.** These are the `register_buffer` names found in the shipped source that appear in these state dicts. They are reported separately:
  - `cascade_byte_table`: 131,072 each in Fwd4.5, Fwd5, Fwd6b and ema_5176.
  - `lib_seen` / `unseen_lib`: 13 in inverse, 12 in f0.
  - Total: 524,313.
- **Dtypes.** Every loaded checkpoint is stored in float32 (the buffers are bool or int64). At runtime, Stage B uses T4 FP16 autocast (`force_fp16 = not --native-bf16`, and the launcher never passes that flag). Omni kin2 runs in fp16 (`omni.json`).

### Totals

| Measure | Value |
|---|---|
| Parameters stored in the 15 loaded files | 354,074,247 |
| Plus buffers (all tensor elements) | 354,598,560 |
| Effective distinct parameters at inference | **346,567,072** |
| LightGBM | 15 boosters, 7,500 trees, 232,475 leaves |

The effective count excludes the 7,507,175 ema_5176 trunk parameters that are overwritten in both E2E engines. Only 46,597 of its head parameters reach inference unchanged.

The LightGBM boosters are all lambdarank with `num_leaves` 31:

| Ensemble | Folds × trees | Leaves | Features |
|---|---|---|---|
| s1 | 5 × 600 | 92,976 | 118 |
| s1_g | 5 × 600 | 92,999 | 123 |
| s2 | 5 × 300 | 46,500 | 184 |

The s2 headers print `num_iterations: 100` but contain 300 trees each.

### Why 362M vs 339.58M

Both earlier figures are reproduced exactly from these counts:

- **362.34M** = all tensor elements in the 15 loaded files (354,598,560) + Forward-v4.0 (7,739,792). It counts a checkpoint v13 does not load.
- **339.58M** (339,584,210) = 362,338,352 − 2 × 7,507,175. It also counts Forward-v4.0, but drops both E2E trunk overlays. It treats the E2E files as just their 8.76M axial head, even though the 7.51M fine-tuned trunks are distinct trained weights that do run. The "14 checkpoints" in that table probably reflect an unusual way of counting files (15 are loaded, or 16 with fwd40); I could not reconstruct it.
- **Recommendation:** for the figure, use 346.6M effective, or 354.1M stored (add 0.52M if buffers are included). Show the E2E engines as 16.26M each, with ema_5176 as a 7.55M "base" that is mostly overwritten. Alternatively, show each E2E as 16.31M as instantiated and fold ema_5176 into them.

## Training time

- **Source.** mlq attempt leases (`finished_at − running_at`, ms) from `~/.local/state/mlqueue/mlqueue.db`, read-only. Job ids for each checkpoint are in `timing.json` (`mlq_final_jobs`, `mlq_chain_jobs`).
- **How jobs were matched.** Each checkpoint was matched to its job through the job's command arguments (`--out` / `--run-dir` / `--init` / `--base-ckpt` / `--parent`) and the checkpoint's embedded `run_dir`, `init_*`, `cascade_init` and `rag_receipt`.
- **Cross-checks.** Where they exist, `result.json` `wall_s` values and `docs/experiments/*.md` agree within about 1%. Where they differ, mlq wins: v8-comp is "~18 min" in the doc but 1259 s in mlq, and TreeCross-v2-10x is 953 s in the doc but 960 s in mlq.
- **Hardware.** 1× RTX 5090 (32 GB) for every neural job (mlq attempt logs, README, `nvidia-smi`). No rented or cloud GPU appears anywhere, so GPU-hours equal wall hours.
- **Status.** Every neural number is `measured`. TC-v3's final stage is the 235.1 s Arm-B phase from the mlq 31692 attempt log. The whole lease was 481.2 s because it also trained a control arm; the frozen-trunk cache build (mlq 31685) adds another 218.6 s.
- **Totals.**
  - Final stages sum to 5.31 GPU-h.
  - The deduplicated union of every final stage plus every warm-start ancestor is **9.69 GPU-h** (39 mlq jobs). This includes Forward-v4.0 and Omni-NP v4-mle/joint as ancestors of ema_5176.
  - Per-model chain hours overlap (the E2E-v2 chain contains E2E-v7 and ema_5176), so do not sum them.
  - The README's "about 7–8 RTX 5090 GPU-hours" matches neither the 5.31 or 9.69 totals.

### Training-time caveats

- Several Stage-B leases (fwd5 31677, ema_5176 27570, TC-v3, E2E-v2) ran while the card was shared with other jobs (per the docs). Lease hours therefore overstate exclusive GPU use.
- The `runs/` directories for isoformer, treecross, omni-np, aligned, f0 and kin2 have been deleted. Those identities rest on manifest and doc sha256 values plus mlq job arguments; local re-hashes were possible for forward, inverse and readout only.
- E2E-v7's axial head is assumed to have started fresh; its fit script has been deleted.
- LightGBM (CPU):
  - s1 took 0.210 h (mlq 11359, measured, including feature building).
  - s1_g took at most 0.249 h. This is an estimated upper bound from a log stamp to file mtimes.
  - s2 is a byte-identical refit, 0.073 h (mlq 23352; the doc says 253 s of training). The original fit's 861 s comes only from an agent transcript and is unverified.

## v12-grand (`v12_grand_comparison`)

- **Load set.** Read only at header level, from `casmi-v10-release.json`, the v12 launcher's command builder and `OrthogonalPhysicsCheckpoints.from_package_v7`:
  - Stage A is the same as v13 (same datasets and the same `own_models` override).
  - Stage B is SpecUni ×6, C1 PeakFormer, SpecEmbed-ANN, the FormulaHead `writer_v5` (bf16) and the orthogonal-physics engines (E2E-v2 on ema_5176, TC-v3, Fwd5 in the fwd40 slot, and Fwd4.5).
  - It has no package-v7 E2E or TreeCross and no Fwd6b.
- **Parameters.** 566.6M stored.
- **Not checked.** The unify bundle `configs/v12_grand_bundle.json` was not traced for further engines.
- **Training time.** No totals. Only the last stage of 4 SpecUni models was found: mlq 31538, 31554, 31555 and 31552.
- **Correction to the timing agent.** It said v12's inverse and readout are casmi-assets' files (7073e34b, efeba65e). The v12 launcher has the same `own_models` override (lines 2629 and 2681–2686), so the overlay's files are the ones loaded.
