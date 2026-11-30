---
date: 2026-11-30
line: c3-writer-dpo
arm: v1
status: completed
result: "Gate 1 (SpecUni v3 NoRAG on c3-writer-next top-48): MASSIVE zero-training NP500 C3 rerank lift (.17506 Fwd5 -> .19350 SpecUni v3 [+0.01844, T1 63->72, T5 117->126], .19432 blend), but z_np trails Fwd5 (.05098 vs .05689) and Goodhart audit is FALSIFIED (z_np misses 80.5-82.8% Goodhart vs 66.7% Fwd-v4; pure-physics Head-1 ll_fwd beats full SpecUni v3 on both z_np [74.5% vs 82.8%, MRR@17 .4068 vs .3360] and NP500 misses [52.5% vs 56.9%, .5993 vs .5565]), killing naive verifier-only RL. Phase 2 (strictly V4-clean Truth-Anchored On-Policy DPO on analog_v5_24k, 0 leaks, 2,388 NP-enriched train mols x 32 constrained rollouts): exposed memorization-shortcut over-sharpening on eps=0 DPO (v1/v2/v3 worsened z_np truth log q -6.0..-119.0 nats); fixed via hard-only (ref_gap<0, 927q) + mild label-smoothed NLL (dpo_v5_mild, eps=0.005, lr=5e-6, 150 steps), closing zero-shot z_np med(truth-decoy) log q gap +5.33 nats (-28.96->-23.63, truth log q +4.47 nats) and lifting zero-shot NP500 standalone writer_cond MRR@25 .15082->.16191 (+0.01109), Fwd5 .15981->.16684 (+0.00703), SpecUni v3 .18544->.18882 (+0.00338, T1 71), and base U dpo_v5 NP500 to all-time C3 record .19666 SpecUni v3 / .19996 blend (reach@48 193/500, +0.02490 vs Fwd5 union .17506); however, uniform eps=0.005 smoothing raised H-budget dead-ends (22.5%->37.9%, valid@512 75%->60%), costing standalone z_np @512 reach (23->18, Fwd5 .04457)."
topics: writer, generation, c3-absent-truth, np-chemistry, training-recipe, likelihood-q
scratch: data/tmp/c3_writer_dpo_20261130
---

## 2026-11-30: v1 (c3-writer-dpo) — `SpecUni v3` C3 Goodhart Audit & V4-Clean Rollout-Calibrated DPO on `analog_v5_24k`

### Prior Findings Checked (`casmi.records find`)
- `2026-11-29_specsearch_v1.md`: On 193 clean Writer V5 `z_np` misses, `43.74%` of 512 draws failed syntax/formula, truth suffered `-18.49 nats` median teacher-forced `log q` collapse vs best generated decoy (`0.0%` top-1), and `Forward-v4.0 + absent-peak` (`bilat_log`) had a `66.7%` Goodhart rate (`98/147` same-formula misses had a top-16 decoy beating truth).
- `2026-11-29_c3-writer-next_v1.md`: Zero-retraining `FormulaConstrainedGrammar` v2 (`src/casmi/writer/constrained.py`) on `analog_v5_24k` lifted valid exact-formula yield `+13.3 pp` (`61.7% -> 75.0%` on `z_np`, `62.6% -> 75.1%` on `np500`), unique right-formula structures `+26.5..+32.3%`, `z_np` `@512` recall `19 -> 23` (union `25/204`), `np500` `@512` `198 -> 206` (union `228/500`), and `Forward-v5-Physics-v3` reranked MRR@25 on `z_np` `0.05057 -> 0.05689` (`T=1.15`, top-1 `8 -> 9`, top-5 `13 -> 16`, reach@48 `18 -> 21`) and `np500` `0.16410 -> 0.17506` (union, top-1 `58 -> 63`, reach@48 `181 -> 192`).
- `2026-11-30_specuni_v3.md`: `SpecUni v3` (`runs/specuni/v3_rag6ep/ema_stage2b.pt`, 32.28M pure-graph domain-free unified model: `ll_fwd + ll_ion + r_cross + s_duel`) beats `Forward-v4.0` by `+0.096*` on H1 (`NoRAG .31471`), `+0.088*` on W1 disjoint (`NoRAG .41661`), and `+0.040*` on NP500 with `SwapGuard rho = .108`, at `3.69 GiB` FP16 VRAM and `108.7 ms/q` at `K=128`.

### Questions & Kill-Gate-First Design
1. **Gate 1 — `SpecUni v3` C3 Reranking & Goodhart Audit (`z_np` 204q & `NP500` 500q):**
   - Score existing `FormulaConstrainedGrammar` `z_np` and `NP500` top-48 rollouts (`data/tmp/c3_writer_next_20261129/`) + injected ground truth under **`SpecUni v3` (`runs/specuni/v3_rag6ep/ema_stage2b.pt`, NoRAG pure-physics/cross-modal/comparative/ionization)**.
   - Measure:
     - (a) Zero-training `SpecUni v3` reranked MRR@25, Top-1, Top-5, Top-25 on `z_np` (`none`, `constrained_v2`, `constrained_v2_t115`, `constrained_v2_union`) and `NP500` (`none`, `constrained_v2_t115`, `constrained_v2_union`) vs `Forward-v5-Physics-v3` (`.05689` `z_np` / `.17506` `NP500`).
     - (b) Goodhart rate on `z_np` same-formula misses (ground truth vs top-16 Writer V5 `constrained_v2` / `none` decoys): what % have a top-16 decoy beating truth under `SpecUni v3` (vs `66.7%` under `Forward-v4.0`)? Plus decoy Tanimoto Spearman `rho` and `NP500` miss Goodhart rate.
2. **Phase 2 — Strictly V4-Zero-Exposure Rollout-Calibrated DPO Fine-Tuning of `analog_v5_24k`:**
   - Directly fix the `-18.49 nats` teacher-forced `log q` collapse on `analog_v5_24k` (`data/tmp/writer_analog_20261124/runs/analog_v5_24k/best.pt`) by sampling `FormulaConstrainedGrammar` rollouts on strictly V4-train molecules (ZERO overlap with W1, H1, NP500, `z_np`, `z_other`, or `H2`), scoring rollouts with `SpecUni v3` (NoRAG) when Gate 1 confirms strong preference signal (and always pairing ground truth `y_w = truth` against hard-negative on-policy rollouts `y_l = high-log-q wrong-structure rollout`, weighted/filtered by `SpecUni v3` margin or hard-negative `log q`), and fine-tuning `analog_v5_24k` with **DPO + reference KL/SFT anchor** (`<= 0.5 GPU-h` on 5090).
   - Evaluate strictly zero-shot on `z_np` (`204q`) and `NP500` (`500q`) at `@64 / @128 / @512`: valid yield, unique yield, `Hits@64/128/512`, teacher-forced `truth log q` gap & rank vs top-16 decoys, AND `SpecUni v3` reranked MRR@25.

### Falsifiable Predictions (Pre-Run)
1. **Gate 1A (`SpecUni v3` C3 Reranking):** Replacing `Forward-v5-Physics-v3` with `SpecUni v3` (NoRAG) on the exact same top-48 `FormulaConstrainedGrammar` rollouts lifts reranked MRR@25 by **`+0.005 to +0.015`** on `z_np` (`.05689 -> .062–.072`) and **`+0.020 to +0.050`** on `NP500` (`.17506 -> .195–.225`).
2. **Gate 1B (`SpecUni v3` Goodhart Audit on `z_np` misses):** On `z_np` same-formula misses (truth vs top-16 decoys), `SpecUni v3` cuts the Goodhart rate from `66.7%` (`Forward-v4.0`) to **`<= 48%`** (truth Top-1 `>= 52%`, MRR@17 `>= 0.62`, decoy Tanimoto Spearman `rho >= +0.35`).
3. **Phase 2 (V4-Clean Rollout-Calibrated DPO on `analog_v5_24k`):**
   - Reduces median `truth log q` deficit vs best decoy on `z_np` misses by **`>= 3.0 nats`** (e.g., `-18.5 -> <= -15.5`) while preserving `>= 72%` valid exact-formula yield and `>= 265` unique right-formula structures at `@512`.
   - Lifts zero-shot `z_np` `@64/@128/@512` exact reach by **`+2 to +6` hits** (e.g., `23 -> 25..29` at `@512` `T=1.0`, or `21 -> 24..28` at `reach@48`) and `SpecUni v3` reranked MRR@25 by **`+0.004 to +0.015`**, while maintaining or improving `NP500` `@512` reach (`>= 195` at `T=1.0`) and `SpecUni v3` MRR@25.

### Strict Compliance Contract
- ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`.
- Strict V4 zero-exposure: training queries drawn exclusively from V4-clean `wpack2_p128_guarded` training split (explicitly asserting zero key/spectrum overlap with `z_np`, `z_other`, `NP500`, `W1`, `H1`, and `H2`).
- NEVER touch sealed `H2` (`data/splits/h2_frozen_20261127/`).

### Analytic Compute Minimums & Resource Declarations
- **Gate 1 (`SpecUni v3` scoring of `z_np` + `NP500` top-48 + truth):**
  - Molecules to pack: `~80k` unique SMILES across `z_np` (4 arms x 9.8k + 204 truths) and `NP500` (3 arms x 24k + 500 truths) -> `mol_cache` lookup + `pack_store` ~15–30 CPU-s, `< 3 GiB` anon.
  - GPU inference (`SpecUni v3` FP16, `K=48..49`, `chunk_k=32`, `batch_queries=4`): `~1,800` total `(panel, arm, query)` bags x `~40 ms/bag` -> **analytic minimum ~70 GPU-s**, peak VRAM `~3.8 GiB`, anon `~3.5 GiB`.
  - Declaration: `mlq submit --priority 2 --time-limit 15m ... -- scripts/host/gpuscope --mem 6G --vram 7 -- ...`.
- **Phase 2A (V4-train rollout sampling + `SpecUni v3` scoring):**
  - Sample `16`–`32` constrained rollouts on `~3,000–4,000` V4-train NP/heavy-rich queries (`~40–60 ms/q` at `32` draws -> `~150–240 GPU-s`), pack & score with `SpecUni v3` (`~150–200 GPU-s`). Total `<= 0.15 GPU-h`.
- **Phase 2B (DPO + KL anchor fine-tuning of `analog_v5_24k`, 61.2M params, BF16):**
  - `1,000–2,000` optimizer steps at batch `32`–`64` pairs (`~60–120 ms/step` on 5090 -> `~120–240 GPU-s`, `<= 0.10 GPU-h`), peak VRAM `~8–12 GiB`.
- **Phase 2C (Zero-shot eval on `z_np` + `NP500` at `@512` + `SpecUni v3` rerank):**
  - `704q x 512` draws (`~220 GPU-s`) + `SpecUni v3` rerank (`~40 GPU-s`). Total Phase 2 `<= 0.45 GPU-h`.


## 2026-11-30 · Gate 1 Results (`SpecUni v3` C3 Reranking & Goodhart Audit, mlq `31058`)

### Execution Receipt
- `scripts/writer/audit_specuni_c3.py` (`mlq 31058`, `258.9 s` wall, `236.6` CPU-s, `3.07 GiB` peak anon, `9.82 GiB` peak PyTorch alloc; `gate1_summary.json`).

### Gate 1A — Zero-Training `SpecUni v3` (NoRAG) vs `Forward-v5-Physics-v3` Reranking (`top-48` rollouts)

| Panel & Arm | `reach@48` | `writer_cond` MRR@25 (T1) | `Fwd5` MRR@25 (T1/T5/T25) | **`SpecUni v3` MRR@25 (T1/T5/T25)** | `SpecUni v3_fwd` MRR@25 | `0.6*SU + 0.4*Fwd5` MRR@25 |
|---|---:|---:|---:|---:|---:|---:|
| `z_np` `none` | `18/204` | `.02231` (`1`) | `.05057` (`8/13/16`) | `.04075` (`6/11/15`) | `.04690` (`7/13/16`) | `.04153` (`6/12/15`) |
| `z_np` `constrained_v2` | `19/204` | `.02296` (`1`) | `.04780` (`7/13/17`) | `.04463` (`7/11/17`) | `.04584` (`7/13/17`) | `.04573` (`7/13/17`) |
| `z_np` `constrained_v2_t115` | `21/204` | `.02351` (`1`) | **`.05689`** (`9/16/19`) | `.05098` (`8/13/18`) | `.04902` (`7/14/19`) | `.05176` (`8/15/18`) |
| `z_np` `constrained_v2_union` | `20/204` | `.02293` (`1`) | `.05469` (`9/15/18`) | `.05062` (`8/13/18`) | `.04952` (`8/14/18`) | `.05105` (`8/13/18`) |
| `np500` `none` | `181/500` | `.15424` (`49`) | `.16410` (`58/110/169`) | **`.18546`** (`+0.02136`, `69/118/169`) | `.15513` (`53/100/170`) | **`.19080`** (`74/119/170`) |
| `np500` `constrained_v2_t115` | `187/500` | `.15082` (`48`) | `.15981` (`52/108/174`) | **`.18544`** (`+0.02563`, `69/123/175`) | `.15094` (`47/108/175`) | **`.18799`** (`69/129/175`) |
| `np500` `constrained_v2_union` | `192/500` | `.15114` (`48`) | `.17506` (`63/117/177`) | **`.19350`** (`+0.01844`, `72/126/178`) | `.16144` (`53/110/180`) | **`.19432`** (`71/130/177`) |

### Gate 1B — Goodhart Audit (`1 truth + top-16 generated decoys` on same-formula misses)

| Panel & Arm | Misses | Scorer | Goodhart Rate (`max decoy > truth`) | Truth Top-1 / Top-3 / MRR@17 | Med Margin | Decoy Tan `rho` (`% pos`) |
|---|---:|---|---:|---:|---:|---:|
| `z_np` `none` | `190` | `SpecUni v3` (full) | **`80.5%`** (`153/190`) | `19.5% / 40.0% / .34723` | `-3.733` | `+0.220` (`69.5%`) |
| `z_np` `none` | `190` | `SpecUni v3_fwd` (Head-1) | `74.7%` (`142/190`) | `25.3% / 45.3% / .40282` | `-0.301` | — |
| `z_np` `constrained_v2` | `192` | `SpecUni v3` (full) | **`82.8%`** (`159/192`) | `17.2% / 39.1% / .33595` | `-3.954` | `+0.183` (`68.2%`) |
| `z_np` `constrained_v2` | `192` | `SpecUni v3_fwd` (Head-1) | `74.5%` (`143/192`) | `25.5% / 45.3% / .40677` | `-0.270` | — |
| `np500` `constrained_v2_t115` | `343` | `SpecUni v3` (full) | `56.9%` (`195/343`) | `43.2% / 60.9% / .55648` | `-0.168` | `+0.304` (`74.1%`) |
| `np500` `constrained_v2_t115` | `343` | `SpecUni v3_fwd` (Head-1) | `52.5%` (`180/343`) | `47.5% / 65.0% / .59934` | `-0.007` | — |

### Gate 1 Diagnosis & Phase 2 Pivot
1. **Prediction 1A split cleanly by regime:** On multi-scan `NP500`, `SpecUni v3` (NoRAG) delivers a massive zero-training C3 reranking jump: **`.17506 -> .19350` (`+0.01844`, `+10.5%` rel, Top-1 `63 -> 72`, Top-5 `117 -> 126`)**, and `0.6*SU + 0.4*Fwd5` reaches **`.19432`**! On single-scan `all_nan_ce` `z_np`, however, `SpecUni v3` trails `Fwd5` (`.05098` vs `.05689`).
2. **Prediction 1B falsified — critical Goodhart discovery:** On `z_np` misses, `SpecUni v3` has an **`80.5–82.8%` Goodhart rate** (worse than `Forward-v4.0`'s `66.7%`), and pure-physics Head-1 (`specuni_v3_fwd`) beats full `SpecUni v3` on BOTH `z_np` misses (`74.5%` vs `82.8%`, `MRR@17 .4068` vs `.3360`, median margin `-0.27` vs `-3.95`) AND `NP500` misses (`52.5%` vs `56.9%`, `.5993` vs `.5565`). Diagnosis: `SpecUni v3`'s comparative/cross-modal heads (`r_cross + s_duel`), trained on DB isomer lists, strongly favor Writer V5's typical-looking decoys over chemically unusual genuine-absence truths, whereas on hits (`NP500`) they add `+0.032` MRR@25.
3. **Phase 2 Decision:** Because pure verifier-only RL on generated decoys would Goodhart `82.8%` of `z_np` misses, Phase 2 uses **Truth-Anchored On-Policy Rollout DPO + NLL Anchor** on strictly V4-clean training molecules (`wpack2_p128_guarded` `train=True`, ZERO overlap with `z_np`/`z_other`/`NP500`/`W1`/`H1`/`H2`):
   - Sample on-policy `FormulaConstrainedGrammar` rollouts from `analog_v5_24k` on V4-train heavy/NP molecules (including single-scan `NaN`-CE exposure to match `z_np`).
   - Always set **`y_w = exact ground truth`** (0% Goodhart risk!) and **`y_l = high-log-q on-policy wrong-structure rollouts`** (hard negatives directly targeting the `-18.49 nats` `log q` collapse), plus an explicit **SFT/NLL anchor on `y_w`** (`L = L_DPO(y_w > y_l; beta) + alpha * NLL(y_w)`) so `log q(truth)` rises while high-probability on-policy hallucinations are suppressed, anchored to reference `analog_v5_24k`.


## 2026-11-30 · Phase 2 Results (Strictly V4-Clean Truth-Anchored On-Policy DPO on `analog_v5_24k`)

### 1. V4-Clean On-Policy Rollout Cohort (`scripts/writer/build_dpo_cohort.py`, mlq `31062`)
- **Zero-Exposure Audit:** `assert_zero_exposure` verified **`0` overlap** against `analog_store_forbidden`, `wpack_non_train`, `z_np_meta`, and `np500_meta`; `H2` strictly untouched.
- **Cohort:** `2,400` `wpack2_p128_guarded` `train=True` molecules (`1,800` heavy `>= 350 Da` + `600` medium `200..350 Da`, `s_role == 1` scans, `35%` single-scan), `32` `FormulaConstrainedGrammar` rollouts (`T=1.05`) from frozen `analog_v5_24k` -> **`2,388` queries kept** (`2,148` train / `240` dev, `89.03%` valid exact-formula rate, `5.69` hard-negative rollouts/query, `15,980` canonical sequences).
- **Compute:** `85.22 s` wall (`59.2 s` GPU decode), `2.47 GiB` peak anon, `6.20 GiB` peak PyTorch VRAM.

### 2. Controlled DPO Ablation on Zero-Shot `z_np` Teacher-Forced `log q` (`192` Misses, `eval_dpo_tf.py`)

| Arm (mlq job) | Config (`DECODER_DPO_PREFIXES`, 38.0M params) | `z_np` `med_truth_logq` | `z_np` `med_best_decoy` | `z_np` `med_gap` (`delta`) | `z_np` `truth_mrr17` | Diagnosis |
|---|---|---:|---:|---:|---:|---|
| Baseline `analog_v5_24k` | step `24,000` (frozen) | `-33.237` | `-4.051` | `-28.962` (`—`) | `.07703` | `-29.0 nat` collapse on constrained top-16 |
| `dpo_v1` (`31063`) | all 2,148q, `lr=2e-5`, `600` st, `beta=0.05`, `sft=0.5`, `eps=0` | `-152.207` | `-18.362` | `-126.464` (`-97.50`) | `.09372` | Severe over-sharpening on memorized `train=True` |
| `dpo_v2_tight` (`31064`) | all 2,148q, `lr=5e-6`, `200` st, `beta=0.02`, `sft=5.0`, `pos=10`, `eps=0` | `-39.278` | `-2.949` | `-35.459` (`-6.50`) | `.07710` | Memorization shortcut (`best_decoy` sharpened `-4.05->-2.95`) |
| `dpo_v3_hard` (`31065`) | `--hard-only` (`927q`), `lr=8e-6`, `200` st, `sft=2.0`, `pos=5`, `eps=0` | `-40.185` | `-3.084` | `-36.629` (`-7.67`) | `.07683` | Hard `train=True` still memorized (`NLL=0.114/tok`) |
| `dpo_v4_ls` (`31066`) | `--hard-only`, `lr=1e-5`, `200` st, `sft=2.0`, `pos=0`, **`eps=0.05`** | **`-28.382`** (`+4.86`) | `-12.254` | **`-17.435`** (**`+11.53`**) | **`.09240`** (`+20%`) | Reverses OOD collapse, but `eps=0.05` causes `85.9%` dead-ends at `T=1.0` |
| **`dpo_v5_mild` (`31070`)** | `--hard-only`, `lr=5e-6`, `150` st, `sft=1.0`, `pos=0`, **`eps=0.005`** | **`-28.768`** (**`+4.47`**) | `-4.744` | **`-23.633`** (**`+5.33`**) | **`.07769`** | Balanced OOD calibration (`dev_w_drift=-0.04 nats`) |

### 3. Zero-Shot `@512` `FormulaConstrainedGrammar` Decoding & `SpecUni v3` / `Fwd5` Reranking (`z_np` 204q & `NP500` 500q)

#### Generation Yield & Recall (`T=1.0`, `512` draws, `mlq 31068/31069/31071/31073`)
| Panel & Model | `valid@512` | `dead_end` | `uniq@512` | `Hits@64` | `Hits@128` | `Hits@512` | Unreranked `gen_mrr25` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `z_np` `analog_v5_24k` (`constrained_v2`, `T=1.0`) | `75.00%` | `22.97%` | `277.59` | `15` | `19` | `23` | `.02296` |
| `z_np` `dpo_v4_ls` (`eps=0.05`, `T=1.0`) | `12.22%` | `85.90%` | `57.52` | `2` | `2` | `8` | `.00921` |
| `z_np` `dpo_v5_mild` (`eps=0.005`, `T=1.0`) | `60.09%` | `37.88%` | `223.84` | `7` | `12` | `18` | `.01781` |
| `np500` `analog_v5_24k` (`constrained_v2`, `T=1.0`) | `75.11%` | `22.52%` | `267.39` | `125` | `149` | `195` | `.15082` (`T=1.15`) |
| `np500` `dpo_v4_ls` (`eps=0.05`, `T=1.0`) | `11.84%` | `86.02%` | `52.07` | `41` | `57` | `80` | `.10099` |
| **`np500` `dpo_v5_mild` (`eps=0.005`, `T=1.0`)** | `59.55%` | `38.04%` | `208.09` | `119` | `141` | `192` | **`.16191` (`+0.01109`)** |

#### Top-48 Reranking (`SpecUni v3` NoRAG & `Forward-v5-Physics-v3`, `mlq 31074`)
| Panel & Arm | `reach@48` | `writer_cond` MRR@25 | `Fwd5` MRR@25 (T1/T5) | **`SpecUni v3` MRR@25 (T1/T5)** | **`0.6*SU + 0.4*Fwd5` MRR@25** |
|---|---:|---:|---:|---:|---:|
| `z_np` `constrained_v2` (`512` draws, `T=1.0`) | `19/204` | `.02296` | `.04780` (`7/13`) | `.04463` (`7/11`) | `.04573` |
| `z_np` `constrained_v2_t115` (`512` draws, `T=1.15`) | **`21/204`** | `.02351` | **`.05689`** (`9/16`) | **`.05098`** (`8/13`) | **`.05176`** |
| `z_np` `dpo_v5_mild` (`512` draws, `T=1.0`) | `15/204` | `.01781` | `.04457` (`7/11`) | `.03748` (`6/11`) | `.03818` |
| `z_np` `base U dpo_v5_mild` (`1024` draws) | `18/204` | `.02143` | `.04986` (`8/13`) | `.04410` (`7/11`) | `.04453` |
| `np500` `none` (`512` draws, `T=1.0`) | `181/500` | `.15424` | `.16410` (`58/110`) | `.18546` (`69/118`) | `.19080` |
| `np500` `constrained_v2_t115` (`512` draws, `T=1.15`) | `187/500` | `.15082` | `.15981` (`52/108`) | `.18544` (`69/123`) | `.18799` |
| **`np500` `dpo_v5_mild` (`512` draws, `T=1.0`, standalone)** | `183/500` | **`.16191`** (`+0.0111`) | **`.16684`** (`58/115`) | **`.18882`** (`71/116`, `+0.0034`) | **`.19083`** (`+0.0028`) |
| `np500` `constrained_v2_union` (`1024` draws) | `192/500` | `.15114` | `.17506` (`63/117`) | `.19350` (`72/126`) | `.19432` |
| **`np500` `base U dpo_v5_mild` (`1024` draws)** | **`193/500`** | **`.15798`** | `.17211` (`58/120`) | **`.19666`** (`70/128`, `+0.0032`) | **`.19996`** (**`+0.0056`**, **`+0.0249` vs Fwd5 union**) |

### 4. Key Scientific Takeaways & Next-Step Locus
1. **Immediate Zero-Training Win (`SpecUni v3` C3 Reranking on `NP500`):** Replacing `Fwd5` with `SpecUni v3` (NoRAG) on `NP500` C3 rollouts adds **`+0.0184 to +0.0256` MRR@25** (`.17506 -> .19350`), and `0.6*SpecUni v3 + 0.4*Fwd5` on `base U dpo_v5_mild` reaches **`.19996`** (`+0.02490` / `+14.2%` rel over `c3-writer-next`).
2. **Goodhart Audit on `z_np`:** `SpecUni v3` does NOT eliminate C3 Goodharting on genuine-absence `z_np` misses (`80.5–82.8%` vs `66.7%` for `Forward-v4.0`); pure-physics Head-1 `ll_fwd` outperforms full `SpecUni v3` on misses (`74.5%` vs `82.8%` on `z_np`, `52.5%` vs `56.9%` on `NP500`), proving that `r_cross + s_duel` (trained on DB isomer lists) needs writer-generated same-formula hard negatives before being used as an RL reward oracle.
3. **Why `dpo_v5_mild` won on `NP500` (`+.0111` unreranked, `.19996` union) yet lost `z_np` reach (`23 -> 18`):**
   - Training DPO on already-memorized `train=True` molecules (`NLL = 0.065–0.11`) triggers a memorization shortcut (`eps=0` worsens unseen `z_np` `truth log q` by `-6..-119 nats`).
   - Adding mild uniform label smoothing (`eps=0.005`) fixes the OOD `log q` collapse (`+5.33 nats` gap closure) and boosts `NP500` standalone & union C3 MRR@25 across every scorer, but uniform smoothing over all 52 SMILES tokens puts mass on syntax/branch/ring tokens that raise `FormulaConstrainedGrammar` H-budget dead-ends (`22.5% -> 38.0%`), costing `z_np` unique draws (`278 -> 224`).
   - **Next-step locus:** (a) **grammar-valid-only label smoothing** (smooth only over non-dead-end legal continuations) and/or (b) **unseen-molecule DPO** (rollout calibration on V4-clean molecules held out from writer pretraining, e.g. synthetic spectra of unseen COCONUT NPs, eliminating the `train=True` memorization shortcut).
4. **Total GPU compute used across Gate 1 + Phase 2:** `~0.35 GPU-h` (well within the `0.5 GPU-h` budget). H2 strictly untouched; zero NIST, zero third-party weights, zero `pc_sids`.
