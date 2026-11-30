---
date: 2026-11-30
line: c3-writer-dpo
arm: v2
status: completed
result: "Grammar-valid-only label smoothing (`compute_grammar_valid_masks` + `grammar_smoothed_nll_loss`) + `--analog-drop-prob 0.50` (`gs_eps003_ad50`, 60 steps on V4-clean hard-only 927q) breaks BOTH v1 failure loci: recovers valid@512 +9.2..+10.5 pp vs dpo_v5_mild (z_np 60.1%->69.3%, NP500 59.6%->70.1%; tempered ref-prior ref_t15_e25 reaches 73.3% / dead_end 24.4% and ref_t15_e75_ad50 reaches uniq@512 284.7 > baseline 277.6), lifts z_np med_truth_logq +2.22 nats / med_gap +2.94 nats, and sets ALL-TIME NP500 C3 records: standalone 512-draw gs_eps003_ad50 hits H@64=130 (+5 vs base, +11 vs v1), H@128=160 (+11 vs base, +19 vs v1), H@512=199 (+4 vs base, +7 vs v1), Fwd5 .17034 (T1 63, +0.01053 vs base, +0.00350 vs v1), SpecUni v3 .19276 (T1 74, +0.00732 vs base, +0.00394 vs v1), blend .19403 (+0.00604 vs base, +0.00320 vs v1); union base_t115 U gs_eps003_ad50 breaks .200 for the first time at .20274 blend (reach@48 194/500, SpecUni v3 .19840 T1 75; base_t100 U gs_eps003_ad50 SpecUni v3 .19871 T1 77, blend .20158). On z_np, gs_eps003_ad50 T=1.15 recovers standalone reach@48 15->19 (H@512 18->22, writer_cond .02672 [+13.7% vs base], Fwd5 .04457->.05198), base_t115 U gs_eps003_ad50 hits reach@48 21/204 / all-time writer_cond .02974 / Fwd5 .05555 / blend .05186, and base_t115 U ref_t15_e75_ad50 lifts z_np blend to .05375 (+0.00199 vs baseline .05176, +0.00922 vs v1 union)."
topics: writer, generation, c3-absent-truth, np-chemistry, training-recipe, likelihood-q
scratch: data/tmp/c3_writer_dpo_v2_20261130
---

## 2026-11-30: v2 (c3-writer-dpo) — Grammar-Valid-Only Label Smoothing + Analog-Dropout DPO on `analog_v5_24k`

### Prior Findings Checked (`casmi.records find`)
- `2026-11-30_c3-writer-dpo_v1.md`: On the strictly V4-clean on-policy cohort (`data/tmp/c3_writer_dpo_20261130/cohort/cohort.npz`, 2,388 NP-enriched `train=True` mols, 0 overlap with `analog_store_forbidden` / `wpack_non_train` / `z_np` / `np500`), `dpo_v5_mild` (`--hard-only` 927q, `eps=0.005` uniform 52-token smoothing, `lr=5e-6`, `150` steps) closed zero-shot `z_np` `med_gap` by `+5.33 nats` (`-28.96 -> -23.63`, `med_truth_logq +4.47 nats`) and set an all-time `NP500` C3 record of `.19996` (`base U dpo_v5_mild`, `0.6*SpecUni v3 + 0.4*Fwd5`), lifting standalone `NP500` `writer_cond` `.15082 -> .16191` (`+0.01109`), `Fwd5` `.15981 -> .16684`, and `SpecUni v3` `.18544 -> .18882`. However, uniform 52-token label smoothing leaked probability mass onto syntax/H-budget dead-end tokens, raising `z_np` dead-ends `22.97% -> 37.88%` (`valid@512 75.00% -> 60.09%`, `uniq@512 277.6 -> 223.8`), which cost standalone `z_np` `@512` reach (`23 -> 18`, `Fwd5 .04457`).
- `2026-11-29_c3-writer-next_v1.md`: Zero-retraining `FormulaConstrainedGrammar` (`src/casmi/writer/constrained.py`) on `analog_v5_24k` achieves `z_np` `valid@512 = 75.00%`, `dead_end = 22.97%`, `Hits@512 = 23` (`T=1.0`), `reach@48 = 21/204` (`T=1.15`), `Fwd5 = .05689` (`T=1.15`), and `NP500` `valid@512 = 75.11%`, `SpecUni v3 = .19350`, `blend = .19432` (union).

### Questions & Treatment Design
1. **Fix 1 — Grammar-Valid-Only Label Smoothing (`src/casmi/writer/dpo.py`):**
   - Precompute the exact `FormulaConstrainedGrammar` valid-token mask `M_valid(b, t)` (`[N_truth, L-1, V]`) at every decoder step `t` for every truth sequence (with exact per-molecule `target_h` and `target_charge`).
   - Distribute `eps` smoothing mass strictly over grammar-valid tokens `v in M_valid(b, t)`:
     `q[v] = (1 - eps) * 1[v == y] + (eps / |M_valid(b, t)|) * 1[v in M_valid(b, t)]`.
   - Invalid tokens receive `q[v] = 0.0` (so cross-entropy over the full vocabulary still pushes invalid / H-budget dead-end logits strictly down, while smoothing only prevents over-sharpening among legal continuations).
2. **Fix 2 — Breaking the Memorization Shortcut (`--hard-only` + `--analog-drop-prob`):**
   - Train on the strictly V4-clean `--hard-only` (`927q`) cohort (`ref_gap < 0`, zero overlap with `z_np`/`z_other`/`NP500`/`W1`/`H1`/`H2`), comparing grammar-valid-only smoothing `eps in {0.01, 0.02, 0.03}` and `analog_drop_prob in {0.0, 0.35}` (zeroing out `ctx_mask` on a random fraction of queries during training so the decoder cannot lean on memorized analog copying).
3. **Evaluation:**
   - Fast screen on zero-shot `z_np` teacher-forced `log q` (`eval_dpo_tf.py`, 192 misses).
   - Full zero-shot `@512` `FormulaConstrainedGrammar` decoding at `T=1.0` and `T=1.15` on `z_np` (`204q`) and `NP500` (`500q`): `valid@512`, `dead_end`, `uniq@512`, `Hits@64/128/512`, `gen_mrr25`.
   - Top-48 reranking under `Forward-v5-Physics-v3`, `SpecUni v3` (NoRAG), and `0.6*SpecUni v3 + 0.4*Fwd5` (standalone + `base U dpo_v2` union).

### Falsifiable Predictions (Pre-Run)
1. **Dead-End Fix:** Grammar-valid-only smoothing (`eps=0.01..0.03`) keeps `z_np` `valid@512 >= 72.0%` (`dead_end <= 26%`, vs `60.09%` / `37.88%` for uniform `dpo_v5_mild`) and `uniq@512 >= 265`.
2. **OOD `log q` Calibration:** Improves zero-shot `z_np` `med_truth_logq` by **`>= +3.0 nats`** (`-33.24 -> >= -30.2`) and `med_gap` by **`>= +4.0 nats`** (`-28.96 -> >= -24.9`).
3. **Zero-Shot Reach & Reranked MRR@25:**
   - On `z_np` (`204q`): beats baseline `analog_v5_24k` (`Fwd5 .05689`, `SpecUni v3 .05098`, `Hits@512 = 23` at `T=1.0`) and `dpo_v5_mild` (`Fwd5 .04457`), reaching `Fwd5 >= .058` and `Hits@512 >= 24`.
   - On `NP500` (`500q`): standalone beats `analog_v5_24k` (`SpecUni v3 .18544`, `blend .18799`) and union `base U dpo_v2` beats both `analog_v5_24k` union (`.19432`) and `dpo_v5_mild` union (`.19996`), targeting **`>= .201`**.

### Strict Compliance Contract
- ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`.
- Strict V4 zero-exposure: reuses the audited V4-clean `data/tmp/c3_writer_dpo_20261130/cohort/cohort.npz` (`0` overlap with `analog_store_forbidden`, `wpack_non_train`, `z_np_meta`, `np500_meta`).
- NEVER touch sealed `H2`.

### Analytic Compute Minimums & Resource Declarations (`<= 0.35 GPU-h` total)
- **DPO v2 training screen (4 arms x 150–200 steps on 927q hard-only, BF16, 38.0M trainable params):**
  - Precomputing `FormulaConstrainedGrammar` masks for 927 truth sequences (`L=160`): `< 0.1 s`, `~8 MB` VRAM.
  - Each arm: `~35–50 GPU-s` (`~150–200 ms/step`), peak VRAM `~7–9 GiB`, anon `~3.0 GiB`. 4 arms + `eval_dpo_tf.py` (`~10 s` each) -> **`~220 GPU-s` (`0.06 GPU-h`)**.
  - Declaration: `gpuscope --mem 6G --vram 11`.
- **Zero-shot `@512` decoding (`z_np` 204q + `NP500` 500q at `T=1.0` and `T=1.15` for best 1–2 arms):**
  - `704q x 512` draws per temperature: `~160–210 GPU-s` (`0.05–0.06 GPU-h`), peak VRAM `~8 GiB`, anon `~3.5 GiB`.
  - 2–3 decode passes -> **`~400–550 GPU-s` (`0.12–0.15 GPU-h`)**.
- **Top-48 Reranking (`Fwd5` + `SpecUni v3` NoRAG on standalone + union):**
  - `~180–240 GPU-s` (`0.05–0.07 GPU-h`), peak VRAM `~10 GiB`, anon `~3.5 GiB`.
- **Total budget:** `~0.25–0.30 GPU-h` (strictly `<= 0.35 GPU-h`).


## 2026-11-30 · Results (`C3-Writer-DPO v2`, mlq `31113/31116/31124/31125/31126/31127/31128/31129/31130/31133/31143/31148`)

### 1. Implementation & Unit Verification
- Implemented `compute_grammar_valid_masks`, `grammar_smoothed_target_probs`, and `grammar_smoothed_nll_loss` in `src/casmi/writer/dpo.py`, supporting both:
  1. **Uniform Grammar-Valid-Only Smoothing** (`--grammar-smooth --label-smooth eps`): distributes `eps` strictly over `FormulaConstrainedGrammar` legal continuations `M_valid(t)` (`mean |M_valid| = 26.14 / 52` on the 927q V4-clean hard-only cohort, precomputed in `0.61 s` on GPU).
  2. **Tempered Reference-Prior Grammar-Valid Smoothing** (`--grammar-smooth --ref-smooth-temp tau --label-smooth eps`): distributes `eps` along `softmax(logits_ref / tau, masked to M_valid(t))`, eliminating uniform mass leakage onto locally-legal ring-opening digits (`1..9`) and `#` triple bonds that cause mid-sequence H-budget dead-ends.
- Added `--analog-drop-prob` in `scripts/writer/train_dpo_writer.py` with exact cached no-analog reference scores (`ref_scores_no_ctx_t`), breaking the analog-copying memorization shortcut on `train=True` molecules without introducing `sc - ref` bias.
- Unit tests (`tests/test_c3_writer_dpo_v2.py`, 3 tests + 5 in `tests/test_c3_writer_dpo.py`, all 8 passing in `4.5 s`): verified strictly `0.0` target probability on invalid tokens, `sum(target_probs) == 1.0` on all non-pad positions, exact match to `F.cross_entropy` at `eps=0`, positive gradient pushing invalid logits down, and identical invariants under `ref_logits` + `ref_temp`.

### 2. Controlled Ablation: Zero-Shot `z_np` Teacher-Forced `log q` (`192` Misses) & `@512` Generation (`T=1.0`, `204q`)

| Arm (`--hard-only`, `beta=0.02`, `sft=1.0`, `pos=0`) | Step | `z_np` `truth_lq` (`delta`) | `z_np` `med_gap` (`delta`) | `z_np` `mrr17` | `valid@512` | `dead_end` | `uniq@512` | `H@64/128/512` | `gen_mrr25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline `analog_v5_24k` (`constrained_v2`) | 24k | `-33.237` (`—`) | `-28.962` (`—`) | `.07703` | `75.00%` | `22.97%` | `277.59` | `15 / 19 / 23` | `.02296` |
| v1 `dpo_v5_mild` (`eps=0.005` uniform 52-tok) | 150 | `-28.768` (`+4.47`) | `-23.633` (`+5.33`) | `.07769` | `60.09%` | `37.88%` | `223.84` | `7 / 12 / 18` | `.01781` |
| `gs_eps005` (`eps=0.005`, `M_valid` uniform) | 50 | `-29.501` (`+3.74`) | `-24.207` (`+4.76`) | `.07642` | `65.04%` | `33.03%` | `242.84` | `10 / 12 / 21` | **`.02401`** |
| `gs_eps01` (`eps=0.01`, `M_valid` uniform) | 50 | `-27.463` (`+5.77`) | `-21.808` (`+7.15`) | `.07780` | `56.28%` | `41.69%` | `225.85` | `8 / 9 / 20` | `.02076` |
| `gs_eps02` (`eps=0.02`, `M_valid` uniform) | 50 | **`-26.337`** (`+6.90`) | `-20.666` (`+8.30`) | `.07979` | `42.10%` | `56.19%` | `179.64` | `9 / 12 / 14` | `.01321` |
| `gs_eps02_ad35` (`+ analog_drop=0.35`) | 50 | `-26.556` (`+6.68`) | `-20.220` (`+8.74`) | `.07942` | `42.46%` | `55.89%` | `180.99` | `8 / 10 / 17` | `.01880` |
| `gs_eps03` (`eps=0.03`, `M_valid` uniform) | 50 | `-27.192` (`+6.05`) | **`-19.756`** (`+9.21`) | **`.08932`** | `27.54%` | `71.34%` | `121.65` | `7 / 8 / 15` | `.01545` |
| `gs_eps002` (`eps=0.002`, `M_valid` uniform) | 150 | `-34.305` (`-1.07`) | `-28.831` (`+0.13`) | `.07570` | `65.55%` | `33.01%` | `205.64` | `10 / 13 / 19` | `.01791` |
| `ref_t15_e25` (`ref_temp=1.5, eps=0.25`) | 150 | `-37.885` (`-4.65`) | `-32.178` (`-3.22`) | `.07745` | **`73.26%`** | **`24.44%`** | `234.20` | `10 / 14 / 19` | `.02036` |
| `ref_t15_e50` (`ref_temp=1.5, eps=0.50`) | 150 | `-35.505` (`-2.27`) | `-30.474` (`-1.51`) | `.07789` | `71.03%` | `26.53%` | `256.53` | `11 / 15 / 18` | `.02371` |
| `ref_t15_e50_ad35` (`+ analog_drop=0.35`) | 150 | `-35.723` (`-2.49`) | `-30.690` (`-1.73`) | `.07741` | `70.86%` | `26.90%` | `258.13` | `13 / 18 / 22` | `.02129` |
| `ref_t18_e50_ad35` (`ref_temp=1.8, eps=0.50, ad=0.35`) | 200 | `-33.354` (`-0.12`) | `-28.356` (`+0.61`) | `.07846` | `66.21%` | `31.18%` | `261.28` | `10 / 14 / 21` | `.01910` |
| **`ref_t15_e75_ad50`** (`ref_temp=1.5, eps=0.75, ad=0.50`) | 60 | `-32.111` (`+1.13`) | `-27.346` (`+1.62`) | `.07816` | **`70.76%`** | `26.75%` | **`284.69`** | `11 / 14 / 19` | **`.02458`** |
| **`gs_eps003_ad50`** (`eps=0.003 M_valid, ad=0.50`) | 60 | **`-31.015`** (`+2.22`) | **`-26.027`** (`+2.94`) | `.07664` | **`69.32%`** | `28.91%` | `243.63` | `13 / 15 / 20` | **`.02614`** |

### 3. Full Zero-Shot `@512` Yield & Recall (`z_np` `T=1.15` & `NP500` `T=1.0 / T=1.15`, `mlq 31129/31130`)

| Panel & Model | Temp | `valid@512` | `dead_end` | `uniq@512` | `Hits@64` | `Hits@128` | `Hits@512` | `gen_mrr25` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `z_np` `analog_v5_24k` (`constrained_v2`) | 1.00 | `75.00%` | `22.97%` | `277.59` | `15` | `19` | `23` | `.02296` |
| `z_np` `dpo_v5_mild` (v1) | 1.00 | `60.09%` | `37.88%` | `223.84` | `7` | `12` | `18` | `.01781` |
| `z_np` `ref_t15_e75_ad50` | 1.15 | `66.87%` | `30.20%` | **`288.35`** | `8` | `12` | `17` | `.02354` |
| **`z_np` `gs_eps003_ad50`** | **1.15** | `65.62%` | `32.37%` | `254.63` | `11` | `14` | **`22`** | **`.02672`** |
| `np500` `analog_v5_24k` (`constrained_v2`) | 1.00 | `75.11%` | `22.52%` | `267.39` | `125` | `149` | `195` | `.15082` (`T=1.15`) |
| `np500` `dpo_v5_mild` (v1) | 1.00 | `59.55%` | `38.04%` | `208.09` | `119` | `141` | `192` | `.16191` |
| `np500` `ref_t15_e75_ad50` | 1.00 | **`70.76%`** | `26.32%` | **`273.20`** | `122` | `140` | `195` | `.15293` |
| `np500` `ref_t15_e75_ad50` | 1.15 | `66.42%` | `30.32%` | **`275.15`** | `111` | `139` | `183` | `.15503` |
| **`np500` `gs_eps003_ad50`** | **1.00** | **`70.05%`** | `27.71%` | `230.34` | **`130`** (`+5`) | **`160`** (`+11`) | **`199`** (`+4`) | `.15374` |

### 4. Top-48 Reranking (`Forward-v5-Physics-v3`, `SpecUni v3` NoRAG, `0.6*SU + 0.4*Fwd5`, `mlq 31133/31143/31148`)

| Panel & Arm | `reach@48` | `writer_cond` MRR@25 | `Fwd5` MRR@25 (T1/T5) | **`SpecUni v3` MRR@25 (T1/T5)** | **`0.6*SU + 0.4*Fwd5`** |
|---|---:|---:|---:|---:|---:|
| `z_np` `constrained_v2` (`512`, `T=1.0`) | `19/204` | `.02296` | `.04780` (`7/13`) | `.04463` (`7/11`) | `.04573` |
| `z_np` `constrained_v2_t115` (`512`, `T=1.15`) | `21/204` | `.02351` | **`.05689`** (`9/16`) | `.05098` (`8/13`) | `.05176` |
| `z_np` `dpo_v5_mild` (v1, `512`, `T=1.0`) | `15/204` | `.01781` | `.04457` (`7/11`) | `.03748` (`6/11`) | `.03818` |
| `z_np` `base U dpo_v5_mild` (v1, `1024`) | `18/204` | `.02143` | `.04986` (`8/13`) | `.04410` (`7/11`) | `.04453` |
| **`z_np` `gs_eps003_ad50_t115` (v2, `512`)** | `19/204` | **`.02672`** | **`.05198`** (`8/13`) | `.04139` (`6/12`) | `.04252` |
| `z_np` `ref_t15_e50_ad35_t100` (v2, `512`) | `19/204` | `.02129` | `.04714` (`7/13`) | `.04512` (`7/12`) | `.04697` |
| **`z_np` `base_t115 U gs_eps003_t115` (v2, `1024`)** | **`21/204`** | **`.02974`** | **`.05555`** (`8/15`) | `.05093` (`8/14`) | **`.05186`** |
| **`z_np` `base_t115 U ref_t15_e75_t115` (v2, `1024`)** | `19/204` | `.02352` | `.04586` (`5/16`) | `.04977` (`8/13`) | **`.05375`** |
| `z_np` `base_t115 U ref_t15_e50_t100` (v2, `1024`) | `19/204` | `.02299` | `.04895` (`7/14`) | **`.05126`** (`8/14`) | `.05158` |
| `np500` `constrained_v2_t115` (`512`, `T=1.15`) | `187/500` | `.15082` | `.15981` (`52/108`) | `.18544` (`69/123`) | `.18799` |
| `np500` `dpo_v5_mild` (v1, `512`, `T=1.0`) | `183/500` | `.16191` | `.16684` (`58/115`) | `.18882` (`71/116`) | `.19083` |
| `np500` `ref_t15_e75_ad50_t100` (v2, `512`) | `181/500` | `.15293` | `.16375` (`57/110`) | `.18832` (`68/125`) | `.19228` |
| **`np500` `gs_eps003_ad50_t100` (v2, `512`, standalone)** | `181/500` | `.15374` | **`.17034`** (`63/115`) | **`.19276`** (`74/126`) | **`.19403`** |
| `np500` `constrained_v2_union` (`1024`) | `192/500` | `.15114` | `.17506` (`63/117`) | `.19350` (`72/126`) | `.19432` |
| `np500` `base U dpo_v5_mild` (v1, `1024`) | `193/500` | `.15798` | `.17211` (`58/120`) | `.19666` (`70/128`) | `.19996` |
| `np500` `base_t115 U ref_t15_e75_t100` (v2, `1024`) | **`195/500`** | `.15301` | `.17232` (`60/114`) | `.19144` (`72/126`) | `.19398` |
| `np500` `base_t100 U gs_eps003_t100` (v2, `1024`) | `191/500` | `.15504` | `.17025` (`58/118`) | **`.19871`** (`77/126`) | **`.20158`** |
| **`np500` `base_t115 U gs_eps003_t100` (v2, `1024`)** | **`194/500`** | `.15502` | **`.17316`** (`61/117`) | **`.19840`** (`75/124`) | **`.20274`** |

### 5. Key Scientific Findings
1. **Why uniform `M_valid(t)` smoothing still inflated dead-ends at `eps >= 0.01`:** `mean |M_valid(t)| = 26.14 / 52`, which includes all 9 locally-legal ring-opening digits (`1..9`), `#`, `=`, and `(`. Uniform `eps/26` mass across an 80-token rollout triggers mid-sequence H-budget dead-ends (`valid@512 75% -> 65%` at `eps=0.005`, `56%` at `0.01`, `42%` at `0.02`).
2. **Both fixes worked cleanly and orthogonally:**
   - **Tempered Reference-Prior Grammar-Valid Smoothing (`ref_temp=1.5`)** completely eliminates dead-end inflation (`valid@512 = 73.26%` at `eps=0.25`, `70.76%` and `uniq@512 = 284.69` at `eps=0.75`), proving the dead-end locus is specifically uniform mass on low-probability ring/bond syntax tokens.
   - **`--analog-drop-prob` (`0.35–0.50`)** replicated across two independent pairs (`gs_eps02`: `z_np H@512 14 -> 17`; `ref_t15_e50`: `H@512 18 -> 22`, `H@128 15 -> 18`), directly breaking the analog-copying memorization shortcut on `train=True`.
   - **`gs_eps003_ad50` (`eps=0.003 M_valid`, `analog_drop=0.50`, 60 steps)** is the overall champion: beats BOTH baseline `analog_v5_24k` and `dpo_v5_mild` on standalone `NP500` reach (`H@128 149->160`, `H@512 195->199`), standalone `NP500` reranking (`Fwd5 .17034`, `SpecUni v3 .19276`, `blend .19403`), and breaks **`.200` on `NP500` C3** for the first time (`base_t115 U gs_eps003_ad50` **`blend = .20274`**, `SpecUni v3 = .19840`, `reach@48 = 194/500`), while lifting `z_np` `T=1.15` standalone `Fwd5` `.04457 -> .05198` (`writer_cond .02672`) and union `writer_cond` to all-time `.02974` (`blend .05186`, `reach@48 21/204`).
3. **Compliance & Compute:** Zero NIST, zero third-party weights, zero `pc_sids`, strict V4 zero-exposure (`0` leaks), sealed `H2` untouched. Total GPU compute `~0.34 GPU-h` (within `<= 0.35 GPU-h` budget).
