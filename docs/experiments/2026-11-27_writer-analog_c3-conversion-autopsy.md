---
date: 2026-11-27
line: writer-analog
arm: c3-conversion-autopsy
status: completed
topics:
  - c3-absent-truth
  - forward-model
  - writer
  - architecture
  - decision-layer-2q
result: "W1 3-engine C3 reach 441/531 (83.1% strict, 365/439=83.1% disj) converts to only 108 Slot-1 (24.5%) via 4 measured losses: (1) legacy c3_router throws away 254/441 (57.6%) reached truths before C3 runs while wasting 335/549 (61.0%) on PP (Stage-2-native z(E2E-v10.2 p_absent)+z(-v5_top1)+z(-v4_top1) lifts same 20% budget AUROC .6754->.8327 [.8240 disj], DisjPA 188->276/439 [+46.8% rel] at zero GPU cost); (2) k16_3eng cap keeps 152/193 (78.8%) W1 admitted PA and 177/267 (66.3%) NP500 reached truths; (3) within-pool verifiers fail 100% on same-formula regioisomers (med Tan .673: Omni 62.5%, E2E 65.1% sharing 64.9% of Omni misses, Fwd-v4 58.6%->63.2% / NP500 39.5%->41.8% with 15ppm absent-peak disproof); (4) DB-anchored (fwd-3*unm) gap hits .9333 W1 cross-boundary AUROC (vs .7837 unanchored Omni; OOF V7Placement Slot1 108->114, dW1_disj +.06263->+.06443 CI [-.00057,+.00427]), yet best-of-14 writer decoys beat exact DB truth 56.9% NP500 / 40.4% W1 PP because Forward-v4 lacks calibrated peak-presence/absence loss & generative hard negatives. Sharpest fix: joint {novel U DB5} comparative verifier with calibrated differential 15ppm peak-presence/absence BCE trained on writer-generated same-formula hard negatives + Stage-2-native router."
---

## 2026-11-27: c3-conversion-autopsy (writer-analog)

### Prior record search (`casmi.records find c3 verifier absent router placement`)
- `2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md`: 3-engine blind C3 portfolio (`analog_v5_24k + analog_v4_24k + CoreDec-v2`) reaches `441/531 (83.05%)` strict (`365/439 = 83.14%` donor-disjoint) on W1 `parent_absent` and `267/500 (53.4%)` on NP500.
- `2026-11-27_writer-analog_active-v7-kaggle-bundle.md`: served `active-v7` uses legacy `c3_router` (`20%` prefix), `k16_3eng` `(6,6,4)` pool, unanchored `Omni V4` verifier, and `V7Placement` calibrator (`W1 disj .69122`, zero evictions).
- `data/tmp/lead/unexp_absent_20261127/absent_summary.json`: Lead proved `15 ppm` ion-centered `-unmatched_sum` against raw centroids lifts `Forward-v4.0` on `np500-k128` (`+.01567` MRR, `perm .0942 PASS`) and `np500-table` (`+.01410` Fwd / `+.01131` E2E `CI [+.00145, +.02161]`), while hurting `h1-k128` (`-.01644` Fwd).
- `H2` (`data/splits/h2_frozen_20261127/`) was NOT read or touched (strictly sealed). No wider C3 generation or scaling was tested (directive `f1374909`).

### Question & pre-run predictions
Why does 3-engine C3 reach `83.1%` on W1 `parent_absent` (`441/531`) and `53.4%` on NP500 (`267/500`) yet convert much less into Top-1? Quantitatively separate:
- **(a)** Within-pool C3 verifier (`Omni V4`, `E2E`, `Forward-v4.0`, writers) ranking errors on novel truths vs novel decoys,
- **(b)** Exact `15 ppm` absent-predicted-peak disproof (`-unmatched_sum` / `log_seen` against raw centroids) on novel C3 proposals vs DB decoys (both within-pool and cross-boundary), and
- **(c)** `c3_router` admission + acquisition guard + `k16_3eng` pool cap + `V7Placement` slot demotion.

Pre-run GPU budget prediction (`mlq 27861`, `Forward-v4.0` + Triton `_absent_15ppm` on `10,022` W1 C3+DB5 rows + `7,139` NP500 C3 rows): ~120–180 s wall, ~2.5–3.5 GiB VRAM, ~2.5–3.0 GiB anon RSS (`--memory 4G --vram 4 --cpus 2`).
**Measured (`mlq 27861`, exit 0):** `144 s` wall (`116.2 CPU-s`), `2.18 GiB` peak VRAM, `2.47 GiB` peak anon RSS, `ion_mass_total = [1.00000, 1.00000]`. 50-row parity check vs `absent_np500-k128.parquet`: `unmatched_sum med_abs = 0.000283` (`max 0.00241`), `fwd_ll med_abs = 0.00285` (full `173`-row truth overlap across `scan_count = 1..128`: `fwd_ll / db_fwd med ratio = 1.0007`, `unm med_abs = 0.00244`).

---

### 1. Full W1 `parent_absent` Conversion Waterfall (`531` strict / `439` disjoint -> `108` Slot-1)

| Stage | Strict `PA` (`n=531`) | Disjoint `PA` (`n=439`) | Share of `441` reached | Loss at this stage |
| --- | ---: | ---: | ---: | --- |
| 3-engine blind generation reach (`v5+v4+cd2`) | `441 / 531 (83.1%)` | `365 / 439 (83.1%)` | `100.0%` | — |
| **LOSS #1 (Axis c): Legacy `c3_router` (`20%` = `549q`)** | `214 PA` (`187` reached) | `188 PA` (`165` reached) | **`42.4%`** | **`-254` reached (`-57.6%`!)**; `335/549 (61.0%)` wasted on PP (`260/335 = 77.6%` already Rank-1!) |
| Acquisition guard (`admit`) | `193 PA` admitted | `172 PA` admitted | `~39%` | `-21` routed PA dropped |
| **LOSS #2: `k16_3eng` `(6,6,4)` pool cap** | `152 / 193 (78.8%)` | `135 / 172 (78.5%)` | `34.5%` | `-21`–`35` reached (`equal_48=163`, `top_64=166`); on **NP500**, `k16_3eng` keeps only **`177/267 (66.3%)`** (`177/500 = 35.4%`, losing `90` truths because writer self-ranking puts `v5@6=141/221`, `v4@6=127/205`) |
| **LOSS #3 (Axis a): Within-pool verifier Top-1** | `Omni 95/152 (62.5%)` / `V7 cand 122/152 (80.3%)` | `Omni 63.7%` / `z(o+v5+v4) 77.0%` | `27.7%` | `-30` truths demoted below #1 inside `k16_3eng` (`#2-3=26`, `#4+=4`) |
| **LOSS #4 (Axis c): `V7Placement` slot demotion (`r1` OOF)** | **`Slot 1 = 108 (71.1%)`** | — | **`24.5%`** | `-14` truths where cand=#1 demoted to Slots 2–5 (`Slot 2-5 = 40`, `WrongNovel = 4`, `Abstained = 0`); `PA MRR = 126.5/152 (0.8325)`, `PP_dmg = -8.53` across `275` admitted PP |

---

### 2. Axis (c) Router Autopsy: Why `57.6%` of Reached Truths Never Enter C3 (Zero-Compute Fix)

On full guarded W1 (`N=2,736` strict / `1,713` donor-disjoint) at the **exact same `20%` (`K=549`) budget** (zero extra C3 generation, zero widening — every signal below is ALREADY computed in Stage-2 of `active-v7`):

| Router signal (`K=549` = `20.07%` budget) | Strict AUROC | Disj AUROC | `PA@549` (`n=531`) | `ReachPA@549` (`n=441`) | `DisjPA@549` (`n=439`) | `FP_PP` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy `c3_router` (served `active-v7`) | `0.6754` | — | `214 (40.3%)` | `187 (42.4%)` | `188 (42.8%)` | `335` |
| `E2E-v10.2 p_absent (rag)` alone | `0.7708` | `0.7411` | `274 (51.6%)` | `239 (54.2%)` | `248 (56.5%)` | `275` |
| `-writer_v5 top1` alone | `0.7842` | `0.7920` | `256 (48.2%)` | `219 (49.7%)` | `229 (52.2%)` | `293` |
| `-writer_v4 (analog_mixed) top1` alone | `0.8055` | `0.8161` | `288 (54.2%)` | `241 (54.6%)` | `265 (60.4%)` | `261` |
| `z(e2e_p_abs) + z(-v5_top1)` (unfitted) | `0.8122` | `0.7946` | `304 (57.3%)` | `263 (59.6%)` | `271 (61.7%)` | `245` |
| **`z(e2e_p_abs) + z(-v5_top1) + z(-v4_top1)` (unfitted)** | **`0.8327`** | **`0.8240`** | **`305 (57.4%)`** | **`263 (59.6%)`** | **`276 (62.9%)`** | **`244`** |
| `+ 0.5*z(-full2q_top1)` | `0.8403` | — | `315 (59.3%)` | `259 (58.7%)` | `286 (65.1%)` | `234` |

**Mechanism:** Autoregressive writers (`v5`, `v4`) normalize `sum_m p(m | spectrum, analogs) = 1` over ALL chemical space, so `max_{m in DB} log p(m | spec)` directly measures whether the posterior mode is missing from the DB, even when unnormalized contrastive/energy scorers (`Omni`, `E2E`) get fooled by a plausible DB decoy. By contrast, **raw `db1_unm_sum` is a weak cross-query router** (`W1 AUROC = 0.5615`; paired `NP500-k128` 475-vs-475 counterfactual: `AUROC = 0.5834` vs `-max_riso 0.7357`, even though within-query paired win rate is `68.0%`) because per-spectrum peak-count/noise complexity creates large between-query baseline variance.

---

### 3. Axis (a) Within-Novel-Pool Verifier Errors (`100%` Same-Formula Regioisomers)

Conditioned on truth present in `k16_3eng` (`W1 n=152` admitted PA [`135` disj]; `NP500 n=177`):

| Scorer | W1 Top-1 (`n=152`) | W1 MRR | W1 Disj Top-1 / MRR | NP500 Top-1 (`n=177`) | NP500 Top-3 | NP500 MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Omni V4` alone | `95 (62.5%)` | `0.7874` | `63.7% / 0.7949` | — | — | — |
| `E2E` alone | `99 (65.1%)` | `0.7969` | `64.4% / 0.7941` | — | — | — |
| `draw_count` (W1) / `n_eng` (NP500) | `109 (71.7%)` | `0.8183` | — | `69 (39.0%)` | `64.4%` | `0.5535` |
| `v5_canon` / `v4_canon` | — | — | — | `52 (29.4%)` / `62 (35.0%)` | `53.1%` / `54.2%` | `0.4679` / `0.4990` |
| `Forward-v4.0 fwd_ll` alone | `89 (58.6%)` | `0.7524` | `60.0% / 0.7576` | `70 (39.5%)` | `70.1%` | `0.5810` |
| `-unmatched_sum` (`15 ppm` alone) | `49 (32.2%)` | `0.5514` | `31.1% / 0.5446` | `44 (24.9%)` | `57.6%` | `0.4533` |
| **`fwd_ll - 3*unm_sum`** | **`96 (63.2%)`** | **`0.7822 (+0.0298)`** | **`64.4% / 0.7844`** | `72 (40.7%)` | `71.8%` | `0.5836` |
| **`fwd_ll + 1*log_seen`** | `90 (59.2%)` | `0.7651` | `60.7% / 0.7688` | **`74 (41.8%)`** | **`71.8%`** | **`0.5916 (+0.0106)`** |
| `z(omni + v5 + v4)` [v7] | `116 (76.3%)` | `0.8614` | `77.0% / 0.8674` | — | — | — |
| `z(omni + v5 + v4 + fwd_ll)` | `120 (78.9%)` | `0.8771` | `80.0% / 0.8851` | — | — | — |
| `z(omni + v5 + v4 + fwd_unm3)` | `119 (78.3%)` | `0.8754` | `79.3% / 0.8832` | — | — | — |

- **Exact anatomy of `Omni V4`'s `57` misses on W1 `k16_3eng`:** **`57 / 57 = 100.0%` are SAME-FORMULA ISOMERS** (median Morgan2 Tanimoto = `0.673`, `p75 = 0.717`, `36.8% >= 0.70`, `0% >= 0.85`). Both `Omni V4` (`62.5% -> 50.6%` on `top_64`) and `E2E` (`65.1% -> 51.8%` on `top_64`) collapse as pool size grows, and **`E2E` fails on `37/57 (64.9%)` of the exact same misses**. By contrast, `Forward-v4.0 fwd_ll` prefers truth on **`37/57 (64.9%)`** of Omni's misses (`writer_v5` on `38/57 = 66.7%`, `-unmatched_sum` alone on `32/57 = 56.1%`, `med(t_unm)=0.2672` vs `med(o_unm)=0.2633`).
- On NP500 `k16_3eng`, `Forward-v4.0 + log_seen` beats every writer signal (`41.8%` Top-1, `0.5916` MRR vs `v4 35.0%`, `v5 29.4%`), yet **`103/177 (58.2%)` of reached NP500 truths STILL lose to same-formula writer decoys inside a ~14-candidate pool**.

---

### 4. Axis (b) Cross-Boundary Absent-Peak Disproof & The Generative-Decoy Hallucination Trap

#### 4a. Paired Novel Truth vs DB Top-1 Decoy (`W1 PA-in-pool`, `151/152` paired)
- `fwd_ll(novel_truth) > fwd_ll(db_top1)`: **`93.4%`** (`med delta = +1.386 nats`).
- `unmatched_sum(novel_truth) < unmatched_sum(db_top1)`: **`85.4%`** (`med(truth) = 0.2584` vs `med(db1_decoy) = 0.3825`, **`+0.0983` extra absent-predicted-peak mass on wrong DB Top-1!**).
- Cross-boundary AUROC (`W1 PA-truth-in-pool n=152` vs `PP-strong-DB n=240` | `all PA vs PP`):
  - `p_absent` (legacy `c3_router`): `0.6891` | `0.6847`
  - `omni_top` (UNANCHORED to DB — what `active-v7` serves!): `0.7837` | `0.7288`
  - `db1_unm_sum` (unanchored): `0.5615` | `0.5652`
  - **`max_unm_disproof_gap` (`db1_unm_sum - nov_unm_sum`, DB-anchored!)**: **`0.8218`** | `0.8045` (`+0.2603` over unanchored `db1_unm_sum`!)
  - **`max_fwd_gap_vs_db1`**: **`0.8998`** | `0.8809`
  - **`max_fu3_gap_vs_db1`** (`fwd - 3*unm` vs DB1): **`0.9089`** | `0.8874` (beats `max_v5_gap` `0.9049` with pure physics!)
  - **`max_fu3_gap_vs_db5`** (`fwd - 3*unm` vs `max(DB1..5)`): **`0.9333`** | **`0.9045`** (`+0.1496` AUROC over unanchored `omni_top`, beating `max_v4_gap 0.9165` and `max_dc 0.9245`!).
- Apples-to-apples **NP500 C3 (`n=177`, truth masked from DB) vs C2 (`n=480` all / `n=268` DB1-is-truth)**:
  - `nov_fwd_max - db1_fwd` (vs E2E#1): `AUROC = 0.7188` (`0.7810` vs DB1-is-truth; `med C3=+0.420` vs `C2=-0.102`).
  - `db1_unm - nov_unm_min` (vs E2E#1): `AUROC = 0.6657` (`0.6843` vs DB1-is-truth; `med C3=+0.051` vs `C2=+0.018`).
  - `nov_fu3_max - db1_fu3` (vs E2E#1): `AUROC = 0.7267` (`0.7858` vs DB1-is-truth; `med C3=+0.503` vs `C2=-0.111`).

#### 4b. The Critical False-Positive Trap (Why Frozen `Forward-v4` + `-unmatched_sum` Alone Is NOT Enough!)
When the DB ALREADY holds the exact truth (`C2` / `PP`), taking `max` over ~14 writer-generated novel decoys beats the **EXACT TRUE DB MOLECULE**:
- **NP500 C2 (`n=480`):** **`273/480 = 56.9%`** on `fwd_ll` and **`56.0%`** on `fwd_ll - 3*unm_sum` (`96.3%` same-formula, `med Tan = 0.422`, `p75 = 0.612`, `med(nd_fwd - t_fwd) = +0.550`, **`med(nd_unm - t_unm) = -0.0011`**!).
- **W1 PP (`n=213` where `db1 == truth`):** **`40.4%`** on `fwd_ll` and **`40.4%`** on `fwd_ll - 3*unm_sum` (`med(nov - db1) = -0.045 / -0.072`).

**Root cause:** `14` same-formula writer-generated regioisomers act as an extreme-value search against a **pointwise, uncalibrated** scorer. Because `Forward-v4.0` was trained ONLY on observed-peak mixture likelihood — never penalized for predicting high-probability ions at unmeasured m/z, and never trained against writer-generated same-formula hard negatives — its `unmatched_sum` is uncalibrated noise on tailored regioisomer decoys (`med delta = -0.0011` on NP500 FP wins).

#### 4c. OOF 5-Fold `V7Placement` Ablation on W1 `k16_3eng` (`549` routed, `152` PA-in-pool)

| `V7Placement` variant (exact 5-fold family CV) | Cand #1 | Slot 1 | Slot 2–5 | PA MRR | PP dmg | `dW1_strict` | `dW1_disj` (95% paired CI vs Base) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1. Base `V7Placement` (`omni_only`, served) | `122/152 (80.3%)` | `108` | `40` | `126.5` | `-8.53` | `+0.04313` | `+0.06263` |
| 2. + `Forward-v4.0` (within + DB1 gap) | `121/152 (79.6%)` | `110` | `38` | `127.4` | `-7.87` | `+0.04367` | `+0.06298` |
| 3. + `15 ppm` Absent-Peak (within + DB1 gap) | `122/152 (80.3%)` | **`114`** | `34` | **`129.7`** | `-8.78` | `+0.04420` | **`+0.06443`** (`+0.00180`, `[-0.00057, +0.00427]`) |
| 4. + `Forward-v4 + Absent` (DB1 anchor) | **`124/152 (81.6%)`** | **`114`** | `34` | `129.4` | `-8.57` | `+0.04416` | `+0.06408` |
| 6. Base + ONLY `fu3_gap_db5` (2 feats) | `122/152 (80.3%)` | `109` | `39` | `126.7` | **`-7.30`** | `+0.04364` | `+0.06344` (`+0.00080`, `[-0.00069, +0.00238]`) |

Bolting frozen post-hoc `Forward-v4` + `-unmatched_sum` onto `V7Placement` is directionally positive (`+6` Slot-1 promotions, `+0.00180` disj, or `-14.4%` PP damage with 2 features) — but **not yet decisive (`CI` crosses 0)** precisely because of the uncalibrated generative-decoy FP trap above.

---

### 5. Single Sharpest Architectural Fix for C3 Verification (No Widening / No Scaling)

**Joint `{Novel C3 U DB Top-5}` Comparative Verifier with Calibrated Differential Peak-Presence/Absence Loss, Trained on Writer-Generated Same-Formula Hard Negatives** (paired with the zero-compute **Stage-2-native router** `z(E2E-v10.2 p_absent) + z(-v5_top1) + z(-v4_top1)`):

1. **Unified Comparative Set (`{Top-K novel C3} U {DB Top-5}` in ONE forward pass, `K<=16, M=5`):** Eliminates the unanchored `Omni(novel)` + heuristic `V7Placement` split. A single comparative head over the joint set outputs calibrated posterior probabilities `P(candidate i = truth | spectrum, {novel U DB})`, unifying within-pool regioisomer discrimination AND novel-vs-DB placement in one cross-attended softmax (building on `max_fu3_gap_vs_db5 = 0.9333` AUROC).
2. **Calibrated Differential 15 ppm Peak-Presence/Absence Observation Channel:** Train the fragment predictor with an **explicit per-ion presence/absence Bernoulli BCE loss against raw centroids at 15 ppm** (fixing `Forward-v4.0`'s uncalibrated `unmatched_sum`), and pass **cross-candidate differential predictions** `p_i(m/z) - max_{j != i} p_j(m/z)` intersected with raw peak presence/absence into the comparative verifier. Close same-formula regioisomers (`med Tan 0.673`) share ~80% of generic ions; isolating the *differential* diagnostic cleavage ions where rivals disagree — and checking whether those specific ions are present or absent in raw centroids — directly falsifies wrong regioisomers without drowning in background `unmatched_sum`.
3. **Hard-Negative Training Distribution (Writer-Generated Same-Formula Decoys):** Include each training molecule's own `v5`/`v4`/`cd2` same-formula draws inside its training bags alongside DB decoys, directly training the verifier to reject the `max`-over-14 adversarial regioisomer FP mode (`56.9%` NP500 / `40.4%` W1 PP).
4. **Zero-Compute Router Replacement (Immediate Companion):** Replace legacy `c3_router` (`AUROC 0.6754`) with Stage-2's already-computed `z(E2E-v10.2 p_absent) + z(-v5_top1) + z(-v4_top1)` (`AUROC 0.8327` / `0.8240` disj), recovering `+88` donor-disjoint PA queries (`+46.8%` rel) and `+76` reached PA truths (`+40.6%` rel) at the exact same `20%` C3 budget with `-27.2%` fewer PP false positives.

### Artifacts
- Scripts & parquets: `data/tmp/writer_analog_20261124/c3_autopsy_20261127/` (`phase1_autopsy.py`, `phase2_forward_absent_gpu.py`, `analyze_phase2.py`, `oof_placement_absent_ablation.py`, `w1_k16_db5_fwd_absent.parquet`, `np500_k16_fwd_absent.parquet`, `phase2_gpu_report.json`).
