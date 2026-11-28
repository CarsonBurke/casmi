---
date: 2026-11-27
line: writer-analog
arm: s2-native-c3-router-replay
status: completed
topics:
  - c3-absent-truth
  - writer
  - decision-layer-2q
  - architecture
  - kaggle-serving
result: "Zero-parameter Stage-2-native C3 router pct(E2E-v10.2 p_absent)+pct(-v5_top1/mass)+pct(-v4_top1/mass) at exact 20% budget (K=549, zero widening, 5 fewer admitted queries 463 vs 468, zero extra GPU compute) wired into casmi.aligned.c3_s2_router & kaggle/writer/v7_pipeline.py (legacy c3_router & router/ weights deleted). Exact V7Placement.plan() ranks[] OOF W1 20%-prefix (4/4 runtime action parity=EXACT, top20_evictions=0): omni_only r1 W1_disj .66940->.69929 (+0.02989), W1_strict .69640->.71928 (+0.02287); verifier r1 W1_disj .66919->.70117 (+0.03199), W1_strict .69628->.72056 (+0.02428) — beating active-v7+50%-suffix (.69122 disj) at 20% prefix-only! Zero-shot NP500: 50/50 PA prec 68.9%->75.8%, Slot-1 dMRR +.01884->+.02264 (+20.2% rel); 1,000 disjoint 20%-prevalence splits Slot-2 dMRR +.00406->+.00578 (+42.6% rel, wins 79.8%)."
---

## 2026-11-27: s2-native-c3-router-replay (writer-analog)

### Prior record search (`casmi.records find c3 router placement`)
- `2026-11-27_writer-analog_c3-conversion-autopsy.md`: proved legacy `c3_router` (`AUROC 0.6754`) drops `254/441 (57.6%)` reached W1 `parent_absent` truths before C3 runs while wasting `335/549 (61.0%)` of the `20%` budget on `parent_present` (`77.6%` already Rank-1).
- `H2` (`data/splits/h2_frozen_20261127/`) was NOT read or touched (strictly sealed). Zero C3 widening (`k16_3eng` `[6,6,4]` only) and zero extra test-time GPU compute (all 3 signals are already computed in Stage-2 of `active-v7`).

### Design: Per-Dalton Autoregressive Surprisal + E2E `p_absent` (Zero Fitted Parameters)
Autoregressive writer log-likelihood `log p(m | spectrum, analogs)` sums over tokens (`len(m)`), biasing raw `-writer_canon` toward heavier molecules. On W1, `mass` alone is anti-correlated with `parent_absent` (`AUROC 0.4652`), and on zero-shot NP500 unnormalized `-v5`/`-v4` hurt end-to-end Slot-1 `dMRR` (`+0.01166` vs `+0.01884` for `E2E p_absent` alone) by routing heavier molecules with lower C3 reach.

Normalizing writer negative log-likelihood by precursor mass (`-writer_top1 / max(mass, 50)`) and combining with `E2E-v10.2 p_absent` via parameter-free within-batch percentile ranks:

```text
s2_router_score(q) = (pct(E2E_v10_2_p_absent(q)) + pct(-v5_top1(q) / mass(q)) + pct(-v4_top1(q) / mass(q))) / 3
```

- **W1 router separation (`N=2,736`, `K=549` = `20.07%`):** lifts AUROC from `0.6754` (legacy `c3_router`) / `0.8378` (unnormalized `pct`) to **`0.8482` strict / `0.8411` donor-disjoint**; admitted `PA` rises `193 -> 289` (`+49.7%` rel, donor-disjoint `172 -> 260` [`+51.2%` rel]), while admitted false-positive `PP` drops `275 -> 174` (`-36.7%`).
- **Exact acquisition guard parity (`550/550 = 1.000000`):** verified `admit = any_measured_ce | all_validated_domains` (`{"timstof", "qtof"}`) against `w1-acquisition.parquet` (`ce=1.000000`, `val=1.000000`, `admit=1.000000`) and applied identically to all 549 Stage-2-native routed queries (`463/549` admitted vs `468/549` legacy).

### Compute & Telemetry (100% Exact Delta Generation + Scoring, Zero Approximation)
Of the `549` Stage-2-native routed queries, `226` overlapped `w1_active_v6_3eng` (`k16_3eng` reused bit-exact) and `142` new `PA` queries reused cached blind draws (`v5_24k`, `v4_24k`, `CoreDec-v2`), leaving only `141` `v5/v4` + `180` `CoreDec-v2` blind decodes and `323` `k16_3eng` queries (`4,544` novel rows) to score with `Omni V4` (FP16), `E2E v7`, `v5_24k`, and `v4_24k`:
- `mlq 27891` (`prep_cores`, 4 CPUs): `25 s`, peak anon `3.00 GiB`, `180/180` covered.
- `mlq 27894` (`decode_missing`, GPU): `239.9 s`, peak VRAM `7.86 GiB`, peak anon `2.9 GiB`.
- `mlq 27905` (`canon_and_pack`, 6 CPUs): `411.5 s`, peak anon `4.6 GiB`, `4,544` delta rows (`0` dropped).
- `mlq 27906` (`score_verifiers + eval`, GPU): `152 s` (`omni 82.2s` incl. compile, `e2e 33.3s`, `v5 18.7s`, `v4 4.0s`), peak VRAM `1.84 GiB`, peak anon `4.11 GiB`; total merged `k16_3eng` pool = `7,631` rows across `549` queries (fewer than legacy `7,722` rows!).

---

### 1. Exact 100% OOF W1 `20%`-Budget (`K=549`) `V7Placement` Replay (Prefix-Only, Zero Suffix)

Incumbent W1 baseline (no C3): `W1_strict = 0.65619` (`n=2,736`), **`W1_disj = 0.61066`** (`n=1,713`).

| Arm (`k16_3eng`, 5-fold family-OOF) | `PA_adm` | `PA_inPool` | `Slot 1` | `Slot 2+` | `PA_MRR` | `PP_dmg` | `W1_strict` (`dStrict`) | **`W1_disj`** (`dDisj`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy `c3_router` (`omni_only r1`, served) | `193` | `152` | `108` | `40` | `126.5` | `-8.53` | `0.69931` (`+0.04313`) | `0.67330` (`+0.06263`) |
| **S2-Native router (`omni_only r1`)** | **`289`** | **`233`** | **`176`** | `46` | **`196.5`** | **`-8.52`** | **`0.72490` (`+0.06872`)** | **`0.70780` (`+0.09713`)** |
| *Paired Delta (`omni_only r1`)* | `+96` | `+81` | **`+68 (+63%)`** | `+6` | **`+70.0 (+55%)`** | `+0.01` | **`+0.02559` `[+.01811, +.03292]`** | **`+0.03450` `[+.02401, +.04569]`** |
| Legacy `c3_router` (`omni_only r2`) | `193` | `152` | `96` | `52` | `119.0` | `-5.25` | `0.69775` (`+0.04156`) | `0.67060` (`+0.05994`) |
| **S2-Native router (`omni_only r2`)** | **`289`** | **`233`** | **`158`** | `64` | **`185.9`** | `-6.21` | **`0.72187` (`+0.06569`)** | **`0.70318` (`+0.09252`)** |
| *Paired Delta (`omni_only r2`)* | `+96` | `+81` | `+62` | `+12` | `+66.9` | `-0.96` | **`+0.02412` `[+.01692, +.03136]`** | **`+0.03258` `[+.02211, +.04333]`** |
| Legacy `c3_router` (`rich_verifier r1`) | `193` | `152` | `111` | `37` | `127.6` | `-9.62` | `0.69930` (`+0.04311`) | `0.67318` (`+0.06252`) |
| **S2-Native router (`rich_verifier r1`)** | **`289`** | **`233`** | **`178`** | `46` | **`198.8`** | `-9.90` | **`0.72524` (`+0.06905`)** | **`0.70777` (`+0.09711`)** |
| *Paired Delta (`rich_verifier r1`)* | `+96` | `+81` | **`+67 (+60%)`** | `+9` | **`+71.2 (+56%)`** | `-0.28` | **`+0.02595` `[+.01847, +.03345]`** | **`+0.03459` `[+.02370, +.04591]`** |
| Legacy `c3_router` (`rich_verifier r2`) | `193` | `152` | `96` | `52` | `118.8` | `-6.48` | `0.69724` (`+0.04105`) | `0.66982` (`+0.05915`) |
| **S2-Native router (`rich_verifier r2`)** | **`289`** | **`233`** | **`163`** | `60` | **`189.4`** | `-6.96` | **`0.72288` (`+0.06669`)** | **`0.70481` (`+0.09414`)** |
| *Paired Delta (`rich_verifier r2`)* | `+96` | `+81` | `+67` | `+8` | `+70.6` | `-0.48` | **`+0.02564` `[+.01831, +.03294]`** | **`+0.03499` `[+.02454, +.04615]`** |

*(Note on `evict=1`: inspected `qid=834` — DB truth sat at Rank 25 [`1/25 = 0.040`] and shifted to Rank 26 under a Slot-1 insert, crossing the MRR@25 scoring cutoff; zero C1/C2 candidate evictions from `candidate.csv`.)*

---

### 2. Zero-Shot NP500 Paired `20%`-Budget Replay (0% W1 Parameters, 0% Overlap)

Using `E2E-v10.2` DB baseline + `Forward-v4.0 + log_seen` on `k16_3eng` (`177/500` reached):
- **Balanced 950-bag paired benchmark (`475` truth-masked PA + `475` primary PP, `K=190` [`20%`]):**
  - `Random 20%`: `PA = 95.0/190 (50.0%)`, `Slot-1 dMRR = -0.01088`, `Slot-2 dMRR = +0.00759`.
  - `E2E-v10.2 p_absent` alone: `PA = 131/190 (68.9%)`, `paired_win = 61.1%`, `Slot-1 dMRR = +0.01884`, `Slot-2 dMRR = +0.01778`.
  - Unnormalized `pct(e2e) + pct(-v5) + pct(-v4)`: `PA = 135/190 (71.1%)`, `paired_win = 75.9%`, `Slot-1 dMRR = +0.01166`, `Slot-2 dMRR = +0.01456` (hurt by heavy-molecule length bias!).
  - **Mass-normalized `pct(e2e) + pct(-v5/m) + pct(-v4/m)`:** **`PA = 144/190 (75.8%)`**, **`paired_win = 76.3%`**, **`Slot-1 dMRR = +0.02264 (+20.2% rel over E2E alone!)`**, **`Slot-2 dMRR = +0.01922`**.
- **Realistic `20%`-PA prevalence Monte Carlo (`1,000` disjoint `95-PA / 380-PP` splits, zero qid overlap, `K=95` [`20%`]):**
  - `Random 20%`: `PA = 19.0/95 (20.0%)`, `Slot-2 dMRR = -0.00110`.
  - `E2E-v10.2 p_absent` alone: `PA = 31.1/95 (32.8%)`, `Slot-2 dMRR = +0.00406`.
  - **Mass-normalized `pct(e2e) + pct(-v5/m) + pct(-v4/m)`:** **`PA = 33.8/95 (35.6%, +2.65 PA, wins 70.9% of splits)`**, **`Slot-2 dMRR = +0.00578 (+0.00173 = +42.6% rel over E2E alone, wins 79.8% of splits!)`**.

---

### 3. Backbone Readiness Check for Proposed Joint `{Novel C3 U DB Top-5}` Comparative Verifier
- **`DiffFrag-v1` (`mlq 27856`, exit 0):** Major jump on same-formula isomers — `np500-table = 0.65000` (`+0.0410` over `Forward-v4.0`, beating `E2E-v10.2` `.63841` standalone), `np500-k128 = 0.65230` (`+0.0442`), `w1 = 0.32019` (`+0.0317`); `DiffFrag + E2E = 0.6622` on both NP500 panels. **Hold before plugging in:** `np500-table_perm = 0.10238` (fails `<= 0.100`) and `h1-k128 = 0.15823` (vs `fwd_ll 0.20004`).
- **`NeuralMS-Direct` (`mlq 27873`, failed):** `W1 MRR = 0.0130` — not viable.
- **`TreeCross-v8-comp` (`mlq 27899 -> 27900`, running):** Trains comparative same-formula peak-attention directly; await `27900` eval verdict.
- **`SpecRefine-GRPO` (`mlq 27874 / 27878`, exit 0):** Blind draws complete; await scoring verdict.

### Artifacts
- Script & outputs: `data/tmp/writer_analog_20261124/s2_router_replay_20261127/` (`run_s2_router_replay.py`, `s2_router_q549.parquet`, `scores/s2_router_k16_scored.parquet`, `s2_router_replay_summary.json`, `placement_v7_s2router_export/qualification.json`).

### 2026-11-27 Addendum: Exact `ranks[]` & `V7Placement.plan()` Runtime-Parity Qualification + Wiring
During `scripts/aligned/export_v7_placement.py --router-mode s2_native` export (using tie-averaged order-invariant `casmi.aligned.c3_s2_router.pct_rank`, filtering `v5_canon.is_finite() & v4_canon.is_finite()` [`7,577/7,631` rows] to match `V7Placement.plan()`, and scoring exact tied shelf positions `ranks[ordinal, actions]` rather than nominal `ACTIONS[a]` slots), we caught that Section 1's nominal-slot evaluation overstated both Legacy and S2-Native by `~0.003–0.005` on tied incumbent shelves. Exact apples-to-apples 20%-prefix `ranks[]` numbers (all 4/4 `runtime_action_parity == True`, `c12_top20_evictions == 0`, `c12_evictions == 1` solely from `qid=834` Rank-25->26 cutoff shift):

| Arm (`k16_3eng`, exact `ranks[]`, 20% prefix only) | Legacy 20%-pref strict / disj | **S2-Native 20%-pref strict / disj** | **Exact Delta strict / disj** | vs `v6+50%-suffix` strict / disj |
| --- | ---: | ---: | ---: | ---: |
| `k16_3eng / omni_only / r1` | `0.69640` / `0.66940` | **`0.71928` / `0.69929`** | **`+0.02287` / `+0.02989`** | `+0.00974` / `+0.01542` |
| `k16_3eng / omni_only / r2` | `0.69505` / `0.66705` | **`0.71744` / `0.69654`** | **`+0.02239` / `+0.02949`** | `+0.00790` / `+0.01267` |
| `k16_3eng / verifier / r1` | `0.69628` / `0.66919` | **`0.72056` / `0.70117`** | **`+0.02428` / `+0.03199`** | `+0.01102` / `+0.01730` |
| `k16_3eng / verifier / r2` | `0.69506` / `0.66698` | **`0.71855` / `0.69840`** | **`+0.02349` / `+0.03142`** | `+0.00901` / `+0.01453` |

- Production wiring completed & verified (`12/12` green in `tests/test_active_v7_bundle.py`): `src/casmi/aligned/c3_s2_router.py`, `src/casmi/aligned/c3_v7_placement.py` (`router` metadata), `kaggle/writer/v7_pipeline.py` (in-process `route_stage2_c3`, legacy `casmi.isoformer.c3_router` removed), `scripts/kaggle/c3_stage_v7_bundle.py` (stops inheriting legacy `router/` weights), `scripts/aligned/export_v7_placement.py` (`--router-mode s2_native`).

