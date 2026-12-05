---
date: 2026-12-05
line: specworld
arm: graph-completion-v4-wrong-core
status: completed
result: "GC v4 post-retainer-audit round 3 verified (all 3 final P1s closed; 38/38 GC + 90/90 suite unit tests pass; raw W1 seed_mks never bypass canonical tautomer embargo; fail-closed v3 receipts binding ordered (qid,scan_ids), current guarded formulas, planner config, jobs_payload_sha256, audit counts & keyed retrieval; exact live-serving parity k_per_query=24/k_empty_db=32 + checkpoint-resolved split(0.5|0.0) + torch.float16 autocast; 14,218 admitted donor jobs 0 leaks; 2/97 unresolved W1 qids [432,661]): live-FP16 masked z_np 39/204 SU@cap (19/96 heavy, 100% donor_only, +33->48/204 4-way union, 0 foreign) & W1 C3/np 41/97 (3H, MRR 0.18023, SwapGuard 0.00452 [39.9x]); live-FP16 v4clean z_np 2/204 SU@cap (1H, 100% donor_only, +2->16/204) & W1 40/97 (1H, +1->90/97, MRR 0.18062, SwapGuard 0.00456 [39.6x]); heavy-16 FP16 probe 100.00% valid (0 NaNs, 17.98 min/400q E2E / 11.32 min GPU-only on 5090)."
topics:
  - generation
  - architecture
  - c3-absent-truth
  - np-chemistry
  - training-recipe
  - analogs
  - eval-protocol
  - speed
scratch: data/tmp/specworld_gc_v4_20261205
---

## 2026-12-05: graph-completion-v4-wrong-core (specworld)

### Prior Evidence Checked (`casmi.records find graph-completion` / `bond_frontier`)
- `docs/experiments/2026-12-05_specworld_graph-completion-v3.md`: `GraphCompletionDecoder v3` (`runs/specworld/gc_real_distill_v3/best.pt`, `7.63M` params, `1,815.0 g/s` at `465–494 W` / `98–100%` util, `17.07 GiB` VRAM) + `404.6k` V4+H2-clean `DistillStore` COCONUT+LOTUS donor bank reached `40/97` (`v2+v3` union `46/97`, `v2+Stage1` `42/97`, `14.0x` over foreign `3/97`, `SwapGuard 0.0044`) on strict `v4clean` `W1 C3/np`, `31/204` (`15/96` heavy `>=500 Da`, `0/204` foreign, `0/31` truth copies) on per-query masked `z_np`, and `1/204` (`QID 239480`, 510 Da) on strict `v4clean` `z_np`.
- `docs/experiments/2026-12-04_specworld_graph-completion-v2.md` & `2026-12-04_specworld_graph-completion-decoder.md`: established `100.00%` exact-formula connected RDKit-sanitizable decoding (`0` FP16 NaNs, `0.75 min/400q` `2xT4`) and showed that `v2`/`v3` remain weak when retrieved donors do not share an exact-subgraph-compatible core.
- `docs/ideas/fragment-posterior-graph-completion.md`: open idea for composing complete graphs from competing fragment hypotheses rather than only extending a fixed donor subgraph.
- **Root structural constraint in `GC v3` (`codex-ambition` audit):**
  1. `src/casmi/specworld/graph_completion_data.py:532/:594` trains exclusively by selecting target-aligned atoms and initializing `cur_bonds[:m, :m] = tb[:m, :m]` from the exact target graph (only perturbing 1 peripheral bond in 15–30% of samples).
  2. `src/casmi/specworld/bond_frontier.py:798` hard-locks every single bond between donor atoms (`if donor_mask[idx, u] and donor_mask[idx, v] and old == 1: continue`), mathematically preventing `GC v3` from breaking an incompatible donor ring, opening a wrong ring, or replacing an incompatible linker/scaffold edge during decode.

### Stage 1 — Controlled Pre-Training Diagnostic (4-Bucket Miss Taxonomy + 2x2 Crossed Right/Foreign Matrix)
Before launching any GPU training run, run a controlled diagnostic on `gc_real_distill_v3` across:
- `z_np (204q, 96 heavy >=500 Da)` under BOTH `masked` (`FH Top-2`) and `v4clean` (`FH Top-2`),
- `W1 C3/np (97q, 15 heavy >=500 Da)` under BOTH `v4clean` (blind) and `masked` (blind),
holding formula menu, raw attempt counts (`max_donors=12`, `draws_per_donor=8`, `draws_empty=32`, `rounds=12`), RNG seed (`20261205`), and shared canonical `@32` (plus `@25` check) strictly fixed:

1. **4-Bucket Miss Taxonomy** (mutually exclusive partition of all misses for each panel/regime, broken down All / Heavy `>= 500 Da`):
   - **Bucket 1 — Formula miss:** truth formula absent from `FH Top-2` (`z_np`) or `blind_formula != truth_formula` (`W1 C3/np`).
   - **Bucket 2 — Compatible-core miss (donor bank / incompatible-core bottleneck):** truth formula present, yet no retrieved donor (neither same-formula `seed_smiles` nor retrieved `SpecEmbed-v3` donors) shares a connected exact-formula-embeddable MCS core `>= 40%` of target heavy atoms. Also decompose Bucket 2 + Bucket 3 by **exact-subgraph-provided vs contaminated-core-provided** (whether any pruned core actually handed by `build_partial_donors_v3` to `GC v3` is a zero-error subgraph of truth, vs every provided core containing `>= 1` wrong locked donor single bond!).
   - **Bucket 3 — Decode miss:** compatible core (`>= 40%` embeddable MCS) WAS provided, yet draws missed exact truth pre-cap.
   - **Bucket 4 — Rerank/cap miss:** exact truth WAS generated pre-cap, lost before `@32` (and `@25`).
2. **2x2 Crossed Right/Foreign Matrix** (`{Right-Spec, Matched-Foreign-Spec}` for Retrieval/pLDDT x `{Right-Spec, Matched-Foreign-Spec}` for `GC v3` Decoding):
   - Reports Pre-Cap, Native `@8/@16/@32`, and `SpecUni v29` `@32` (both decoding-spectrum and right-spectrum rerank) to cleanly separate spectral retrieval lift, spectral decoding lift, and formula/chemical prior.

#### Falsifiable Pre-Run Predictions (Stage 1)
- **4-Bucket Miss Taxonomy:**
  - `z_np masked` (`204q`, `31` hits -> `173` misses): Bucket 1 (formula miss in `FH2`) is ~`15–25` queries; Bucket 4 (rerank/cap miss at `@32`) is `0–2` queries (already `31` pre-cap vs `31` `SpecUni @32`, though native `@32` loses ~`7`); Bucket 2 (no `>= 40%` embeddable MCS donor) is ~`55–80` queries; Bucket 3 (compatible `>= 40%` MCS donor exists, yet missed) is ~`70–100` queries — AND within Bucket 3, we predict a **majority (`>= 50%`) had EVERY pruned core handed to `GC v3` contaminated by `>= 1` wrong locked donor single bond** (meaning `bond_frontier.py:798` made truth unreachable!).
  - `z_np v4clean` (`204q`, `1` hit -> `203` misses): Bucket 2 (compatible-core miss) will dominate (`>= 130/204`), with ~`40–60` queries in Bucket 3 (smaller/incompatible-core donors `40–65%` MCS where locked donor edges + lack of core-rewrite block recovery).
  - `W1 C3/np v4clean` (`97q`, `40` hits -> `57` misses): Bucket 1 (blind formula miss) ~`10–15` queries; Bucket 4 ~`0–2`; Bucket 2 + Bucket 3 ~`40–46` queries, with `>= 15` Bucket-3 misses having contaminated locked donor cores.
- **2x2 Crossed Right/Foreign Matrix:**
  - On `z_np masked`: `(R_ret, R_dec) = 31`, `(R_ret, F_dec)` drops sharply to `<= 12` (showing `GC v3` decoding uses the spectrum strongly, `>= 2.5x` lift even with identical right donors!), `(F_ret, R_dec)` drops to `<= 8` (showing spectral retrieval provides the donor cores), `(F_ret, F_dec) = 0`.
  - On `W1 C3/np v4clean`: `(R_ret, R_dec) = 40`, `(R_ret, F_dec)` ~`12–20` (chemical/formula completion from right donors without spectrum), `(F_ret, R_dec)` ~`14–22` (same-formula seeds + right-spectrum decoding), `(F_ret, F_dec)` ~`3–5`.

### Stage 2 — Conditional `GC v4` Wrong-Core Rewrite Architecture & Training (Gated on Stage-1 Numbers)
If Stage-1 confirms Bucket 2 (incompatible donor cores / locked donor single bonds) + Bucket 3 (contaminated-core + low-keep/empty-start decode) hold `>= +15` queries of reachable headroom:
1. **Core-Rewrite `BondFrontierState` (`v4`):**
   - Remove the hard lock on donor single bonds in `try_reversible_edits_batch` and add a **donor-aware core-rewrite kernel** supporting:
     - **Non-bridge donor single-bond break (ring-opening / ring-contract-rewrite)**: breaks strongly disfavored donor single bonds inside cycles while preserving `n_components`, valence, H-reachability, and non-stranding invariants (`100.00%` exact-formula connected RDKit-sanitizable).
     - **Bridge-preserving linker/ring-swap (`(a,b)` break + `(u,v)` bridge formation / disconnected-component re-bridging when `e_rem` allows!)**: allows breaking a donor bridge edge `(a, b)` when `e_rem + 1 >= n_comp_new - 1` and both resulting components retain `comp_rem >= 1`! Think about that: breaking a bridge edge increases `n_comp` by `+1` AND increases `e_rem` by `+1`, so `e_rem' >= n_comp' - 1` STILL HOLDS automatically! And since `rem[a]` and `rem[b]` both increase by `+1`, BOTH resulting components automatically have `comp_rem >= 1`! The ONLY invariant to check is non-stranding `max(rem[a]+1, rem[b]+1) <= h_target + e_rem + 1`! That means **ANY bond (ring OR bridge!) can be broken in `O(N^2)` Union-Find rebuild with 100.00% mathematical preservation of exact-formula connectedness**!
     - Let's double check that invariant carefully before coding and prove it with exhaustive unit tests (`cpujob`).
2. **Real Out-of-Fold Incompatible-Donor Training (`v4` curriculum):**
   - Instead of only initializing `cur_bonds[:m, :m]` from exact target bonds (`tb[:m, :m]`), train directly on **real out-of-fold incompatible-core donors** (including actual `SpecEmbed-v3` / cross-formula analogs aligned to the target graph via partial MCS + **actual donor wrong edges/rings/linkers injected into `cur_bonds`**, NOT oracle target-aligned cores!) so the model's bond head learns sharp negative logits on wrong donor single/double bonds AND learns to rewrite them into the true target core from the MS/MS spectrum.
   - Maintain `v3`'s high-efficiency training loop (`>= 450 W`, `>= 1,600 g/s` on RTX 5090, `<= 18 GiB` VRAM, `0` FP16 NaNs).

#### Falsifiable Pre-Run Predictions (Stage 2, subject to Stage-1 confirmation)
- **Unit tests:** `100.00%` exact-formula connected zero-radical RDKit-sanitizable validity across `>= 1,000` random + adversarial core-rewrite trajectories (ring-opening, bridge-break + re-bridging, wrong-ring replacement, heavy `>= 500 Da` NPs) and `0` FP16 NaNs.
- **50-step micro-profile:** `>= 450 W` mean GPU power, `>= 1,600 g/s` throughput, `<= 18 GiB` VRAM, `< 1.0 ms` median loader wait, `0` FP16 NaNs.
- **Head-to-head vs `gc_v3` (identical donor bank, formula menu, shared `@32` cap):**
  - `z_np masked`: lift `31 -> >= 36/204` (`heavy >= 17/96`, `0/204` foreign, `0` truth copies).
  - `z_np v4clean`: lift `1 -> >= 3/204` (`0/204` foreign).
  - `W1 C3/np v4clean`: lift `40 -> >= 44/97` (`>= 10x` over foreign, `SwapGuard < 0.006`).

### Provenance & Hard Zero-Exposure Rules
- STRICTLY ZERO sealed `H2` access (`data/splits/h2_frozen_20261127/` never touched).
- STRICTLY ZERO NIST, ZERO third-party pretrained weights, ZERO `pc_sids`.
- All training & donor indices verify `data/splits/h2_embargo_mask_library_open_v2.npy` (`sha256: 43df5992b41e92b8...`), `v4_overlap == 0`, `h2_lib_overlap == 0`, `train_val_overlap == 0`.

### Analytic Minimum, Compute & Memory Budgets
- **Stage 1a — 2x2 GPU generation (`gc_real_distill_v3`, `z_np` masked+v4clean + `W1 C3/np` v4clean+masked, 4 crossed cells each):**
  - Work: 16 arms total (`4 x 204q x ~120 draws` + `4 x 204q x ~120 draws` + `4 x 97q x ~110 draws` + `4 x 97q x ~110 draws` ≈ `280k` draws x `12` rounds = `3.36M` graph-rounds). At `v3`'s measured `~2,000` graph-rounds/s -> wait: we can run `z_np masked` (4 cells) + `W1 v4clean` (4 cells) + `z_np v4clean` (4 cells) + `W1 masked` (4 cells), OR avoid redundant recomputation by caching `(R_ret, R_dec)`/`(F_ret, F_dec)`? Even better: running all 16 arms in 2 clean GPU jobs (one for `masked`, one for `v4clean`, 8 arms each, identical scale to `eval_graph_completion_v3.py`'s 8 arms!) -> predicted wall **`~10–13 min` GPU per regime**, peak VRAM `<= 6.5 GiB` (`--vram 8`), peak anon `<= 6.0 GiB` (`--mem 10G`).
- **Stage 1b — CPU render + 4-bucket MCS taxonomy (`cpujob --mem 10G --threads 8`):**
  - Work: render unique generated graphs (`~60–80k` unique per regime on 8 workers -> ~`4–6 min`) + exact RDKit `rdFMCS` + subgraph isomorphism check on `204 + 97 = 301` queries x `~12` donors (`~3,600` pairs at ~`5 ms` each on 8 workers -> `~3–5s`!). Predicted wall `5–8 min` per regime, peak anon `<= 5.0 GiB`.
- **Stage 1c — GPU rerank (`SpecUni v29`, `mlq --priority 2`, `gpuscope --mem 10G --vram 12`):**
  - Work: score rendered candidates for 2x2 cells. Predicted wall `3–5 min` per regime, peak VRAM `<= 10.5 GiB`, peak anon `<= 6.5 GiB`.
- **Stage 2a — 50-step micro-profile (`mlq --priority 2`, `gpuscope --mem 10G --vram 18`):**
  - Predict warm compile `120–200s` + 50 timed steps `3–5s`, `>= 1,600 g/s`, `>= 450 W`, peak VRAM `<= 17.5 GiB`.
- **Stage 2b — Full `gc_v4` training (`22,000–25,000` steps, `~5.0M` graphs, `mlq --priority 2`, `gpuscope --mem 10G --vram 18`):**
  - Analytic minimum at `1,700–2,000 g/s`: `42–50 GPU-min`, peak VRAM `<= 17.5 GiB`, peak anon `<= 6.5 GiB`.
- **Stage 2c — Head-to-head decoupled 3-phase eval (`gc_v4` vs `gc_v3`, `v4clean` + `masked`):**
  - `gpu_gen` `~12 min` (`--vram 8`), `cpu_render` `~6 min` (`cpujob --threads 8`), `gpu_rerank` `~4 min` (`--vram 12`).

## 2026-12-05: Stage 1 — 2x2 Crossed Right/Foreign Matrix & 4-Bucket Miss Taxonomy on `gc_real_distill_v3` (`mlq 32783, 32794, 32800, 32801, 32806, 32822, 32826, 32836`)

All runs used hardened `main` (`56377a39b`, strict original-seed embargo filter on `v4clean`, verified `polarity_manifest.json`), identical formula menus (`FH Top-2` on `z_np`, `blind_formula` on `W1 C3/np`), raw attempts (`max_donors=12`, `draws_per_donor=8`, `draws_empty=32`, `rounds=12`), RNG seed `20261205`, and shared canonical `@32` / `@25` caps.

### 1. Exact 4-Bucket Miss Taxonomy (`Rret_Rdec` on `gc_real_distill_v3`)

| Panel & Regime | Slice | Total | Hits (`SU@32` / `@25` / `Nat@32` / Pre) | Hits w/ Clean Exact Core | **B1 Formula Miss** | **B2 MCS `<40%` (`cos_gate` lost)** | **B3 Decode Miss (`>=40%` MCS / `>=70%`)** | **B3a Zero Clean Exact (Zero Clean Topo!)** | **B3b Clean Exact Provided** | **B4 Rerank Miss (`@32` / `@25`)** |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`z_np masked`** | **ALL** | 204 | `30 / 29 / 24 / 30` | **29 / 30 (96.7%)** | 47 | 23 (`12`) | **104 (`64`)** | **74 (`49`)** | 30 | `0 / 1` |
| **`z_np masked`** | **H500** | 96 | `14 / 13 / 9 / 14` | **14 / 14 (100%)** | 30 | 10 (`3`) | **42 (`30`)** | **30 (`16`)** | 12 | `0 / 1` |
| **`z_np v4clean`** | **ALL** | 204 | `0 / 0 / 0 / 0` | `0 / 0` | 47 | 33 (`17`) | **124 (`56`)** | **97 (`77`)** | 27 | `0 / 0` |
| **`z_np v4clean`** | **H500** | 96 | `0 / 0 / 0 / 0` | `0 / 0` | 30 | 17 (`5`) | **49 (`29`)** | **40 (`28`)** | 9 | `0 / 0` |
| **`W1 C3/np v4clean`** | **ALL** | 97 | `40 / 38 / 38 / 40` | **39 / 40 (97.5%)** | 3 | 1 (`0`) | **53 (`51`)** | **20 (`8`)** | 33 | `0 / 2` |
| **`W1 C3/np v4clean`** | **H500** | 15 | `3 / 3 / 3 / 3` | **3 / 3 (100%)** | 0 | 1 (`0`) | **11 (`11`)** | **6 (`4`)** | 5 | `0 / 0` |
| **`W1 C3/np masked`** | **ALL** | 97 | `41 / 40 / 41 / 41` | **40 / 41 (97.6%)** | 3 | 0 (`0`) | **53 (`51`)** | **17 (`8`)** | 36 | `0 / 1` |
| **`W1 C3/np masked`** | **H500** | 15 | `1 / 1 / 1 / 1` | **1 / 1 (100%)** | 0 | 0 (`0`) | **14 (`14`)** | **5 (`4`)** | 9 | `0 / 0` |

### 2. 2x2 Crossed Right/Foreign Matrix (`{Right, Foreign}` Retrieval/pLDDT x `{Right, Foreign}` `GC v3` Decode)

| Panel & Regime | Cell (`Ret x Dec`) | Pre-Cap | Native `@8 / @16 / @25 / @32` (`H`) | `SpecUni(dec) @8 / @16 / @25 / @32` (`H`) | `SpecUni(right) @32` (`H`) |
|---|---|---:|---|---|---|
| **`z_np masked` (`204q`)** | `R_ret x R_dec` | **30** | `20 / 20 / 24 / 24` (`9` H) | `24 / 24 / 29 / 30` (`14` H) | `30` (`14` H) |
| **`z_np masked`** | `R_ret x F_dec` | **28** | `15 / 16 / 20 / 20` (`8` H) | `4 / 8 / 11 / 14` (`8` H) | `28` (`14` H) |
| **`z_np masked`** | `F_ret x R_dec` | `0` | `0 / 0 / 0 / 0` (`0` H) | `0 / 0 / 0 / 0` (`0` H) | `0` (`0` H) |
| **`z_np masked`** | `F_ret x F_dec` | `0` | `0 / 0 / 0 / 0` (`0` H) | `0 / 0 / 0 / 0` (`0` H) | `0` (`0` H) |
| **`z_np v4clean` (`204q`)** | All 4 cells | `0` | `0 / 0 / 0 / 0` (`0` H) | `0 / 0 / 0 / 0` (`0` H) | `0` (`0` H) |
| **`W1 C3/np v4clean` (`97q`)** | `R_ret x R_dec` | **40** | `35 / 38 / 38 / 38` (`3` H) | `36 / 37 / 38 / 40` (`3` H) | `40` (`3` H) |
| **`W1 C3/np v4clean`** | `R_ret x F_dec` | **35** | `28 / 30 / 32 / 33` (`2` H) | `2 / 10 / 15 / 20` (`2` H) | `35` (`2` H) |
| **`W1 C3/np v4clean`** | `F_ret x R_dec` | **15** | `15 / 15 / 15 / 15` (`0` H) | `15 / 15 / 15 / 15` (`0` H) | `15` (`0` H) |
| **`W1 C3/np v4clean`** | `F_ret x F_dec` | **11** | `9 / 10 / 10 / 10` (`0` H) | `1 / 2 / 3 / 3` (`0` H) | `11` (`0` H) |
| **`W1 C3/np masked` (`97q`)** | `R_ret x R_dec` | **41** | `36 / 38 / 41 / 41` (`1` H) | `38 / 38 / 40 / 41` (`1` H) | `41` (`1` H) |
| **`W1 C3/np masked`** | `R_ret x F_dec` | **34** | `29 / 31 / 33 / 33` (`1` H) | `2 / 6 / 14 / 22` (`1` H) | `34` (`1` H) |
| **`W1 C3/np masked`** | `F_ret x R_dec` | **14** | `12 / 13 / 13 / 13` (`0` H) | `13 / 14 / 14 / 14` (`0` H) | `14` (`0` H) |
| **`W1 C3/np masked`** | `F_ret x F_dec` | **10** | `8 / 10 / 10 / 10` (`0` H) | `1 / 2 / 3 / 6` (`0` H) | `10` (`0` H) |

### 3. Decisive Scientific Takeaways (Falsifying Naive Predictions & Pinpointing `GC v4` Architecture)
1. **The locked-donor-core barrier is MASSIVE — much larger than expected on `z_np v4clean`!**
   - Contrary to our pre-run guess that `z_np v4clean` lacked donors (`>= 130` Bucket-2 misses), **`124 / 204` (`49 / 96` heavy) of `z_np v4clean` ALREADY have a `>= 40%` MCS donor** (`56` with `>= 70%` MCS!), and **`104 / 204` (`42 / 96` heavy) of `z_np masked`** plus **`53 / 97` (`11 / 15` heavy) of `W1 C3/np v4clean`** are Bucket-3 misses!
   - Why did `GC v3` convert `29 / 59 (49.2%)` on `z_np masked` (`14 / 26 = 53.8%` heavy) and `39 / 72 (54.2%)` on `W1 v4clean` when handed a **clean exact core**, yet ONLY **`1 / 75 (1.3%)` (`0 / 30 = 0.0%` heavy!)** on `z_np masked` and **`0 / 97 (0.0%)`** on `z_np v4clean` when handed **contaminated donor cores**?
   - Direct molecular inspection (`QID 196539` 42-atom bisbenzylisoquinoline macrocycle, `QID 135893` 45-atom macrocycle, `QID 215456` isoindolinone) proved the exact mechanism: the donor shares `95%–100%` of the scaffold, differing only by a regioisomer shift (`C=O` on C1 vs C2, `sec-butyl` vs `isobutyl`, para vs meta diaryl-ether bridge, `O-Me` vs `N-Me`), and **`bond_frontier.py:798/:805` mathematically forbids breaking ANY donor single bond or ANY bridge bond!**
2. **2x2 Crossed Matrix exposes weak spectral decoding reliance in `GC v3`!**
   - On `z_np masked`, `R_ret x F_dec` got **`28 / 30` (`93.3%`)** of `R_ret x R_dec`'s pre-cap hits even with a completely wrong foreign spectrum (pure spectral decode lift = only `+2` pre-cap, `+4` native `@32`, `+5` native `@8`)! On `W1 v4clean`, `R_ret x F_dec` got `35 / 40` (`87.5%`, pure decode lift `+5` on right donors and `+4` on foreign donors).
   - **Root cause:** Because `GC v3` trained `85%+` of steps with `cur_bonds[:m, :m] = tb[:m, :m]` (exact oracle cores), chemical grammar alone completed clean donors without forcing the decoder to read the MS/MS spectrum to identify & relocate wrong bonds.
3. **Bucket 4 (`@32` rerank) is `0` everywhere**, and `cos_gate = 0.70` drops `12` (`masked`) / `17` (`v4clean`) `z_np` queries whose ONLY `>= 40%` MCS donor sits in `sim in [0.62, 0.70)`.
4. **Stage-2 Go Decision (STRONG GO for `GC v4` Wrong-Core Rewrite + Real Incompatible Donors + Spectrum CFG):**
   - Built & unit-tested (`26/26` pass via `cpujob 32838`, `24.0s`):
     1. Unlocked invariant-preserving `BondFrontierState.break_bond` + `try_core_rewrite_batch` (ring-opening AND bridge-breaking, including `e_rem == 0` full-isomer edits, Round-0 core-audit + fresh re-decode, multi-threshold draw diversity `(inf, 1.8, 1.1, 0.55)`).
     2. Real incompatible-donor training (`curriculum="v4"`: `25%` `xform_incompat` with actual donor wrong bonds/charges via Numba `align_incompatible_donor_core`, `15%` `wrong_core_synth` regioisomer/wrong-ring/wrong-linker edits, symmetric `4.0x` `false_pos_existing` loss weight, `10%` null-spectrum dropout for exact Bayesian Spectrum CFG at inference!).
   - Receipts: `data/tmp/specworld_gc_v4_20261205/stage1/stage1_diag_{masked,v4clean}.json`, `early_mcs_audit.json`.

## 2026-12-05: Stage 2 — `GC v4` Wrong-Core Rewrite Architecture, Training & Head-to-Head Evaluation

### 1. Architecture, Data & Speedup Changes
1. **Invariant-Preserving Core-Rewrite Kernel (`src/casmi/specworld/bond_frontier.py`):**
   - Added `BondFrontierState.break_bond(u, v, delta)` and parallel Numba `@njit(cache=True, nogil=True, parallel=True)` `try_core_rewrite_batch(...)`: removes the `GC v3` lock on donor single bonds AND enables bridge/ring/double-bond breaks (including from `e_rem == 0` full same-formula regioisomer seeds!) while preserving all 6 exact-formula connectedness invariants (`e_rem' = e_rem + delta >= n_comp' - 1`, `comp_rem >= 1`, `max_rem <= h_target + e_rem'`).
   - Added Numba `parallel=True` (`prange`) across `compute_observed_partial_features_batch`, `adjust_hypervalent_batch`, `try_reversible_edits_batch`, `advance_frontier_batch` (~`3x` faster batched eval frontier stepping, bit-exact).
2. **Symmetric Wrong-Bond Loss, Round-0 Core-Audit & Spectrum CFG (`src/casmi/specworld/discrete_generator.py`):**
   - `compute_loss`: `4.0x` loss weight on `false_pos_existing = (~bonded) & cur_bonds.ne(0) & pairs` + logs `loss_wrong_bond`.
   - `sample_complete_graphs`: Round-0 core-audit rewrite (`allow_core_rewrite=True`, per-draw thresholds `(inf, 1.8, 1.1, 0.55)`, `max_round0_breaks=5`, `max_mid_breaks=2`, 2-round soft `-1.5` taboo bias on broken pairs, immediate fresh re-decode before Round-0 bond addition) + exact Bayesian Spectrum CFG (`cfg_scale`, `precomputed_null_spec`).
3. **Real Out-of-Fold Incompatible-Donor Training (`src/casmi/specworld/graph_completion_data.py`, `scripts/specworld/train_graph_completion.py`):**
   - Added Numba `align_incompatible_donor_core`: aligns a real cross-formula training analog `D` to target `T` via WL-2 MCS and expands into `D`'s incompatible region, initializing `cur_bonds[:m, :m]` and `donor_charges_obs[:m]` strictly from `D` (ZERO target-bond/charge oracle shortcut).
   - Added `wrong_core_synth` (regioisomer substituent shifts, wrong-ring/linker edge swaps, bond-order flips), `curriculum="v4"` (`25%` `xform_incompat`, `15%` `wrong_core_synth`, `15%` `xform_mcs`, `15%` `low_keep`, `10%` `ring_del`, `10%` `frontier`, `10%` `empty`), and `spec_drop_prob=0.10` for CFG.
   - Mined fresh digest-bound `xform_nbrs_v4` (`mlq 32851`, `k=12`, `Tan in [0.38, 0.94]`, `51.86s`, `369 W` / `86%` util, `11.91 GiB` VRAM, `99.14%` train cov, `99.59%` heavy cov, `v4_overlap=0`, `h2_lib_overlap=0`, `val_nbr_leak=0`, `same_formula_check=0`).
4. **Strict Unit Tests (`tests/test_specworld_graph_completion.py`, `cpujob 32838`):**
   - `26/26` passed in `24.02s` (`ruff check` clean), including exact `QID 215456` regioisomer `C=O` shift + ring-opening from `e_rem==0`, 144-graph diverse/heavy NP aggressive core-rewrite `100.00%` exact-formula connected RDKit validity stress test, real flavone-vs-isoflavone incompatible-donor alignment, and pure FP16 `allow_core_rewrite=True` + `cfg_scale=0.8` `0`-NaN test.

### 2. Micro-Profile & Full Training (`gc_real_distill_v4`)
- **50-Step Micro-Profile (`mlq 32854`, `data/tmp/specworld_gc_v4_20261205/prof50/profile.json`):**
  - **`2,522.92 g/s`** (`100.3 ms/step`, `0.451 ms` median loader wait), **`478.9 W` peak GPU power**, `17.38 GiB` VRAM reserved, **`0` FP16 NaNs** (`16/16` checked).
- **Full Training (`mlq 32856`, `runs/specworld/gc_real_distill_v4/best.pt`, `train_summary.json`):**
  - `20,000` steps (`4,386,464` new graphs, warm-started from `gc_real_distill_v3/best.pt`, `~9.24M` cumulative graphs), **`31.0 min` wall (`1,862.6s`)**, **`2,373.91 g/s`** (`1.31x` `gc_v3`, `3.43x` `gc_v2`), **`482–501 W` mean GPU power / `98–100%` util (`gpulog`)**, **`17.12 GiB` peak VRAM**, `v4_leak_check=0`, `h2_mask_leak_check=0` (`h2_mask_sha256: 43df5992b41e92b8...`).
  - **Held Real Val (`step 0 [gc_v3] -> step 20,000 [gc_v4]`):**
    - `val_mean` (v2 4-mode): `1.00684 -> 0.99314` (`-0.01370`)
    - `val_mean_v3` (5-mode): `1.09799 -> 1.08073` (`-0.01726`)
    - `val_mean_v4` (6-mode): `1.20899 -> 0.99775` (`-0.21124`)
    - `wrong_core_loss`: `1.76398 -> 0.58283`, **`wrong_core_wb` (wrong donor bond BCE): `4.53706 -> 0.05235` (`86.7x` reduction!)**
    - `low_keep_loss`: `1.46257 -> 1.43113`, `empty_loss`: `1.75338 -> 1.72923`, `ring_del_loss`: `0.79570 -> 0.78088`
    - `spec_gap_empty`: `+0.22095 -> +0.25059`, `spec_gap_wrong_core`: `+0.12897 -> +0.15120`, `fp_f1`: `0.5230 -> 0.5299`.

### 3. Head-to-Head Decoupled 3-Phase Evaluation (`gc_v4` vs hardened `gc_v3`)
All donor graphs were prebuilt strictly on CPU (`cpujob 32852`, 0 GPU) before acquiring GPU leases (`mlq 32875, 32876, 32888, 32889, 32890, 32899, 32906, 32910`; GPU decode phases sustained **`420–457 W` / `89–100%` SM util** on `gpulog`; peak decode VRAM `5.92–6.30 GiB`). Both `cfg=0.5` (`gc_v4_full`) and `cfg=0.0` (`gc_v4_nocfg`) were evaluated from the exact same `gc_real_distill_v4/best.pt` checkpoint with identical formula menus, RNG seed `20261205`, and shared canonical `@32` / `@25` caps.

#### A. Strict `v4clean` Regime (`z_np 204q [96H]` + `W1 C3/np 97q [15H]`)

| Model | `z_np` Pre / `Nat@32` / **`SU@32`** (`H`) | `z_np` `Rret_Fdec` / `Fret_Fdec` (`SU@32`) | `z_np` 4-Way Union (`H`) | `W1 C3/np` Pre / `Nat@32` / **`SU@32`** (`H`) | `W1` `Rret_Fdec` Pre (`SU@32`) / `Fret_Fdec` (`SU@32`) | `W1` Full-Chain **MRR** (`Top-1 / Top-10`) | `W1` **SwapGuard** (`Margin`) |
|---|---|---|---|---|---|---|---|
| `gc_v3` (hardened `main`) | `0 / 0 / 0` (`0` H) | `0 / 0` | `14` (`1` H) | `40 / 38 / 40` (`3` H) | `35 (20) / 11 (3)` | — | `0.0044` |
| **`gc_v4` (`cfg=0.5`)** | `2 / 2 / 1` (`1` H; `2` H `@8` nat) | `0 / 0` (`1 / 0` pre) | `15` (`2` H, `+1` H) | **`44 / 43 / 43`** (`3` H; `42` `@8`, `43` `@16`) | **`26 (15) / 5 (3)`** (`+18` pre / `14.3x` for.) | **`0.19073`** (`13.4% / 33.0%`) | **`0.00326`** (`58.5x`) |
| **`gc_v4` (`cfg=0.0`)** | **`3 / 2 / 2`** (`2` H `@16/@32`, `3` H pre) | `1 / 0` (`1 / 0` pre) | **`16`** (`3` H, **`+2` H**) | `43 / 40 / 42` (`3` H; `+1` net-new->`90/97`) | `33 (22) / 7 (4)` (`+10` pre / `10.5x` for.) | **`0.18529`** (`13.4% / 30.9%`) | **`0.00300`** (`61.8x`) |
| **`gc_v4` (`0.5 \| 0.0` union)** | **`3` pre / `2` `SU@32`** (`2` H) | `0` `Fret_Fdec` | **`16`** (`3` H) | **`46` pre / `45` `SU@32`** (`3` H) | — | — | — |

#### B. Per-Query Masked Regime (`z_np 204q [96H]` + `W1 C3/np 97q [15H]`)

| Model | `z_np` Pre / `Nat@32` / **`SU@32`** (`H`) | `z_np` `Rret_Fdec` Pre / `Fret_Fdec` (`SU@32`) | `z_np` 4-Way Union (`H`, `+net-new`) | `W1 C3/np` Pre / `Nat@32` / **`SU@32`** (`H`) | `W1` `Rret_Fdec` Pre (`SU@32`) / `Fret_Fdec` (`SU@32`) | `W1` Full-Chain **MRR** (`Top-1 / Top-10`) | `W1` **SwapGuard** (`Margin`) |
|---|---|---|---|---|---|---|---|
| `gc_v3` (hardened `main`) | `30 / 24 / 30` (`14` H) | `28 / 0` | `41` (`15` H, `+26`) | `41 / 41 / 41` (`1` H) | `34 (22) / 10 (6)` | `0.17650` | — |
| **`gc_v4` (`cfg=0.5`)** | `31 / 29 / 31` (`15` H) | `36 / 0` | `42` (`16` H, `+27`) | **`48 / 43 / 48`** (`3` H; `+2` net-new->`91/97`) | **`33 (17) / 6 (4)`** (`+15` pre / `12.0x` for.) | **`0.18430`** (`11.3% / 34.0%`) | **`0.00570`** (`32.3x`) |
| **`gc_v4` (`cfg=0.0`)** | **`36 / 30 / 35`** (**`18` H `@25/@32`**, `19` H pre!) | `35 / 0` (`0` for.) | **`46`** (**`19` H, `+31`**; `shared32=33`) | `44 / 41 / 43` (`2` H; `+1` net-new->`90/97`) | `37 (24) / 7 (4)` (`+7` pre / `10.8x` for.) | `0.17828` (`11.3% / 32.0%`) | **`0.00490`** (`36.4x`) |
| **`gc_v4` (`0.5 \| 0.0` union)** | **`36` pre / `36` `SU@32`** (**`19` H**) | `0` `Fret_Fdec` | **`47`** (**`20` H**) | **`50` pre / `50` `SU@32`** (`3` H) | — | — | — |

### 4. Forensic Attribution, Validity & Pure FP16 `2xT4` Safety
1. **Direct Wrong-Core Rewrite Proof (Zero New Donors Needed for `z_np`!):**
   - On strict `v4clean z_np`, **100% (`3/3`) of `gc_v4`'s new heavy hits** (`QID 86841` 49a `clean_ex=0, min_wb=30`; `QID 226191` 44a `clean_ex=0, min_wb=29`; `QID 239480` 37a) and **`6/7` of `masked z_np`'s new hits** (`45313, 85404, 86841, 239480, 259305, 267414`) had **`new_m==n_regio = 0` and `new_m<n_fallback = 0`** — they came from the **exact same donors already handed to `gc_v3`**! Cracking `QID 86841` (`30` wrong donor bonds) and `QID 226191` (`29` wrong donor bonds) proves `try_core_rewrite_batch` + incompatible-donor training directly breaks locked donor cores and reconstructs exact heavy natural products.
   - On `W1 C3/np`, `gc_v4` additionally cracked zero-clean-topology locked cores `QID 1259` (`clean_ex=0, clean_tp=0, min_wb=9`), heavy `QID 2459` (`38a, clean_ex=0, clean_tp=0, min_wb=24`), `QID 631` (`clean_ex=0, min_wb=23`), and `QID 471` (`clean_ex=0, min_wb=15`) via unlocked rewrite + `m==n` full-isomer regioisomer seeds (`631, 2459, 2471`).
2. **Mechanistic `cfg=0.5` vs `cfg=0.0` Trade-Off (and Serving Implication):**
   - `cfg=0.5` sharply amplifies spectral decoding on medium/scaffold-ambiguous queries (`W1 C3/np`: `v4clean` spectral decode lift jumped **`+5 -> +18` (`3.6x`)**, `MRR 0.19073` beating `v2+S1`'s `0.17983` by `+0.01090`; `masked` `41 -> 48/97`, spectral lift `+7 -> +15`), whereas `cfg=0.0` preserves exploration entropy on heavy `600–800 Da` `z_np` (`31 -> 35/204` `SU@32`, `18/96` heavy; `v4clean` `2/204` `SU@32`, `3` pre-cap). Splitting the draw budget per query (e.g., half `cfg=0.5` + half `cfg=0.0` from the same `best.pt`) captures both regimes (`50/97` `W1 masked`, `45/97` `W1 v4clean`, `36/204` `z_np masked`).
3. **Forensics, Validity & `2xT4` FP16 Safety:**
   - **Donor truth-copy leaks:** `0/35` (`masked cfg=0.0`), `0/31` (`masked cfg=0.5`), `0/2` (`v4clean cfg=0.0`), `0/1` (`v4clean cfg=0.5`).
   - **RDKit exact-formula validity:** **`100.00%`** of all completed graphs passed RDKit sanitization (`11,784/11,784` on `W1 v4clean`, `11,914/11,914` on `W1 masked`, `24,078/24,078` completed on `z_np v4clean` with `56/24,134 = 0.23%` hitting the 12-round cap uncompleted).
   - **Pure FP16 heavy-16 safety:** **`256/256 (100.00%)` valid, `0` NaNs** in all 4 eval runs; `2xT4` projected serving time **`0.79–1.02 min / 400q` (`cfg=0.0`)** and `2.48–2.72 min / 400q` (`cfg=0.5`).
   - **Receipts:** `data/tmp/specworld_gc_v4_20261205/eval_v4/eval_gc_v4_{full,nocfg}_{masked,v4clean}.json`, `data/tmp/specworld_gc_v4_20261205/prof50/profile.json`, `runs/specworld/gc_real_distill_v4/train_summary.json`.

## 2026-12-05: Post-Audit Verification (`codex-retainer` 3 P1 + 4 P2 Fixes on `fix-gcv4-retainer-p1s`)

### 1. Summary of All 7 Audit Fixes Verified by Unit Tests (`31/31` `test_specworld_graph_completion.py`, `83/83` with `test_v14_specworld_clean_issuer.py`, `cpujob 32922/32923`, `ruff check` clean)
1. **P1 #1 — Strictly batch-independent decode (`src/casmi/specworld/discrete_generator.py`):** Per-draw `finalized` freezing immediately locks state, `broken_ttl`, and snapshotted raw `final_bonded_sc` on the exact round each draw completes (`e_rem == 0 and n_comp == 1`), slicing `_eval_step` and Round-0 re-eval strictly to active/broken rows and using per-draw RNG seeds. Unit test reproduces `C3H6` alone vs `[C3H6, C8H18]` vs `[C8H18, C3H6]` under fixed logits with bit-identical graphs and scores.
2. **P1 #2 — Checkpoint-bound v4 serving (`src/casmi/specworld/gc_serve.py`, `scripts/specworld/train_graph_completion.py`):** Added `detect_gc_checkpoint_version`, `resolve_gc_serve_policy`, `build_partial_donors_v4_live`, and `_split_jobs_across_cfg_scales`. Loading `runs/specworld/gc_real_distill_v4/best.pt` (`curriculum: "v4"`) automatically activates v4 donor construction (`m == n` full regioisomer seeds + `0.62` fallback cosine gate), `allow_core_rewrite=True`, and one fixed draw budget split evenly across `cfg_scales=(0.5, 0.0)`, while failing closed on mismatched `serve_mode` / flags and keeping v2/v3 checkpoints strictly v3.
3. **P1 #3 — Guarded blind formula resolver & realistic autocast FP16 timing probe (`scripts/specworld/eval_graph_completion_v4.py`, `scripts/specworld/diagnose_gc_v3_2x2_taxonomy.py`):** Restored `resolve_query_formula_menu` across both regimes (`v4clean`, `masked`), both donor modes, and the timing probe, explicitly logging `unresolved_formula_queries` (`0/204` on `z_np`; **`2/97` heavy empty-roster queries `[432, 661]` on `W1 C3/np`** that previously fell back to `blind_formula`). Replaced the 16-query empty-start `.half()` timing check with a live `torch.amp.autocast('cuda', dtype=torch.float16)` probe on the real capped v4 donor workload measuring donor construction + GPU decode + CPU render separately from rough unmeasured 2xT4 estimates.
4. **P2 #4 — Rewrite bookkeeping (`src/casmi/specworld/bond_frontier.py`):** Added `_is_non_bridge_decrement(bonds, u, v, delta)` so `allow_bridge=False` tests connectivity after the FULL proposed decrement (blocking double-bond bridge deletion in both Numba `try_core_rewrite_batch` and Python `BondFrontierState.break_bond`); releasing a detached neutral donor atom now clears its entire incident `donor_pair_state` row and column.
5. **P2 #5 — Wrong-core training admission (`src/casmi/specworld/graph_completion_data.py`):** Both `align_incompatible_donor_core` / `_sample_xform_incompat_core` and `apply_synthetic_wrong_core_edits` strictly enforce BOTH single-component connectivity AND `>= 1` genuine mapped bond/charge edit (rejecting unchanged pentane->hexane and disconnecting synthetic swaps).
6. **P2 #6 — Bound neighbor receipts (`src/casmi/specworld/graph_completion_data.py`, `scripts/specworld/prep_graph_completion_data.py`):** `compute_prep_molecule_split_digests` and `verify_xform_neighbor_store` now bind all 8 graph payload arrays (`mol_atom_*`, `mol_bond_*`) and ordered structure keys (`mol_key.npy`), and make BOTH `idx_sha256` and `cnt_sha256` mandatory (fail-closed on missing or mismatched hashes; note existing Dec 4 `prep`/`xform_nbrs_v4` on disk lack `mol_key.npy` and must be rebuilt before reuse in future training).
7. **P2 #7 — Eval `(qid, formula)` FP keying, hit provenance & full donor-copy audit (`scripts/specworld/eval_graph_completion_v4.py`, `scripts/specworld/eval_graph_completion_v3.py`):** Keyed predicted fingerprints by `(qid, formula)` (never reusing formula #0's FP for formula #1), propagated job provenance (`donor_full_regio`, `donor_partial_same`, `donor_partial_cross`, `empty_start`) through render/dedupe/rerank, and audited ALL admitted donor jobs across both panels, both retrieval tags (`Rret`/`Fret`), and both channels.

### 2. Post-Fix Verification Metrics on `runs/specworld/gc_real_distill_v4/best.pt` (`mlq 32928, 32930, 32938–32949`)

Unresolved blind formula counts (guarded `resolve_query_formula_menu`): **`0 / 204`** on `z_np`, **`2 / 97`** on `W1 C3/np` (`QIDs [432, 661]`, both heavy `>= 500 Da`).

| Regime & Arm (`cfg_scales`) | `z_np` Pre / `Nat@32` / **`SU@32`** (`H`) | `z_np` Provenance (`SU@32`: don / emp / both) | `z_np` `Fret_Fdec` (`SU@32`) & 4-Way Union | `W1 C3/np` Pre / `Nat@32` / **`SU@32`** (`H`) | `W1` Provenance (`SU@32`: don / emp / both / `m==n`) | `W1` Full-Chain **MRR** (`Top-1 / Top-10`) | `W1` **SwapGuard** (`Margin`) |
|---|---|---|---|---|---|---|---|
| **`v4clean` `split (0.5\|0.0)`** | `3 / 2 / 2` (`2` H) | `2 / 0 / 0` (`100%` donor) | `0` for., **`16`** (`3` H, `+2` H) | **`46 / 44 / 45`** (`3` H, `+1`->`90/97`) | `42 / 1 / 2` (`2` `m==n`) | **`0.18126`** (`12.4% / 32.0%`) | **`0.00251`** (`72.2x`) |
| **`v4clean` `cfg05 (0.5)`** | `3 / 3 / 2` (`2` H; `3` H `Nat@32`) | `2 / 0 / 0` (`100%` donor) | `0` for., **`16`** (`3` H, `+2` H) | `43 / 43 / 43` (`3` H) | `42 / 0 / 1` (`2` `m==n`) | `0.17766` (`12.4% / 30.9%`) | **`0.00262`** (`67.8x`) |
| **`masked` `nocfg (0.0)`** | **`35 / 31 / 35`** (**`18` H**) | `35 / 0 / 0` (`100%` donor) | `0` for., **`46`** (**`19` H, `+31`**) | **`46 / 44 / 46`** (`2` H, `+1`->`90/97`) | `41 / 1 / 4` (`2` `m==n`) | **`0.18422`** (`11.3% / 34.0%`) | **`0.00437`** (`42.2x`) |
| **`masked` `split (0.5\|0.0)`** | `35 / 31 / 34` (`16` H) | `34 / 0 / 0` (`100%` donor) | `0` for., `44` (`17` H, `+29`) | `45 / 43 / 45` (`2` H, `+1`->`90/97`) | `40 / 1 / 4` (`2` `m==n`) | `0.17505` (`10.3% / 33.0%`) | **`0.00435`** (`40.2x`) |

### 3. Full Admitted-Donor Copy Audit & Real Capped-Donor `autocast('cuda', float16)` Timing
- **Full Admitted-Donor Copy Audit (all panels, `Rret` + `Fret`, both same-formula seeds & cross-formula analogs):**
  - `v4clean`: **`7,001`** admitted donor jobs audited -> **`0`** truth-copy source leaks, **`0`** full-subgraph truth-copy leaks, **`0`** `v4_h2_forbid` embargo leaks.
  - `masked`: **`7,009`** admitted donor jobs audited -> **`0`** truth-copy source leaks, **`0`** full-subgraph truth-copy leaks, **`0`** embargo leaks.
- **Provenance attribution:** **`100%`** of `z_np` hits across all 4 runs (`35/35` `masked nocfg`, `34/34` `masked split`, `2/2` `v4clean split`, `2/2` `v4clean cfg05`) came strictly from donor-core rewriting (`donor_only`, `0` `empty_only`); on `W1 C3/np`, `40–42 / 43–46` hits are `donor_only` (including `2` from `donor_full_regio` `m == n` seeds), `1–4` `both`, and `0–1` `empty_only`.
- **Real Capped-Donor `torch.amp.autocast('cuda', dtype=torch.float16)` Timing Probe (16 resolved heavy `z_np` queries, `221–223` jobs [`189–191` donor + `32` empty], `1,912–2,062` draws, `compute_gc_max_total_draws` cap):**
  - **FP16 Safety & Validity:** **`1,912 / 1,912 (100.00%)`** (`v4clean`) and **`2,062 / 2,062 (100.00%)`** (`masked`) valid, **`0` `failed_none`, `0` `nonfinite_scores`, `0` `render_failed`, `0` NaNs**.
  - **Measured RTX 5090 wall (single-threaded donor build + autocast FP16 GPU decode + single-threaded RDKit render):**
    - `cfg=0.5` (`v4clean`, quiet card): `846.9 ms/q` donor build + `999.0 ms/q` GPU decode + `52.6 ms/q` CPU render = **`1,898.5 ms/q` (`12.66 min / 400q` E2E, `6.66 min / 400q` GPU-only on 5090)**.
    - `split (0.5|0.0)` (concurrent with 3 other GPU jobs on shared 5090): `812.9–846.9 ms/q` donor build + `2,962.4–3,097.3 ms/q` GPU decode + `49.1–49.2 ms/q` CPU render = `25.50–26.62 min / 400q` E2E (`19.75–20.65 min / 400q` GPU-only under heavy GPU contention).
    - **Rough unmeasured 2xT4 estimate (clearly separated from 5090 measurements; assuming `1.5–3.0x` slower GPU wall on 2xT4 vs quiet 5090):** `~10.0–20.0 min / 400q` GPU-only (`~16.0–26.0 min / 400q` E2E with 1-thread CPU, faster with multi-worker CPU donor build & render) — strictly replacing the superseded `0.79 min / 400q` 16-empty-start pure-FP16 projection.
- **Post-Audit Receipts:** `data/tmp/specworld_gc_v4_20261205/postfix_audit/eval_v4/eval_gc_v4_{split_v4clean,split_masked,cfg05_v4clean,nocfg_masked}.json`.

## 2026-12-05 (Addendum): Re-Audit Round-2 P1 Fixes & Unified Production Planner Verification (`fix-gcv4-retainer-p1s`)

### 1. Summary of 4 Re-Audit P1 Fixes (`35/35` `test_specworld_graph_completion.py`, `87/87` with `test_v14_specworld_clean_issuer.py`, `cpujob 32972`, `ruff check` clean)
1. **P1-1 — Batch-order & draw-cap invariant stochastic RNG (`src/casmi/specworld/discrete_generator.py`, `src/casmi/specworld/bond_frontier.py`):** Added SHA-256 `_stable_draw_seed(base_seed, query_id, formula, donor_identity, abs_draw_idx)` and passed `draw_seeds` to Round-0 NumPy RNG plus all three Numba kernels (`adjust_hypervalent_batch`, `try_core_rewrite_batch`, `advance_frontier_batch`), removing all batch-row `idx`, chunk-index (`chunk_seq * 10007`), and eval-bucket RNG salts. Verified `C6H14` stochastic draws produce `>= 2` distinct isomers yet stay bit-identical across alone, prepended/appended `C8H18`, `max_total_draws=2`, and `max_total_draws=1`.
2. **P1-2 — Explicit-only checkpoint version resolution (`src/casmi/specworld/gc_serve.py`):** Removed all `val` dict inspection (`val_mean_v4`, `wrong_core_loss`) from `detect_gc_checkpoint_version`; version is resolved strictly from explicit `version`/`curriculum`/`enable_core_rewrite`/`cfg_drop_prob` metadata with fail-closed `ValueError` on unsupported or conflicting declarations. Verified trainer-shaped `v2`/`v3` checkpoints containing v4 validation keys strictly resolve to `v2`/`v3`.
3. **P1-3 — Fail-closed versioned prep receipts & audits (`scripts/specworld/eval_graph_completion_v4.py`):** Added `PREP_RECEIPT_FORMAT = "casmi_gcv4_prep_receipt_v2"` tied to `FORMULA_GUARD_TAG`, `ordered_qids_sha256`, and `formula_provenance_sha256`, plus fail-closed `validate_prebuilt_arm_cache`, `validate_timing_probe_cache`, `validate_donor_copy_audit`, and `validate_regime_donor_audits`. Legacy (`v3_exact`) caches, reordered QIDs, legacy 6-tuple jobs, or missing audit pools/fields immediately raise `ValueError` (zero default-to-0 fallbacks).
4. **P1-4 — Single unified production donor builder & draw planner (`src/casmi/specworld/gc_serve.py`, `scripts/specworld/eval_graph_completion_v4.py`):** Extracted `gc_serve.plan_gc_formula_quotas` and `gc_serve.plan_gc_query_jobs` (`GCPlannedJob`, `UNIFIED_DONOR_POLICY_TAG = "gc_serve_v4_unified"`) and wired `gc_serve.sample_graph_completion_gpu_only`, `eval_graph_completion_v4.py`, and the heavy-16 `autocast('cuda', float16)` timing probe to call the exact same planner (zero Atom-pLDDT divergence; fast `gpu_retrieve_se` SpecEmbed-v3 retrieval phase). Unit test verifies exact job-plan parity between `gc_serve` and `eval_graph_completion_v4`.

### 2. Unified Production-Planner Verification (`split 0.5|0.0`, `mlq 32973–32980`)

| Regime (`gc_serve_v4_unified`, `split 0.5\|0.0`) | `z_np` Pre / `Nat@32` / **`SU@32`** (`H`) | `z_np` Provenance (`SU@32`) & 4-Way Union | `z_np` `Rret_Fdec` / `Fret_Fdec` (`SU@32`) | `W1 C3/np` Pre / `Nat@32` / **`SU@32`** (`H`) | `W1` Provenance (`SU@32`: don / emp / both / `m==n`) | `W1` **MRR** (`Top-1 / Top-10`) & **SwapGuard** | Audited Donors / Leaks |
|---|---|---|---|---|---|---|---|
| **`masked`** (`0/204` `z_np`, `2/97` `W1` unres) | **`39 / 36 / 39`** (**`19` H**, `+5`/`+3H` vs pre-unification) | `39/0/0` (`100%` donor), **`48/204`** (`20` H, `+33` net-new) | `23` (`12` H) / **`0`** | **`45 / 41 / 44`** (`3` H, `+1`->`90/97`) | `38 / 1 / 5` (`2` `m==n`) | **`0.18858`** (`12.4% / 36.1%`), **`0.00453`** (`41.6x`) | `6,906` / **`0`** |
| **`v4clean`** (`0/204` `z_np`, `2/97` `W1` unres) | `2 / 2 / 2` (`1` H) | `2/0/0` (`100%` donor), **`16/204`** (`2` H, `+2` net-new) | `0` / **`0`** | `40 / 38 / 40` (`1` H, `+1`->`90/97`) | `33 / 1 / 6` (`2` `m==n`) | **`0.16780`** (`11.3% / 30.9%`), **`0.00395`** (`42.5x`) | `6,864` / **`0`** |

- **Unified Production-Planner `autocast('cuda', float16)` Timing Probe (16 heavy `z_np` queries, `216–223` jobs [`184–191` donor + `32` empty], `1,874–2,064` draws):**
  - **FP16 Safety:** **`1,874/1,874`** (`v4clean`) and **`2,064/2,064`** (`masked`) = **`100.00%` valid, `0` NaN / `0` None / `0` non-finite**.
  - **Measured RTX 5090 (shared card):** `593.7–599.2 ms/q` donor build + `1,983.4–2,353.0 ms/q` GPU decode + `48.7–49.1 ms/q` CPU render = **`2,631.3–2,995.8 ms/q` (`17.54–19.97 min / 400q` E2E, `13.22–15.69 min / 400q` GPU-only)**; rough unmeasured `2xT4` estimate (`1.5–3.0x` GPU slowdown): `24.15–51.35 min / 400q` E2E (`19.83–47.06 min / 400q` GPU-only).
- **Receipts:** `data/tmp/specworld_gc_v4_20261205/postfix_unified/eval_v4/eval_gc_v4_unified_split_{v4clean,masked}.json` (`mlq 32973–32980`).

## 2026-12-05 (Addendum 2): Final Re-Audit P1 Fixes & Live-FP16 Production-Cap Parity Verification (`fix-gcv4-retainer-p1s`)

### 1. Summary of 3 Final Re-Audit P1 Fixes (`38/38` `test_specworld_graph_completion.py`, `90/90` with `test_v14_specworld_clean_issuer.py`, `cpujob 33011`, `ruff check` clean)
1. **P1-1 — Canonical embargo immune to raw `seed_mks` hints (`src/casmi/specworld/gc_serve.py`, `scripts/specworld/eval_graph_completion_v4.py`):** Separated `canonical_key_map` from `raw_key_map` in `_smiles_exclusion_keys` / `filter_gc_excluded_*` / `plan_gc_query_jobs` (conservatively routing legacy `key_map` to `raw_key_map` so raw hints NEVER skip canonical `metric_key(smi)` tautomerization); `_build_v4_jobs_worker` passes W1 `seed_mks` strictly as `raw_key_map`, and `cpu_donors` / `validate_donor_copy_audit` fail closed (`ValueError`) on any `v4clean` embargo violation or truth-copy leak. Regression test confirms acetone embargo rejects enol (`C=C(O)C`) with or without raw hint `ZAMOUSCENKQFHK`.
2. **P1-2 — End-to-end bound receipts across `gpu_retrieve_se` -> `cpu_donors` -> `gpu_decode` (`scripts/specworld/eval_graph_completion_v4.py`):** Upgraded retrieval handoff to keyed `by_qid` pools with `casmi_gcv4_retrieval_receipt_v1` (rejecting bare positional lists and binding ordered `(qid, scan_ids)`), and upgraded prep receipts to `casmi_gcv4_prep_receipt_v3` binding `panel_scan_identity_sha256`, current runtime guarded `formula_provenance_sha256`, `planner_config_sha256`, `jobs_payload_sha256`, job formula membership, and exact `audit_summary_sha256` / donor & empty job counts across all 4 arms and the heavy-16 timing probe. Regression test reproduces and rejects the `C2H6` receipt + `C3H8` donor job + zero-donor audit + `C4H10` runtime formula mismatch and positional retrieval joins.
3. **P1-3 — Exact live-serving cap, checkpoint policy & `torch.float16` parity (`src/casmi/specworld/gc_serve.py`, `scripts/specworld/eval_graph_completion_v4.py`):** Added shared `resolve_gc_query_cap(has_db_incumbents, cfg)` (`k_per_query=24` -> `[16, 8]` with DB incumbents; `k_empty_db=32` -> `[21, 11]` when empty DB) and `resolve_gc_amp_dtype(force_fp16=True)` (`torch.float16`), and wired `eval_graph_completion_v4.py` + the heavy-16 timing probe to resolve policy via `resolve_gc_serve_policy(ckpt, serve_cfg)` and decode in live `torch.float16` autocast with exact DB-incumbent caps.

### 2. Live-FP16 Production-Cap Parity Verification (`k_per_query=24 / k_empty_db=32`, `torch.float16`, checkpoint-resolved `split 0.5|0.0`, `mlq 33012–33019`)

| Regime (`gc_serve_v4_unified`, `torch.float16`, `cap 24/32`) | `z_np` Pre / `Nat@cap` / **`SU@cap`** (`H`) | `z_np` Provenance & 4-Way Union | `z_np` `Rret_Fdec` / `Fret_Fdec` (`SU@cap`) | `W1 C3/np` Pre / `Nat@cap` / **`SU@cap`** (`H`) | `W1` Provenance (`don / emp / both / m==n`) | `W1` **MRR** (`Top-1 / Top-10`) & **SwapGuard** | Audited Donors / Leaks |
|---|---|---|---|---|---|---|---|
| **`masked`** (`0/204` `z_np`, `2/97` `W1` unres) | **`39 / 34 / 39`** (**`19` H**) | `39/0/0` (`100%` donor), **`48/204`** (`20` H, `+33`) | `18` (`10` H) / **`0`** | `42 / 37 / 41` (`3` H, `+1`->`90/97`) | `36 / 0 / 5` (`2` `m==n`) | **`0.18023`** (`12.4% / 33.0%`), **`0.00452`** (`39.9x`) | `7,121` / **`0`** |
| **`v4clean`** (`0/204` `z_np`, `2/97` `W1` unres) | `2 / 2 / 2` (`1` H) | `2/0/0` (`100%` donor), **`16/204`** (`2` H, `+2`) | `0` / **`0`** | `41 / 37 / 40` (`1` H, `+1`->`90/97`) | `35 / 1 / 4` (`2` `m==n`) | **`0.18062`** (`12.4% / 33.0%`), **`0.00456`** (`39.6x`) | `7,097` / **`0`** |

- **Live-FP16 Production-Cap Timing Probe (16 heavy `z_np` queries, `225–231` jobs, `1,961–2,147` draws):** **`1,961/1,961`** (`v4clean`) & **`2,147/2,147`** (`masked`) = **`100.00%` valid, `0` NaN / `0` None / `0` non-finite**; `v4clean` `17.98 min / 400q` E2E (`11.32 min` GPU-only on 5090; rough `2xT4` est `23.64–40.62 min` E2E), `masked` (under shared GPU load) `26.34 min / 400q` E2E (`20.45 min` GPU-only).
- **Receipts:** `data/tmp/specworld_gc_v4_20261205/postfix_r3_livefp16/eval_v4/eval_gc_v4_livefp16_{v4clean,masked}.json` (`mlq 33012–33019`).
