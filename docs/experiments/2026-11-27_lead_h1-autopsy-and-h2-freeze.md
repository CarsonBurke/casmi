---
date: 2026-11-27
line: lead
arm: h1-autopsy-and-h2-freeze
status: completed
result: "Task 1 (H1 autopsy, mlq 27721): Stage2-v5.2 flat on H1 (.4901/.5022 vs legacy .50158) traced to missing _pct ranks (+0.0346), n_curated_dbs override at non_np=0.30 (+0.0237), and writer/phys_max_z imbalance. Task 2 (H2 freeze, mlq 27734): Froze 3-stratum zero-exposure H2 (507 keys, 0 overlap with 274,494 exposed keys). Task 3 (Sealed zero-shot H2 read, 407 Q ce_masked, mlq 27744/27760/27763/27765/27772/27774/27775/27776, K128 recall 360/407=88.5%, 0/360 truths in library): Stage2-v5.3 capped_prior_k128_s1 (.65002, +0.00723 [-.0159,+.0295], 90.1% top-1 pres) & capped_prior_shelf_s1 (.64821, +0.00542) edge legacy 184-feat stage2_score (.64278) overall, winning strongly on H2-MultiplexHeavy (+0.0214/+0.0246, nopop +0.0293), syn 1..5 (+0.0234), lit_0 (+0.0099), mass<350 (+0.0206), and negative mode (+0.0161), while trailing slightly on H2-EnvedaExt (-.0046/-.0129) and H2-ExtZeroCE (-.0085/-.0133); CRITICAL FALSIFICATION: global mask_writer=True HURT every Stage2-v5.3 bundle on H2 (-.0104 to -.0275, SIG- -.0319 on 350-550 Da) where writer coverage is 99.9% (only helped >=550 Da +.0098); standalone E2E v10.2 rag (.54456) is #1 single engine (+0.0198 over legacy omni .52472), live RAG boosts E2E +.0101 (+0.0543 on ExtZeroCE) & TreeCross +.0887 (.5305 #1 on >=550 Da), and 100% of Forward-v4 (.4967) vs legacy Fwd-v2 (.5031) gap is on [M+Na]+ (-.0493)."
topics: ranker-gbdt, eval-protocol, prior-shift, popularity, catalogue-prior, shortcut-leakage
code: scripts/fwd_cascade/forensic_stage2_h1_and_holdout.py, scripts/fwd_cascade/build_h2_holdout.py, scripts/fwd_cascade/eval_h2_zeroshot.py, tests/test_h2_holdout.py, tests/test_eval_h2_zeroshot.py
scratch: data/splits/h2_frozen_20261127
---

# 2026-11-27: Forensic Autopsy of `Stage2-v5.2` on `H1-154` & Freeze of Strictly Zero-Exposure `H2` Holdout Suite

## Prior Findings Cited

- `2026-11-27_gemini_stage2-v5-refit.md` (`27612`, `27635`, `27659`, `27666`, `27673`): `Stage2-v5.2` (`E2E v10 + Fwd-v4 + TC-v7b + Dual-Writer v4+v5 + S1`, zero `pc_sids`) jumped `+.026` on W1 disjoint shelf (`.63685` vs `full_2q .61066`) and `+.073` on pure-physics H1 (`noprov .241 -> .314`), yet stayed flat on `H1-154` overall (`.4946` with writer / `.5063` no-writer vs legacy `stage2_score .50158`). Because `27666` probes 0–9 tuned `v5.2` using H1 reads, **`H1` is no longer zero-shot for `v5.2`**.
- `docs/data.md`: `splits/panel_enveda_ext_frozen.parquet` (`110` keys, `450` timsTOF spectra, frozen 2026-11-20), `library_gnps/` (`135,994` added structures from open `CC0-1.0` GNPS2 Multiplex + `gnps_ext`), and `casmi1617_screen` (`0` CASMI-2016 and `4` CASMI-2017 c2/F0/dev-unexposed keys).

---

## Task 1: Why `Stage2-v5.2` is Flat on `H1-154` (`mlq 27721`, `cpujob`, zero GPU, `3.59 GB` anon peak)

### 1.1 Exact Query-by-Query Win/Loss Decomposition (`154` H1 Queries)

Reproduced exact `Stage2-v5.2` (`run_v52_e2e_v10` engine inputs: `e2e_v10_cascade_20261127/eval`, `codex_fwd_cascade_20261127/held-scores`, `tc_v7b_view`, `analog_v4_24k + analog_v5_24k`, `non_np_share=0.30`, `writer_drop_share=0.35`, fit strictly on `W1-strict K128`):

- **Legacy `stage2_score`** (`casmi-overlay-s2o-nbl-mk-em1-safe-fix`, 184 features, **confirmed `0` `pc_sids` features in `contract.json`**): `MRR = 0.50158`, `Top-1 = 0.40260` (`62` rank-1 truths).
- **`v5.2` (`wdrop=0.35`, with writer):** `0.49010` (`-0.01148`, CI `[-.0558, +.0308]`): **37 wins (`+0.06848` MRR mass)** vs **34 losses (`-0.07996` MRR mass)**, 83 ties, `47/62` rank-1 preserved.
- **`v5.2` (same model, writer masked on H1):** `0.49561` (`-0.00596`, CI `[-.0493, +.0355]`): **34 wins (`+0.06620`)** vs **31 losses (`-0.07216`)**, 89 ties, `48/62` preserved.
- **`v5.2` (no-writer fit):** `0.50220` (`+0.00062`, CI `[-.0431, +.0454]`): **36 wins (`+0.07396`)** vs **30 losses (`-0.07333`)**, 88 ties, `48/62` preserved.

### 1.2 Exact Sliced Performance on `H1-154` (Where the Gains & Losses Live)

| H1-154 Slice | `n` | Legacy `s2` | `v5.2 noprov` | `v5.2 nopop` | `v5.2 w` | `v5.2 mw` | `v5.2 nw` | `nw - s2` | `syn_raw` | `syn_cap4` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL** | `154` | `.5016` | `.3096` | `.3923` | `.4901` | `.4956` | `.5022` | `+.0006` | `.4935` | `.4965` |
| `syn == 0` *(28/30 not in K128)* | `30` | `.0361` | `.0017` | `.0018` | `.0015` | `.0015` | `.0015` | `-.0346` | `.0004` | `.0004` |
| **`syn 1..5` (low-syn standards)** | **`46`** | **`.6230`** | `.2821` | `.3851` | `.5323` | `.5587` | `.5470` | **`-.0760`** | `.5230` | `.5230` |
| **`syn 6..54` (mid, unclipped)** | **`73`** | `.5925` | `.4199` | `.5294` | `.6362` | `.6312` | **`.6525`** | **`+.0600`** | `.6611` | `.6611` |
| **`syn > 54` (clipped at 4.0)** | **`5`** | `.8500` | `.8000` | `.8000` | **`.9000`** | **`.9000`** | **`.9000`** | **`+.0500`** | `.7333` | **`.8264`** |
| `lit == 0` (`83.8%` of H1) | `129` | `.4422` | `.2571` | `.3204` | `.4255` | `.4360` | `.4438` | `+.0016` | `.4387` | `.4387` |
| `lit > 0` | `25` | `.8080` | `.5806` | `.7637` | `.8233` | `.8033` | `.8033` | `-.0047` | `.7762` | `.7948` |
| `in_coconut/lotus == 1` | `13` | `.9385` | `.3774` | `.7821` | `.8654` | `.8654` | `.8654` | `-.0731` | `.8718` | `.8862` |
| `non-NP (pub only)` | `111` | `.5762` | `.3849` | `.4523` | `.5782` | `.5858` | `.5950` | `+.0188` | `.5824` | `.5849` |
| `writer finite` / `writer NaN` | `87 / 67` | `.4692 / .5436` | `.2901 / .3349` | `.3418 / .4579` | `.4858 / .4957` | `.4955 / .4957` | `.4995 / .5057` | `+.0304 / -.0380` | `.5554 / .4131` | `.5586 / .4159` |
| `mass < 350` | `55` | `.4193` | `.3141` | `.3451` | `.4052` | `.4012` | `.3845` | `-.0348` | `.3152` | `.3237` |
| `mass 350-550` | `50` | `.5439` | `.3499` | `.4277` | `.5214` | `.5215` | `.5540` | `+.0101` | `.4981` | `.4981` |
| `mass >= 550` (heavy) | `49` | `.5507` | `.2634` | `.4093` | `.5534` | `.5753` | **`.5815`** | **`+.0307`** | `.6889` | `.6889` |

### 1.3 Four Mechanistic Root Causes

1. **`cap_syn <= 4.0` clipping is NOT the culprit:** Standalone `MRR(pc_synonyms RAW) = 0.49347` vs `MRR(cap_syn <= 4.0) = 0.49649` (`+0.00302` better capped). Only `5/154` (`3.2%`) H1 truths have `pc_synonyms > 54`, only `2/154` tie a decoy at the cap, and `v5.2` already scores `.9000` vs legacy `.8500` on them.
2. **Missing scale-invariant within-query percentile ranks (`_pct`) — largest single defect (`+0.03462` diagnostic lift):**
   - Legacy `stage2_score` puts **>50% of all LightGBM gain on `_pct` features**: `forward: 43.63%` (`fwd_readout_pct 32.22%`, `fwd_readout 6.46%`, `fwd_readout_gap 2.22%`), `omni: 23.17%` (`omni_total_pct 9.95%`, `omni_total_gap 6.70%`), `popularity_prior: 11.35%` (`log_pc_synonyms 3.02%`, `prior_pct 2.65%`, `log_pc_n_cids 1.90%`, `log_pc_literature 1.32%`), `curated_db_gen: 7.47%`, `inverse: 6.73%`, `analogs: 5.94%` (`anb_*_pct`), `library: 0.76%`, `pc_sids: 0.00%`.
   - `Stage2-v5.2` has **zero `_pct` features** — only `z`-scores and `qgap` whose spread and tail shape shift sharply from W1 (`67.9%` CE, `99.9%` writer finite, `44.1%` NP, `33.1%` generated decoys) to H1 (`0.0%` CE, `69.0%` writer finite, `10.3%` NP, `54.6%` generated decoys).
3. **Lopsided `phys_max_z` (`34.4%` gain) + `writer` (`7.6%`, `31%` missing on H1) starving `Forward-v4` (`0.51%`!) and `TreeCross-v7b` (`1.07%`!):**
   - `v5.2` block gains: `consensus_2cut 53.43%` (`phys_max_z 34.40%`, `phys_mean_z 18.37%`), `e2e 17.68%`, `curated_db 10.17%` (`n_curated_dbs 8.30%`), `writer 7.59%`, `capped_popularity 5.28%`, `stage1_shelf 4.02%`, `treecross 1.07%`, `forward 0.51%`.
4. **NP-DB override (`n_curated_dbs 8.3%` at `non_np_share=0.30`) & generated-decoy overrides on `syn 1..5` (`-.0760`):**
   - 14/15 worst H1 losses fall into two exact buckets on `syn 1..5`:
     - **NP-DB decoy (`R_np=1`) overriding unanimous physics wins on non-NP truth (`T_np=0`)** — e.g. `qid 22` (`dE2E +3.74, dFwd +7.61, dTC +3.25`, `T_syn=R_syn=2`) and `qid 45` (`dE2E +0.70, dFwd +4.03, dTC +3.67, dW4 +9.39`).
     - **Generated decoy (`R_pub=0, R_syn=0`) beating `T_pub=1, T_syn=2..7` truth** (`qid 40, 19, 117, 81, 124, 148, 74, 85, 123`).

### 1.4 Diagnostic W1-Only Counterfactuals *(Diagnostic ONLY — H1 is no longer zero-shot; must validate on frozen H2!)*

| W1-Strict K128 Counterfactual (zero H1 labels) | `W1 K128` | `H1-154` | `H1 heavy` | `H1 syn<=5` | `H1 syn>54` | `H1 vs s2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Base no-writer (`cap=4.0, non_np=0.30`) | `.66438` | `.49058` | `.5829` | `.3325` | `.9000` | `-.01100` |
| Raise popularity cap `4.0 -> 6.0` | `.66410` | `.49605` | `.5674` | `.3230` | `.9000` | `-.00553` |
| Uncapped popularity (`cap=inf`) | `.66432` | `.50052` | `.5877` | `.3228` | `.9000` | `-.00106` |
| **`+ within-query _pct ranks (cap=4.0)`** | `.66348` | **`.52520`** | **`.6113`** | **`.3527`** | `.9000` | **`+.02362`** |
| `+ formula_syn/lit/pub/share (cap=4.0)` | `.66389` | `.50143` | `.5951` | `.3340` | `.9000` | `-.00015` |
| `- drop s1_lib_* & ce_present (cap=4.0)` | `.65018` | `.49111` | `.5724` | `.3292` | `.9000` | `-.01046` |
| **`non_np_share 0.30 -> 0.60 (cap=4.0)`** | `.65727` | **`.51432`** | `.5964` | `.3301` | `.9000` | **`+.01274`** |
| Drop `e180` from W1 train (`cap=4.0`) | `.66008` | `.44537` | `.5521` | `.2775` | `1.000` | `-.05620` |
| **COMBO (`uncapped + _pct + fagg + non_np=0.60`)** | `.65518` | **`.53797`** | **`.6099`** | **`.3547`** | `.9000` | **`+.03639`** |
| WITH writer (`cap=inf`) | `.67047` | `.47612` | `.5286` | `.3124` | `.8500` | `-.02546` |
| WITH writer `+ _pct (cap=4.0)` | `.67083` | `.49075` | `.5573` | `.3201` | `.8667` | `-.01083` |

---

## Task 2: Zero-Exposure Holdout Audit & Frozen `H2` Suite (`mlq 27734`, `cpujob`, `528 s`, `3.39 GB` anon peak)

### 2.1 Exposure Audit & Ruled-Out Candidates

Checked every local open dataset against the **exact union of `274,494` exposed `metric_key`s** (`corpus` `274,194`, `library` `274,340`, `wpack` `266,527`, `wpack2` `266,527`, `W1` `2,750`, `NP500` `500`, `H1` `154`) using **strict RDKit tautomer-canonical `metric_key` closure**:
- **Critical catch on `MassSpecGym[test+val]`:** raw `ik14` appeared to leave `565` fresh keys, but **540/565 were tautomers/charged forms of keys already in `corpus`/`library`**; strict `metric_key` closure leaves **`25`** (`12` test + `13` val; `21` strictly `0%` CE).
- **Ruled out:** `splits/panel_policy_fresh.parquet` (`154/156` IS `H1`), `CASMI-2016` (`0/188` fresh after `metric_key` closure), `corpus/train_excluded_mols` unused `900` (`900/900` in `library/structures.parquet`), `clean_z` (`8,561/8,619` reference keys in trained corpus & heavily tuned in writer/C3 evals).

### 2.2 Frozen `H2` Holdout Suite (`data/splits/h2_frozen_20261127/`)

- **Policy:** **STRICTLY ZERO-SHOT ONLY. NEVER tune hyperparameters, select checkpoints, or fit rankers on `H2`.**
- **Cryptographic Receipts:**
  - `manifest.json` SHA-256: `e0ac30ccede90c8f9033f87db786a5845afdc12630fedd341d2b3d0a64103fbe`
  - `all_keys_sha256` (`507` unique `metric_key`s, `0` cross-stratum duplicates, `0` overlap with `274,494` exposed keys): `503433d29828b7e42f61d1e86b9c1d8bf426043e0e0f47bef400ca1d78b8bbff`
  - `queries.parquet` (`41,361` B): `9e2dd3dbfac14fc6c41a56de543c9109d93f445271e11b975f7ec787a2845bd0`
  - `spectra.parquet` (`813,978` B): `fcbf9ee66ca0c3924547e7be06219596f9d4727e48bfc55dcbe94d396bc1a05c`
  - `test_native.parquet` (`805,927` B): `81d494de5ed389f3d666dc2bb3bed5869fc60e4731fd3bf9965acaee5321d17f`
  - `test_ce_masked.parquet` (`796,922` B, `100%` null CE): `65f1c75a7798a6417b569a8076a6473ac601cb08d003013f4b9bc89c9bab3db9`
  - `candidates_db.parquet` (`3,113,683` rows at `10 ppm`, `119,723,450` B, exact `metric_key` `is_true`, `curated_flags`, zero `pc_sids`): `b81f780ac49e15b9f826faf34267d36f1805019a5ff31ce57f7cac5fe3372e2c`
  - `candidates_k128.parquet` (`2,974,940` B, prior top-128): `fcba24df24bc9a5b4479806cdc5fff94830058d5f97880a4960adca8f932c715`

| `H2` Stratum | `Q` (`C2 / C3`) | `Spec` | `Fam` | `>=550` | `Med Da` | `Neg` | `Na+` | `NP-DB` | `syn<=5 (C2)` | `Med DB 10ppm` | `Prior K128 Rec` | `Prior MRR@25` | `Syn MRR@25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H2-EnvedaExt`** | `110` (`107 / 3`) | `450` | `108` | `0` | `329.6` | `38` | `7` | `0` | `102` | `9,488` | `3 / 107` | `.00042` | `.00435` |
| **`H2-ExtZeroCE`** | `97` (`77 / 20`) | `156` | `77` | `22` | `370.1` | `5` | `12` | `35` | `21` | `3,628` | `56 / 77` | `.23828` | `.21751` |
| **`H2-MultiplexHeavy`** | `300` (`200 / 100`) | `1,323` | `151` | `150` | `547.4` | `0` | `113` | `10` | `173` | `1,069` | `80 / 200` | `.04832` | `.03187` |
| **Total `H2`** | **`507` (`384 / 123`)** | **`1,929`** | **`336`** | **`172`** | — | **`43`** | **`132`** | **`45`** | **`296`** | — | **`139 / 384`** | — | — |

### 2.3 Honest Caveats & Next Scoring Step

1. **Legacy negative-table exposure caveats (zero positive exposure everywhere):**
   - `H2-EnvedaExt`: `79/110` keys appeared as negatives in legacy `data/decoys/{mined,hard}` (`31/110` have `0` negative exposure; `110/110` have `0` exposure in V4 zero-exposure engines & `Stage2-v5`).
   - `H2-ExtZeroCE`: `CASMI-2017` contributes `20` positive-unexposed keys (`4` also unexposed to legacy c2/F0 negatives per `casmi1617_screen`); `gnps_ext` (`52`) and `MassSpecGym` (`25`) have `0` exposure.
   - `H2-MultiplexHeavy`: `300/300` are `CC0-1.0` Orbitrap multiplex conjugates (positive mode only), with `0` exposure to any model.
2. **Why `candidates_db.parquet` (`3.11M` rows) is critical (not just prior top-128!):** On `H2-EnvedaExt` (`102/107` `syn<=5`, `med_cands=9,488`) and `H2-MultiplexHeavy` (`173/200` `syn<=5`), **popularity-only top-128 reaches only `3/107` and `80/200` C2 truths (`prior_MRR = .0004` and `.0483`)** — matching the true Kaggle hidden-test obscurity regime (`prior-only LB = .119`). When `E2E v10.2` (`27729`) finishes, run full Stage-1 spectral retrieval (`inverse` / `E2E` bi-encoder over `candidates_db.parquet`) -> `K=128` shortlist -> zero-shot `E2E v10.2` + `Forward-v4` + `TreeCross-v7b` + `Writer v4/v5` + `Stage2-v5.x` vs legacy `stage2_score`!

---

## 2026-11-27 Update: Sealed One-Shot Zero-Shot `H2` Read (`407` Queries, `ce_masked`)

### 3.1 Exact Protocol, Receipts & Compute Cost

Evaluated BOTH **legacy `v7-fix`** (`stage2_score`: full 184-feature `casmi-overlay-s2o-nbl-mk-em1-safe-fix` including `forward.pt` + `readout.pt` + `omni/ema_2822.pt` + `anb_*`, scored via the frozen overlay's exact `casmi.rank.predict`) AND **`active-v7`** (`E2E v10.2` `norag+rag` + `Forward-v4-cascade` + `TreeCross-v7b` `norag+rag+bi` + `Writer v4+v5+PMI` + ALL 6 exported `Stage2-v5.3` bundles in `data/tmp/stage2_v53_e2e_v10_2_bundle/`, strictly zero-shot with ZERO H2 fitting/tuning) on the **EXACT SAME locked `K=128` shortlist** (`51,523` rows across `406` readable / `407` total queries; `1` unreadable query `H2_0120` with unknown adduct `[M-H2+H]+` scored `0.0` for all models).

- **Scope:** `H2-EnvedaExt` (`110` Q) + `H2-ExtZeroCE` (`97` Q) + `H2-MultiplexHeavy` C2 (`200` Q) = **`407` queries (`280` scaffold families)**, `ce_mode=ce_masked` (`0%` CE).
- **Zero-Exposure Runtime Proof:** `4,121,521`-row Stage-1 pool (`2,739,901` DB + `1,412,279` generated C3) had **`0` truths in `data/library`** (`truths_in_library = 0`, `387` truths in pool = `384` C2 + `3` generated C3 rescues). Live `LibrarySidecar` (`donor_width=25`, `iso-rag-sidecar-v3` + `iso-rag-topology-v2`, copy-quarantined against `data/library`) retrieved purely spectral analogs.
- **Stage-1 `K=128` Shortlist Recall (`shortlist_k128.parquet` SHA-256 `b1170567...`):**
  - `H2-EnvedaExt`: `101 / 110` (`91.8%`; C2 recall `101 / 107 = 94.4%`)
  - `H2-ExtZeroCE`: `79 / 97` (`81.4%`; C2 recall `75 / 77 = 97.4%`, plus `4` generated C3)
  - `H2-MultiplexHeavy` (C2): `180 / 200` (`90.0%`)
  - **ALL:** **`360 / 407` (`88.5%`)**
- **Engine Score Coverage (`51,523` rows):** Legacy `stage2_score` `100.0%`, `omni_total` `99.95%`, `E2E v10.2` (`norag/rag/p_absent`) `99.95%`, `Forward-v4-cascade` `99.95%`, `TreeCross-v7b` (`norag/rag/bi`) `99.95%`, `Writer v4/v5 (+PMI)` `99.88%` (`51,463/51,523`), zero `pc_sids`.
- **Jobs & Measured Cost:** CPU `prepare` `27744` (`4 s`, `2.28 GB`), CPU `build-pool` `27760` (`110 s`, `4.53 GB`), GPU `legacy-s1-s2` `27763` (`500 s`, `7.9 GiB` anon, `16.7 GiB` VRAM) + CPU `ranker_s2` finish `27765` (`12 s`, `4.38 GB`), CPU `pack-v7-cpu` `27772` (`9 s`, `1.08 GB`), GPU `Forward-v4` `27768` (`108 s`, `2.8 GiB` VRAM), GPU `E2E v10.2 + TreeCross-v7b` `27774` (`174 s`, `3.2 GiB` anon, `23.8 GiB` VRAM, `73%` GPU busy), GPU `Writer v4+v5` `27775` (`129 s`, `2.5 GiB` anon, `3.1 GiB` VRAM), CPU `rank-and-report` `27776` (`4 s`, `0.38 GB`). Report artifact: `data/tmp/h2_zeroshot_eval_20261127/report_v53_e2e_v10_2/h2_zeroshot_report.json`.

### 3.2 Paired Zero-Shot `H2` MRR@25 Results (Canonical `mkey` Dedupe, Expected Ties, Family-Clustered 95% CIs)

| Model / Bundle (`ce_masked`, paired `K=128`) | **ALL (`407`, 280 fam)** | **Δ vs `s2` [95% CI]** | **`EnvedaExt` (`110`)** | **`ExtZeroCE` (`97`)** | **`Core 207`** | **`MultiplexHeavy` (`200`)** | **`>=550 Da` (`122`)** | **`syn 1..5` (`247`)** | **`lit=0` (`303`)** | **`Neg` (`43`)** | **`Na+` (`88`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `prior_score` (popularity only) | `.10684` | `-.5359 [-.608,-.469]` | `.00269` | `.25813` | `.12239` | `.09075` | `.15006` | `.05654` | `.03564` | `.03753` | `.06521` |
| Legacy `s1_inv_max` | `.29104` | `-.3517 [-.405,-.301]` | `.53443` | `.15268` | `.35554` | `.22428` | `.21367` | `.36010` | `.30909` | `.45972` | `.20572` |
| Legacy `s1_fwd_ll` (`Fwd-v2`) | `.50310` | `-.1397 [-.175,-.107]` | `.75718` | `.24205` | `.51579` | `.48997` | `.47715` | `.60800` | `.54621` | `.77584` | **`.48070`** |
| Legacy `omni_total` (`ema_2822`) | `.52472` | `-.1181 [-.149,-.089]` | `.80960` | `.25423` | `.54935` | `.49922` | `.51608` | `.63206` | `.56767` | `.78237` | `.50885` |
| **Legacy `stage2_score` (`v7-fix`, BASELINE)** | **`.64278`** | **BASELINE (`57.25%` top-1)** | **`.85606`** | **`.53259`** | **`.70448`** | `.57892` | `.62406` | `.70714` | `.63278` | `.85388` | `.61637` |
| Standalone `E2E v10.2` (`norag`) | `.53450` | `-.1083 [-.146,-.075]` | **`.82775`** | `.25849` | `.56100` | `.50707` | `.49105` | **`.65669`** | **`.58414`** | `.74873` | `.52007` |
| Standalone **`E2E v10.2` (`rag`)** | **`.54456`** | `-.0982 [-.132,-.069]` | `.82271` | `.31282` | **`.58377`** | `.50397` | `.51339` | `.65413` | `.58184` | `.76562` | **`.52467`** |
| Standalone `Forward-v4-cascade` (`fwd_ll`) | `.49666` | `-.1461 [-.183,-.114]` | `.75737` | `.24179` | `.51577` | `.47688` | `.47137` | `.60524` | `.54273` | **`.78029`** | `.43144` |
| Standalone `TreeCross-v7b` (`norag`) | `.41960` | `-.2232 [-.269,-.185]` | `.68706` | `.20779` | `.46247` | `.37522` | `.37301` | `.51753` | `.45474` | `.67467` | `.34032` |
| Standalone **`TreeCross-v7b` (`rag`)** | `.50834` | `-.1344 [-.174,-.099]` | `.75881` | `.29173` | `.53993` | `.47565` | **`.53047`** | `.59907` | `.52835` | `.77190` | `.44460` |
| Standalone `Writer v4` / `Writer v5` | `.49025 / .46984` | `-.1525 / -.1729` | `.71256 / .71028` | `.30725 / .32626` | `.52263 / .53033` | `.45673 / .40724` | `.40193 / .38109` | `.57414 / .53412` | `.50638 / .48179` | `.68420 / .70030` | `.42701 / .40168` |
| **`Stage2-v5.3 capped_prior_k128_s1`** | **`.65002`** | **`+.00723 [-.0159,+.0295]`** | `.85152` | `.52406` | `.69807` | `.60028` | `.61800` | **`.73050`** | `.64247` | `.86642` | `.60950` |
| `Stage2-v5.3 capped_prior_k128_s1` (`mask_writer`) | `.63745` | `-.00534 [-.0291,+.0181]` | `.84939` | `.51623` | `.69328` | `.57966` | `.62545` | `.71217` | `.62643` | `.83907` | `.61143` |
| **`Stage2-v5.3 capped_prior_shelf_s1`** | **`.64821`** | **`+.00542 [-.0185,+.0277]`** | `.84318` | `.51927` | `.69140` | `.60350` | `.62614` | `.72912` | `.64266` | **`.87001`** | `.61142` |
| `Stage2-v5.3 capped_prior_shelf_s1` (`mask_writer`) | `.63782` | `-.00496 [-.0263,+.0163]` | `.84545` | `.51541` | `.69080` | `.58299` | **`.63594`** | `.71691` | `.62964` | `.85168` | **`.61741`** |
| `Stage2-v5.3 capped_prior_shelf4` (no S1) | `.63660` | `-.00618 [-.0315,+.0172]` | `.83879` | `.50261` | `.68126` | `.59038` | `.61442` | `.72389` | `.63216` | `.86544` | `.61124` |
| `Stage2-v5.3 nopop_k128_s1` | `.63923` | `-.00355 [-.0301,+.0205]` | `.83977` | `.47574` | `.66919` *(SIG-)* | **`.60823`** | `.62647` | `.72386` | **`.64594`** | `.86512` | `.61327` |
| `Stage2-v5.3 nopop_shelf_s1` | `.63533` | `-.00745 [-.0335,+.0169]` | `.83434` *(SIG-)* | `.47692` | `.66685` *(SIG-)* | `.60271` | `.61888` | `.71910` | `.64029` | `.86628` | `.60481` |
| `Stage2-v5.3 nopop_shelf4` | `.62067` | `-.02211 [-.0497,+.0037]` | `.83212` | `.44102` *(SIG-)* | `.64885` *(SIG-)* | `.59150` | `.60823` | `.71860` | `.63120` | `.85741` | `.58035` |

- **True-First Preservation (`ALL 407`, baseline `233` top-1s):** `capped_prior_k128_s1` and `capped_prior_shelf_s1` both preserve **`210 / 233 = 90.13%`** (`21` gained vs `23` lost; `231` top-1s).

### 3.3 Key Zero-Shot Scientific Conclusions (Zero Spin)

1. **`Stage2-v5.3` (`capped_prior_k128_s1 = .65002`, `capped_prior_shelf_s1 = .64821`) beats legacy `stage2_score` (`.64278`) overall (`+.0072 / +.0054`, CI overlaps 0), with large directional wins in the realistic obscurity/heavy regime:** `+0.0214 / +0.0246` on `H2-MultiplexHeavy` (`nopop_k128_s1 +0.0293`), `+0.0234` on `syn 1..5` (`n=247`, closest to Kaggle C2 popularity), `+0.0099` on `lit=0` (`n=303`, `nopop +0.0132`), `+0.0357` for `nopop` on `syn=0` (`n=72`), `+0.0206` on `<350 Da` (`n=205`), and `+0.0161` on negative mode (`n=43`).
2. **CRITICAL FALSIFICATION — Do NOT deploy global `mask_writer=True`:** On `H1`, `mask_writer=True` gained `+.044` solely because `31%` of `H1` queries lacked Writer scores. On `H2` (where live `Writer v4/v5` covers `99.88%` of rows cleanly), `mask_writer=True` **hurt EVERY single `Stage2-v5.3` bundle** (`-.0126` on `capped_prior_k128_s1`, `-.0104` on `capped_prior_shelf_s1`, `-.0275` on `nopop_k128_s1`, and **SIG- `-.0319 [-.0607,-.0074]`** on `350–550 Da`). It only helped on `>=550 Da` (`+.0098` to `.63594`) where standalone Writer degrades (`.402 / .381`).
3. **Why `capped_prior` beats `nopop` (`+.011` overall, `+.029` on `Core 207`):** On `syn 6..54` (`n=83`), `nopop` suffers a **SIG- `-.0891 [-.1436,-.0248]`** regression vs legacy `stage2_score` (`.5486` vs `.6376`), whereas `capped_prior_k128_s1` holds `.6195` (`-.0181`, ns) while still beating legacy on `syn 1..5` (`+.0234`) and `lit=0` (`+.0097`). Including `s1_*` features adds **`+.0134` overall** (`k128_s1 .6500` vs `shelf4 .6366`).
4. **Live `LibrarySidecar` RAG works strongly at 0% exact library overlap:** Even with `0` truths in `data/library`, spectral-analog RAG lifts standalone `E2E v10.2` from `.53450 -> .54456` (`+.0101` overall, **`+.0543`** on `H2-ExtZeroCE`, beating legacy `omni_total .52472` by **`+.0198`** overall and **`+.0344`** on `Core 207`) and lifts `TreeCross-v7b` by **`+.0887`** (`.41960 -> .50834`), making `tc_rag` (**`.53047`**) the **#1 single standalone engine on `>=550 Da` heavy molecules**!
5. **Exact physics & ranker headroom still left on the table:**
   - **`Forward-v4-cascade` (`fwd_ll .49666`) vs legacy `Fwd-v2` (`.50310`):** Exact tie on `H2-EnvedaExt` (`.7574 vs .7572`), exact tie on `H2-ExtZeroCE` (`.2418 vs .2421`), wins negative mode (`.7803 vs .7758`), and **100% of its `-.0064` gap is `[M+Na]+` (`-.0493`: `.4314 vs .4807`)** — directly validating why `Forward-v4.4/v4.5` exact-DAG (`[M+Na]+` `+2x` on H1) complements `v4.0`!
   - **Why legacy `stage2_score` still matches/edges `Stage2-v5.3` on `H2-EnvedaExt` (`.8561 vs .8515`) despite weaker standalone engines (`omni .810` vs `E2E .828`):** Legacy `ranker_s2` consumes per-peak neural **`fwd_readout` (`43.6%` of legacy gain)** + **withhold-own analog Tanimoto (`anb_t1/tmax5/max/wmean`)**, neither of which `Stage2-v5.3` currently ingests. Adding a per-peak readout head on `Forward-v4` and/or `anb_*` features (tested on W1 OOF, never tuned on H2!) is the clearest remaining Stage-2 ceiling gap.
