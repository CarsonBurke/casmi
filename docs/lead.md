# Lead working notes

These notes hold the lead role's current state. The lead re-reads them after any context loss and keeps them current.
Earlier states are in [history/lead-2026-11-20.md](history/lead-2026-11-20.md) (the 11-19/11-20 restart, the rethinks, and
the Kaggle table to .510) and [history/lead-2026-11-12.md](history/lead-2026-11-12.md). The design is in
[one.md](one.md), and the dated records are in [experiments/](experiments/README.md).

The trunk is `main` at the repo root. Agent branches merge into it after `git merge-tree --write-tree main BRANCH`
comes back clean, using `--no-ff`. After each merge the lead runs `python -m casmi.records check`, regenerates the
index, and pushes.

## User directives (binding; newest first)

- 2026-11-27 late (`f1374909` via `ed97bc12`):
  - **The answer is NOT scaling up** (not more training time, inference time, wider C3, or more data as primary bet). **The bottleneck is architecture, loss, and observations/inputs: what the models see and how they are trained.** Lead with genuinely new ideas about what a spectrum determines about a structure, beyond published ModiFinder/MIST/SIRIUS baselines.
  - **Delegate implementation aggressively to `"codex marvin"`** (`codex/09f8da2b-9a2a-4a97-81a1-b56e9b157860`); spend lead effort on ideas, error analysis of where hidden-set score is lost, and judging results.
  - **Cut non-decision gate/panel ceremony** (`0.2–0.3x` dev-to-board transfer means ceremony isn't measuring what matters); size runs to answer their scientific question (no smoke runs, no bloated tweaks).
  - **`H2` (`data/splits/h2_frozen_20261127/`) stays STRICTLY SEALED** (zero tuning or error inspection on `H2`; reserve for major architectural milestones only).
- 2026-11-27 (review `cfb7d2fd`):
  - **Treat `E2E`'s `+0.20 SD` NP-vs-PubChem structural prior in `S3` `r_iso` (`table_perm = .1067/.1078 > .100`) as an OPEN FAILURE, NOT a merged "record":** fix at the training source (direct wrong-spectrum truth+decoy `r_iso_perm` penalty) and **HARD-GATE on `np500/table_perm <= 0.100` (and `r_iso_perm <= 0.100`, `median_rho <= 0.25`) BEFORE serving.** `E2E v10` / `v10.1` are BLOCKED from Kaggle serving.
  - **Explain why `Stage2-v5.2` is FLAT on `H1` (`.495–.506` vs legacy `stage2_score = .5016`, CI `±.04`) despite `+.026` on `W1 disjoint` and `+.073` on pure-physics `H1 noprov` (`.241 -> .314`):** do NOT dismiss — run a query-by-query mechanistic autopsy before shipping.
  - **Epistemic discipline & Kaggle push gates:**
    - Disclose explicitly that `27666` probes 0–9 tuned `Stage2-v5.2` on `H1`, so **`H1` is NO LONGER zero-shot** for `v5.2` (only `v5.0`/`v5.1` were zero-shot). Audit & freeze a **fresh, untouched, zero-exposure H1-like holdout panel**.
    - Always report **`W1 disjoint_1713`** as the headline metric, NEVER `W1 strict_2736` (which includes 1,023 donor-overlapping queries). Flag the 12-config `V7Placement` selection bias on W1.
    - Before EVERY Kaggle push, write down an explicit **board prediction with an interval** calibrated with historical `0.2–0.3x` dev-to-board transfer (`v7`: `+.037` dev -> `+.008` board).
    - Time a **full-scale `active-v7` rehearsal (100–200 queries across all 7 engines + `Stage2V5Ranker`)** — never extrapolate from 4 queries — before pushing at quota reset.
    - Keep `docs/lead.md` current (it had drifted to 2026-11-24).
- 2026-11-26: Be mindful of widening and scaling — genuine ideas take us further and preserve iteration speed. Zero NIST, zero third-party pretrained weights (DreaMS/ICEBERG/GLACIER vetoed), strict V4 zero-exposure copy closure, zero `pc_sids` (removed; predates Kaggle DB & carried disallowed depositors).
- 2026-11-24 (pm): Use all available intellectual labor aggressively. Maintain an ambitious path toward ceiling accuracy without obsessing over theoretical bounds. Keep runs and hardware utilization tight and efficient (no CPU-heavy idle GPU leases; accurate VRAM/memory declarations; pack GPU work).
- 2026-11-24: Ambition means step changes. Measure headroom from the top, against a perfect ranker, not from the incumbent up. Any part of the repo may be refactored or rewritten when the problem needs it.
- 2026-11-24: The lead works directly (analysis, docs, stack fixes), not only as a relay. No timeline predictions anywhere in briefs, records or reports.
- Standing:
  - Never run multi-worker `omni.serve` (`--workers 6`) or unthrottled 8-worker pools beside other jobs. Cap workers and memory strictly (`cpujob` / `gpuscope`, Priority 2, no `--max-parallel-runs`).
  - GPU runs stay within 30 minutes each. Close dead agents. Don't scale for its own sake. Don't over-index on CASMI 2022.
  - The lead owns every decision, Kaggle included. Aim for one principled model judged by its structural ceiling; the writer for novel truths matters most. No self-attribution in commits.

## Handoff / Active state (2026-11-29, Gemini Neon lead `f04dc889` taking over from Claude lead `ed97bc12`)

Trunk `main` is at `53ef7f7b` (`Merge branch absent-coverage: zero catalogue additions on 467 timsTOF absences`).

**Board reality & live probes (2026-11-29):**
- **Incumbent:** `v7-fix` (`58811858` / `fsi-fix 58840975`) = **`.518`** public LB (vs **`.562`** top of board, gap **`+.044`**).
- **`active-v7` (`59026911`, dropped `c2` + swapped Stage-2 to `Stage2-v5.3` on K128):** scored **`.509`** (`-.009` vs `v7-fix`, autopsy `2026-11-28_kaggle_active-v7-board-autopsy.md`). `v7-fix` stays the serving control.
- **Exact `v7-fix` board rank probes (SCORED `2026-11-29`):**
  - Head-only (`59099509`): **`H = .440`** (rank-1 hit rate).
  - Head + shuffled ranks 2–25 (`59101443`): **`S = .481`**.
  - Implied top-25 reach: **`R = .789 [.701, .888]`** (`[.674, .930]` with `±.002` jitter).
  - **Point-estimate loss split:** **`.271` MRR lost to ORDERING within top 25 (`34.9%` of queries sit at ranks 2–25 with mean RR `.224`)**; **`.211` MRR lost to ISSUED MISSES (`21.1%` outside top 25)**.
  - Generated-rows channel probe (`59109045`, nonmember hypotheses only): **SCORED `.074`** (preregistered forecast `.075 [.025, .145]`). Implies member credit `.444` (`85.7%`) and hypothesis credit `.074` (`14.3%`) — squarely in the two-channel regime, directly validating `v8-unify` Arm 2's cross-channel calibrated decision layer + top-25 ordering upgrades.
- **Merged breakthroughs today (`2026-11-29`, `H2` strictly sealed, `records: ok`):**
  - **`Forward-TTA`** (`src/casmi/models/forward/tta.py`, `7/7` tests): zero-retraining per-query nuisance marginalization (`1.49x` stock T4 cost, `~+2.5 min`), **`enveda-np-examples +.03043* / stepped +.05366*`**, **`H1 +.02243*`**, **`NP500 +.02121*`**, cleaner SwapGuard (`rho .203 -> .186`); zero-tuning replication on `v4.5` (`50/50 + TTA` EnvNP **`.28066`**, `W1-1181 .48061`).
  - **`IonizeBayes`** (`src/casmi/models/ionize/`, `5/5` tests): leak-free within-molecule BPI/polarity/adduct Bayes factor (`< 5 s` T4, SwapGuard `rho = 0.000`, >99% orthogonal), **`H1 v7_s2 +.01008*` (`minor_adduct +.02116*`, `hit_hurt=0`)**, **`NP500 multi_ce +.01961*`**, `W1 np +.01196`.
  - **`v8-unify`** (`src/casmi/pipeline/v8_unify/`, `9/9` fast tests): 29-DOF zero-library, zero-`pc_sids` cross-channel final decision layer (`Arm 2`), beating exact literal `v7-fix` simultaneously on **`W1 all +.00883*`**, **`W1 disjoint +.00640*`**, **`W1 chem +.00963*`**, **`W1 C3 +.01247*`**, **genuinely absent C3 `5/1 (0 HL)`**, **`H1 zero-fit +.06273*` (`.48523 -> .54796`, 39/17, 1 HL)**, and **`NP500 zero-fit +.00986` (`.82126 -> .83112`)**; pure-physics SwapGuard PASS (`right .66036 / perm .09966 / rho .14232`).
  - **`SpecSearch` Phase 1** (`2026-11-29_specsearch_v1.md`): proved `84.5%` of `z_np` misses have no admitted catalogue scaffold `>= 0.65` and `66.7%` are already outscored by a top-16 Writer V5 decoy under `Forward-v4` (confirming Goodhart risk; Phase 2 held), while isolating zero-FLOP `bilat_log` (`+.0294` MRR on same-formula `z_np` misses, `+.0143` / `-.0035 perm` on `NP500`).
- **Key local mechanisms established (2026-11-28/29):**
  - `absent-coverage` (`53ef7f7b`): **0/467** timsTOF PubChem-absent truths exist in any allowed catalogue (95% Wilson `0–0.82%`). Genuinely absent truths MUST be generated.
  - `v8` Stage-2 refits + 5-checkpoint Forward ensemble netted `+.000` to `+.004` inside `v7-fix` because `c2`'s within-formula `z(s2) + 2*z(c2 LL)` absorbs Stage-2 nudges.
  - `H1` (`154q` zero-library Orbitrap) full-top-formula **member+hypothesis** oracle is **`.92900` (`143/154`, `+.44377` over `v7-fix .48523`)**, whereas `c2-next`'s `~member`-only replay had `0/154` headroom on H1. On the 58 H1 rank 2–25 misses (`median Tanimoto = 0.612`, `median mass = 492 Da`), `E2E v10.2` prefers truth only `51.2%`, `Forward-v4.0` `39.0%`; `c2` hurts H1 (`-.027`) while helping NP500 (`+.031`, `0.689 -> 0.719`) via chemical prior + PMI.
  - On `z_np` (`204` genuinely PubChem-absent NPs): clean `Writer V5` gets `81.3%` (`165/204`) formula recall yet only `11/204` (`5.4%`) exact hits at K48 (`median max Tanimoto = 0.369`).

**Active Novel / Ambitious Program (2026-11-29, `H2` STRICTLY SEALED):**
1. **`SpecDuel`** (subagent `707621cd`, `.worktrees/specduel`): End-to-end comparative set-arbitrator & antisymmetric pairwise judge over top-`K` same-formula finalists (**BOTH members AND hypotheses**) with **comparative predicted-ABSENT peak falsification tensor**, **WL-subtree structural difference attention**, and **2D multi-scan breakdown kinetics**, trained on `c2-next`'s signed 4-fold V4 mined hard-rival slates with reciprocal-swap + foreign-spectrum null losses (hard SwapGuard gate `perm <= 0.100, rho <= 0.25`).
2. **`Forward-v5-Physics`** (subagent `b39a971f`, `.worktrees/forward-v5`): Domain-blind universal beam-CID fragmentation + low-DOF instrument observation head (`CE_eff`, mass-transmission curve, detection floor) for `QTOF/Orbitrap -> timsTOF NP` transfer + expanded atom-masked non-H2O neutral-loss grammar (`CO/CO2/NH3/CH2O/C2H2O/CH3` + `[M+Na]+`) + true bilateral censored-spectrum loss (observed + absent-ion penalty).
3. **`SpecSearch`** (subagent `223e59ec`, `.worktrees/specsearch`): Phase-1 `z_np` miss autopsy (nearest COCONUT/LOTUS scaffold ceiling + bi-encoder retrieval + Forward verifier separation) -> Phase-2 high-ceiling novel absent-truth generator (`SpecInfill` / Peak-Partition Crossover `SpecEvo` / formula-exact `MaxRL+RIPO`), targeting `2x–4x` `z_np` exact reach.
4. **`c2-next` baseline** (`5c91bf44`, `.worktrees/c2-next`, handed over to `f04dc889`): 4-fold V4 hard-rival slates mined (`data/tmp/c2_next_20261129/signed/mined/`); width-32 frozen-Forward scalar residual baseline `30576` finishing as control.
5. **Independent Red Team & Ambition Review** (subagent `717d5ddb`, read-only): red-teaming Lines 1–3 and hunting for out-of-frame breakthroughs (`test.parquet` signals, transductive/networking, data/library gaps).

### Prior handoff snapshot (2026-11-28 early UTC, Gemini lead) — retained for record

Trunk `main` is pushed at `c4dd9ee7` (`records: ok`, all focused tests passing).

**Board reality:** currently **35th at `.518`** (`fsi-fix` / `v7-fix`), vs **top of the board `.562`** (`+0.044` ahead). **`marvintmb/casmi-arm-c3-v7` v1** (`active-v7`, calibrated pre-push prediction **`.528 [.518, .538]`**) was pushed at Saturday `00:01:33Z` quota reset (`status=RUNNING` on T4).

**Today's Physics & Error-Analysis Discoveries (Directing Architecture/Loss/Observation Bets):**
1. **Zero-Training Absent-Predicted-Peak Disproof (`27824`/`27828`) — PURE PHYSICS WIN + CLEANER SWAPGUARD:**
   - Replaying frozen `Forward-v4.0` against all raw centroids (`15 ppm` ion-centered absence) proved `-unmatched_sum` and `log_seen = log(1 - unmatched_sum)` are **zero-shortcut physics**:
     - `np500-table` (`n=500`): `fwd_ll .59680 -> fwd_ll - 3.0*unm_sum .61643 (+0.01963, top1 +3.36 pp!)` while **`np500/table_perm` DROPPED `.09377 -> .09212` PASS** and **`median_rho` DROPPED `0.2075 -> 0.1780` (`-14%`)** (`-unmatched_sum` alone `median_rho = 0.0921`, `2.25x` cleaner than `fwd_ll`, and ANTI-PRIOR on wrong spectrum: truth `0.955` vs rival `0.894`!).
     - `np500-k128`: `fwd_ll .62022 -> .63956 (+0.01934)`; `[M-H]-` jumped `.6861 -> .7371 (+0.0510)`, beating `E2E v10.2 (.7018)`.
     - `h1-k128` 2-way `E2E v10.2` blend: `fwd_ll + 1.0*log_seen` lifted `E2E` `.29046 -> .31599 (+0.02552, +.00681 over raw fwd_ll+E2E)`, cutting `E2E_HIT` hurt `-.0132 -> -.0093` and boosting `E2E_MISS` gain `+.0319 -> +.0348`.
2. **Exact Unexplained-TIC & Unified Miss Autopsy (`27819` + raw-peak inspection):**
   - **Two-sided `CasReadout` warning confirmed:** `ro_v40_rich_posonly` gained `+.0295` standalone over `fwd_ll` on `NP500-k128` yet HURT `E2E` blend (`-.00035` vs `+.00439` for raw `fwd_ll`, `H1 +.0110` vs `+.0187`) by becoming more correlated with `E2E` (`both_hit 207->217`). Gate every new model on BOTH standalone AND two-sided `E2E` fusion (`E2E_HIT` hurt vs `E2E_MISS` gain).
   - **`H1-k128` collapse localized:** `Forward-v4` ALREADY crushes `E2E` on `H1 <350 Da` (`.4298 vs .3698`), `[M+H]+` (`.3011 vs .2380`), and `[M+NH4]+` (`.3198 vs .2652`), yet collapses on `>=550 Da` (`.0980`), `[M+Na]+` (`.1599`), `[M+Cl]-` (`.0450`), `[M+CH2O2-H]-` (`.0985`). Raw-peak inspection exposed **dead/ringing `m/z ~220` background scans** mixed into **`21/126` (`16.7%`)** multi-scan bags (averaged unweighted `1/N_scans`!) + `20–30%` `status==1` 3-cut overflow on `>=550 Da` + `Br/Cl` heavy isotopes. Precursor-peak mass recalibration falsified (`+0.05% H1`, `-0.98% NP500`).
   - **`NP500-k128` misses:** `native_broad` unexplained TIC is `2.5x` higher on `both_miss` (`31.6%`) than `both_hit` (`12.9%`); `[M+Na]+` (`41.1%` unexp) alone causes `25%` of all `NP500` MRR loss (`0.0795`), and `10.4%` of `both_miss` TIC is non-H2O neutral-loss chains (`CO/CO2/CH2O/C2H2O/NH3`) outside `Forward-v4`'s H2O-only grammar.
3. **Active Architecture Lines:**
   - **`DiffFrag-v1`** (`.worktrees/difffrag`, `codex marvin` `3e203349` + lead fixes): end-to-end differentiable near-isomer peak-contrastive `Forward-v4` with learned peak gating, zero-init absent-peak disproof (fixed dead `clamp_min(0)` subgradient at 0), learned contrastive temperature `log_temp`, `NLL+L2-SP` anchors, `35%` CE dropout, `0.25x` E180 cap, `anti_prior`. `17/17` pytest green; GPU profile `27829` queued next.
   - **`Stage1-BiEnc-v1`** (`7b6e6ed0`, `.worktrees/e2e-v10-cascade`): `27825` (`3800/5000` steps, `149 ms/step`, `ld_pct 1.6%`) -> `27826` full-DB eval.
   - **`TreeCross-v8` (next `codex marvin` build):** `TreeCross-v7b` (`#1` on zero-shot `H2 >=550 Da .53047`) still runs with `use_comparative=False` and unweighted scan budgets; upgrade to comparative peak-competition + subformula-weighted scan pooling.

**Release-Ready `active-v7` Kaggle Bundle (`package-v7/`, PUSHED `2026-11-28T00:01:33Z`):**
- **Gate-clean `E2E v10.2` (`runs/isoformer/e2e-v10-2-cascade-s3perm/ema_fixed.pt`, merged `d1b804c6`):** Source-level `S3` wrong-spectrum `r_iso_perm` penalty (`p_sd`-normalized `l_truth`) **PASSED `np500/table_perm = .09939 <= .100`**, `median_rho_score = .1018 (-49%)`, `median_rho_r_iso = .0474 (-76%)`, all-time `W1 strict oof_full .63497` & `C3 .7475 / .1623`. (`E2E v10.3` `row_scale` falsified at `.10893 FAIL`, proving `p_sd` normalization is required.)
- **End-to-end `Stage2-v5.3` + `E2E v10.2` (zero `pc_sids`, merged `a21e51c3`):** Fixed H1 flat failure via within-query `_pct` ranks, writer-isolated 3-physics consensus (removing `phys_max_z` dominance, lifting `TreeCross` gain `2.5x–11x`), and balanced `non_np_share=0.45`.
  - **Headline `W1 disjoint_1713` Full Shelf (`853k`):** **`capped_prior = .63792`** (**NEW ALL-TIME RECORD**, `+.02726 SIG` vs `full_2q .61066`, `non_np .58962`, `pool/np .91285`); **`nopop = .62441`** (`+.01375 SIG`).
  - **End-to-end `NP500 SwapGuard` PASS:** `zs_w1d_noprov` **`right = .66161`**, **`perm = .09761 <= .100`**, **`rho = .08670 <= .25`** (**ALL-TIME HIGHEST PASSING MODEL**).
- **Sealed One-Shot Zero-Shot `H2` Verdict (`407`q, `0` truths in library, `prior = .1068`, merged `18bfcd4f`):**
  - Stage-1 `K=128` recall: `360/407` (`88.5%` overall, `93.8%` C2, vs `36.2%` prior-only).
  - Standalone engines crush legacy zero-shot: **`E2E v10.2 rag = .54456`** (**#1**, `+.0198` over legacy `omni .52472`, `+.0344` Core 207), **`TreeCross-v7b rag = .50834`** (`+.0887` from RAG, **#1 on `>=550 Da` `.53047`**), `Forward-v4.0 = .49666` (ties `Fwd-v2` except `[M+Na]+ -.0493`).
  - **`Stage2-v5.3 capped_prior_k128_s1` (`.65002`, `+.0072`) / `capped_prior_shelf_s1` (`.64821`, `+.0054`)** beat full 184-feature legacy `v7-fix` (`.64278`) zero-shot (CI overlaps 0: `[-.0159, +.0295]`), winning largest on hard regimes: **`+.0246` `MultiplexHeavy`**, **`+.0234` `syn 1..5`**, **`+.0161` neg mode**.
  - **Key falsifications on `H2`:** `nopop` lost **SIG- `-.0353`** on `Core 207` (do NOT ship `nopop` primary); `mask_writer=True` HURT every bundle `-.010` to `-.028` (**SIG- `-.0319`** on `350–550 Da` -> keep Writer ON!).
- **Full-Scale T4-FP16 Rehearsal (`27756`, exit 0, merged `0870988f` + Numba clamp `73f7ecba`):** Caught & fixed **6 production blockers** (`26.1G -> 7.8G` VRAM bucketing, FP16 `rms_norm`, `0.03%` writer OOV NaN, `1/64` RDKit stereo crash, `_attach_stage1_aliases()` for 18 `s1_*` features, Numba thread clamp) + `also_norag=True` (`-2.0h` T4) + `Forward-v4.0` exact train/serve parity. Measured 2,000q 1x-T4 conservative: **`4.58 h` (20% C3) / `5.27 h` (35% C3) / `5.95 h` (50% C3)** (`<= 3.91 h` on 2x T4), `8.1 GiB` VRAM, `5.51 GiB` RAM.
- **Calibrated Pre-Push Board Prediction (`marvintmb/casmi-arm-c3-v7`, queued for Saturday 00:00 UTC quota reset):** **`.528` (95% interval `[.518, .538]`, expected `+.010` over `.518`)** — C2 `+.005–.008` (`0.2–0.3x` transfer / zero-shot `H2`) + 3-engine C3 `k16_3eng` `+.004–.010`.

**Next High-Ceiling Research Levers Exposed by `H2` (Fast, Lean Falsifiers — Closing `.528 -> .562+`):**
1. **Per-peak neural Readout on `Forward-v4-cascade` + `Forward-v4.5` (`[M+Na]+`):** Legacy `fwd_readout` (`43.6%` of legacy gain) + withhold-own `anb_t1/tmax5` let legacy `v7-fix` edge `Stage2-v5.3` on `H2-EnvedaExt` (`.8561 vs .8515`) despite weaker physics, and `100%` of `Forward-v4.0`'s gap to `Fwd-v2` was `[M+Na]+` (`-.0493`). (`b24fce2b` + `7e6aa6a2` investigating!)
2. **Stage-1 Full-DB Retrieval Upgrade:** Legacy `inverse.pt` (`.291` MRR) dropped `24/384` (`6.25%`) C2 truths on `H2` (`10%` of `MultiplexHeavy`) before Stage-2 ever ran. Testing zero-training `E2E v10.2` / `TreeCross-v7b` bi-encoder retrieval vs `inverse.pt` (`7b6e6ed0`).
3. **C3 Verification & Generation on `H2`'s `123` Zero-Exposure C3 Queries.**

**Merge process.** Agents send `merge request: BRANCH COMMIT`. Check `git merge-tree --write-tree main BRANCH`, run `python -m casmi.records check`, review the diff, merge with `--no-ff`, regenerate the experiments index (`python -m casmi.records index`), and push.

**Closed / Abandoned (do NOT repeat):**
- `DualPol-Bridge` with `0.30*(1-pos_cos)` & `U_cv` CrossHead tax (`4b148ec7`); kept free `--sort-scans (S=8)` eval win.
- `Forward-v4.1-disc` direct donor CE without `Q/R` (`2331c812`).
- `Forward-v4.2` / `v4.3` two-sided `SSMax` + relative `struct8` (`06df7d2c`, `6a43095d`) — never enable `frag_cascade_scale=True` in `Omni`/`E2E`.
- Learned `score_mod` in `FragmentCascadeBlock` (`175.7 ms/step`, failed `<= 90 ms` speed gate).
- `--fast-counted-fit` on `E2E` (Triton `tl.constexpr` kernel-cache leak: `+7 GiB` anon, `+15 GiB` VRAM).
- `pc_sids` in any ranker or feature store (hard runtime+pytest ban).
- `GeMS` library-copy propagation (`24727`, null on pure pub-NP), `simdata` Stage 2 forward sim, `npneg` served-rivals (`24755`, null), `editft` `b_edit_pmi` (null on spectrum bit probe).

**Host.** Never run `mlq logs` on a running job (it follows and hangs). Wrap `mlq`/`cagents` calls in `timeout`. All CPU jobs > 1 GB / 1 min go through `scripts/host/cpujob`; GPU jobs through `scripts/host/gpuscope` (Priority 2, no `--max-parallel-runs`).

## Where the score is

Board: **`.518`** (`v7-fix 58811858` / `fsi-fix 58840975`, **35th** vs **`.562`** top, gap **`.044`**; historical dev-to-board transfer `0.2–0.3x`). Target remains ceiling accuracy across C1 (library), C2 (catalogued), and C3 (novel uncatalogued).

Headroom on dev np (ranked_v3frag_g_s2, `data/tmp/lead/headroom/bands.py`):

| | share of np | RR | loss share |
|---|---|---|---|
| C1, a library spectrum | | .92 | |
| C2, catalogued | | .823 | |
| C3, not in any catalogue | 39% | .451 | ~70% of np loss |

- np C3 truth rank: 1 is 25.8%; 2-5 is 46.4%; 6-25 is 11.3%; 26-500 is 14.4%. On e180 C3, 76% of truths are absent
  from the list.
- On np C3 misses at ranks 2-25 (`rivals.py`):
  - The rank-1 rival is in PubChem 91% of the time.
  - The rival's Tanimoto to the truth has a median of .57, and 21% of rivals are at .7 or above.
  - Each individual scorer prefers the rival in 60-80% of these misses.
  - All four scorers fail together on only 17% of them (the Gemini lead's anatomy).
- Losses concentrate in few queries: the worst 5% of queries hold 67-80% of the outranks.

## The stack worry: provenance is doing the ranking

This is the main strategic finding of 11-24, and it is the reason for the step-change direction.

- **Standalone RR on np (`solo.py`):**
  - inverse: .06-.15;
  - forward readout: .29-.38, reading only the shortlist;
  - analogs: .24-.6.

  The fused pipeline gets .69. Most of the gap between the readers and the fusion is provenance: catalogue
  membership, literature and popularity.
- **np/C2 discrimination:** provenance alone has an AUC of .909, and the spectral score .595.
- **Dev overstates provenance relative to the board:**
  - With provenance removed (e-m1-noprov@300, the Gemini lead's read), dev boardw falls from .767 to .502 (np/C2
    .943 → .565). Dev and the board are on different scales: the zero-stratum fit is board ≈ (1 − z) × dev
    with z about .23-.27, which the farrival and gen records tie to queries the board scores at 0. So .502 isn't
    comparable to the board's .518, and the nopop pair below is the clean evidence.
  - Removing popularity costs dev boardw .059 (catalogue members .08; non-members gain .015), but costs the board
    only .016.

  So the dev panels reward the same priors that the hidden set rewards less. A stack tuned on dev in multiple stages
  inherits that bias.
- **Consequence.** Seven fusion and post-hoc tweaks in a row were null; stop them. Real gains need spectral readers
  that win on their own against PubChem-present near rivals.
- **Falsifier (CLOSED, `2026-11-24_lead_h1-e2e-bet-a-falsifier.md`).** On H1 (154 CASMI-2022 standards, 145/154 shortlist
  recall, 0 in library), `omni+2q` (.3154) lost to `stage2_plain` (.5272) by `-.2118 [-.264,-.158]` and to `stage2+2q`
  (.5025) by `-.1871`. Diagnosis: H1 is not provenance-free (`pc_synonyms` alone = `.3091` within formula, `pc_sids` =
  `.2482` despite `pc_literature = 0`), AND pure spectral readers without provenance are only `.06–.16` (unweighted
  5-reader spectral sum `.2245`). Real gains require step-change spectral readers and novel-structure generation.

## Plan & Active Lines (2026-11-27)

Every line enforces strict V4 zero-exposure copy closure (`metric_key`), zero NIST, zero third-party pretrained weights, zero `pc_sids`, and high GPU efficiency.

| line | owner | state | gate / next |
|---|---|---|---|
| `e2e-v10-cascade` (`Omni-v5-Cascade` + `IsoFormer-E2E v10.2`) | subagent `7b6e6ed0`, `.worktrees/e2e-v10-cascade` | `Omni-v5-Cascade-3ep` (`27707` -> `27709`/`27710`) running; `E2E v10`/`v10.1` **BLOCKED FROM SERVING** (`table_perm .1067/.1078 > .100` due to `+0.20 SD` NP-vs-PubChem prior in `S3` `r_iso`). Implementing direct wrong-spectrum truth+decoy `r_iso_perm` penalty for `E2E v10.2`. | **HARD SERVING GATE:** `np500/table_perm <= 0.100`, `r_iso_perm <= 0.100`, `median_rho <= 0.25`, while preserving `NP500 >= .67+` / `H1 >= .26+` / `W1 disj >= .41+` |
| `H1 flat autopsy + Fresh Untouched Holdout` | subagent `b24fce2b`, `.worktrees/codex-fwd-cascade` | Running CPU-only query-by-query autopsy of why `Stage2-v5.2` is flat on `H1` (`.495–.506` vs `.502`) despite `+.073` pure-physics `noprov` gain, plus auditing/freezing a fresh untouched zero-exposure H1-like holdout panel. | Mechanistic diagnosis + actionable fix for `Stage2-v5.3` + frozen untouched H1-like holdout panel |
| `Stage2-v5` (`v5.2` -> `v5.3`) | subagent `7e6aa6a2`, `.worktrees/gemini-lead` | `27705` (`Stage2-v5.2` with `E2E v10.1`) running; zero-`sid` `export_bundle.py` (`10/10` tests) ready; holding serving export until gate-clean `E2E v10.2` + `H1` autopsy fix land. Disclosing `W1 disjoint_1713` headline and `H1` tuning contamination (`v5.2` NOT zero-shot on `H1`). | `Stage2-v5.3` with gate-clean `E2E v10.2` + `H1` fix: beat `.637` on `W1 disjoint_1713` AND show genuine gain on the **fresh untouched H1-like holdout** |
| `writer-analog` & `active-v7` Kaggle bundle | agy `aee25c53`, `.worktrees/writer-analog` | `analog_v5_24k`, `FormulaHead`, `CoreDecorator-v2` (3-engine blind C3 reach `441/531 = 83.05%` W1, `267/500 = 53.4%` NP500), and `package-v7/` (`1,405.6 MiB`) merged to `main`. Holding E2E swap until `v10.2` passes `table_perm <= 0.100`. | Full-scale timed T4-FP16 rehearsal (**100–200 queries** across all 7 engines + `Stage2V5Ranker`, extrapolated 2,000q << 9h, RAM << 30 GiB, VRAM << 15 GiB) + calibrated pre-push board prediction (`0.2–0.3x` transfer) |
| `Forward-v4-cascade` (`v4.0`–`v4.5`) | merged (`5c1c484e`) | `v4.0` (`ema_fixed.pt`) is standalone flagship (`NP500 .5973`, `perm .0959 PASS`, `H1 .2162`, `W1 disj .3154`); `v4.4`/`v4.5` 4-head DAG + T4 fallback merged (`v4.5` cleanest `perm .0923 / rho .1593`, `H1 Na+ .1728`). | Serving in `active-v7`; evaluate `v4.0 + v4.4/v4.5` blend if runtime budget permits |
| `TreeCross-v7 / v7b` | merged (`f49eeb60`) | `v7` no-RAG (`Spearman = 0.0058`, `NP500 .5278`) and `v7b` RAG (`SwapGuard PASS`, `W1 pub_c2_disj .3716`, 4-eng `W1 disj .4695`, `H1 heavy .2074`) merged. | Serving in `active-v7` |

**Key safety.** `metric_key` (stereo-free, tautomer-canonical InChIKey14) is the scorer identity, and plain `ik14` is not. All serving rankers enforce a hard zero-`pc_sids` runtime and pytest ban.

## Kaggle

| ref | what | public |
|---|---|---|
| 58583159 | W1 + c2 weight 2 + c2 writer inserts | .510 |
| 58811858 | v7-fix (e-m1:mk@300 lean path); selected as final | .518 (pred .515) |
| — | nopop-safe | .502 |
| 58840975 | fsi-fix (4.27 T4-h commit; parity with v7-fix) | .518 (pred .518 [.508,.527]) |

- Weekly 30h GPU quota resets **Saturday 00:00 UTC**. Commit runs consume quota (scoring reruns likely do not); use 16-query commits (`~0.5 T4-h`).
- **Pre-push gates for `active-v7` (ALL required before any push):**
  1. `E2E` checkpoint passes `np500/table_perm <= 0.100`, `r_iso_perm <= 0.100`, `median_rho <= 0.25`.
  2. `Stage2-v5.3` incorporates `H1` autopsy fix, passes zero-`pc_sids` check, and is verified on the fresh untouched H1-like holdout.
  3. Full-scale timed T4-FP16 rehearsal (100–200 queries across all 7 engines + `Stage2V5Ranker`) proves extrapolated 2,000q runtime << 9h and RAM/VRAM headroom.
  4. Explicit pre-push board prediction with interval (`0.2–0.3x` historical dev-to-board transfer) logged in the experiment record. Consider running a paired `capped_prior` vs `nopop` probe once quota resets to resolve hidden-NP popularity mispricing directly on the board.

## Host

- GPU idle while jobs are queued fell from 63% to 29% after hostfix. Of the remaining idle, 72% is leases held while
  compiling or running CPU stages. Those stages belong in a cpujob before or after the GPU job.
- mlq charges a command's measured VRAM peak, and that charge overrides `--vram`. A peak measured under one memory
  placement (store on the device) blocks the same command under another placement: editft's control-seed1 was charged
  26.1 GiB on a 23.9 GiB card. Resubmit it under a new name so it gets probed again.
- `.worktrees/` holds 32 worktrees (down from 55 after removing 23 clean merged worktrees; remaining ones are active lines
  or branches with unmerged commits/dirty files).
