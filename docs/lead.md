# Lead working notes

These notes hold the lead role's current state. The lead re-reads them after any context loss and keeps them current.
Earlier states are in [history/lead-2026-11-20.md](history/lead-2026-11-20.md) (the 11-19/11-20 restart, the rethinks, and
the Kaggle table to .510) and [history/lead-2026-11-12.md](history/lead-2026-11-12.md). The design is in
[one.md](one.md), and the dated records are in [experiments/](experiments/README.md).

The trunk is `main` at the repo root. Agent branches merge into it after `git merge-tree --write-tree main BRANCH`
comes back clean, using `--no-ff`. After each merge the lead runs `python -m casmi.records check`, regenerates the
index, and pushes.

## User directives (binding; newest first)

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

## Handoff / Active state (2026-11-27, Gemini lead)

Trunk `main` is pushed at `5c1c484e` (`records: ok`, focused tests passing).

**Board reality:** currently **35th at `.518`** (`fsi-fix` / `v7-fix`), vs **top of the board `.562`** (`+0.044` ahead). Historical dev-to-board transfer is **`0.2–0.3x`** (`v7`: `+.037` dev -> `+.008` board). Chasing `+0.02` on famous W1 dev will not close `+0.044` on the board; solving the `E2E` structural prior, the `H1` flat mystery, obscure-NP popularity mispricing (`nopop` vs `capped_prior`), and absent-from-DB C3 ranking is what moves the board. Kaggle weekly 30h GPU quota resets Saturday 00:00 UTC.

**Established on `main` (`5c1c484e`):**
- **Forward (`codex-fwd-cascade`, `v4.0`–`v4.5`):** **`Forward-v4-cascade` (`v4.0`, `runs/forward/v4-cascade-normuon/ema_fixed.pt`)** is the undisputed standalone flagship (`W1 NP 63.64% [+13.3 pp]`, `W1 clean 67.93%`, `NP500 .5973` [`perm .0959, rho .201 PASS`], `H1 .2162`, `W1 disj .3154`). Heavy audit (`27622`) proved V4 embargoed `41.3%` (`3,841`) of `>=650 Da` owners (explaining ~70% of Pub & >50% of `>=650 Da` legacy `Fwd-v2` gap). Added zero-atomic 4-head DAG `mask_mod` (`v4.4`/`v4.5`) + T4 SM75 `_packed_dag_sdpa` fallback (`v4.5`: cleanest `NP500 perm .0923 / rho .1593`, all-time `H1 Na+ .1728`, `W1 full+4 .6004`, frozen `H1 s2+4 .5196`; 50/50 `v4.0+v4.4` `+.0185` NP500).
- **TreeCross (`gemini-lead`, `v6b`/`v7`/`v7b`):** Fixed dead `L1/L2.p2a` (`99.4–99.9%` uniform mean pooling) via learnable `log_scale` + `SSMax` + `p2a_hit_bias(+1.5)` + `perm_scale_norm` + `25%` `ce->NaN` dropout + `2–3x` eval speedup. `TreeCross-v7` no-RAG: `NP500 .5278`, **`Spearman = 0.0058`**, `H1 .1411` (`heavy .0781`, `+63%`), `W1 disj .2791`. `TreeCross-v7b` (Flash v3 RAG): `W1 pub_c2_disj .3716`, `W1 np_c2_disj .2278`, 4-eng `W1 disj .4695`, `H1 heavy .2074`, `NP500 SwapGuard PASS` (`perm .0996, rho .1161`).
- **Omni-v5-Cascade (`e2e-v10-cascade`):** Fixed silent `FragmentCascadeBlock` param drop in `OmniModel(emission="kinetics")` + missing `ce_missing` dropout in `Omni v4` & `E2E v7`. Stage 1 (`ema_5176.pt`, 1 traversal): `NP500 .6335 (+0.0303 SIG)`, **`perm .0915 PASS, rho .1015 PASS`**, `H1 .2312 (+0.0515)`, `W1 NP .3484 (+0.0746 SIG)`, `clean z_np .5190 (+0.0753)`.
- **IsoFormer-E2E `v10`/`v10.1` (`e2e-v10-cascade`) — BLOCKED FROM SERVING:** Strong raw metrics (`NP500-K128 .6707`, `H1 .2669 [heavy .2301]`, `W1 disj .4111`, `C3 Brier .1655 / AUROC .7456`, `-8.9 GiB` VRAM via SWAR popcount + chunked FFN + `RowHead` checkpointing, T4 SM75 `_packed_run_sdpa` fallback), **BUT OPEN FAILURE on `np500/table_perm = .1067/.1078 > .100` (`+0.206/+0.226 SD` NP-vs-PubChem structural prior in `S3` `r_iso`; `ll_weighted` alone passes at `.0908/.0941`)**. Blocked until `v10.2` passes `table_perm <= 0.100`, `r_iso_perm <= 0.100`, `median_rho <= 0.25`.
- **Writers & C3 (`writer-analog`):** `analog_v5_24k` (100% `synth_v5_clean`, `0/0/0/0/0` leaks): `NP500 PMI .4763` (`v4+v5 .4891 [+0.0537]`), `FormulaHead` blind top-3 `520/531 (97.93%)` with causal `7/10` rescued hits inside `@48`, 3-engine blind C3 reach `441/531 (83.05%)` on W1 & `267/500 (53.4%)` on NP500, `5.4x` CPU dedup speedup. `active-v7` Kaggle bundle (`package-v7/`, `1,405.6 MiB`, zero-`sid` `Stage2V5Ranker`, top-K128 DB gap parity, float64 `adduct_line` preserved) passed 4-query T4-FP16 smoke (`27704`) — **needs gate-clean E2E + full-scale 100–200q timed rehearsal before push**. (Note: `V7Placement` best-of-12 W1 selection bias must be disclosed.)
- **Stage2-v5 (`gemini-lead`):** Scrubbed `pc_sids` completely with hard runtime+pytest ban (improved BOTH W1 and H1). **`Stage2-v5.2` (`27678`, with `E2E v10`, zero `pc_sids`):** headline **`W1 disjoint_1713` `.63685` (`+.0262 SIG` vs `full_2q .6107`, heavy `.7649 [+.0585]`)**, **`nopop` `.62442` (`+.0138 SIG` above `full_2q`)**; secondary `W1 strict_2736` `.69158` (1,023 donor-overlapping queries). On `H1`, pure-physics `v5.2 noprov` jumped `+.073` (`.241 -> .3145`), **BUT `v5.2 capped_prior` is FLAT at `.4946` (`.5026` writer-masked, `.5063` no-writer) vs legacy `stage2_score .5016` (AND `H1` is H1-tuned / NOT zero-shot for `v5.2` due to `27666` probes 0–9).**

**Active work in flight (2026-11-27):**
1. **`Omni-v5-Cascade-3ep` (`27707` -> `27709`/`27710`) -> `E2E v10.2`** (`7b6e6ed0`, `.worktrees/e2e-v10-cascade`): 3-traversal `Omni-v5-Cascade` finishing -> `E2E v10.2` with direct wrong-spectrum truth+decoy `r_iso_perm` penalty, **HARD-GATED on `np500/table_perm <= 0.100`, `r_iso_perm <= 0.100`, `median_rho <= 0.25`**.
2. **Query-by-query `H1` flat autopsy + Fresh Untouched H1-Like Holdout Audit** (`b24fce2b`, `.worktrees/codex-fwd-cascade`, CPU-only): Mechanistically diagnose why `+.073` pure-physics gain vanished under popularity on `H1`, and audit/freeze an untouched zero-exposure H1-like holdout panel before `Stage2-v5.3`.
3. **`Stage2-v5.2` (`27705`) + `export_bundle.py` + Epistemic Disclosures** (`7e6aa6a2`, `.worktrees/gemini-lead`): Finishing `v10.1` comparison, committing zero-`sid` `export_bundle.py` + disclosures (`W1 disjoint` headline, `H1` tuning contamination); holding serving export until gate-clean `E2E v10.2` + `H1` fix land in `Stage2-v5.3`.
4. **Full-scale `active-v7` Kaggle Rehearsal** (`aee25c53`, `.worktrees/writer-analog`): Holding E2E swap until `v10.2` clears `table_perm <= 0.100`; running 100–200q timed T4-FP16 rehearsal across all 7 engines + `Stage2V5Ranker` before any Kaggle push at quota reset.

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
