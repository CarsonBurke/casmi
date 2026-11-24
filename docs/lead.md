# Lead working notes

These notes hold the lead role's current state. The lead re-reads them after any context loss and keeps them current.
Earlier states are in [history/lead-2026-11-20.md](history/lead-2026-11-20.md) (the 11-19/11-20 restart, the rethinks, and
the Kaggle table to .510) and [history/lead-2026-11-12.md](history/lead-2026-11-12.md). The design is in
[one.md](one.md), and the dated records are in [experiments/](experiments/README.md).

The trunk is `main` at the repo root. Agent branches merge into it after `git merge-tree --write-tree main BRANCH`
comes back clean, using `--no-ff`. After each merge the lead runs `python -m casmi.records check`, regenerates the
index, and pushes.

## User directives (binding; newest first)

- 2026-11-24 (pm): Use all available intellectual labor (`codex/system` 99% weekly, Claude Ultra accounts, `agy` leads) aggressively. Maintain a concrete, ambitious, detailed end-to-end path toward ~100% accuracy without obsessing over theoretical ceiling bounds. Keep runs and hardware utilization highly optimal and efficient (no CPU-heavy idle GPU leases; tight VRAM/memory declarations; pack GPU work).
- 2026-11-24: Ambition means step changes. Don't frame the plan as a portfolio of small bets (">= .01 each"). Measure
  headroom from the top, against what a perfect ranker would get, not from the incumbent up.
- 2026-11-24: Any part of the repo may be refactored or rewritten if that is what the problem needs. Be anxious about
  everything, the stack included.
- 2026-11-24: The lead works directly: analysis, docs, and fixing the stack. It isn't only a relay. Subagent use is
  light because usage is limited. Gemini leads (agy) take the heavy lines.
- 2026-11-24: No timeline predictions anywhere, in briefs, records or reports. They silo the work.
- 2026-11-23: A second Gemini lead takes some of the hardest work.
- Standing:
  - Never run multi-worker `omni.serve` (`--workers 6`) or unthrottled 8-worker pools beside other jobs. Cap workers
    and memory strictly.
  - GPU runs stay within 30 minutes each.
  - Close dead agents.
  - Don't scale for its own sake.
  - Don't over-index on CASMI 2022.
- Unchanged from history/lead-2026-11-20.md:
  - The lead owns every decision, Kaggle included.
  - Aim for one model with a smart architecture, judged by its structural ceiling.
  - The writer for novel truths matters most.
  - No self-attribution in commits.

## Handoff / Active state (2026-11-24, Gemini lead 4518d661 from Claude lead 5838a3e8)

Lead handed off cleanly from `5838a3e8` to `4518d661`. Active agents (`npneg`, `gemini-lead`) notified to send merge
requests and blockers to `4518d661`.

**Active agents** (`cagents ls --channel`; judge Antigravity sessions by branch and records):
- `npneg` (codex, session `821d9dbe` / agent `62e8598e`, `.worktrees/npneg`, brief `data/tmp/lead/briefs/npneg.md`, high
  effort): served-rival negatives for the inverse reader. Finished composition audit (24717: S1-P local negative slots
  hold only 0.77% NP-inclusive overall / 8.1% on public NP queries vs 34-59% on served W1 same-formula lists; 0 np500
  leak). Control baseline scoring queued (`24726`, `24728`, after VRAM corrected from 24.5G). Gate: `np500 >= +.03` and
  positive `noprov` lift, judged against seed noise.
- `gemini-lead` (agy `c4477d33`, `.worktrees/gemini-lead`, branch head `44318cb2`, unmerged): IsoFormer Stage 1 A/B.
  Packed 2-epoch plan cache (`24718`) and queued fast profile (`24710`). Merge only after its A/B read.
- `a3d7ff73` (agy, "De Novo Molecule Generation"): still no brief, worktree, branch, or record. Not treated as a line
  until it commits work.

**Merge process.** Agents send `merge request: BRANCH COMMIT`. Check `git merge-tree`, run `python -m casmi.records check`,
review the diff, merge with `--no-ff`, regenerate the experiments index (`python -m casmi.records index`), and push.

**Jobs and open reads.**
- `24696` / `24763` / `24778` (H1 e2e, v7-fix on Astra's 154 CASMI-2022 standards, Bet A falsifier): **CLOSED**
  (`docs/experiments/2026-11-24_lead_h1-e2e-bet-a-falsifier.md`, `data/tmp/lead/h1e2e/score.json`). Shortlist recall
  `145/154` (94.2%), 0 in library. `stage2_plain` = **.5272** (top1 .4221); `stage2_2q` = **.5025** (`-.0247 [-.057,+.008]`,
  `+2q` hurts); Bet A falsifier `omni_2q` = **.3154** (`-.2118 [-.264,-.158]` vs `stage2_plain`, `P(>=+.03)=.000`).
  Key diagnosis: (1) H1 is **not** provenance-free despite median `pc_literature=0` — `pc_synonyms` alone gets `.3091`
  within formula (median 6 vs 0) and `pc_sids` `.2482` (median 7 vs 0); (2) pure spectral readers without provenance
  score only `.0565–.1645` (`omni_total .1645`, `fwd_readout .1634`, `writer_pmi .1013`, `inv_mean .0565`; 5-reader
  unweighted spectral sum `.2245`). Huge pure-spectral headroom exposed.
- `fsi-fix` Kaggle (`58840975`): **completed, public .518** (exact parity with `v7-fix 58811858`, on-target vs `.518 [.508,.527]`).
- `24638`/`24639` (gen-zero `(d)` npex-510 halves): **CLOSED on h1 (`n = 116`)** (`2026-11-23_gen_zero-stratum-b-c-d.md`,
  `24734`). Both halves hit the 30-min wall, but `24639` (h1) completed both stage-2 `ranked.parquet` and writer top-500
  `rows.parquet` before timing out in final inserts. Scored directly (`data/tmp/lead/score_npex_h1.py`): **0/116
  `e2e_zero_dev_hit`** on both W1 plain (.9145) and W1+2q top-500 (.9345, vs dev .7394), 0 `cco_top1`, 0 `f1_wrong`,
  0 `unknown_adduct_stamp`, 0 `short_lists` (95% bound < 2.6%). Hypothesis `(d)` is closed without re-running `h0`.
  (Note: `npex-510` tests `.510` on in-catalogue `enveda-np-examples` with no exclusions, so it checks format/pipeline
  failures only and does not estimate absent-truth RR `r`.)
- `24518`/`24519` (D1 e2e and stress): priority 1, queued.
- `casmi1617` metric-key recompute (`data/tmp/lead/casmi1617_mk.py`): **DONE (24713, 14 s, 0.88 GB anon)**. Fixed missing
  `if __name__ == "__main__":` (which had fork-bombed 24702) and switched to `casmi.chem.keys_sharing`. Result: CASMI2016
  catalogue membership rises 0.989 -> **1.000** (+2 gained, 188/188), CASMI2017 rises 0.935 -> **0.988** (+9 gained,
  168/170), 0 lost, 0 drawing-vs-key mismatches.
- `editft` (inverse2): **CLOSED & MERGED** (`docs/experiments/2026-11-23_inverse2_inverse-editft.md`, `24719`/`24720`/`24766`).
  All leakage checks pass; featcache parity exact (`0.0` on `b_edit_pmi`). On the registered `b_edit_pmi` recall@1%
  (`inner_depth>=2`, n=274, control `.0566`, `control-seed1` noise `-.0018`): `switch` `+.0000 [-.016,+.015]` (**reject**:
  `e517` `-.0176 [-.036,+.002]`, `np113` `+.0074`), `bits` `-.0018 [-.005,.000]` (**null at this budget**: `BitHead`
  trained, `spec.out` moved 2.6%, `np113` `.0000`, `e517` `+.0006`). Key finding: `switch` roughly **doubled** direct
  encoder edit-round ranking (`inv_mean_own` r@1% `.1131 -> .2117`, `+.0985 [+.062,+.139]`; `joint_mean_own` `.1533 ->
  .2445`, `+.0912 [+.047,+.135]`; `depth1` joint `.3249 -> .4599`, `+.1350 [+.084,+.186]`, vs seed noise `-.0255/-.0365`),
  showing 1-switch hard negatives strongly sharpen direct edit-search scoring (molecule tower + cross-head) even though
  the spectrum-only bit probe sees none of it. Merged `inverse-editft` for `molecules_resident`, `switch_decoys`, tests,
  and record; removed `.worktrees/inverse-editft`.
- `writer-lossless`: `ctrl_s0`/`ctrl_s1` at step 6000 (slice 2 queued: `24646`, `24684`); `lossless_s0` paused at step
  2154 in `24633` (1.65 steps/s, 22% GPU busy, 20.7 GiB VRAM; `24708` queued from newer snapshot `0d88f7197c9d`). Expect
  merge request after its read.
- `GeMS propagation gate`: **CLOSED (null)** (`docs/experiments/2026-11-24_lead_gems-spectra-per-molecule-gate.md`,
  24724/24727). No positive slope of held-out NP accuracy on nearest-relative training spectra count once e180 is
  controlled (pure pub-NP n=401: `kin2` RR -.014 ± .014, `S1-P xe` contrast rank-1 -.023 ± .015), and corpus NPs already
  average 30.2 (median 8.0) spectra/molecule. Do not build library-copy propagation or download the remaining ~85 GB of
  GeMS shards. Unlabelled-structure pseudo-labelling onto unmeasured COCONUT/LOTUS structures stays open behind a winning
  provenance-free reader.
- Cleanup: removed 23 verified clean, merged, non-active worktrees and 18 merged local branches (55 -> 32 worktrees).

**Kaggle, after the quota reset** (believed Sat 11-28, unverified):
- upload `data/kaggle/casmi-writer-c2-slotfill-safe-cq16` (reduced commit, 16 molecules) and run its local e2e receipt;
- push D1 (`24518`/`24519`);
- check the quota before the push, after the commit, and after the rerun;
- `fsi-fix` (`58840975`) finished at **0.518** (parity with `v7-fix`).

**Open questions for the user:** priority of the cleanrl jobs and the host memory budget; a cloud GPU budget. (The GeMS
~85 GB shard download question is now answered: skip unless/until a provenance-free reader passes its gate for
unlabelled-structure pseudo-labelling.)

**Host.** Thrash earlier came from other projects' agents, not mlq. Never run `mlq logs` on a running job (it follows
and hangs). Wrap `mlq` calls in `timeout`.

## Where the score is

The board is .518 (v7-fix 58811858; predicted .515). That puts us about 22nd of 5,928, against a top score of .554.
The gap to the top is .036. The gap to a perfect score is .48, and the plan aims at that larger gap.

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

## Plan: the 5-pillar path toward ~100% accuracy (2026-11-24 pm)

Target: close the entire gap from `.518` toward `~1.00` MRR@25 across C1 (library), C2 (catalogued), and C3 (novel
uncatalogued) by attacking all five structural barriers in parallel with our full Codex + Claude + Gemini capacity:

1. **Pillar 1 — Provenance-free neural spectral readers** (target: pure spectral same-formula MRR from `.16` H1 / `.50`
   `noprov` / `.60` `np500` toward `.85–.95+`):
   - `gemini-lead` (`IsoFormer` Stage 1 A/B): atom↔peak cross-attention graph-spectrum reader (`24768`/`24769`).
   - `npneg` (Codex): served-composition NP hard-negative training for inverse (`24749` → `24753` → `24755`).
   - `analog-ctx` (Codex, NEW): neural in-context spectral-analog & peak-shift localization reader (AF3-template /
     ModiFinder over `(S_q, G_c, {(S_r, G_r, delta_M, delta_F)})`, strictly self-excluded by `metric_key` with template
     dropout; attacks positional/near isomers where removing crude analog scalars already costs `np non-member -.105`).
2. **Pillar 2 — NP Forward Simulator v2 + Simulated/Pseudo-Label Data Engine (`simdata`, Codex, NEW):**
   - Fix why `fwd-v2`/`omni` `ll` is flat on NP (e180 training dominance, thin-support sparse-scan rival shortcut,
     missing rearrangement subformula emission) to build `fwd-np`.
   - Use `fwd-np` + provenance-free scorers to (a) simulate multi-CE/multi-adduct spectra for all ~440k unmeasured
     COCONUT/LOTUS NPs + 1-step derivatives (the ICEBERG+MIST +44-pt flywheel, strictly leak-free by `metric_key`), and
     (b) harvest >=95%-precision pseudo-labels from `data/raw/gems/` onto unmeasured COCONUT/LOTUS structures.
3. **Pillar 3 — Novel C3 molecule generation & test-time iterative search:**
   - `writer-lossless` (`24750` running at 489 W / 100% GPU → `24772`): lossless graph/canonical writer (already +0.75
     nats on non-e180 chemistry at step 6k). Next: guided sampling + wake-sleep on unlabelled NP spectra.
   - `c3-search` (Claude Ultra, NEW): spectrum-guided multi-round beam search over formula-exact & `delta_F`-exact
     tailoring/substituent-exchange edits seeded from BOTH same-formula hits AND different-formula spectral analogs,
     pruned per round by `editft/switch` (which just doubled direct edit-round r@1%) + `writer-lossless` PMI + `IsoFormer`.
4. **Pillar 4 — Cross-candidate set reranker & class-conditional decision layer (triggered as Stage 1 readers land):**
   - Replace the 28-provenance-feature GBDT + `+2q` hack (which hurt H1 `-.0247`) with a cross-candidate neural set
     reranker over top-64 candidates trained on 100k+ cross-fitted / simulated lists, plus a class-conditional posterior
     `t(G | S)` + expected-MRR@25 portfolio over `metric_key`-deduplicated slots so C3 writes win cleanly.
5. **Pillar 5 — Hardware & serving efficiency (`hwopt`, Codex, NEW):**
   - Eliminate 5090 idle leases (`gpulog`: `kaggle` 9% busy / 1.82 h wasted; `inverse`/`npneg` 38% busy): split
     `local_e2e.sh` CPU stages into `cpujob --vram 0`, decouple CPU packing from GPU scoring, pack 8–12 GiB GPU jobs
     cleanly to keep card >= 80% busy.
   - Complete Kaggle `make-fast` (`3.9–4.3 T4-h -> <= 1.4 T4-h`), unlocking > 6 T4-hours on Kaggle for test-time
     `IsoFormer` + `writer-lossless` + `c3-search`.

Earlier 2026-11-24 evidence synthesis (`data/tmp/stepchange_20261124/EVIDENCE.md`):
- **Stopped:** stage-2/fusion/decision-layer GBDT tweaks (7 nulls), per-rival thinning, e180 as reader target, stage-2
  trained on in-sample reader features, library-copy GeMS propagation (`2026-11-24_lead_gems-spectra-per-molecule-gate.md`).

## Lines

Portfolio rule (user, 2026-11-24): spread ambitious, parallel step-change bets across all available Codex, Claude, and
Gemini capacity; every line enforces strict `metric_key` holdouts and high GPU efficiency (`>= 75–80%` busy).

| line | owner | state | gate |
|---|---|---|---|
| IsoFormer: atom↔peak cross-attention scorer | Gemini lead, agy `c4477d33`, `.worktrees/gemini-lead` | Stage 1 A/B (`24768`/`24769` → `24770`/`24771`) queued after bf16 fix (`2071c82f`) | Fused W1 lift on `e-m1:mk@300+2q` **and** `noprov`; beat `z(k2)+.5·z(s1p_xe)` on `np500` (`.637`); low prior leak `rho < .25` |
| npneg: served-composition NP negatives for inverse | codex `821d9dbe` (closed & merged `66ee9817`) | **closed & merged** (`2026-11-24_npneg_served-rivals.md`, `24749`/`24780`/`24753`/`24755`) | Gate failed: `np500` `.5120` vs S1-P `.5177` (`-.0057 [-.020,+.008]`), `noprov+2q` `-.0050 [-.021,+.011]`. Standalone W1 joint jumped `+.0359 [+.019,+.060]` (`np·non +.026`, `pub·non +.019`, raw `noprov +.011` / `+.031` vs control), driven by generated negatives (`0%->22.5%`) cutting generated blockers — absorbed by `+2q`. Confirms 1-epoch single-vector inverse fine-tune cannot solve DB NP isomers; reassigned `821d9dbe` to `simdata`. |
| writer-lossless: exact lossless writer | agy writer (closed & merged `1eb5aca7`) | **PASSED & MERGED** (`2026-11-23_writer_lossless-evidence-encoder.md`, `24750`/`24772`/`24781`) | Clears every kill-rule bar: `clean_z` PMI `+0.981 [+.460,+1.498]` nats (`RR +.0417 [+.021,+.062]`), `np500` PMI `+0.520` (`+0.729` vs `ctrl_s1`, `rmp +0.580`, `RR +.011/+.027`), S1 `evidence 7.004` vs `6.544/6.452` (`own_rr_sel .6935` vs `.6614/.6629`), `e180/C2 +.0029`, `boardw +.0050/+.0059`, `H1 +.0068`, `top30 0.032/0.002 < .05 SD`. Caveat: `z_np` PMI `-.959` (while `z_np` RR `+.0085`). Next: guided sampling + wake-sleep. |
| hwopt: 5090 >=80% GPU busy & Kaggle T4 make-fast | codex (`codex/system`, full access), `.worktrees/hwopt`, brief `data/tmp/lead/briefs/hwopt.md` | **launched (full access)** | Split `local_e2e.sh` CPU/GPU (parity exact, GPU busy >= 75%), decouple eval CPU prep, Kaggle `<= 1.4 T4-h` |
| c3-search: spectrum-guided iterative edit & analog-delta search | claude Ultra (`d67d88ca`, full access), `.worktrees/c3-search`, brief `data/tmp/lead/briefs/c3-search.md` | **launched (full access)** | Series-held-out `z_np` reach@25 `.112 -> >= .30+` with net positive provenance-free MRR@25 (beats decoy dilution) |
| simdata: NP forward simulator v2 + GeMS/sim-NP data engine | codex `821d9dbe` (`codex/system`, full access), `.worktrees/simdata`, brief `data/tmp/lead/briefs/simdata.md` | **assigned & active** | Stage 1: `fwd-np` beats `omni_ll`/`fwd_ll` by `>= +.05` on `np500` & large H1 lift; Stage 2: reader trained on sim/GeMS lifts real `np500`/`H1`/`noprov` |
| analog-ctx: neural in-context spectral analog & peak-shift reader | codex (`codex/system`, full access), `.worktrees/analog-ctx`, brief `data/tmp/lead/briefs/analog-ctx.md` | **launched (full access)** | Standalone `>= +.10` over `anb_wmean` on analog-covered `H1`/`np500` (`rho(right,perm) < .25`); fused `>= +.03` on `np500` + `Tanimoto >= .8` lift |
| setrank: cross-candidate set reranker & provenance-clean decision layer | claude Ultra (`787a3e59`, full access), `.worktrees/setrank`, brief `data/tmp/lead/briefs/setrank.md` | **launched (full access)** | Beat best linear/GBDT provenance-free combiner by `>= +.02–.03` on `noprov` dev, `np500`, and `H1` + calibrated C1/C2/C3 posterior & 25-slot portfolio |
| writer-analog: analog-conditioned lossless de novo writer + guided C3 generation | agy `a3d7ff73` (author of `writer-lossless`, full access), `.worktrees/writer-analog` | **approved & launched** (off `main` `3c9699c0` with merged `writer-lossless`) | Stage 1: benchmark `lossless_s0` PMI-guided C3 reach@25. Stage 2: condition lossless writer on top-K any-formula spectral analogs (`G_r`, `delta_F_r`, unshifted/`delta_M`-shifted ion alignment flags) with strict `metric_key` self-exclusion + `p=0.5` full analog dropout. Gate: series-held-out `z_np` reach@25 `.112 -> >= .25–.40+` with net positive MRR@25; `np500` MRR `>= +.03` over `lossless_s0`, zero `k=0` regression, `top30 < .05 SD`, GPU busy `>= 80%`. |
| H1 e2e / Bet A falsifier | lead | **closed** (`2026-11-24_lead_h1-e2e-bet-a-falsifier.md`) | `omni+2q` `.3154` vs `stage2_plain` `.5272`; H1 `pc_synonyms` alone `.3091`, pure spectral `.06–.16` |
| GeMS library-copy propagation | lead | **closed (null)** (`2026-11-24_lead_gems-spectra-per-molecule-gate.md`, `24727`) | null on pure pub-NP `np500` (n=401); unlabelled-structure pseudo-labelling moved to `simdata` |
| gen-zero `(d)`: npex-510 halves | lead | **closed on h1 (n=116)** (`2026-11-23_gen_zero-stratum-b-c-d.md`, `24734`) | 0/116 `e2e_zero_dev_hit` on W1 and W1+2q |
| editft (inverse2): edit-aware fine-tune of S1-P | lead (closed & merged) | **closed & merged** (`2026-11-23_inverse2_inverse-editft.md`) | `b_edit_pmi` null, but `switch` doubled direct edit-round r@1% (`depth1 .325->.460`, `depth>=2 .153->.245`) — feeds `c3-search` |
| Kaggle | lead | `fsi-fix 58840975` = **.518** (parity with `v7-fix`); D1 (`24518`/`24519`) waits for quota reset | Push only on a significant expected gain. |

**Key safety.** metric_key (stereo-free, tautomer-canonical InChIKey14) is the scorer identity, and plain ik14 is
not. The lowlit-NP panel was invalidated by that mismatch: 100/107 truths were corpus structures by metric_key.
The leak sweep found no unguarded training leak. Two conditional risks remain:

- inverse/train.py:482, where decoy masks are optional for non-list objectives;
- the CASMI16/17 in_catalogue screen at scripts/macro/panel_casmi1617_screen.py:37.

The writer red team (aa1a8705f06e9c8ce) reports the fixes.

## Kaggle

| ref | what | public |
|---|---|---|
| 58583159 | W1 + c2 weight 2 + c2 writer inserts | .510 |
| 58811858 | v7-fix (e-m1:mk@300 lean path); selected as final | .518 (pred .515) |
| — | nopop-safe | .502 |
| 58840975 | fsi-fix; the commit run took 4.27 T4-h because stage-1 library features read 3.3 GB from /kaggle/input under parallel readers | .518 (parity with v7-fix; pred .518 [.508,.527]) |

- The GPU quota is 30 h a week. Commit runs are what use it up; scoring reruns very likely don't count. Release pushes
  therefore commit on 16 visible molecules (`derive_bundle.py --commit-queries`, writer
  `casmi-writer-c2-slotfill-safe-cq16`), at about 0.5 T4-h, against 3.6 for a full commit.
- A full push costs about 3.6 T4-h, and a probe about 0.6.
- Private dataset storage counts unpacked size. Three superseded sets were deleted, freeing 32.6 GB, and the
  catalogue was re-sent (24630).

## Host

- GPU idle while jobs are queued fell from 63% to 29% after hostfix. Of the remaining idle, 72% is leases held while
  compiling or running CPU stages. Those stages belong in a cpujob before or after the GPU job.
- mlq charges a command's measured VRAM peak, and that charge overrides `--vram`. A peak measured under one memory
  placement (store on the device) blocks the same command under another placement: editft's control-seed1 was charged
  26.1 GiB on a 23.9 GiB card. Resubmit it under a new name so it gets probed again.
- `.worktrees/` holds 32 worktrees (down from 55 after removing 23 clean merged worktrees; remaining ones are active lines
  or branches with unmerged commits/dirty files).
