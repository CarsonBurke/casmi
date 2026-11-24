# Lead working notes

These notes hold the lead role's current state. The lead re-reads them after any context loss and keeps them current.
Earlier states are in [history/lead-2026-11-20.md](history/lead-2026-11-20.md) (the 11-19/11-20 restart, the rethinks, and
the Kaggle table to .510) and [history/lead-2026-11-12.md](history/lead-2026-11-12.md). The design is in
[one.md](one.md), and the dated records are in [experiments/](experiments/README.md).

The trunk is `main` at the repo root. Agent branches merge into it after `git merge-tree --write-tree main BRANCH`
comes back clean, using `--no-ff`. After each merge the lead runs `python -m casmi.records check`, regenerates the
index, and pushes.

## User directives (binding; newest first)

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
- `24696` / `24763` (H1 e2e, v7-fix writer on Astra's fresh H1 set): `24696` hit 30 m after completing Stage 1
  (`1590 s`, 2.29M candidates, populating all 6 caches); requeued warm (`WARM=1 DUMP=1 MEM=10G VRAM=15`) as **`24763`**.
  Scorer `data/tmp/lead/h1e2e/score.py` is ready for RR + Bet A's falsifier (`omni+2q` vs full pipeline on the same
  stage-2 shortlist). Fill `data/tmp/lead/h1e2e/PREDICTION.md` and write a record on completion.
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
- push D1, then fsi-fix;
- check the quota before the push, after the commit, and after the rerun;
- the fsi-fix score (58840975) is still pending.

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
- **Falsifier (running).** Run v7-fix end to end on H1 (154 obscure CASMI-2022 standards), dump stage 2, and compare
  omni+2q alone with the full pipeline on the same lists. The run is `data/tmp/lead/h1e2e/`; the predictions are
  registered in its PREDICTION.md. If omni+2q alone beats the full pipeline by .03 or more, the stack is suppressing
  its best reader on obscure molecules.

## Plan: the step change (2026-11-24)

The strategy analyst died at the suspend. This plan is the lead's synthesis of its evidence pack
(`data/tmp/stepchange_20261124/EVIDENCE.md`), the red team's review, and the web research.

**What decides the plan.**
- **The host's classes.** C3 is "in neither PubChem nor COCONUT". A C3 truth can therefore never be in a catalogue
  window; it is reachable only by generation.
  - The community's estimate of the class mix is 28/20/52% (a fit to leaderboard probes, not host data). One post
    speculates that C3 is concentrated in the private split.
  - Our own estimate of the absent share a is .19-.47, and it is the decisive unknown. The rows_not_pubchem probe
    gives a·r = .063, where r is our RR on absent truths (if r ≈ .15, then a ≈ .4; note `npex-510` runs `.510`
    without DB exclusions so it tests format/pipeline failures only, not absent-truth r).
- **The board doesn't pay for provenance the way dev does.** Three sources agree:
  - the nopop pair (record above);
  - community: curated-database membership flags hurt on the leaderboard;
  - community: inserting PubChem candidates helped locally and lowered the leaderboard.
- **Losses are per-query collapses** (the worst 5% of queries hold 67-80% of outranks), not a per-rival rate. The
  question to ask is why the truth's score collapses below most of its formula.
- **Forward simulation is not the missing piece here, despite the literature.** ICEBERG leads MassSpecGym
  formula-matched Hit@1 (46, against 10-12 for MIST and JESTR). But our own measurements (model.md §2.11) show:
  - learned forward models (omni, fwd-v2) read NP spectra flat in every public library (ll SD .57 against 1.94 on
    e180, at matched peak count);
  - ≤ 3-cut fragments explain the truth and its top rival equally;
  - about half of omni's NP gap is the data's identifiability.
  NP evidence has to come from in-regime training: dense NP spectra and served-composition negatives (omni's lists
  hold about 10% NP negatives, against 34% served).
- **The public board is about 130 molecules.** The SE of one absolute probe is about .04, and of a paired delta about
  .01. Mixture fits stacked on probes look more precise than they are.

**Directions, in priority order.**
1. **A spectral reader that wins without provenance** (Gemini lead, IsoFormer).
   - Gate: the np·non and noprov cells, not boardw alone.
   - The training data matters more than the architecture: NP spectra beyond e180 and served-composition NP
     negatives.
   - **What a winning reader enables (second-order; the user's challenge, 2026-11-24).** A forward simulator is
     not funded as a ranker: the measurements above are about forward models trained on e180-heavy data. If
     IsoFormer passes its gate, it unlocks a loop in which the forward model returns as a data engine:
     1. scored generation: generated candidates have no provenance, so this reader is the precondition for C3,
        and it is also the reward for edit search;
     2. pseudo-labels for unlabelled NP spectra: GeMS/MassIVE is on disk (`data/raw/gems/`, 11 GB), and the hidden
        queries can be labelled transductively. Only high-confidence, calibrated labels are used;
     3. a forward model retrained on those labels, outside e180's regime, used to simulate spectra for generated and
        C3-like structures. The literature's strongest result is this use: MIST with ICEBERG-simulated spectra gets
        53.8 leak-free against 9.6;
     4. the simulated spectra train the reader on chemistry that has no measured spectra, and the loop repeats;
     5. a simpler stack: provenance becomes one coarse prior term instead of many stage-2 features.
     The pseudo-label pool passes its coverage check already (ideation probe 8, 11-20): one GeMS shard of ten (C.0,
     20M spectra, positive mode, 60 peaks) holds cosine ≥ .8 matches for 42.8% of the 250 NP eval molecules
     (49% of the positive-mode ones), against 15.6% for the public-library ones. The catch: MassIVE is mostly
     Orbitrap, not timsTOF, so labels carry NP chemistry, not the hidden instrument.
     Requirements this puts on IsoFormer now: scores calibrated across lists, so they work as confidences for
     pseudo-labels and as a reward; no dependence on candidate provenance or source; and per-peak grounding output
     to filter labels.
2. **Generation for C3**, sized by a. If genrank's r implies a ≥ .3, generation is the only route above about .6,
   and it gets equal standing with (1).
   - The generator proposes one-step and few-step NP derivatives, which the reader in (1) and the forward model
     score. The public top notebook's 47.7M derivatives were worth +.004 with weak scoring, so scoring is the bottleneck.
3. **Evaluation that tracks the board.**
   - boardw-non as the proxy;
   - H1 and the 500 novel NPs as obscure panels (reported, not tuned on);
   - no dev np deltas quoted alone (cell ESS 16-19).

**Stopped:**
- stage-2, fusion and decision-layer tweaks (seven nulls; slope .12 ± .61);
- per-rival thinning;
- e180 as a target for reader behaviour;
- stage 2 trained on in-sample reader features.

## Lines

Portfolio rule (user, 2026-11-24): no single line carries the plan; IsoFormer's predicted gains are modest, so
independent data-side and generation lines run beside it.

| line | owner | state | gate |
|---|---|---|---|
| IsoFormer: a new spectrum↔structure scorer for same-formula ranking | Gemini lead, agy session `c4477d33`, `.worktrees/gemini-lead` | Stage 1 approved (1A vs 1B A/B); plan cached (`24718`), fast profile queued (`24710`). Owns omni's architecture. | Fused W1 lift on e-m1:mk@300+2q **and** noprov. Evaluated on served list composition, must beat naive z(k2)+.5·z(s1p_xe) baseline (np500 .600 → .637), np500 held out by metric_key. |
| De novo generation and spectra analysis | agy session `a3d7ff73` | no committed work, branch, or record | not treated as a line until committed work lands |
| npneg: readers trained on served NP-member negatives | codex session `821d9dbe` (`62e8598e`), `.worktrees/npneg`, brief `data/tmp/lead/briefs/npneg.md` | composition audit done (`24717`: 0.77% NP-inclusive in S1-P local slots vs 34-59% served); baseline scoring queued (`24726`/`24728`) | np500 ≥ +.03 over S1-P and positive noprov fused lift, against seed noise |
| GeMS library-copy propagation | lead | **closed (null)** (`2026-11-24_lead_gems-spectra-per-molecule-gate.md`, `24727`) | null on pure pub-NP np500 (n=401); unlabelled-structure pseudo-labelling stays open behind a winning reader |
| gen-zero `(d)`: npex-510 halves | lead | **closed on h1 (n=116)** (`2026-11-23_gen_zero-stratum-b-c-d.md`, `24734`) | 0/116 `e2e_zero_dev_hit`, 0 `f1_wrong`, 0 `cco_top1` on W1 and W1+2q; no `h0` rerun needed |
| editft (inverse2): edit-aware fine-tune of S1-P | lead (closed) | **closed & merged** (`2026-11-23_inverse2_inverse-editft.md`) | `b_edit_pmi` null/reject (`switch` `+.0000`, `bits` `-.0018`), but `switch` doubles direct encoder edit-round r@1% (`inv` `+.0985`, `joint` `+.0912`, `np113` `+.0074`) |
| writer-lossless | agy writer (`.worktrees/writer-lossless`) | `ctrl_s0`/`s1` at 6k (`24646`/`24684` queued); `lossless_s0` at 2154 (`24708` queued from new snap) | merge request when read |
| Kaggle | lead | fsi-fix `58840975` still pending (pred .518 [.508,.527]); D1 (`24518`/`24519`) waits for quota reset | Push only on a significant expected gain. |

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
| 58840975 | fsi-fix; the commit run took 4.27 T4-h because stage-1 library features read 3.3 GB from /kaggle/input under parallel readers | pending (pred .518 [.508,.527]) |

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
