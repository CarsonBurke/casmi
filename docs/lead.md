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

## Handoff (2026-11-24, Claude lead 5838a3e8 to the next lead)

The Claude lead ran out of plan usage. Everything below is the open state; the rest of this file is the plan.

**Agents you inherit** (`cagents ls --channel`; Antigravity transcripts can't be read through cagents, so judge
Gemini work by its branch and records):
- npneg (codex, agent 62e8598e, `.worktrees/npneg`, brief `data/tmp/lead/briefs/npneg.md`, high effort): served-rival
  negatives for the inverse reader. Gate np500 >= +.03 and a positive noprov lift, judged against seed noise.
- gemini-lead (agy c4477d33, `.worktrees/gemini-lead`, branch head cc79599c, unmerged): IsoFormer Stage 1 A/B
  (profiling job 24706). Merge only after its A/B read.
- a3d7ff73 (agy, "De Novo Molecule Generation"): never answered for a brief, worktree, or state, and has left no branch
  or record. Treat it as not a line until it shows committed work.

**Merge process.** Agents send `merge request: BRANCH COMMIT`. Check `git merge-tree`, run the records check, review the
diff, merge with `--no-ff`, regenerate the experiments index, and push.

**Jobs and open reads.**
- 24696 (H1 e2e, v7-fix writer on Astra's fresh H1 set): queued. On completion, score RR against
  `data/tmp/lead/h1e2e/truth.parquet`. Compare omni+2q alone (from the stage-2 dump) with the full pipeline; this is
  Bet A's falsifier. Fill `data/tmp/lead/h1e2e/PREDICTION.md` and write a record.
- 24638/24639 (genrank npex-510 halves): score them. This also estimates RR on absent truths, and hence the absent share.
- 24518/24519 (D1 e2e and stress): priority 1. Raise them to 2 on Thursday if they haven't run.
- casmi1617 metric-key recompute (`data/tmp/lead/casmi1617_mk.py`): timed out under host thrash (24702). Rerun under
  cpujob with a longer limit. The screen-script fix in `scripts/macro/panel_casmi1617_screen.py` is committed.
- editft: prepare_read, then yardstick, then the S1 read (record steps 4-6). The gain must be >= max(.02, the
  control-seed gap).
- writer-lossless: expect a merge request after its read.
- GeMS propagation gate: build it only if NP inverse accuracy rises with training spectra per molecule.

**Kaggle, after the quota reset** (believed Sat 11-28, unverified):
- upload `data/kaggle/casmi-writer-c2-slotfill-safe-cq16` (reduced commit, 16 molecules) and run its local e2e receipt;
- push D1, then fsi-fix;
- check the quota before the push, after the commit, and after the rerun;
- the fsi-fix score (58840975) is still pending.

**Open questions for the user:** priority of the cleanrl jobs and the host memory budget; a cloud GPU budget; OK to
download the remaining ~85 GB of GeMS shards.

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
    gives a·r = .063, where r is our RR on absent truths. So genrank's yield on the npex-510 halves (r) also
    estimates a: if r ≈ .15, then a ≈ .4.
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
| IsoFormer: a new spectrum↔structure scorer for same-formula ranking | Gemini lead, agy session c4477d33 (agent 8a8ed567), `.worktrees/gemini-lead` | Stage 1 approved: the 1A vs 1B A/B. It owns omni's architecture. | Fused W1 lift on e-m1:mk@300+2q **and** noprov. It is evaluated on the served list composition, must beat the naive z(k2)+.5·z(s1p_xe) baseline (np500 .600 → .637), and np500 must be held out from S1-P and omni by metric_key. |
| De novo generation and spectra analysis | agy session a3d7ff73 | running | to be confirmed with its brief |
| npneg: readers trained on the rivals they are served (NP-member negatives at the served 34%, not 10%) | codex agent 1f54b797, `.worktrees/npneg`, brief `data/tmp/lead/briefs/npneg.md` | measuring the composition, then a fine-tune from S1-P | np500 ≥ +.03 over S1-P and a positive noprov fused lift, against seed noise |
| GeMS label propagation (lead) | lead | downgraded: it adds replicate spectra of already-labelled molecules, not new chemistry | built only if NP reader accuracy rises with training spectra per molecule |
| genrank / gen-zero (d): npex-510 halves | kaggle jobs 24638 (h0, running), 24639 (h1) | scored by genrank after both halves run | D1 registered at .11 [.01,.19] |
| editft (inverse2): edit-aware fine-tune of S1-P | lead (owner closed) | control, switch and bits trained; control-seed1 resubmitted as 24685 | Gain >= max(.02, the control-seed gap). Then the yardstick, then the S1 read (record, steps 4-6). |
| writer-lossless | agy writer | 24633, 24646, 24684 queued | merge request when read |
| Kaggle | lead | fsi-fix 58840975 pending, predicted .518 [.508,.527]. D1 (24518/24519) waits for the quota reset, believed Sat 11-28 but unverified. | Push only on a significant expected gain. |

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
- `.worktrees/` holds about 80 worktrees. Most belong to closed lines and are cleanup debt.
