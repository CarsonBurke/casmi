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
- **Falsifier, cheap, on CPU with cached scores.** Cross-fit the readers with no provenance and compare them with the
  full pipeline on obscure strata and on H1 (CASMI 2022, .370). If readers without provenance match the pipeline on
  those strata, the stack's extra stages are dev-fitted, not real.

## Lines

| line | owner | state | gate |
|---|---|---|---|
| IsoFormer: a new spectrum↔structure scorer for same-formula ranking | Gemini lead, agy session c4477d33 (agent 8a8ed567), `.worktrees/gemini-lead` | Stage 1 approved: the 1A vs 1B A/B. It owns omni's architecture. | Fused W1 lift on e-m1:mk@300+2q **and** noprov. It is evaluated on the served list composition, must beat the naive z(k2)+.5·z(s1p_xe) baseline (np500 .600 → .637), and np500 must be held out from S1-P and omni by metric_key. |
| De novo generation and spectra analysis | agy session a3d7ff73 | running | to be confirmed with its brief |
| strategy, step change from the top | subagent a774290100299ed6d | report pending | |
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

- The GPU quota is 30 h a week.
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
