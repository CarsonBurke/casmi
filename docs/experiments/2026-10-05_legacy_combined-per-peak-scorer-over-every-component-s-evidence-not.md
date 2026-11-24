---
date: 2026-10-05
line: legacy
arm: combined-per-peak-scorer-over-every-component-s-evidence-not
status: completed
result: combined per-peak scorer (B2) not adopted: group blocks +0.0031 (90% -.0045..+.0135, p .65) vs readout chain 0.5217; frag/ann/xe add nothing, expl hurts, ana redundant with stage-2 analogs
topics: neural-ranker, ranker-gbdt
moved_from: ABLATIONS.md line 1971 at b2b89c7b
---
### Combined per-peak scorer over every component's evidence (2026-10-05, Path B2): not adopted

`docs/readout_b2.md` (worktree `rankfold`, `casmi.combined`, score `comb_readout`). Path B's readout widened
to more per-(candidate, peak) blocks: `group` (contrast within the candidate's formula group), `frag`/`ann`
(model-free bond-cut fragment and subformula matches, `casmi.peaks`), `expl` (the forward item that
explains the peak, `--peak-detail`), `xe` (the inverse cross head's per-peak attribution), `ana` (whether
the peak occurs in each spectral analog, times the candidate's Tanimoto to that analog). Same table, folds,
weights and fwd-v2 densities as Path B. Jobs 11620 (tests, 78 pass), 11621-11631; stage 2 on CPU.

Screen: within-shortlist OOF weighted MRR, trained queries (1495; np 236, pub 1259):

| blocks | all | np | pub | note |
|---|---|---|---|---|
| none | 0.3434 | 0.2962 | 0.3590 | reproduces Path B exactly (by construction) |
| group | 0.3458 | 0.3161 | 0.3557 | np gain mostly np C1 (40 queries) |
| group frag ann | 0.3434 | 0.3054 | 0.3560 | |
| expl | 0.3235 | 0.2927 | 0.3338 | below the baseline; dumps verified aligned (dens corr 0.99999999) |
| xe | 0.3434 | 0.2976 | 0.3586 | |
| ana | **0.4470** | 0.5095 | 0.4262 | |
| group ana | 0.4422 | 0.4942 | 0.4249 | |
| ana expl xe | 0.4421 | 0.5007 | 0.4226 | |
| all six | 0.4258 | 0.4766 | 0.4088 | |

Stage 2 (8 jittered fits each, `s2_sensitivity`; against the readout chain: single fits 0.5217, mean score 0.5225):

| stage 2 forward inputs | single fits: mean, sd | mean score of 8 fits |
|---|---|---|
| `fwd_ll` + `comb_readout` (group), replacing `fwd_readout` | 0.5247, 0.0029 | 0.5256 (paired vs chain +0.0031, 90 % -0.0045..+0.0135, p_better 0.65) |
| `fwd_ll` + `comb_readout` (ana), replacing `fwd_readout` | 0.5162, 0.0024 | 0.5153 |
| `fwd_ll` + `fwd_readout` + `comb_readout` (ana) | 0.5191, 0.0028 | 0.5218 |

- `frag`/`ann` and `xe` add nothing given the forward densities. The fragment evidence itself is real
  (truth's mean rank percentile by matched-peak fraction alone 0.24, chance 0.5), so it is redundant with
  what the forward model reads, not broken.
- `expl` hurts out of fold in every pub cell. The likely reading: the item/fragment-size codes let the
  readout fit structure-class regularities that do not carry across query folds. Not investigated further.
- `ana` is the one block with large signal, but it is the analog information stage 2 already has
  (`analogs_k`, the same analog set): in place of `fwd_readout` it loses the forward-only signal (-0.007),
  alongside it it adds nothing. The within-shortlist screen cannot see redundancy with stage 2's other
  features; for blocks that overlap them it is no guide.
- `group` is the only arm above the chain (+0.003), under the +0.004 bar and p_better 0.65: undecided,
  not adopted.
- Seen-structure shortcut (diagnostic D, `casmi.studies.seen_decoys`): the truth's MRR against each kind of
  decoy alone. Path B's readout gains against unseen decoys (0.333 -> 0.376) more than overall, and
  `ana`'s gain lives there too (0.376 -> 0.493), flat against library decoys: neither is a shortcut.
  Side fact: 1779 of 2319 shortlisted truths are in the inverse's decoy tables (14 % of decoys are),
  because `data/decoys/decoys.parquet` holds every corpus structure; training excludes held-out
  structures by key, so this is not a leak.
- Decision: Path B (fwd-v2 readout) stays; B2 closed. Per-peak evidence from the other components
  is either already in the forward densities or already in stage 2.

