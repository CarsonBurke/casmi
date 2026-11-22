# Open lines carried across the 2026-11-20 restart

Ideas and work from before the restart that are still promising, with their state. Closed lines are in
`docs/macro-bets-2026-11-20.md` and the common brief. Merges and the legacy lines below run through lead2
(session d850a130) under the lead's direction.

| Line | Owner | State | Next step | Why it might matter |
|---|---|---|---|---|
| No-caps likelihood: marked point process with per-spectrum noise intensity, censoring at the detection limit, listwise CE | proposal, `data/tmp/lead_briefs_20261120/no_caps.md` | given to the judge brief as a principle | judge decides | removes arbitrary caps and floors |
| Learned, acquisition-conditioned ion probabilities, with a price on each explanation (Occam) | Astra's recommendation, `data/tmp/toys_20261119/astra/CHALLENGE.md`; integrate2's LightGBM version closed | open | judge or ideation | rivals win through permissive multi-cut and H-shift explanations |
| Test-time adaptation of c2 (SOUR/FRIGID mechanism), label-free spectrum-only arm first | tta (4a9df60e) | profile done; provisional 2,750-bag replay approved at a 220-s cap | gate on bench's panel | targets the lab shift H1 exposes |
| Kaggle runtime: tiled catalogue mount, writer archive, 2-5.6x faster .510 | pipefast (504cc418) | held: the user's decision; remote-action list owed | the user | room for heavier models in the 9-hour T4 limit |
| BF16 numerics in the writer's q | denovo, f0fast | FP32 opt-in merged (f0fast 55b2085); serving impact measured at -.0006 | none | closed for serving |
| Insert channel with a better verifier (macro Bet 2) | none | waits on a verifier that separates truths from c2's own writes | after judge | absent truths, a·k_a about .1-.2 on the board |

Closed at the restart: c2rank2 and rerank cross-fitted fine-tuning on historical eval bags (their gates cannot certify
transfer; small listwise c2 fits read -.006 on .510 placement), integrate2's Occam features in the stage-2 LightGBM
(stage 2 is being replaced; the principle moves to judge).

Previous "one judge" (listwise head over frozen cached latents, c2-rank), for the record: every arm with a fixed-slot
.510 read lost. Base 21864 -.34 to -.41 on C2 (placebo included), q-free 21866 -.69, residual 22019 -.001 with zero
first-place changes. The F0 arms (21991, 21867, 21952, 21990) were cancelled untrained. Hard-negative arms became
macro Bet 1, closed at -.0014 to -.0065. Source: `data/tmp/aligned_20261116/agents/lead/NOTES.md` lines 1195-1206, 1284.

Closed later on 2026-11-20: physics2's full-peak c2 graft (full minus cap +.001, all from one C1 query) and
integrate2's Occam features (matched stage 2 -.0001). Available input: uncapped F0 scores on 24,591 W1 blocker views,
`data/tmp/f0_nocap_20261120/scores.parquet` (sha 8838be0c...; scalar likelihoods omit the undetected-bin term).

Astra's write-harm check (CHALLENGE.md on astra-toys 3c8fda0): writer insertion costs present-truth queries (H1
-.0167, 0 helped / 19 hurt; historical C2 -.0057 [-.0138, -.0002]) and gains on absent ones (C3 +.0230
[+.0060, +.0425], all from truths missing from the W1 pool); net all-class +.0063, spanning zero. Open idea: gate
writes on a per-query P(truth in catalogue), up to about +.017 on present-heavy labs like H1. In a single model this
is the absent-truth mass of one normalised distribution over catalogue candidates and writes, not a separate gate.

Near-isomer weakness (Astra, `data/tmp/toys_20261119/astra/challenge_c2_510/placement/discriminative/paired_refresh/swap/RESULT.md`):
c2 assigns swapped measured isomer pairs about 1.000 on 255 far controls, but only 5 of 10 near pairs (Morgan >= .7)
get both directions right, the same 5 for every checkpoint, with equal-length token tapes. Relevant to judge.
Embargo: Astra's reciprocal singleton ledger (`paired_refresh/singletons/receipt.json`) has 66/98 controls tagged
Enveda-180; read once (job 22230), never trained on; marked unusable.
