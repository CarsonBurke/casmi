---
date: 2026-10-25
line: legacy
arm: october25-stage-2-failures-follow-truth-novelty-through-the
status: legacy
result: Stage-2 failures follow truth novelty through the inverse: dropping novelty costs AUC -.098 (all features .820); novel C2/C3 hold .466 weight, 46% of loss; fragment alternatives readout killed (-.0062 [-.0217,+.0080]); absent shortlist mass .1065
topics: domain-token, shortlist, inverse
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 6266 at b2b89c7b
---
### October25: stage-2 failures follow truth novelty through the inverse; novelty-inverse study queued; DiffMS constants and contracts (cached CPU, no model run yet)

Status: analyses on saved outputs and a frozen, red-teamed study design. No model output is new. Packets:
`data/tmp/directions_20261025/proposals_evidence.md` (sections 1–9, scripts in `scratch/`),
`data/tmp/directions_20261025/proposals_support.md`, `data/tmp/novelty_inverse_20261025/` (prereg sha256 `dde048a7…`),
`data/tmp/diffms_compare_20261024/STATE_20261025.md`, handoff `data/tmp/research_lead_20261025/HANDOFF.md`.

**Identifiability of dissimilar rivals (upper bound).** On enveda-180 [M+H]+ structures with a replicate spectrum at the
same CE (2,495 queries), real spectra of same-formula rivals at Tanimoto < 0.4 beat the replicate in 0.07 % of 120,573
pairs (median rival cosine .10 vs replicate .96); oracle RR .960. Replicates are probably same-session, so this is
optimistic. It refutes "dissimilar isomers are spectrally indistinguishable" as a general statement; it is not an
achievable ceiling.

**Where the T < 0.4 residual is** (random same-formula rivals from A3's shortlist, np/pub):
- Truth win rate against such rivals: forward .88–.90, inverse-m8x .81–.89, stage 2 (A3) .95–.97.
- Stage-2 losses are query-concentrated. The top 10 % of queries hold 78 % (np) and 92 % (pub) of the lost pairs, and only 27 % / 18 % of queries lose any.
- Forward and inverse fail together 2.3–2.5× more often than chance.
- A two-sided entropy score helps random rivals but not the lost pairs (np .456 = .456).

**What explains the bad queries** (95 of 1,470 queries with stage-2 T < 0.4 tail > 10 %; .082 headline weight, RR .19 vs .69).
Cross-validated logistic regression, all features AUC .820. Removing truth novelty (max Tanimoto to the 266,820 training
structures) costs −.098; spectral information +.005, pool/instrument +.007, chemistry −.025. The bad set is inverse-driven:
from novelty > .9 to ≤ .4 the inverse tail rises about 11×, the forward tail .07 → .11–.15. The forward tail itself is
explained by spectra count and chemistry, not novelty. Novel C2/C3 truths (≤ .6) are 375 queries, .466 of weight and
46 % of loss. mined8x's A3 − C gain sits there: +.0118 [.0005, .0254] at ≤ .5, about 0 above .8.
Caveat (design agent): this novelty used the first truth row, a tautomer for about 20 % of queries; the canonical structure
shrinks the np novel bin (64 → 21). Novelty also proxies library-analog availability.

**Train-proximity tilt.**
- In bad queries, 59 % of the T < 0.4 rivals that beat the truth under the inverse are closer to training than the truth, against 42 % of those that do not. Within-query Spearman of inverse score against rival proximity is +.25 (forward +.05).
- Subtracting proximity is negative: truth win rate .630 → .591 in bad queries and .894 → .525 in clean ones, because proximity is a valid prior when the truth is familiar.
- No stage-2 feature encodes it (`lib_sim_*` is spectral similarity to the candidate's own library spectra).

**Per-layer same-formula RR on novel C2/C3 truths:** forward .26–.34 and readout .27–.38 hold, inverse-m8x .13–.19 drops (pub .291 → .190).
So the inverse, not the evidence, fails on novel chemistry.

**Simulated-spectra inverse (v12_inv_sim2, October closure revisited).** sim2 − ctl on the v12 lists:
- pub novel +.081 [+.035, +.134] (n 128), pub novel C3, never simulated, +.077 [+.011, +.155], pub C1 +.076.
- So the gain is general, not novelty-specific.
- Its October closure rested on a pass-through estimate (5–10 % to stage 2) that mined8x contradicts. Sim-pretraining followed by real-only fine-tuning was never run.

**Study queued** (`data/tmp/novelty_inverse_20261025`, MLQ 14933–14938, default priority):
- Jobs: simulated-only pretraining (7,665 steps, 280,438 C3-clean structures, 861 eval C2 keys excluded), then the exact mined8x recipe from those weights; an unchanged mined8x rerun (`ctlp`, trainer-reproduction control); scoring; A3's stage-2 bag8 with the inverse table swapped; judge.
- Primary P: the stage-2 gain on novel np+pub truths.
- Rules:
  - KILL if P ≤ +.003 or np C2 falls by more than .03.
  - CONTINUE if P ≥ +.008 with lower bound > 0, overall gain ≥ 0, and P − P(ctlp) ≥ .005.
  - INCONCLUSIVE otherwise.
- SE(P) is about .009. Calibrated on mined8x − v3_frag, P = +.021 [.0075, .037], CONTINUE.
- Prediction: P +.004; KILL .5, INCONCLUSIVE .3, CONTINUE .2.
- Refreshed mining (about 75.9M re-embeddings) is the follow-up only on CONTINUE.

**Fragment alternatives, selection-free readout: KILLED** (`data/tmp/fragment_readout_20261025/readout/VERDICT.md`).
- Both matched-step EMA checkpoints (step 7182) reproduce their recorded dev macro exactly: MLQ 14790 (control, 206 s) and 14915 (alternatives, 177 s).
- On the 1,159 outer C2/C3 lists, alternatives − control is −.0062 [−.0217, +.0080]: np −.0139, pub +.0015, C2 −.0192 [−.042, +.001], C3 +.0068.
- H1 hard rivals −.064 (np cells tiny); H2 +.006.
- The rule D ≤ 0 kills it, so no ranker increment and no 6156 readout. The prediction (P(kill) .55) matched.
- The dev matched-step −.0068 reproduces, so the earlier pub gain was checkpoint selection. This scopes to this recipe, not to fragment evidence generally.

**Candidate support.**
- Absent mass is .1065 (C3 .1039, almost all pub).
- One isomer step from A3's top 25 reaches .054 (52 %); 35 % of the absent mass is beyond any local repair.
- A repair round from A3's top 25 (≤ 1000 rows a query, about 12 GPU-min) is estimated at +.003 to +.015 net (central +.008), below judge resolution. It is parked as the next GPU candidate.

**DiffMS constants.**
- Computed inside the isolated packet by upstream code from the published archives (downloads after the user's 00:49Z authorisation, checksums verified).
- msg reproduces the archive's own stats byte for byte; canopus is deterministic across seeds (max_n_nodes 71) but not yet probed against the weights.
- The frozen pilot holds only 3 eligible W1-absent truths, so execution is re-scoped to a preregistered W1-absent sample. MLQ 14918/14920/14921 are queued.

**Contracts.** Committed 6c42e85 (expected-tie RR canonical, tie definitions named) and 94ff34d (checkpoint split binding,
binding checks at initialiser, evaluation and resume, physical-step forward schedules). CPU suite 1517 passed, 61 skipped.

