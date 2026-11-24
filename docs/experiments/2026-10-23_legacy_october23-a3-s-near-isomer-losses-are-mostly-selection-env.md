---
date: 2026-10-23
line: legacy
arm: october23-a3-s-near-isomer-losses-are-mostly-selection-env
status: legacy
result: A3 near-isomer losses mostly selection, env and two queries (318, 1877), not a mined8x defect: RR near part at Tanimoto>=.7 e180 -.0026 [-.0046,-.0008], about 60% env; inverse ensemble not carried to stage 2
topics: analogs, neural-ranker, np-chemistry
parent: 2026-10-19: D control completed; selected-pair structure specificity
moved_from: ABLATIONS.md line 5994 at b2b89c7b
---
### October23 (b): A3's near-isomer losses are mostly selection, env and two queries, not a broad mined8x defect (exploratory, cached, no compute)

Status: read-only post hoc diagnosis of the stored C, Cenv (W1 v3frag + env) and A3 bags, their fits and the cached
score tables. Packet `data/tmp/p2_isomer_20261023/` (README there); independent red-team in `redteam/`. Similarity
bins were chosen after the results; the RR decomposition below does not depend on them except through its threshold.

- Method: the earlier `loss_isomers` contrast conditioned on "the rival above the truth", so a model that removes
  dissimilar rivals leaves near-isomers on top with no change in how it orders any pair. Instead:
  - Pair level (`pair_isomers.py`): rivals = union of the three bags' top-10 non-true candidates (29,499 pairs). Per
    pair: Morgan-2 Tanimoto to the truth, and whether each layer orders the truth first. Layers: inverse, stage 1,
    readout, forward, env, stage-2 bags. Query-cluster bootstrap in `pair_contrasts.py`.
  - RR level (red-team `rr_decompose.py`): a Shapley-style split of each query's A3 − C RR change into rivals
    near the truth and the rest. It counts every rival, with gate weights and the 0.22 non-NP mix, and reproduces the
    stored per-query RR exactly.
- pub/np: the near-isomer reading is mostly selection.
  - Stage-2 pair win rate, A3 − C, Tanimoto ≥ 0.7: pub −0.004 [−0.011, +0.003], np +0.016 [−0.010, +0.056].
    Below 0.55: pub +0.040, np +0.055.
  - RR near part at ≥ 0.7: np +0.0007. pub has a small real give-back the pair rates hid: −0.0053 [−0.011, −0.0005],
    7 of 8 matched fits negative, about half of it env (Cenv − C −0.0029). The gains sit against dissimilar rivals
    (far part pub +0.016, np +0.032).
- e180: real, fit-stable, but small at the gate's metric except through 318 and 1877.
  - Pair win rate at ≥ 0.7: A3 − C −0.020 [−0.033, −0.009]. All 8 matched fits are negative (−0.011 to −0.021);
    the half-bag null is ±0.004. Split: Cenv − C −0.008 [−0.020, +0.002] and A3 − Cenv −0.011 [−0.025, −0.000].
  - RR near part at ≥ 0.7: −0.0026 [−0.0046, −0.0008], 8/8 fits negative. About 60 % is env (Cenv − C −0.0015);
    mined8x given env, −0.0008 [−0.0025, +0.0009], is not established.
  - At ≥ 0.55 (or the same Murcko scaffold) the near part is −0.018 [−0.039, −0.0006]. Without 318 and 1877
    (rivals at 0.647 and 0.615) it is −0.0019. The e180 risk is two hard queries plus a small spread-out term,
    offset by gains against dissimilar rivals.
  - C's bag luck (amendment) sits almost entirely in the dissimilar-rival part.
- What decides the flipped pairs:
  - Stage 2 follows its arm's inverse in both directions: on pairs A3 newly loses (e180, ≥ 0.55), v3_frag's
    inverse favours the truth in 81 %, mined8x's in 45 %; mirror image on pairs it newly wins. This is
    outcome-conditioned and fits any mechanism.
  - No detected increase in stage 2 following the inverse under A3 (−0.034 [−0.104, +0.044], a non-detection).
  - The readout refit is not implicated (0.42 vs 0.415 truth-favouring on the bad flips).
- Env is anti-informative on e180, measured on all pairs: the truth wins env 0.25 below Tanimoto 0.55, 0.30 at
  0.55–0.7 and 0.49 at ≥ 0.7. In pub it wins about 0.56–0.60. This matters only through stage 2's use of env, which
  costs about 60 % of A3's ≥ 0.7 e180 give-back and half of pub's.
- 318 and 1877 are positional or chain isomers that the forward model (`fwd_ll`) and env both put on the rival
  side. Only v3_frag's inverse ordered them correctly; on 1877, 5 of 8 cached v3-family inverses favour the truth
  and v3_base reverses it too. These look close to unidentifiable from the current signals. That is inferred, from
  two queries.
- Re-draw versus mined-family domain error: open.
  - `inverse_panel.py`: every retrained v3 inverse flips 30–40 % of e180 ≥ 0.7 pairs relative to v3_frag. Near-isomer
    orderings are weakly identified at the inverse level. That is measured, but on the non-guided rows only (108 of
    564 e180 ≥ 0.7 pairs; 318's rival is a guided row).
  - On that subset mined8x has no established deficit (−0.027 [−0.153, +0.103]), so "mined8 and hard8 do not share
    it" compares against nothing.
  - Flip correlations with mined8x (0.42–0.58) sit near the 0.5 that independent re-draws against a common
    reference produce. The mined family is slightly higher (0.50–0.57 against 0.41–0.44), a weak hint of shared
    structure.
- Inverse-checkpoint ensemble (`inverse_ensemble.py`; members fixed before the run: the 8 v3-family checkpoints,
  mean of per-query z-scored `inv_mean`):
  - Standalone inverse MRR@25 on the non-guided pool, 90 % (`redteam/ens_boot.json`): e180 +0.106 [0.067, 0.152]
    over v3_frag and +0.053 [0.023, 0.092] over its best member; pub +0.071 [0.058, 0.087] and +0.034 [0.014, 0.052].
    np −0.010 against its best member (mined8).
  - No member carries it alone (drop-one changes ≤ 0.012).
  - Leakage: all 8 trained on `data/splits` with every C2/C3 and e180 truth held out (`runs/inverse/*/config.json`,
    checkpoint configs). The decoy tables have no e180 hit; the one C2 hit is the already-exempt pub 1711
    (`redteam/decoy_leakage.json`). npv trained on 124 np truths and is excluded.
  - Not carried to stage 2. Standalone gains have repeatedly failed to transfer: hard8_fwdinit, the best member
    here, was −0.002 at stage 2 (ABLATIONS ~2807); mined8 went +0.011 at stage 1 and −0.001 at stage 2; ens2/ens3
    were null in the stage-1 ranker with weaker members (~2763). mined8x itself is −0.052 standalone on e180 against
    v3_frag and ties it at stage 2. Red-team prior for a ≥ +0.01 stage-2 gain is about 15–20 % (judgement).
- Revised reading (inference):
  - A3's near-isomer weakness is mostly selection plus env, with a small mined8x part that is not established. The
    e180 gate risk is concentrated in 318 and 1877. "W1's env bag keeps both at rank 1, so mined8x" holds for those
    two queries only; env carries most of the diffuse give-back.
  - P2 should not be framed as fixing mined8x. The near-isomer cost it could recover from A3 at RR level is about
    0.003 plus two queries.
  - Env's place in the stack is the open stage-2 question. Env alone failed the judge (P 0.565), it is
    anti-informative on e180, and its value given mined8x is unmeasured: that is the A2 contrast, held by the user.
- Designed, not run (no compute was authorised):
  - Ensemble-inverse stage 2 at A3's frozen shortlist. Swap only the inverse columns (inv/joint/xe mean and max) for
    8-member z-mean ensembles. Score the shortlisted guided rows with the 6 unscored checkpoints (about 3–5
    GPU-min, inferred from P1's 3.2 min for 3.77 M rows), then fit matched 4-fit halves against A3's fits 0–3 and
    4–7 (CPU, about 35 min each).
  - Read the mechanism from the fit-stable quantities: e180/pub RR near part and the ≥ 0.55 pair win rate (fit sd
    ≈ 0.003). Not from e180 RR, whose matched single-fit sd is 0.0106.
  - Stop if either half's headline gain is below +0.005, or the e180 change comes only through 318/1877.
  - Continue to the full chain with the judge only if both halves gain at least +0.008, pub's lower bound and e180
    are no worse than −0.005, and the ≥ 0.55 near part improves.
  - Not proposed now, given the transfer record. It becomes worth running if a stage-2 change elsewhere shows the
    inverse's weight on near-isomers is binding.

