---
date: 2026-11-29
line: c3-order
arm: truth-vs-leader-mechanism
status: completed
result: "376 W1 C3 rank-2–25 losses: 155 truth already best hypothesis but slot 1 is a member (slot fill never crosses channels), 131 lose hypothesis order to c2/A′ (F0 prefers truth 61%), 90 both. Family-held promotion gate on served non-W1-ranker features: nominal board +.0072 [+.0038,+.0109], C3 +.0285, C2 −.0047, C1 −.0114; leans on c2/A′/F0 likelihoods, so masking may inflate it."
topics: c3-absent-truth, catalogue-prior, shortlist
---

## 2026-11-29: truth-vs-leader-mechanism (c3-order)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

**Question.** On the 376 W1 v2 C3 owners whose truth sits at issued rank 2–25 of the exact v7-fix
issuance ([census](2026-11-29_ideate-chem_c3-issued-location-census.md)), what puts the leader above the
truth: spectral readers, membership/catalogue priors, or the writer's fusion and slot channels? Then: does a
served-feature correction, fit held-out by family and read through the exact issuance, move C3 credit
without paying it back on C1/C2 heads?

### Predictions (written before joining truth and leader rows)

Seen beforehand: the census tables and one rival row (qid 1, leader a member with fused score below the truth).

1. Leaders are database members and truths hypotheses (non-member) in ≥ 60% of the 376 (P=.75), since
   W1 masks the truth's membership and 245 leaders are PubChem-flagged.
2. Readers (inverse, forward, Omni, TreeCross/xe) taken one at a time prefer the truth over its leader in
   40–60% of pairs. No single reader prefers the leader in more than 65% (P=.6). So spectral evidence is
   near-uninformative on these pairs, not decisively against the truth.
3. In Stage-1/Stage-2 contributions, membership/literature/catalogue features (in_pubchem, pc_*,
   formula_*, prior_*) explain more than half of the summed leader-minus-truth margin (P=.6).
4. Slot-fill's fixed member/hypothesis channel split is the binding constraint in ≥ 25% of pairs: the truth
   outranks the leader on the hypothesis score or on fused s, but cannot take a member's slot (P=.5).
5. Fix: a pairwise or prior correction gated on a served C3 proxy, held out by family. Predict a W1 C3
   issued delta of +.01 to +.03 MRR, with a 95% family-bootstrap CI that includes zero for the low end, and
   C1/C2 damage at most −.005 each. Net nominal board effect < +.01 (P=.7). The largest risk is that the
   W1 masking makes "member" a near-perfect anti-truth signal in simulation that does not hold on the board,
   where real C3 rivals and real C1/C2 truths are members.

Cost: CPU only, pandas/polars joins over seven lanes (~2 GB of parquet). Expect < 5 CPU-min and < 4 GiB.

## 2026-11-29 · Mechanism: where the issued order is decided

Code and tables: `data/tmp/c3_order_20261129/` (`pairs.py`, `slot.py`, `issued_all.py`, `oracle.py`, `gate.py`,
`evalgate.py`, `imp.py`; `gate_eval.json`). Every issued list is joined literal by literal to its slot-fill row
(highest final score among that literal's ik14, as the census does), with slot-fill `m` recomputed from the
deployed `slot_fill.json` through `casmi.absent.slotfill.features/score`. Consistency check: all 604 rank-1 C3
truths are the top hypothesis by `m` in a query whose first issued slot is a hypothesis, and per-owner RR equals
the census and the issued panel's `issued_rr`.

The served order has two steps. The interleave release fixes which positions hold a member and which a
hypothesis. Slot fill then permutes hypotheses among hypothesis slots by `m`. It never moves one across channels.
All 376 truths are hypotheses (one exception) because W1 masks them, so a loss sits in one of these two steps:

| Locus | Owners | Lost RR | Nominal board |
| --- | ---: | ---: | ---: |
| Channel-blocked: truth is the best hypothesis by `m`, but slot 1 is a member | 155 | 89.1 | .0303 |
| Hypothesis order: slot 1 is a hypothesis, but `m` prefers another | 131 | 87.9 | .0299 |
| Both | 90 | 74.1 | .0252 |

Evidence on truth versus leader, as the share of pairs where the leader scores higher (n where both are scored):
- Stage 1 (raw `score`) prefers the leader in .88 of pairs (n=152, median +1.81). Stage 2 does so in .74 (+.88) and fused `s` in .91.
- The spectral readers lean only mildly to the leader: inverse .61–.62, TreeCross xe .57–.58, joint .59, forward
  ll/readout .58/.61, Omni total/ll .59/.57, analog max .62.
- F0 prefers the **truth** in .60 of pairs (n=376).
- c2 q, c2 prior and A′ prefer the leader in .55, .61 and .57.
- pc_synonyms is higher for the leader in .78, and pc_literature is 0 on every masked truth.

So the spectra are close to uninformative on these same-formula pairs, with a mild lean to the leader. Stage 1
turns that into a decisive margin through membership and literature priors (prediction 2 holds; 3 is supported
but not measured with SHAP, which was skipped for budget). Within the 131 hypothesis-order losses, the leader is
a c2 write in 65 and an edit product in 26. `m` prefers it in all 131 (median +1.36). F0 prefers the truth in
.61, while c2 q and A′ prefer the leader in .73 each. Slot fill's weights let the writers' own catalogue-shaped
likelihoods outvote the one forward reader that favours the truth.

Prediction 1 holds (244/376 leader a member while the truth is a hypothesis, 65%). Prediction 4 holds strongly:
155 (41%) are channel-blocked, and 245 counting "both".

## 2026-11-29 · Fix 1: promote the first issued hypothesis over a slot-1 member

The action is an exact permutation of each issued 25: when slot 1 is a member and a hypothesis is issued, move
the first issued hypothesis to slot 1 and shift the rows between down one. Applied blanket, it lifts C3 from
.636 to .714 but drops C2 from .904 to .469, so it needs a gate. The release already acts as one: slot 1 is a
hypothesis in 795/1,146 C3 queries, against 44/1,428 C2 and 5/176 C1.

The gate is a LightGBM classifier on the 1,882 W1 queries with a member at slot 1 and an issued hypothesis. Its
label is whether promotion raises RR, weighted by |ΔRR| × class weight / class count (board weights .16/.45/.39).
It is fit out-of-fold with 5-fold GroupKFold by family. Class enters only the weights, never the features. Its
features are served values of the slot-1 member and the first hypothesis: c2 q and prior, A′, F0, `m`, catalogue
fields, readers, issued position and the count of issued hypotheses. The main arm excludes W1-fitted rankers
(Stage-1/2 scores, fused `s`). The rule p>.5 was fixed beforehand. Higher thresholds are shown for context only.
The CI is a 2,000-draw family bootstrap.

| Arm | Nominal board | C1 | C2 | C3 | Promoted C1/C2/C3 |
| --- | ---: | ---: | ---: | ---: | --- |
| Served, no W1 rankers, p>.5 (preregistered) | **+.0072 [+.0038, +.0109]** | −.0114 [−.0229, −.0027] | −.0047 [−.0077, −.0023] | +.0285 [+.0214, +.0366] | 4/18/88 |
| Same, p>.8 | +.0047 [+.0024, +.0073] | −.0057 | −.0008 | +.0153 | 2/5/44 |
| With W1 rankers, p>.5 | +.0114 [+.0080, +.0150] | −.0028 | −.0027 | +.0334 | 1/15/108 |

Damage to correct heads: 4/4 promoted C1 queries and 16/18 promoted C2 queries had their truth at slot 1 (RR 1→.5).
Prediction 5 holds (C3 +.0285 within +.01–.03, net < +.01), but its C1 damage (−.0114) exceeds the predicted −.005.

**What the gate reads, and the transfer risk.** By gain, the top features are the hypothesis's `m` (.16), F0
hypothesis-minus-member (.07), the hypothesis's c2 prior (.07) and the count of issued hypotheses (.05). Then
come catalogue fields of the member: np_likeness, pc_synonyms and lib_sim. OOF by feature group (summed RR gain,
C1/C2/C3):
- writer likelihoods alone: −2.0/−9.7/+27.0;
- catalogue alone: −2.0/−7.4/+14.3;
- spectral readers alone: −2.5/−3.5/+3.8.

The gate mostly reads how strongly c2, A′ and F0 back the hypothesis. On W1 that hypothesis is a masked PubChem
compound, so the writers trained on catalogue-like structures may favour it more than they would a genuinely
absent board C3 truth. These numbers are an upper read until ideate-chem's masking check says how far writer
likelihoods differ between masked and genuinely absent truths. The 23 PubChem-absent W1 owners are too few to test it.

Other reasons to read this as optimistic:
- W1 C1/C2 heads (.95/.90) sit far above held H1 C2 (.485), and the deployed Stage 2 was fit on W1.
- With fewer C2 truths at slot 1 on the board, the C2 loss per promotion would be smaller.
- The C2 rate of "member at slot 1 but writer backs a hypothesis strongly" is unmeasured off W1.

Exact-trace scope: the fix acts after the writer, as a permutation of the literal issued 25. Its issued RR is
therefore exact from the issued lists, and the kaggle-v8 CPU trace was not needed.

**Next build (not run).** For hypothesis-order losses, refit slot fill's within-hypothesis weights with F0 up-weighted
against c2/A′, held out by family on W1 C3 plus the bench-v3 dev it was fit on. The ceiling is .0299 + part of .0252
nominal. The same masking caveat applies to c2/A′ in the other direction: they may *under*-favour real absent
truths, so lowering their weight is the move that is more robust to masking.

CPU: under 1 CPU-min in total, peak well under 2 GiB. No GPU, H2 or board read.

## 2026-11-29 · Held-base reread (not run)

kaggle-v8 says the CPU writer trace (`.worktrees/kaggle-v8/scripts/kaggle/v8_writer_cpu.py`,
`writer_issued(lane, scores)`; provisional) should take the held-fold parent `w1-refit-v2/control-lane-N.parquet`
as the v7-fix base, not the in-sample deployed `stage2_score` that the census and this record read. So the heads
in the promotion gate's read are optimistic for C1 and C2 as well as for C3. The decisive next read is to re-issue
all seven lanes from the held base through the trace, keeping the `exact` flag. Then refit and re-read the gate on
those lists. The trace's per-query output (rank, rr) is not enough for a channel permutation, so the reread needs
each query's issued literals with their member and hypothesis flags.

## 2026-11-29 · Genuine-absence stratum

ideate-chem's [membership counterfactual](2026-11-29_ideate-chem_c3-membership-counterfactual.md) finds that
restoring the masked truths' catalogue metadata resolves 86 of the 376 losses. Since the host defines C3 by PubChem
absence, the board-relevant stratum is the 23 W1 C3 owners whose truth is genuinely absent from PubChem
(`pc_true` false). Gate (served features, p>.5) and slot-fill arm B (F0 × 1.5, deployed slot fill otherwise), by stratum:

| Stratum | Owners | Issued MRR | Slot 1 a member (with an issued hypothesis) | Gate promoted | Gate ΔRR mean | Arm B ΔRR mean (moved) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Masked, PubChem-present | 1,123 | .641 | 334 (30%) | 87 | +.0287 | +.0041 (92) |
| Genuinely absent | 23 | .399 | 12 (52%) | 1 | +.0217 | +.0037 (5) |

The channel block is more common on genuine absence, at 52% against 30%. The gate barely fires there: it promotes
1 of the 12 blocked owners. Its p is mostly .005–.03, including .027 on an owner where promotion was worth +.75.
So the gate's C3 recognition is largely a recognition of masked PubChem compounds. This matches the
feature-group read, where writer likelihoods dominated. On the board the gate should be expected to promote rarely
and to transfer little of its +.0285 W1 C3 gain. Arm B's per-owner gain is similar across strata, but 5 moved owners
is too few to call it transferred. Both reads are n=23, observational.

For the interleave sketch, this means π must be fit or validated on genuine absence. Masked W1 C3 can only serve
as a mechanism diagnostic. Extending the genuine-absence panel (for example, W1 queries whose truths are absent
from PubChem but present in COCONUT/LOTUS, or the z_np panel) is a precondition, not a refinement.
