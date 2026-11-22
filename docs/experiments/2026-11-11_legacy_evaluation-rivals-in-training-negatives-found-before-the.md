---
date: 2026-11-11
line: legacy
arm: evaluation-rivals-in-training-negatives-found-before-the
status: legacy
result: A3 shortlist rivals leak into store-drawn training negatives (22% of 98,638 in-store A3 keys unmasked; 127,119 generated rows match an eval non-truth key across 2,371 of 2,749 queries); decoy formula beats truth at init for 17.3%
topics: shortcut-leakage, eval-protocol
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10469 at b2b89c7b
---
### Evaluation rivals in training negatives: found before the first slice-scorer training (2026-11-11; e2s-build, independent reviewer)

Measured by the reviewer (scripts `/var/tmp/claude-review/`), nothing trained yet.
- A3's shortlist was not in the isomer store's mask lists: of 98,638 in-database non-truth keys A3 has, W1 lacks
  and the store holds, 22 % were blocked (W1's: 100 %). Any model trained on store draws could train A3 rivals as
  negatives; A3-table numbers of such models are biased upward by an unmeasured amount. Which earlier arms (old
  e2s trainer: J/JD .174, t1 .021) are affected has not been checked.
- One-edit generated rows were filtered by held-out keys only: 127,119 of 3,845,965 rows (68,503 keys) equal an
  evaluation non-truth candidate's ik14, touching 2,371 of 2,749 queries (47,631 of the matched evaluation rows
  are generated, not in a database). Lower bound (ik14 against the metric key).
- At initialisation a decoy formula scores more than 5 nats above the true formula for 17.3 % of queries (n 320);
  a single bounded softmax then leaves those queries about 6 % of their gradient.
Changes (code and tests, not yet run on GPU): `build_masks` takes A3 as a competitor list and writes `keys.npy`
(`IsomerStore.blocked_keys()`); `slices.generated_rows` drops those keys; index manifest bound to the masks'
digest; `slice_loss` bounds p(formula) and p(truth | formula) separately; no checkpoint on non-finite statistics;
token proposal tables rebuilt with a recorded producer from training spectra only. Jobs 19600 (masks), 19601
(proposal). Open: the same filter on e2s-reach's generated-row table and other streams' generated negatives.
s0 predictions before training (`data/tmp/e2s_20261109/train_predictions.txt`): headline .30-.42 (W1 .5415); A3
same-formula np/pub C2/C3 macro .12-.22; e180 .45-.65; 3-4 GPU-hours.

