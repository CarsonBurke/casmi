---
date: 2026-11-19
line: legacy
arm: toy-prior
status: completed
result: structure-only prior without popularity: NP-vs-NP at chance once matched (AUC .48-.56); catalogue-neighbour support best vs non-catalogue rivals (.88 L) but .41 on novel clean z; writer A q anti-informative (.31)
topics: toy, catalogue-prior, popularity
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11677 at b2b89c7b
---
### toy-prior (2026-11-19, completed; CPU only; agent toy-prior, branch `toy-prior`; `data/tmp/toys_20261119/prior/NOTES.md`)

Question: among the same-formula near isomers a spectrum cannot separate, can a structure-only prior without
popularity pick the natural product, and which design does it best?

Setup:
- **Confusion model:** toy-observe's e180 per-(relation, Tanimoto band) confusion table (multi-CE pm, independent).
- **Rivals:** every other identity of the truth's formula group in the 90.8M isomer store. Confusable means
  Tanimoto > .3.
- **Panels:**
  - X: np-ex, 250.
  - L: 4,000 catalogue NPs with no literature and no spectra.
  - M: 5,000 measured catalogue NPs, 4,000 of them with literature <= 10.
  - N: K1 novel_z clean z, 685.
- **Series hold-out:** every panel truth's series (Tanimoto >= .7) is dropped from all training, positives and
  negatives. Training is cross-fitted by formula-group fold.
- **Designs:**
  - D2: RDKit NP-likeness.
  - D3: writer A's spectrum-free q(G|f), on N.
  - D4: a within-formula contrast, catalogue NP vs DB non-NP, on Morgan bits, linear or MLP.
  - D5: exact catalogue-NP neighbour support.
  - D6: measured vs unmeasured NP.
- **Ceiling:** RR@25 with p_eff = min(1, 2 p a), where a is the probability that the prior places the rival above the
  truth.

Observation:
- **Two jobs.** A structure prior has only two jobs left, because the catalogue flag t already removes non-catalogue
  rivals of a listed truth:
  - job 1: catalogue NP vs catalogue NP;
  - job 2: an unlisted truth vs non-catalogue rivals.
- **Job 1 is at chance once rivals are matched to the truth's selection** (measured status, literature bin), for every
  design: L .48-.53, M .49-.56. The only exception is X, at .62-.68: dense catalogue series carry popularity, and on
  unmatched M the same score runs .45 (lit 0) to .77 (lit > 10).
- **Job 2 (AUC against non-catalogue confusable rivals):**

| design | L | M | M lit 0 | X | N | N z_np |
|---|---|---|---|---|---|---|
| D5 neighbour support | .88 | .84 | .85 | .91 | .41 | .28 |
| D5, series removed | .83 | .80 | .82 | .88 | .41 | .28 |
| D4 MLP | .84 | .78 | .77 | .77 | .53 | .42 |
| D4 linear | .69 | .56 | .59 | .62 | .58 | .72 |
| D2 NP-likeness | .58 | .52 | .54 | .70 | .63 | .56 |
| D3 writer A q | | | | | .31 | .22 |

- **Break point** (by the truth's nearest catalogue-NP similarity, L, M and N pooled):
  - D5 runs .95 (.8-.9), .79 (.6-.7), .44 (.4-.5) and .28 (< .4).
  - D3 is .26-.32 below .5.
  - The MLP falls to .50.
  - Shallow features hold .55-.63.
- **D4 data scaling** (1/8 to 1): M .64/.69/.73/.78, validation loss 1.12/1.01/.91/.84. It has not saturated, but the
  catalogue is all the positive data there is. On N it declines (.57 to .53).
- **Ceilings** (spectrum only / with the best structure prior for an unlisted truth / with the flag for a listed truth
  / flag plus the best prior / perfect):
  - X .667 / .893 / .848 / .929 / .986
  - L .868 / .906 / .924 / .925 / .986
  - M .741 / .861 / .894 / .913 / .986
  - N .959 / .966 (D4 linear) / - / - / .986
  - Writer A's q lowers N to .950, and z_np from .934 to .909.
- **Taxon priors:** not built. No organism signal exists at test time, and collection-prior measured about 0.
- **Cost:** about .75 CPU-h in total, the largest anon peak 4.74 GB (panels; a defect, not removed). knn took 1,267
  CPU-s against a predicted 2 CPU-h.
- **Superseded by a red-team review before this entry:**
  - a ceiling that let a coin-flip prior halve confusions;
  - knn removing a listed truth from its rivals' reference;
  - non-NP negatives left inside held-out series.

Interpretation (inferred; scope: e180 confusion model, DB windows, these panels):
- **The answer to "about 100% without popularity" is no.**
  - The NP-vs-NP residue is .03-.09 RR on these panels (t vs perfect). No structure prior resolves it at matched
    selection.
  - NP vs synthetic is well resolved (.84-.91) only while the truth lies within about .6 of the catalogue.
- **The best prior is catalogue-neighbour support, not a learned classifier,** wherever the truth is near the
  catalogue. Even with the truth's series removed it beats the full-data MLP.
- **c2's q is beaten on N by every learned contrast and by NP-likeness.** q is anti-informative there, which matches
  one.md's prior weight 0 on novel chemistry.
- **Implication for the one model's prior readout:**
  - Read the prior as support from the cached catalogue latents the model already attends to (nearest and dense
    neighbours), not as an absolute q(G|f).
  - Gate its weight by catalogue distance, because every catalogue-anchored prior inverts for novel truths (their DB
    rivals sit nearer the catalogue than they do).
  - Do not expect any prior to break NP-vs-NP ties beyond popularity.
  - The never-listed term therefore stays spectrum-bound against DB rivals.

Unresolved:
- The confusion transfer to rivals without spectra.
- Whether hidden truths resemble X/M (near the catalogue) or N (novel).
- How a gate would read distance without knowing the truth: the confusable set's support spread is a candidate.
- D4's anon excess (~2-3 GB against .5 GB).

