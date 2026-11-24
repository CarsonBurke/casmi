---
date: 2026-11-21
line: omni-full
arm: whose-np-losses-are-they-close-analogues-or
status: legacy
result: pre-registration only: split each model's NP losses on S1 by rival-to-truth Tanimoto across omni-kin2, kin2, fwd-v2, inv_v3; read in 2026-11-21_omni-full_cross-model-np-losses-the-held-row-guard-and.md
topics: omni, np-chemistry, inverse
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26791 at b2b89c7b
---
### 2026-11-21 · omni-full: whose NP losses are they, close analogues or unrelated structures, across models · pre-registration

Regime: S1 (882 validation molecules no model in the lineage trained on), non-e180 synthetic (NP-likeness < -0.5, 115) against NP-like (> 1, 237), "all" rivals (slice + generated). The lead asked: if every model fails on the same NP isomers, that is identifiability, not architecture. After the omnifit red team the sharper form is to split each model's NP losses by how similar the beating rival is to the truth.

**Models on the same S1 lists** (index arrays checked identical):
- omni-kin2 (EMA 2822).
- kin2 (`runs/e2s/ktrain/kin2`, the likelihood-only arm, its read at step 16400).
- fwd-v2 (`runs/e2s/ktrain/base/read.npz`, prepare's base read).
- inv_v3 (`runs/inverse/v3_frag/best.pt`, joint_mean), *if the lead approves its GPU scoring*. Its checkpoint was selected on this validation split's MRR, which favours it on S1.
- The three forward models share a lineage (fwd-v2 → kin2 → omni-kin2), so agreement among them is weak evidence. inv_v3 is the independent family.

**Reads**, per model (script `data/tmp/omnifull_20261120/xmodel.py`; rival SMILES from the s0 val_table by (qid, ik14), Morgan r2/2048):
- RR gap (synthetic minus NP-like).
- The gap against rivals with Tanimoto < .5 to the truth only.
- Per truth, the rate of being beaten by a rival at Tanimoto ≤ .2 ("unrelated") and at ≥ .5 ("close").
- The overlap of failing NP-like truths across models: Jaccard of the sets with RR < .5.

**Predictions:**
- The three forward models' gaps are within ±.06 of omni-kin2's (+.29). Same family, same data.
- Unrelated-structure losses: NP-like at least 5 times synthetic's rate, in all three forward models.
- inv_v3, if read:
  - Its gap is at least +.10. NP chemistry is hard for it too; bench's catalogue-scope inverse showed np ~.32 against e180 ~.79.
  - Its NP-like unrelated-loss rate is under half of omni's: an inverse model's fingerprint head has no peak-likelihood failure mode.
  - The Jaccard of failing NP-like truths between inv_v3 and omni is at least .4.

**Reading rule:**
- Identifiability: inv_v3's NP gap is at least two-thirds of omni's, and the failing sets overlap (Jaccard ≥ .4), concentrated on close-analogue losses.
- An omni-family (forward model) weakness: inv_v3's gap is under a third of omni's.
- Spectrum or label quality: NP-like unrelated-structure losses are shared across families (inv_v3's rate at least half of omni's on the same truths).

**Price.** The forward-model part is CPU only, a few minutes. inv_v3 is one GPU scoring of about 882 × ~85 candidates × ~3.4 spectra, minutes on mlq, pending approval.

