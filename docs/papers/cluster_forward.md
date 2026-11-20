# Cluster: forward MS/MS prediction for ranking candidate structures

Reviewed 2026-10-09; updated 2026-11-19 (new papers, code check of ICEBERG/GLACIER, Wild v2 numbers; critique of
our own scorers in [critique-2026-11.md](critique-2026-11.md)). Scope: models that turn a structure into a predicted spectrum, published 2019 or later and
judged by how well they rank candidates, especially same-formula isomers. Every number below is copied from a
per-paper note, which cites its table or section in the fetched full text under [full/](full/).

| Paper | Note | Kind |
|---|---|---|
| GLACIER (2026) | [glacier.md](glacier.md) | One-stage learned fragment detector, ±6 H × charge retention/migration, contrastive finetuning |
| ICEBERG 2025 ("Neural spectral prediction…") | [iceberg2.md](iceberg2.md) | ICEBERG 2.0: CE/polarity, entropy loss, charge migration, Sinkhorn contrastive finetuning |
| ICEBERG (2023/24) | [iceberg.md](iceberg.md) | Autoregressive fragment DAG + intensity scorer |
| SCARF (2023) | [scarf.md](scarf.md) | Formula-level prefix-tree generation + intensities |
| FraGNNet (2024/25) | [fragnnet.md](fragnnet.md) | Enumerated bond-break DAG (depth 3/4), probabilistic fragment → formula model |
| MARASON (2025) | [marason.md](marason.md) | ICEBERG + retrieval of reference spectra with neural graph matching |
| FIORA (2025) | [fiora.md](fiora.md) | Single-bond-cleavage edge GNN, 5 ion states, sqrt-intensity MSE |
| SPARC (2026) | [sparc.md](sparc.md) | Reference-guided test-time specialisation of a pretrained predictor |
| MolSpecFlow (2026) | [molspecflow.md](molspecflow.md) | Joint molecule/spectrum flow-matching foundation model |
| ESP (2022/24) | [esp.md](esp.md) | Gate over two forward models, trained to maximise candidate rank |
| CFM-ID 4.0 (2021) | [cfm-id-4.md](cfm-id-4.md) | Probabilistic fragmentation (brief) |
| MassFormer (2021/23) | [massformer.md](massformer.md) | Graph transformer, binned output (brief) |
| 3DMolMS (2023) | [3dmolms.md](3dmolms.md) | 3D point-cloud encoder (brief) |
| Graff-MS (2023) | [graff-ms.md](graff-ms.md) | Formula and neutral-loss vocabulary classification (brief) |
| FERA-MS (2026) | [fera-ms.md](fera-ms.md) | FraGNNet-style depth-3 DAG, H-shift + neutral-loss channels, multi-level CE, out-of-support bucket (NIST20) |
| DeepMS2Reasoner / AIMe (2026) | [deepms2reasoner.md](deepms2reasoner.md) | Neuro-symbolic Markov fragmentation DAG, Graphormer action/halting heads, shared "other" bin (NIST20) |
| FlexMS (2026) | [flexms.md](flexms.md) | Benchmark crossing 11 molecule encoders with binned heads; fit and ranking diverge |
| GIF (2025) | [gif.md](gif.md) | LLM-generated fragments and intensities; a negative result (cosine .35 vs FraGNNet .52) |
| ActiveMS (2026) | [activems.md](activems.md) | Candidate verification ordering from candidate-candidate predicted-spectrum similarity |

Related audit, written by another agent: [full/massspecgym-wild.md](full/massspecgym-wild.md) (MassSpecGym v1.5).

## Shared benchmarks

### MassSpecGym simulation-challenge subset (read this warning first)

MassSpecGym's spectrum-simulation challenge uses only a **subset** of the benchmark: [M+H]+ spectra with
instrument and collision energy present (MassSpecGym v3 appendix, "Subsetting spectra for the spectrum
simulation challenge"; about 53% of entries carry a normalised CE). Each query has up to 256 candidates: the
mass challenge draws same-mass candidates and the bonus challenge draws same-formula candidates. GLACIER's
Table 1 baseline rows are identical to MassSpecGym Table 4 (FraGNNet 46.64 / 31.93, NEIMS-FFN 8.44 / 7.62), so
these are the simulation-subset numbers. GLACIER's text never names the subset; it quotes the size of the full
dataset (231,104 spectra), so treat this as an inference.

These numbers do **not** measure retrieval on the full MassSpecGym test. On the full test, with formula known
and missing CEs imputed, the data-safe ICEBERG retrain in MassSpecGym v1.5 scores Hit@1 **36.18%**
(massspecgym-wild Table 3). The ICEBERG 2.0 formula-challenge entry on the simulation subset is 44.35. Do not put
these two figures side by side, and do not compare either with inverse-model rows from the full retrieval
leaderboard.

Recall@1 (%), 99.9% bootstrap CIs in the sources:

| Model | Mass challenge (≤256 same mass) | Formula / bonus (≤256 same formula) | Source |
|---|---|---|---|
| Precursor m/z only (single peak) | 0.38 | 2.09 | MassSpecGym Table 4 |
| NEIMS (FFN) | 8.44 | 7.62 | MassSpecGym Table 4; GLACIER Table 1 |
| NEIMS (GNN) | 3.95 | 3.63 | same |
| FraGNNet | 46.64 | 31.93 | same |
| MARASON | – | 34.03 | MARASON Table 2; GLACIER Table 1 |
| MolSpecFlow | 55.32 (0.1 Da bins, not 0.01) | – | GLACIER Table 1 |
| ICEBERG 2.0 (with contrastive finetuning) | 63.95 | 44.35 | GLACIER Table 1 |
| GLACIER, no finetuning | 69.69 | 48.49 | GLACIER Table 1 |
| GLACIER, contrastive finetuning | **69.95** | **49.88** | GLACIER Table 1 |

GLACIER Sec. 4.2.2 notes that the mass challenge is easier than the formula challenge. Mass-matched candidates
often have other formulas and are easy to reject. The formula column is the one that matches our problem.

### NIST'20 (forbidden for us; read for relative ordering only)

The protocols differ between papers and cannot be pooled across rows of different blocks.

| Setting | Model: top-1 | Source |
|---|---|---|
| All adducts, PubChem isomer candidates, random / Murcko-scaffold split | GrAFF-MS 0.165 / 0.140; MassFormer 0.212 / 0.179; ICEBERG 2.0 0.335 / 0.316; GLACIER 0.390 / 0.384; GLACIER + CF **0.525 / 0.460** | GLACIER Table 2 (baselines taken from ICEBERG 2025) |
| [M+H]+, PubChem isomers (candidate count in an unfetched supplement), random / scaffold split | ICEBERG 2.0: 25.1% → 40.0% / 22.9% → 33.5% (see note) | ICEBERG 2025 Results / Fig. 2 text |
| ≤49 Tanimoto-nearest same-formula PubChem decoys + truth, structure-disjoint split; NIST20 / NPLIB1 | ICEBERG 0.189 / 0.290; MassFormer 0.191 / 0.198; SCARF 0.187 / 0.135 | ICEBERG SI Tables 4–5; SCARF Tables A1–A2 |
| 50 candidates (truth + 49 Tanimoto-nearest PubChem molecules), InChIKey / scaffold split | FraGNNet-D4 36.0 / 30.3; ICEBERG 36.0 / 27.9 (v2; v1 reported 23.8 vs 23.0 with Hungarian cosine) | FraGNNet Table 2; [full/fragnnet-v1.md](full/fragnnet-v1.md) |
| 50 candidates, random split, positive adducts | MARASON 0.278; ICEBERG 0.189; ICEBERG + CE 0.202 | MARASON Table 1 |

The ICEBERG 2025 row moves from the earlier model to ICEBERG 2.0. The two ends differ in training and data;
see [iceberg2.md](iceberg2.md). The NPLIB1 column is the only GNPS-derived (non-NIST) structure-ranking result
in the cluster. There, ICEBERG's fragment model beats the formula-level SCARF by a wide margin (0.290 vs 0.135),
while the two tie on NIST20.

Other settings, each reported only once:
- CASMI 2016 with mass-window ChemSpider candidates: MassFormer average rank 27.1, top-1 0.29, against a
  fingerprint model's 0.34 ([massformer.md](massformer.md) Table 1).
- CASMI 2016 category 3 with CFM-ID's own 10 ppm database ([cfm-id-4.md](cfm-id-4.md) Table 3).
- Same-formula PubChem sets for ESP: on NPLIB1, plain MLP/GNN forward models beat the ESP ensemble and MIST
  beats all of them ([esp.md](esp.md) Table 1D, Sec. 3.6).

## State of the art, November 2026 update

- **GLACIER is still the best published forward model on a comparable protocol.** No paper since reports
  MassSpecGym formula-track or simulation-subset numbers against it. FERA-MS and DeepMS2Reasoner train on NIST20
  and compare only to FraGNNet/ICEBERG v1 under their own decoy protocols; FlexMS benchmarks binned heads only;
  GIF is worse than FraGNNet.
- **Full test, data-safe retrains (Wild v2 Table 3, formula known, Hit@1):** GLACIER 39.47, ICEBERG 36.18
  (imputed CEs). The best inverse model there, MIST trained with 78M GLACIER-simulated pairs, gets 40.31; GLACIER
  leads at Hit@5/20. Source: the massspecgym-wild note on branch lit-denovo.
- **Code check (ms-pred e2fc3a9).** ICEBERG 2.0 also has 3 fragment-set attention layers, so cross-fragment
  attention does not explain GLACIER's lead (item 4 below is corrected). ICEBERG's MassSpecGym configs train with
  cosine, not entropy; the +7.4 entropy step is NIST-only. GLACIER's H shift is bounded by hydrogen availability
  (≤6 each way), not by broken bonds. Details in [glacier.md](glacier.md) and [iceberg2.md](iceberg2.md).

## State of the art for same-formula isomer ranking (October 2026)

- **Best reported:** GLACIER with contrastive finetuning, 49.88% Recall@1 (CI 48.25–51.49) on MassSpecGym's
  formula challenge, simulation subset, ≤256 same-formula candidates.
  - ICEBERG 2.0 scores 44.35 in the same table. GLACIER is the only open-source model above 45 there.
  - The GLACIER margin without finetuning (48.49) is already +4.1 points. Finetuning adds +1.4, which is
    inside the CIs.
- **Caveats:**
  - The authors of GLACIER and ICEBERG 2.0 also wrote MARASON and ran the table (all Coley group); there is no
    independent reproduction.
  - The evaluation is the simulation subset ([M+H]+, CE annotated), not the full test.
  - How missing CEs and the CE inputs were handled on MassSpecGym is not described.
- **No forward model reports MassSpecGym results with natural-product-specific or near-isomer
  (generated-edit) candidate sets.** The closest analogue is the single-step graph mutants that GLACIER and
  ICEBERG 2.0 use as contrastive negatives (Appendix E; ICEBERG 2025 Methods). They are trained against these
  but never evaluated on them.
- **Our position:** forward-v2 has never been run on any of these benchmarks
  ([comparisons.md](../comparisons.md)), so we cannot say where it stands. Our own same-formula shortlist
  statistic (forward top-1 among same-formula candidates: np 0.140, database-only 0.470, generated-only 0.195;
  ABLATIONS.md) is a different setting and not comparable.

## What the evidence supports for our design

What each item does to forward-v2 is our extrapolation, marked as such.

1. **Intensity modelling and the scoring rule matter more than fragment reach.**
   - ICEBERG 2025 ablation (Extended Data Table 1): replacing the loss with the entropy loss is the largest
     single step (top-1 0.214 → 0.288). This is a NIST20 result; the released MassSpecGym configs use cosine. Charge migration adds 0.307 → 0.335. CE adds 0.203 → 0.214.
   - FraGNNet Tables 9–10: the scoring rule alone moves top-1 from 25.4 (cosine) to 35.7 (sqrt cosine) to 36.0
     (the model's own loss).
   - FraGNNet Tables 4, 6 and 8:
     - Going from depth 3 to depth 4 cuts the unexplained intensity from 0.171 to 0.098 but barely changes v1
       retrieval.
     - ICEBERG fed oracle fragments almost matches D4 on fit.
   - This agrees with our own finding that isomers share 70–76% of their explained mass and are told apart by
     intensity on shared peaks. **Supports:** keep ≤3 cuts and spend effort on intensity and how scores are
     computed, not on wider support. The FraGNNet note derives (own derivation, not stated in the paper) that
     FraGNNet-D3 support equals our ≤3-boundary-cut support.
2. **Charge-site and hydrogen channels.**
   - Charge migration is the one ion-state change with a measured retrieval gain (+2.8 top-1, ICEBERG 2025
     Ext. Data Table 1). GLACIER carries it forward: 13 H states (±6) × CRF/CMF = 26 outputs (Sec. 3.3). The
     paper says shifts are bounded by broken bonds; the code bounds them by hydrogen availability (≤6 each way).
   - No paper ablates the width of the H window for retrieval. FraGNNet uses ±4, FIORA 5 states, ours ±3 plus
     0–2 waters. Our vocabulary extensions lowered the truth-vs-isomer reach ratio.
   - **Supports, as a test:** a charge-retention/charge-migration split of our ion items with the H window
     unchanged. Do not widen the H window.
3. **Contrastive or ranking finetuning: real but inconsistent; the gain depends on the negatives.**
   - GLACIER Table 4: +13.5 top-1 on NIST random, +7.6 on scaffold, only +1.4 on MassSpecGym formula; cosine
     drops (0.821 → 0.802 on NIST random).
   - ICEBERG 2025: +0.006 top-1 on the ablation.
   - ESP: its rank-trained gate does not win on NPLIB1.
   - Ours: the "joint-rank-mined" head tied fwd-v2, and the likelihood and ranking gradients were opposed on a
     shared head.
   - What none of them did, and what our data says matters: train the ranking term against our *generated*
     near-isomers (71–72% of np/pub same-formula competitors). GLACIER and ICEBERG 2.0 use 50% same-formula
     PubChem + 50% single-step mutants as negatives, the nearest published analogue.
   - **Supports, as a test:** a hinge or Sinkhorn soft-rank finetune of fwd-v2 on likelihood differences
     against edit-generated decoys. Keep the likelihood term, since GLACIER and ICEBERG keep their reconstruction
     loss, and report generated-only same-formula top-1. Our tie result is the prior.
4. **Learned support selection beats enumerate-then-score at equal data, and is faster.**
   - GLACIER over ICEBERG 2.0: +5.7 mass, +4.1 formula without finetuning; 1.3 vs 10.8 ms per spectrum
     (Table 3).
   - The gain cannot be separated from the backbone and set-level attention: GLACIER publishes no ablation
     with a fixed backbone.
   - Our enumeration already covers its support, since GLACIER's k=3 breakpoint atoms are trained from MAGMa
     and so do not reach beyond it. Its plausible benefit for us is **fragment-set attention** (global
     consistency between fragments), which our formula pooling lacks. Correction (2026-11-19 code check):
     ICEBERG 2.0 has 3 such layers too, so this is what both models have and F lacks, not the source of
     GLACIER's lead over ICEBERG.
   - **Supports, as a test:** a set-attention layer over enumerated fragment states. A detector is not needed.
5. **Retrieval augmentation and test-time specialisation are unproven for isomer sets.**
   - MARASON helps on NIST (0.278 vs 0.202) but trails ICEBERG 2.0 on the MassSpecGym formula challenge (34.03
     vs 44.35).
   - A same-formula near-isomer set will usually share one library neighbour, so retrieval may add little
     contrast between candidates (extrapolation).
   - SPARC targets the domain-shift problem we have (np on timsTOF).
     - On transfer from MassSpecGym to NPLIB1 it lifts ICEBERG's cosine from 0.517 to 0.650. An ICEBERG
       trained on NPLIB1 itself reaches 0.586 ([sparc.md](sparc.md) Table 1).
     - Its gains come from suppressing unsupported peaks (Table 3).
     - It evaluates no candidate ranking at all, so there is no isomer evidence to carry over.
   - **Supports:** cheap measurements first (neighbour-coverage rate for truths), not adoption.
6. **Likelihood is a fine retrieval score, but likelihood is not a model-selection criterion.**
   - FraGNNet's own-loss ranking ties the best tuned similarity.
   - GLACIER and ICEBERG show finetuning that improves ranking while lowering spectral similarity.
   - Our dropout run had better validation likelihood and worse ranking.
   - **Supports:** select forward checkpoints on same-formula ranking (including generated decoys), never on
     likelihood alone.
7. **Data.**
   - Most top numbers are NIST-trained: GLACIER/ICEBERG NIST results, FraGNNet, ESP, MassFormer, 3DMolMS,
     Graff-MS, CFM-ID, and FIORA's default model. MARASON's MassSpecGym CEs were pseudo-labelled by a
     NIST-pretrained model.
   - Usable external assets are limited to MassSpecGym-trained, data-safe releases (MassSpecGym v1.5 ICEBERG)
     and FIORA-OS. Audit them against AGENTS.md before any use.

## Benchmark we should run

To place forward-v2 among these numbers, run it on the MassSpecGym simulation subset, formula challenge
(≤256 same formula). Required first:
- Retrain with MassSpecGym test molecules excluded under its MCES split (our corpus likely overlaps; unverified).
- Use the v1.5 canonicalised candidates.
- Bind the bin width (0.01 Da) when computing cosine; our own ranking uses fwd_ll.

Report Recall@1/5/20 with bootstrap CIs, next to GLACIER 49.88 and ICEBERG 2.0 44.35. Add a generated-edit
decoy variant of the same queries, which no paper reports.
