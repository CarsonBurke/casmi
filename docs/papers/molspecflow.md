# MolSpecFlow: Mass-Constrained Hybrid Flow Matching for Joint Molecular-Spectral Analysis

| | |
|---|---|
| Authors, venue, year | Yu Wang, Fan Yang et al. (Peking University, Tencent AI for Life Sciences, others); bioRxiv 10.64898/2026.01.28.702438 v1 (posted 2026-02-01). The PDF header reads "Proceedings of the 43rd ICML, PMLR 267, 2026"; acceptance is not otherwise verified |
| Links | bioRxiv https://www.biorxiv.org/content/10.64898/2026.01.28.702438v1 / code: not released ("Software and Data" promises release upon acceptance; GLACIER Table 1 notes "does not have an open-source implementation") |
| Full text | [full/molspecflow.md](full/molspecflow.md) |
| Task | de novo generation / forward prediction / inverse retrieval (one joint model) |
| Input → output | MS/MS spectrum (+ mass/formula constraints) → SMILES; molecule → binned spectrum; spectrum → fingerprint for retrieval |

## Claim in one paragraph

MolSpecFlow is one transformer trained by "hybrid" flow matching: continuous optimal-transport flows for
spectral peaks and fingerprints, and discrete probability flows for SMILES tokens. Generation is constrained so
that token masses add up to the precursor mass. It is pretrained on about 100M molecules (ZINC) and 42M
unlabeled spectra (GeMS), then finetuned on MassSpecGym. It claims state of the art on MassSpecGym for de novo
generation (Top-1 3.11% vs DiffMS 2.30%, Table 1), spectrum simulation (cosine 0.63 vs FraGNNet 0.52,
Table 2) and retrieval (HR@1 15.31% vs MIST 14.64%, Table 3). For this cluster, the only relevant part is the
forward-simulation row. Its hit rate is 55.32% on the mass challenge, but it is binned at 0.1 Da rather than
MassSpecGym's 0.01 Da, and no formula-challenge (same-formula isomer) number is reported.

## Method

- **Joint model:** an 8-layer, d_model 512 transformer (8 heads, d_ff 2048, dropout 0.1; Appendix D.2).
  Molecule tokens, spectrum peaks and fingerprints are modelled jointly with mask-conditioned pretraining
  (Sec. 3.1.2), then conditional finetuning per task (Sec. 3.1.3).
- **Continuous flow** (Sec. 3.3.1) covers spectra and fingerprints. Peaks are encoded with learnable Gaussian
  basis kernels: 128 for m/z (max 5000) and 64 for intensity (Appendix C.1). A relative m/z attention bias is
  added (C.3).
- **Discrete flow** on the probability simplex covers SMILES tokens (Sec. 3.3.2).
- **"Path-marginalised learning"** trains on multiple SMILES orderings of each molecule, to counter
  canonicalisation bias (Sec. 3.2).
- **Physics constraints:**
  - Token-level mass and formula embeddings, with expectation-based mass/formula objectives (Sec. 3.4).
  - Inference uses synchronised hybrid Euler integration (Sec. 3.5).
- **Forward prediction** fixes the molecule and integrates only the spectral flow (Appendix "Forward Prediction
  (Simulation)").
  - There is no fragment enumeration and no explicit ion or formula annotation: peaks are generated directly as
    continuous (m/z, intensity) points.
  - The paper says global attention captures "long-range rearrangement reactions … (e.g., hydrogen scrambling)"
    (Sec. 4.3). That is an explanation it offers, not something it tests.

## Data

- **Pretraining:** "ZINC 100M" (~100M drug-like molecules) and GeMS (42M unlabeled MS/MS spectra; Appendix
  B.1).
- **Paired data:** MassSpecGym only, the official MCES split (231,104 spectra / 31,602 molecules quoted;
  Sec. 4.1). Figure 1 also mentions "~700K MS-Mol pairs", which the text does not explain further.
- **Forbidden sources:** no NIST, NPAtlas, NPASS or HMDB is named. GeMS is the unlabeled MassIVE/GNPS
  corpus from DreaMS ([dreams.md](dreams.md)), so it is permitted. The molecule set is "ZINC 100M" in Appendix B.1
  and "a 100M subset of ZINC22" in "Software and Data"; the spectrum side is DreaMS-A. The source of Figure 1's
  "~700K" pairs is never named, so forbidden paired data cannot be ruled out. Its overlap with MassSpecGym test spectra is not
  discussed.

## Results

**Spectrum simulation, MassSpecGym (Table 2; the setting is not stated in the paper).** Bins are 0.1 Da per
Appendix E.3. The baseline rows are identical to MassSpecGym's simulation-challenge mass-challenge table (≤256
same-mass candidates, [M+H]+ subset with CE annotations), so the HR columns are mass-challenge numbers. That is
our inference, supported by GLACIER Table 1, which lists MolSpecFlow under the mass challenge only.

| Model | Cosine Sim. | J.S. Sim. | HR@1 | HR@5 | HR@20 |
|---|---|---|---|---|---|
| Precursor m/z | 0.15 (0.14-0.17) | 0.15 (0.14-0.16) | 0.38 (0.21-0.62) | 1.72 (1.32-2.18) | 7.17 (6.32-8.04) |
| FFN Fingerprint | 0.25 (0.24-0.26) | 0.24 (0.23-0.25) | 8.44 (7.56-9.34) | 21.43 (20.10-22.79) | 38.57 (36.99-40.23) |
| GNN | 0.19 (0.18-0.20) | 0.20 (0.19-0.20) | 3.95 (3.37-4.62) | 11.92 (10.87-13.00) | 26.27 (24.83-27.82) |
| FraGNNet | 0.52 (0.51-0.53) | 0.47 (0.46-0.48) | 46.64 (44.98-48.26) | 72.56 (71.18-74.00) | 83.58 (82.34-84.75) |
| MolSpecFlow | 0.63 (0.61-0.64) | 0.59 (0.57-0.59) | 55.32 (52.97-56.87) | 79.98 (79.01-81.32) | 89.54 (88.32-90.76) |

On the same mass challenge, GLACIER Table 1 lists ICEBERG 2.0 at 63.95 and GLACIER at 69.69 / 69.95
([glacier.md](glacier.md)). MolSpecFlow is below both.

**Retrieval (Table 3, Appendix E.4).** This ranks candidates by Tanimoto similarity between a fingerprint
predicted from the spectrum and each candidate's fingerprint. It is inverse retrieval, not forward-spectrum
matching. The baselines match MassSpecGym's standard (mass) retrieval table.

| Model | HR@1 | HR@5 | HR@20 | MCES@1 |
|---|---|---|---|---|
| MIST | 14.64 (13.82-15.54) | 34.87 (33.69-36.10) | 59.15 (57.89-60.39) | 15.37 (15.12-15.62) |
| MolSpecFlow | 15.31 (14.45-16.21) | 35.76 (34.42-36.32) | 61.32 (59.73-61.92) | 14.32 (14.15-14.98) |

De novo (Table 1): MolSpecFlow_pred Top-1 3.11%, Top-10 5.23%; MolSpecFlow_oracle 13.6% / 17.1%; DiffMS 2.30% /
4.25%.

## Limitations and caveats

- **Bin width.** Spectral similarity and simulation hit rates use 0.1 Da bins (Appendix E.3), against
  MassSpecGym's 0.01 Da. GLACIER Table 1 flags that "the comparison has to be made with extra care". Coarser
  bins make similarity easier, so the 0.63 cosine against FraGNNet's 0.52 is not like for like.
- **Setting not described.** The paper never states which candidate set (mass or formula) or which subset the
  simulation hit rates use, nor how missing collision energies are handled. Several CI bounds are odd: Table 2
  J.S. 0.59 has CI (0.57-0.59), and Table 3 HR@5 35.76 has an upper bound of 36.32.
- **Not usable as a forward scorer.** There is no code, no speed figure (GLACIER Sec. 4.2.4) and no ablation of
  the forward head. The ablation in Sec. 4.5 covers de novo only.
- **Isomer claims not shown.** "Distinguishable spectral fingerprints unique to specific isomers" (Sec. 4.3)
  rests on a mass-challenge hit rate, which mixes in other formulas. It is not shown on same-formula sets.
- **Formula handling contradicts itself.** De novo is described as the setting without a formula, yet the
  model conditions on formula embeddings and trains a formula objective (Sec. 3.4, Sec. 4.5 ablation). This
  does not affect the forward task.
- **Possible leakage.** GeMS unlabeled spectra may contain the test spectra; this is not discussed. See the
  pretraining-leakage discussion in [full/massspecgym-wild.md](full/massspecgym-wild.md).

## Relevance to CASMI

- **Little to adopt for same-formula ranking.** The forward evidence is mass-challenge only, at 0.1 Da, and
  below ICEBERG 2.0 and GLACIER on the same table.
  - Our discriminating evidence is intensity on shared, formula-identical peaks.
  - A peak generator that does not commit to ion formulas gives no per-ion likelihood. Our fwd_ll, the
    noise gate and the per-peak readout all rely on one.
- **What differs from forward-v2:**
  - Continuous peak generation with no fragment support. Our support is ≤3-cut enumeration with ±3 H.
  - Large unlabeled-spectrum pretraining (42M GeMS) and 100M-molecule pretraining. We pretrain on nothing
    comparable for the forward model.
  - A joint inverse/forward model. Our shared-encoder joint models (combined/One/Seven) have not beaten
    separate models.
- **What it predicts for us (extrapolation):** unlabeled-spectrum pretraining helped their fingerprint
  retrieval slightly (HR@1 +0.67 over MIST, overlapping CIs). There is no evidence that it improves isomer
  ranking by a forward model.
- **Recommendation:** none to adopt. Keep it as a reference point for the mass challenge only. Revisit if code
  and a formula-challenge result at 0.01 Da appear.
