# Cluster: de novo structure generation from MS/MS spectra (2021 to 2026-11)

**Update 2026-11-19 (agent lit-denovo). Read this first: it supersedes the state-of-the-art claims below.**
- **FRIGID v3 retraction.** FRIGID v3 (25 Oct 2026) retracted its v2 MassSpecGym MIST checkpoint ("vFRIGID").
  Its ICEBERG augmentation molecules had been selected to resemble the test molecules.
  - On clean encoders (MIST 2M/4M-aug), FRIGID is 14.16 / 25.27 (NPLIB1) and 9.05 / 12.23 (MassSpecGym).
  - MS-GPT v2 is 17.09 / 27.59 and 10.22 / 13.21.
  - MassSpecGym in the Wild v2 rebuilt its leaderboard on MIST 4M-aug: FRIGID 9.05 leads, corrected MolForge 3.29.
- **Which numbers no longer stand.** Every row below that uses vFRIGID or the DiffMS-released checkpoint: MS-GPT
  v1, FRIGID v2, DualLGD, CoRe-Gen, and the new GEMS and Anchora.
- **Clean state of the art.** SOUR: 11.67 / 14.94 with a query-independent encoder, 17.98 / 24.70 with transductive
  test-set encoder adaptation.
- **Where the synthesis is.** New papers, per-method hardest-split results, the reach-versus-verification evidence
  and the ranked toy ideas are in [denovo-2026-11.md](denovo-2026-11.md). The tables below are kept with flags added.

Status as of 2026-10-09 (original text below, flagged where superseded). This page compares the per-paper entries in this directory. Every number below
comes from the cited paper's own table or section, through its `<slug>.md` entry and `full/<slug>.md`.
Where a number in paper X is quoted from paper Y, it is labelled that way. Metric conventions:
- "acc" is exact match on the 2D InChIKey first block, unless the paper's own entry says otherwise.
- "Top-10" is the best of the top 10 candidates.
- MCES and Tanimoto are best-of-k values.

## Papers in this cluster

| Slug | Method (venue, date) | Type | Conditioning at inference |
|---|---|---|---|
| [msnovelist](msnovelist.md) | MSNovelist (Nat Methods 2022) | fingerprint to SMILES RNN, formula hinted, rescored with CSI:FingerID | formula + CSI fingerprint |
| [spec2mol](spec2mol.md) | Spec2Mol (Commun Chem 2023) | spectrum to embedding to SMILES | precursor mass only |
| [massgenie](massgenie.md) | MassGenie (Biomolecules 2021) | transformer trained on simulated spectra | formula used as a filter |
| [ms2mol](ms2mol.md) | MS2Mol (ChemRxiv 2023, Enveda) | seq2seq transformer + learned reranker, natural-product focus | none (formula forcing ablated) |
| [nps-skinnider](nps-skinnider.md) | CLM for novel psychoactive substances (Nat Mach Intell 2021) | formula/mass-constrained sampling ranked by frequency | mass/formula |
| [deepmet](deepmet.md) | DeepMet (Nature 2026; bioRxiv 2024) | CLM generates a structure universe, ranked by mass + CFM-ID | mass window |
| [diffms](diffms.md) | DiffMS (ICML 2025) | discrete graph diffusion | formula fixes heavy atoms; MIST encoder |
| [madgen](madgen.md) | MADGEN (ICLR 2025) | scaffold retrieval, then scaffold-conditioned graph diffusion | formula + predicted or oracle scaffold |
| [msanchor](msanchor.md) | MSAnchor (AAAI 2026) | anchor-extended scaffold, then side chains | formula + predicted scaffold |
| [mist-molforge](mist-molforge.md) | MIST + MolForge (NeurIPS 2025 workshop) | fingerprint to SMILES | formula; **headline invalid (batched-MIST bug)** |
| [ms-bart](ms-bart.md) | MS-BART (NeurIPS 2025) | BART over fingerprint and SELFIES tokens | formula used only in reranking |
| [testtime-tuning](testtime-tuning.md) | TTT LM (arXiv 2510.23746, ICLR 2026 workshops) | transformer pretrained on simulated spectra, test-time tuned | formula as input |
| [omg](omg.md) | OMG (Anal Chem 2025; full text paywalled) | per-query fine-tuned generator, ranked by JESTR | formula (PubChem formula-mates) |
| [mbgen](mbgen.md) | MBGen (AAAI 2026) | many-body graph diffusion | formula fixes atoms |
| [flowms](flowms.md) | FlowMS (ICLR 2026) | discrete flow matching | formula fixes atoms |
| [msflow](msflow.md) | MSFlow (arXiv 2602.19912) | flow matching on CDDD embedding | **withdrawn (v2: possible data leakage)** |
| [linegraph-diffusion](linegraph-diffusion.md) | DualLGD (arXiv 2605.07048) | dual-stream line-graph diffusion | formula fixes atoms; DiffMS-released encoder weights |
| [core-gen](core-gen.md) | CoRe-Gen (arXiv 2605.12980 v2) | corruption-robust fingerprint-to-SMILES | formula (reranking + element mask) |
| [frigid](frigid.md) | FRIGID (ICML 2026) | SAFE masked-diffusion LM + ICEBERG-guided remask refinement | formula + MIST fingerprint |
| [ms-gpt](ms-gpt.md) | MS-GPT (arXiv 2607.23607) | SAFE-GPT conditioned on a band of fingerprint thresholds, LoRA | formula + MIST (vFRIGID) posterior |
| [marlin](marlin.md) | MARLIN (arXiv 2607.04774) | mass-shell-constrained block diffusion | **no formula** (precursor mass + ppm) |
| [foam](foam.md) | FOAM (arXiv 2602.07709) | formula-preserving graph GA, ranked by ICEBERG similarity | formula + **seed structures** |
| [sitgen](sitgen.md) | SiTGen (Research Square 2026) | retrieve from an in-silico library, rerank, generate conditioned on references | formula + **retrieved references** |
| [metgenx](metgenx.md) | MetGenX (Nat Commun 2026) | template (reference-structure) informed generation + LightGBM rerank | formula + **retrieved templates** |
| [msgo](msgo.md) | MSGo (Nat Mach Intell 2025; main text paywalled) | transformer trained only on CFM-ID pseudo-spectra of a PFAS library, beam 500 + formula filter | oracle formula + precursor |
| [diffnovo](diffnovo.md) | DiffNovo (Anal Chem 2025; paywalled, no numbers known) | latent diffusion decoded by BART, NIST20 only | apparently none (from the code) |
| [gems](gems.md) | GEMS (arXiv 2610.23617; ICLR 2027 submission) | learned 2-switch edit search from PubChem isomers, fingerprint-likelihood + consensus ranking | formula + MIST fingerprint (FRIGID-v2 checkpoints; **MassSpecGym one retracted**) + PubChem starts |
| [anchora](anchora.md) | Anchora (ICLR 2027 submission, anonymous) | retrieve, anchor-extended scaffold, SAFE diffusion completion, ICEBERG refinement | formula + retrieved reference (**DB holds target for 57-81 %**) |
| [mass-asm](mass-asm.md) | SpectraForge / MassProof (ICLR 2027 submission, anonymous) | state-machine "assembly" decoder + rule-based fragment reranker | formula + MIST fingerprint (**NIST20-trained**) |
| [sour](sour.md) | SOUR (ICLR 2027 submission, anonymous) | query-targeted GLACIER augmentation + transductive pseudo-label encoder adaptation; error-calibrated SAFE decoder | formula + adapted MIST; **clean encoder** |
| [esdm](esdm.md) | ESDM (ICLR 2027 submission, anonymous) | accelerated DiffMS sampling | formula |
| [mars](mars.md) | MARS (ICLR 2027 submission, anonymous) | LLM MCTS editing with CFM-ID and MIST | formula + retrieved references |
| [denims](denims.md) | DeniMS (ChemRxiv Feb 2026) | contrastive spectrum-graph embedding guiding graph diffusion | NIST23 headline (forbidden) |
| [llm-tools-msms](llm-tools-msms.md) | Shah et al. (arXiv 2611.03308; NeurIPS 2026 workshops) | frontier LLM agent with and without de novo tools | documented vs undocumented split |
| [llm-cot-ms](llm-cot-ms.md) | Wang et al. (arXiv 2601.06289) | zero-shot chain-of-thought LLMs | 0 % top-1 |
| [critical-mass](critical-mass.md) | Critical Mass (arXiv 2610.12694) | benchmark: MCES-10 splits percolate at 227k structures | |
| [nn-fp-baselines](nn-fp-baselines.md) | Khoo (arXiv 2610.02249) | nearest-neighbour fingerprint baselines | |
| [genret](genret.md) | GLMR (AAAI 2026) | generation used to rerank retrieval candidates | none |
| [formula-structure-comparison](formula-structure-comparison.md) | Che et al. (arXiv 2601.00941) | benchmark: oracle vs predicted formula for DiffMS, MSNovelist | NIST23/MoNA random split |
| [massspecgym-wild](massspecgym-wild.md) | MassSpecGym in the Wild (arXiv 2606.19624) | benchmark audit, corrected leaderboard | |
| [spurious-evals](spurious-evals.md) | Gupta et al. (bioRxiv 2026) | retrieval-benchmark shortcuts | |
| [denovo-review-2026](denovo-review-2026.md) | Molecules 31(5):769 (2026) | review | |

Not covered here (seen cited, not fetched): Pollmann, Bushuiev et al. review (ChemRxiv 2026);
MS2SMILES (BIBM 2023); Neuraldecipher (2020; appears only as the MIST+Neuraldecipher baseline). "Gaia-01" (Novogaia, 2025) has no entry: it exists only as a company blog post with no paper,
and FOAM excluded it over leakage concerns (it uses the DiffMS-released MIST checkpoint). Also not covered:
DiffSpectra (multi-modal, not MS/MS only) and ModiStruct (dissertation).

## Benchmarks and protocol pitfalls

- **NPLIB1** (also called CANOPUS) is GNPS natural-product spectra on the DiffMS split. Train and test
  molecules are structurally similar, so it is in-distribution and natural-product-like: this is the
  closer proxy for our queries. TTT also reports "NPLIB1-Full", its own split.
  - Where the spectra come from is disputed. The review (denovo-review-2026, Sec. 4.1) says NPLIB1's
    8030 spectra come "from NIST2020, GNPS, and MoNA". DiffMS (Sec. 4) calls it "the subset of GNPS
    data used to train the CANOPUS tool", and TTT (App.) says GNPS + MassBank.
  - Until the CANOPUS data page is checked, treat NPLIB1-trained checkpoints as possibly NIST-tainted.
    That is one more reason to retrain on our own allowed data.
- **MassSpecGym** uses the MCES >= 10 held-out split. Its de novo "bonus" challenge gives the formula.
  Every top-1 number below assumes the true formula unless marked.
- **MIST encoder provenance decides MassSpecGym results.**
  - Wild Sec. 6.1 reports two problems: a padding-mask bug in batched MIST, and an unreproducible,
    leakage-like "MIST vDiffMS" checkpoint. Wild Table 3 greys that checkpoint out (retrieval hit@1 46.42%,
    against 9.57% for MassSpecGym's MIST).
  - CoRe-Gen App. B Table 7 shows the effect: swapping only the encoder moves its MassSpecGym top-1 from
    1.23% (own encoder) to 20.02% (DiffMS-released checkpoint).
  - FRIGID and MS-GPT use MIST vFRIGID, which Wild does not grey out (hit@1 53.76%; trained with
    leakage-free ICEBERG augmentation according to Wild Table 1).
  - DualLGD loads the DiffMS-released encoder weights (its text).
  - MBGen's repo still carries the buggy masking code (frigid/mbgen entries).
- **Decoder-pretraining leakage.** Wild Sec. 4.1, Fig. 2 and Table 6 show that accuracy depends on near
  analogs of test molecules being present in the unlabelled pretraining corpus. Example: MolForge 2.5M
  corpus, top-1 11.0% when only exact matches are excluded vs 7.8% when Tanimoto >= 0.6 analogs are also
  excluded. Wild recommends excluding pretraining molecules with Tanimoto >= 0.7 to any test molecule.
  Most papers exclude exact 2D matches only.
- **Metric divergence.**
  - MCES thresholds differ: 100 for DiffMS and MS-GPT, 15 for MassSpecGym, Wild, FOAM and MS-BART. DiffMS
    MassSpecGym top-1 MCES appears as 18.45 or 13.96 depending on the paper.
  - MS-BART uses full-InChIKey (stereo-sensitive) matching, and TTT probably does too.
  - Ignore MCES across papers; compare accuracy.
- **Sample budgets** are mostly 100 candidates per spectrum: DiffMS, MBGen, FlowMS, CoRe-Gen and MS-BART
  (beam 100), MS-GPT (B=100). The exceptions are FRIGID (128 samples per round, plus refinement), MARLIN
  (384), TTT (top-10 valid out of 50) and MetGenX (beam 128).

## Comparison: MassSpecGym de novo, formula known (top-1 / top-10 acc)

| Method | Top-1 | Top-10 | Source | Validity flags |
|---|---|---|---|---|
| MSFlow | 32.00% | 42.53% | MSFlow Table 1 | **withdrawn by the authors (possible leakage)** |
| MIST+MolForge (as published) | 30.97% | 40.04% | MolForge Table 1 (v4) | **invalid**: Wild Table 4 corrected to 10.73 / 14.48 |
| MS-GPT v1 | 23.91% | 28.65% | MS-GPT v1 Table 1 | **superseded: vFRIGID encoder retracted; v2 = 10.22 / 13.21** |
| GEMS | 30.22% | 41.33% | GEMS Table 1 | **retracted vFRIGID encoder**; one-edit-excluded starts 22.44 / 29.57 |
| SpectraForge | 25.8% | 40.6% | Mass-ASM Table 4 | NIST20-trained MIST, 13,702-spectrum subset |
| Anchora | 23.50% | – | Anchora | target in retrieval DB for 57 %; target absent: 0.65 % |
| SOUR-full (transductive encoder) | 17.98% | 24.70% | SOUR Table 3 | **clean** (MIST 4M-aug start, no test labels) |
| SOUR-full (query-independent encoder) | 11.67% | 14.94% | SOUR Table 3 | **clean** |
| MS-GPT v2 | 10.22% | 13.21% | MS-GPT v2 | **clean** (MIST 4M-aug) |
| FRIGID v3 | 9.05% | 12.23% | FRIGID v3 Table 12; Wild v2 Table 5 | **clean**; leads Wild v2's leaderboard |
| DualLGD | 23.89% | 33.08% | DualLGD Table 1 | DiffMS-released encoder weights; no FRIGID/MS-GPT comparison; **treat as unverified** |
| CoRe-Gen | 20.02% | 22.45% | CoRe-Gen Table 2 | DiffMS-released checkpoint; **1.23 / 2.67 with its own encoder** (Table 7) |
| FRIGID v2 | 18.29% | 22.00% | FRIGID v2 Table 1; Wild v1 Table 9 | **retracted in FRIGID v3 (test-informed encoder); v3 = 9.05 / 12.23** |
| FRIGID-base (no refinement) | 16.09% | 18.19% | FRIGID Table 1 | |
| MIST+MolForge (corrected) | 10.73% | 14.48% | Wild Table 4/9; FRIGID Table 7 | reimplementation |
| SiTGen | 9.48% | 18.74% | SiTGen Table 1 | retrieval-augmented; in-silico library includes HMDB-derived structures |
| MBGen | 7.58% | 12.54% | MBGen Table 1 | possible buggy-MIST inheritance |
| TTT (full MassSpecGym) | 3.16% | 6.07% | TTT v2 Table 1 | 10.37% of test spectra overlap the pretraining set (FRIGID Table 11) |
| MSAnchor | 2.68% | 4.67% | MSAnchor Table 1 | predicted scaffold |
| MetGenX (no reranker) | 2.50% | 4.62% | MetGenX SI Table 2 | |
| OMG | 2.42% | 5.53% | as cited in FOAM Table 1 / OMG abstract | full text not read |
| DiffMS | 2.30% | 4.25% | DiffMS Table 1 | |
| FOAM (DiffMS + PubChem seeds) | 1.50% | 10.28% | FOAM Table 1 | |
| MADGEN (predicted scaffold) | 1.31% | 1.54% | MADGEN Table 2 | **oracle scaffold: 10.5% / 12.4%** |
| MS-BART | 1.07% (1.26% InChIKey-14) | 1.11% (1.28%) | MS-BART Tables 1, 7 | |
| Spec2Mol, MIST+MSNovelist, MIST+Neuraldecipher, SMILES/SELFIES Transformer, random | 0% | 0% | DiffMS Table 1, Wild Table 9 | |

## Comparison: NPLIB1 de novo (top-1 / top-10 acc)

| Method | Top-1 | Top-10 | Formula | Source / flags |
|---|---|---|---|---|
| MSFlow | 44.70% | 58.53% | not given to the decoder | withdrawn |
| DualLGD | 34.37% | 44.96% | known | DualLGD Table 1; 25.53% even without any pretraining (Table 2), and DiffMS from scratch is 0.50%: unexplained |
| GEMS | 29.64% | 50.81% | known | GEMS Table 1; FRIGID-v2 `mist_canopus.pt` (replaced in v3, not named test-informed) |
| SOUR-full (transductive) | 27.35% | 40.42% | known | SOUR Table 3; clean |
| MS-GPT v1 | 29.76% | 41.07% | known | **superseded; v2 = 17.09 / 27.59** |
| SOUR-full (query-independent) | 18.32% | 28.57% | known | SOUR Table 3; clean |
| MS-GPT v2 | 17.09% | 27.59% | known | clean (MIST 2M-aug) |
| FRIGID v3 | 14.16% | 25.27% | known | FRIGID v3 Table 12; clean |
| FRIGID v2 | 25.03% | 33.37% | known | **retracted; v3 = 14.16 / 25.27** |
| FRIGID | 21.79% | 30.14% | MIST-CF top-5 | FRIGID Table 8 |
| CoRe-Gen | 21.49% | 35.42% | known | CoRe-Gen Table 2 |
| FRIGID-base | 19.80% | 24.41% | known | FRIGID Table 1 |
| MARLIN (MIST encoder) | 19.18% | 26.65% | **none** | MARLIN Table II |
| MARLIN (DreaMS encoder) | 16.94% | 23.54% | none | MARLIN Table II |
| TTT | 13.95% | 31.38% | known | TTT v2 Table 1, NPLIB1-DiffMS; 14.90% of test spectra overlap the pretraining set |
| CoRe-Gen | 13.94% | 28.45% | MSBuddy top-5 | CoRe-Gen Table 10 |
| DiffMS + ICEBERG refinement | 13.33% | 23.29% | known | FRIGID Table 3 (1423 s/spectrum) |
| MBGen | 12.20% | 22.29% | known | MBGen Table 1 |
| FlowMS | 9.15% | 12.05% | known | FlowMS Table 1 |
| MSAnchor | 8.51% | 16.90% | known | MSAnchor Table 1 |
| DiffMS | 8.34% | 15.44% | known | DiffMS Table 1 |
| MS-BART | 7.45% | 10.99% | known (rerank only) | MS-BART Table 1 |
| DiffMS | 7.03% | 14.98% | MIST-CF top-5 | DiffMS Table 3 |
| MIST + MSNovelist | 5.40% | 11.04% | known | DiffMS Table 1 (reimplementation) |
| MADGEN, predicted scaffold | 2.10% | 2.39% | known | MADGEN Table 2 (its own CANOPUS split) |
| MADGEN, oracle scaffold | 18.7% | 22.2% | known | MADGEN Table 2 |

MARLIN reports FRIGID at 13.95% top-1 with the formula unknown, giving it the MIST-CF top-1 formula;
FRIGID's own Table 8 gives 21.79% with the top-5 formulas. Both are documented in marlin.md and frigid.md.

Other evaluation settings, not comparable with the tables above:
- MSNovelist (GNPS n=3,863): top-1 24.85% vs CSI:FingerID PubChem retrieval 39.06% (Supp. Tables).
- MS2Mol EnvedaDark (226 novel natural products): exact-match top-1 1.6%, close-match top-1 21.4% (Table 1).
- MetGenX NIST20: database-free top-1 21.7%; restricted to formula-matched database structures 55.9%.
- DeepMet (HMDB metabolites, 10-fold CV, mass within 10 ppm, 1e9 CLM samples ranked by frequency):
  - mass only: top-1 29% (Fig. 3b);
  - frequency x CFM-ID cosine: top-1 52% in positive mode, 49% in negative (Fig. 4b).
- NPS-Skinnider (designer drugs, time-split held-out set of 194):
  - mass only: top-1 35.2%, top-10 75.0% (preprint text);
  - 79 held-out compounds with MS/MS: top-1 51% with prior x CFM-ID, 38% with the prior alone, 1% with
    CFM-ID alone.
- MSGo (300 experimental PFAS spectra, oracle formula, beam 500; Source Data Fig. 2A):
  - top-1 48%, top-10 80.67%;
  - without probability-oriented peak masking: 13.33% top-1.
  - Our check found 249 of the 300 test structures in the 34k-molecule training library, so this is
    closer to library lookup than to de novo generation.
- formula-structure-comparison (NIST23 random split): retrained DiffMS top-5 0.664. Random split, so
  likely optimistic.

## State of the art (2026-10; superseded by the 2026-11-19 update at the top)

- **Best claims.**
  - MassSpecGym (formula known): MS-GPT (23.91% top-1) and DualLGD (23.89% top-1, 33.08% top-10).
  - NPLIB1: DualLGD (34.37%), then MS-GPT (29.76% top-1, 41.07% top-10).
- **Best audited number.** FRIGID, 18.29% / 22.00% on MassSpecGym, is the only one in an independent
  (though lab-adjacent) corrected leaderboard (Wild Table 9). MS-GPT uses the same vFRIGID encoder and a
  stronger SAFE-GPT decoder; it is credible but unreproduced. DualLGD and CoRe-Gen on MassSpecGym depend on
  the flagged DiffMS encoder checkpoint, and DualLGD's from-scratch NPLIB1 result is anomalous.
- **Dominant recipe as of 2026.** A MIST spectrum-to-fingerprint encoder, then a large decoder pretrained on
  10^8 to 10^9 unlabelled molecules (SAFE fragments, masked diffusion or GPT), conditioned on the formula
  and a soft or multi-threshold fingerprint. Top-k comes from 100+ samples ranked by frequency or
  formula/fingerprint agreement. Forward-model (ICEBERG) refinement adds roughly 2 to 5 points top-1
  (FRIGID-base to FRIGID: 19.80 to 25.03 on NPLIB1, 16.09 to 18.29 on MassSpecGym).
- **What limits accuracy.**
  - Fingerprint quality. FRIGID Table 9 gives top-1 by predicted-fingerprint Tanimoto bin [0, 0.25),
    [0.25, 0.5), [0.5, 0.75), [0.75, 1]: NPLIB1 0.0%, 6.09%, 23.55%, 60.00%; MassSpecGym 0.2%, 3.00%,
    7.68%, 42.44%.
  - The decoder ceiling given a perfect fingerprint: MS-BART 73.50% NPLIB1 / 47.56% MassSpecGym;
    CoRe-Gen 82.91% NPLIB1.
- **Structural novelty.** Performance collapses on novel chemistry. CoRe-Gen NPLIB1 top-1 falls to 2.3%
  when the truth's maximum similarity to training is below 0.4. Wild shows a similar dependence on
  pretraining analogs.

## How much does conditioning help?

**Formula** (true vs predicted, same model):

| Model, benchmark | True formula top-1 | Predicted formula top-1 | Formula predictor |
|---|---|---|---|
| DiffMS, NPLIB1 | 8.34% | 7.03% | MIST-CF top-5 (DiffMS Table 3) |
| DiffMS, MassSpecGym | 2.30% | 1.86% | MIST-CF top-5 |
| FRIGID, NPLIB1 | 25.03% | 21.79% | MIST-CF top-5 (FRIGID Table 8) |
| FRIGID, MassSpecGym | 18.29% | 14.28% | MIST-CF top-5 |
| CoRe-Gen, NPLIB1 | 21.49% | 13.94% | MSBuddy top-5; 82.42% top-1 formula accuracy (Tables 9, 10) |
| CoRe-Gen, MassSpecGym | 20.02% | 4.88% | MSBuddy top-5; 49.93% top-1 formula accuracy |
| MSAnchor, MassSpecGym | 2.68% | 1.72% | MIST-CF (MSAnchor Table 2) |

Reading:
- A known formula is worth roughly 10 to 25% relative top-1 when the formula predictor is good, and far
  more when it is poor (CoRe-Gen on MassSpecGym).
- MARLIN shows a formula-free model can still reach 19.18% NPLIB1 top-1. Its top-1 has the correct formula
  76.7% of the time, against 82.3% top-1 for MIST-CF.
- Since our formula is effectively known, the "true formula" rows are the relevant ones.

**Scaffold (oracle vs predicted, MADGEN Table 2).**
- MassSpecGym: 1.31% to 10.5% top-1 (8x).
- CANOPUS: 2.10% to 18.7%.
- NIST23: 4.6% to 49.0%.
- MADGEN's scaffold predictor is right only 13.2% (MassSpecGym), 17.7% (CANOPUS) and 40.3% (NIST23) of
  the time, so the oracle gap is the value of a correct scaffold.
- MSAnchor's anchor-extended scaffold adds little over a plain Murcko scaffold when predicted: 2.68% vs
  2.28% (MSAnchor Table 2).
- No paper reports oracle-scaffold numbers for the 2026 fingerprint-LM generators.

**Seed, analog and reference conditioning (closest to our setting).**
- FOAM, NIST'20, after 3 generations (Fig. 3b): top-10 exact match is 8.1% when the closest seed has
  Tanimoto 0.2 to 0.4 to the truth, and 31.5% at 0.4 to 0.6.
  - On MassSpecGym, seeding with DiffMS samples plus PubChem raises top-10 from 4.25% to 10.28% but lowers
    top-1 from 2.30% to 1.50% (Table 1).
  - The truth is encountered in 33% of searches after one generation, vs 5.8% in the seeds.
  - Decoys outscoring the truth appear in 95.2% of NIST searches: ranking, not proposal, is the
    bottleneck.
- SiTGen, MassSpecGym: generation conditioned on reranked in-silico references reaches 9.48% / 18.74%.
  - Reranking raises the share of queries with a reference at Tanimoto >= 0.6 from 4.4% to 34.3%.
  - The text gives no numeric with/without-reference ablation; it is only in figures.
- MetGenX, NIST20: generation from retrieved templates reaches 21.7% top-1 database-free and 55.9% when
  restricted to formula-matched database structures.
  - Its mean best-template Tanimoto is 0.65, about the 0.64 of our missing pub C3 truths to their nearest top-20 candidate (ABLATIONS.md, "Repair reach").
  - Generation is much more likely to be correct when the best template exceeds Tanimoto 0.71 (TPR 0.60,
    FPR 0.33).
- TTT: widening the test-time neighbour pool with MassSpecGym spectra lifts NPLIB1 top-1 from 12.21% to
  17.28% (Table 2).

**Unconditioned or weakly conditioned generation.**
- Spectrum-only end-to-end transformers (SMILES/SELFIES Transformer, Spec2Mol) score 0% on MassSpecGym.
- FRIGID Table 10: direct spectrum conditioning underperforms fingerprint conditioning, especially on
  MassSpecGym.

**Conclusion.** Conditioning strength dominates architecture.
- In the strict MCES split, formula + fingerprint gets the 2026 models to roughly 18 to 24% top-1.
- A correct scaffold multiplies a weak generator's top-1 about 8 to 10x (MADGEN).
- A seed within Tanimoto 0.4 to 0.6 roughly quadruples top-10 recovery compared with a 0.2 to 0.4 seed
  (FOAM).
- Every source agrees that ranking among near-isomers, not proposing them, is the remaining bottleneck.

## Implications for CASMI

1. **Analog generation around retrieved candidates is the best-evidenced add-on.** For our missing pub C3 truths, the
   median Tanimoto to the nearest top-20 candidate is 0.64 (ABLATIONS.md, "Repair reach"), above FOAM's 0.4 to 0.6 bin and matches MetGenX's template regime. A cheap
   T4 version:
   - take our top-k candidates as seeds;
   - apply FOAM's formula-preserving mutation/crossover operators (MIT code) for 1 to 3 generations, or
     FRIGID-style remask-and-redenoise if we train a decoder;
   - score with our existing forward + inverse scorer;
   - merge a capped number of new candidates into the pool.
   Expect gains mainly in top-10/top-25 coverage. FOAM's top-1 fell when GA products replaced the seed
   ranking, so never let them displace retrieved candidates by default.
2. **Unseeded fingerprint-to-molecule generation would mostly help C3 queries.**
   - Realistic expectation on novel chemistry is low single digits to about 20% top-1, and accuracy decays
     sharply with distance from training chemistry (CoRe-Gen, Wild).
   - Cost on modern GPUs: MS-GPT 0.93 s/spectrum at B=100, FRIGID-base 6.58 s (both on an RTX 6000 Ada),
     CoRe-Gen about 2 s on an RTX 4090.
   - T4 timings are not reported anywhere; expect several times slower and fp16 only.
3. **Checkpoints are almost all unusable as-is.**
   - The HMDB-containing DiffMS 2.8M corpus is behind DiffMS, MBGen, FlowMS, DualLGD, CoRe-Gen,
     MolForge, MSFlow and Wild's 2.5M set.
   - The SAFE-GPT / UniChem corpora behind FRIGID and MS-GPT include HMDB as a UniChem source.
   - MSNovelist's training data includes HMDB. Spec2Mol and MS2Mol use NIST; MetGenX uses NIST20 + HMDB.
   - SiTGen's library includes HMDB-derived structures, and FOAM's MassSpecGym ICEBERG was trained with
     labels from a NIST-trained ICEBERG.
   - TTT's simulated USPTO pretraining is the only plausibly clean one; check its ICEBERG/SCARF
     provenance.
   - Using any of these methods means retraining the decoder on our allowed structure universe.
4. **Ranking is the bottleneck.**
   - Generators find the truth far more often than they rank it first (FOAM: 68.1% encounter rate vs 11%
     top-1 on NIST; MSNovelist rescoring 24.85% vs RNN-score ranking 18.74%).
   - Our reranker matters more than which generator we pick.
   - Forward-model guidance helps but is exploitable (FOAM decoys; FRIGID refinement +5 points).
   - DeepMet and NPS-Skinnider show that a chemical-language-model prior (sampling frequency) multiplied
     by a spectrum-match score beats either one alone (NPS: 51% vs 38% vs 1% top-1). A structure-
     likelihood feature from a CLM trained on allowed data (COCONUT, LOTUS, PubChem) is a cheap candidate
     feature for our combiner.
5. **Natural products.** NPLIB1, the natural-product-like benchmark, is easier than MassSpecGym because it
   is in-distribution. Our natural-product queries with close retrieved analogs resemble NPLIB1 or
   seeded settings more than the MCES split.
