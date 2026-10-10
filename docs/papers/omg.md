# OMG: Optimized De Novo Molecular Generation (OMG) for Mass Spectra Annotation Using Transfer and Reinforcement Learning

| | |
|---|---|
| Authors, venue, year | Margaret R. Martin, Soha Hassoun (Tufts University); Analytical Chemistry 97(38):20734-20742, 2025 (published 2025-09-16) |
| Links | DOI https://doi.org/10.1021/acs.analchem.5c01770 ; code https://github.com/HassounLab/OMG (no license file) |
| Full text | [full/omg.md](full/omg.md) (stub: paywalled, no preprint found; abstract only) |
| Task | de novo generation (per-query fine-tuned SMILES RNN) + candidate ranking |
| Input → output | MS/MS spectrum + molecular formula (+ precursor mass) → sampled SMILES → ranked by JESTR or ESP |

**The full text was not available.** Everything below comes from the abstract (PubMed/Europe PMC), FOAM's citation of OMG, or the public code repository, labelled as such. Numbers not in those sources are not reported.

## Claim in one paragraph

From the abstract: OMG generates candidates per query. It takes a pretrained, unbiased REINVENT4 generator and fine-tunes it by transfer learning on PubChem molecules that share the query's molecular formula. It then applies reinforcement learning with custom scoring functions arranged as a curriculum, samples the fine-tuned model, and ranks the samples with JESTR or ESP. Reported top-1 accuracy is 10.51% on CANOPUS (NPLIB1) and 2.42% on MassSpecGym, "outperforming current baselines".

## Method

From the abstract: a two-step process (generation, ranking). Transfer learning uses formula-matched PubChem molecules, RL uses a curriculum of custom scores, and ranking uses JESTR or ESP (both from the Hassoun lab).

From the public code (github.com/HassounLab/OMG, files step1.py, utils_step1.py, comp_custom_OMGformula.py; not the paper, and the paper's settings may differ):
- Transfer-learning set: PubChem compounds with the query formula, fetched online via pubchempy with up to 1000 records. The target's InChIKey first block is excluded, and SMILES with tokens outside the REINVENT vocabulary are dropped. The set is split 80/20 into train and validation.
- Transfer learning: from REINVENT4's `priors/reinvent.prior`, 100 epochs, checkpoints every 10.
- Staged RL curriculum in REINVENT4 (min/max steps: numCarbons 200/400; later stages 100/150; max score 0.9; weight 0.7; batch 32). The stage scores, as plugin components, are:
  1. carbon count matches the target;
  2. full molecular formula matches;
  3. formula plus mass matches.
- Sampling: 1000 SMILES from each of 4 models (the TL model plus the 3 RL stage checkpoints).
- Ranking: step2.py ranks with JESTR (code for NPLIB1 and MassSpecGym). The ESP ranking variant used for the MassSpecGym number in FOAM's table is not visible in the repository top level.
- Generation is fine-tuned per query: a separate TL and RL run for every spectrum. The candidate set is driven by the formula; the spectrum enters only through the final ranker.

## Data

- From the abstract: evaluation is on CANOPUS (NPLIB1) and MassSpecGym. The repo uses JESTR's NPLIB1 data and splits and the MassSpecGym data from Zenodo record 16334702.
- The REINVENT4 prior's training data is not stated in the sources read. It is believed to be ChEMBL-based per REINVENT4's documentation, not verified here. ESP and JESTR are trained on NPLIB1 and/or MassSpecGym (not verified for OMG's checkpoints).
- Forbidden-data use: none apparent from the sources read. Not verifiable without the full text. PubChem is used at inference as the TL source.

## Results

- Abstract: top-1 accuracy 10.51% on CANOPUS and 2.42% on MassSpecGym. Formula conditioning is evidently the true formula (the TL set is formula-matched), but this is not stated in the abstract. The sample count and the ranker for each number are not stated in the abstract.
- FOAM's citation of OMG (docs/papers/full/foam.md, Table 1, MassSpecGym; FOAM says metrics are "reproduced from corresponding works" unless marked; the OMG row is unmarked) lists OMG (ESP):

| Model | Top-1 acc | Top-1 MCES | Top-1 Tanimoto | Top-10 acc | Top-10 MCES | Top-10 Tanimoto |
|---|---|---|---|---|---|---|
| OMG (ESP) (as cited by FOAM) | 2.42% | 55.43 | 0.13 | 5.53% | 54.21 | 0.18 |
| DiffMS (same FOAM table) | 2.30% | 13.96 | 0.28 | 4.25% | 11.68 | 0.39 |

The MCES of about 55 for OMG, against about 14 for DiffMS in the same table, is anomalous. FOAM's table note says scores use myopic MCES (threshold 15) and marks recalculated rows with ‡. The OMG row has no ‡, so its MCES is presumably OMG's own, non-myopic number and is not comparable with the other rows. It cannot be resolved without the paper.

## Limitations and caveats

- No full text: the split details, sample counts, top-10 for CANOPUS, timing and ablations are unknown.
- The PubChem TL set is drawn from compounds with the exact query formula, so it contains PubChem isomers. The target is excluded by InChIKey first block in the code, but close analogs and stereo/tautomer variants of the target may remain. Leakage via near-duplicates is plausible on PubChem-indexed benchmarks.
- Per-query fine-tuning (100 TL epochs + up to 3 RL stages) is very expensive per spectrum. Online PubChem queries are needed unless a local formula-indexed PubChem copy is used.
- Top-1 Tanimoto in FOAM's table is 0.13, against 0.28 for DiffMS. That metric is comparable across rows, and it suggests that OMG's non-exact top candidates are structurally farther from the truth.

## Relevance to CASMI

- For us, OMG is essentially "formula-matched PubChem isomers as a prior, densified by a generator, then reranked". Our retrieval already ranks formula-matched database candidates with a stronger, spectrum-aware scorer. OMG's added value would be the novel molecules the RNN samples near PubChem's formula space, and its top-1 on MassSpecGym (2.42%) is no better than DiffMS-class models.
- Not attractive for Kaggle:
  - per-query TL + RL runs are far beyond a T4 time budget for many queries;
  - inference needs internet (PubChem) unless it is replaced by a local formula index;
  - the repository has no license.
- Idea worth noting: fine-tune a small SMILES generator per query, or per formula, on our own top retrieved candidates rather than on all PubChem isomers. This would generate local analogs, and it is an alternative to template-conditioned generation (cf. MetGenX). The RL rewards (exact carbon count, then formula, then mass) are trivial; with a formula-constrained decoder they are unnecessary.
- What it predicts for us: on MassSpecGym-like novelty, about 2.4% top-1 and about 5.5% top-10 (as cited by FOAM). This is low, and when wrong its top-1 is less similar to the truth than DiffMS's (Tanimoto 0.13 vs 0.28).
