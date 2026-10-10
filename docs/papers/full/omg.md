<!-- Stub: full text unavailable. Fetched/checked 2026-10-09. -->

# Optimized De Novo Molecular Generation (OMG) for Mass Spectra Annotation Using Transfer and Reinforcement Learning

*Authors:* Margaret R. Martin, Soha Hassoun (Tufts University, Hassoun Lab). Analytical Chemistry 97(38):20734-20742, published 2025-09-16. DOI https://doi.org/10.1021/acs.analchem.5c01770 (PubMed 40955540).

## Full-text status: unavailable

What was tried (2026-10-09):

- ACS PDF https://pubs.acs.org/doi/pdf/10.1021/acs.analchem.5c01770: HTTP 403 (subscription). Crossref lists only ACS standard (non-open) license policies.
- Europe PMC record 40955540: "Subscription required", no PMC copy.
- Europe PMC preprint search (SRC:PPR), web searches for bioRxiv/chemRxiv/arXiv preprints by Martin and Hassoun: no preprint of this paper found.
- Code repository found: https://github.com/HassounLab/OMG (no license file; README cites the paper as "Under review"). Repository files were downloaded to ~/.cache/casmi-papers/raw/omg/ and used only to describe the implementation, labelled as such in docs/papers/omg.md.

## Abstract (from PubMed / Europe PMC)

Despite the size increase in spectral reference libraries and available annotation tools, the rate of assigning molecular structures to tandem mass spectra remains low. As not all chemical products are known nor cataloged in databases, generative AI models are poised to address this gap through de novo structural candidate generation. We develop a novel method, Optimized Molecular Generation (OMG), for de novo molecular generation for mass spectra annotation. OMG comprises two steps: molecular generation and candidate ranking. During molecular generation, we finetune a prior unbiased molecular generation model using transfer learning on molecules retrieved from PubChem based on a target molecular formula. Using reinforcement learning, we utilize custom scoring functions to create a curriculum-learning scheme that guides the generation of novel molecular candidates for a queried spectrum. After sampling the finetuned model, we rank the generated candidate structures. OMG finetunes REINVENT4's pretrained molecular generator and ranks generated molecules using two recent ranking models, JESTR and ESP. We evaluate OMG on the CANOPUS and MassSpecGym data sets, for which OMG achieves 10.51 and 2.42% for top-1 accuracy, respectively, therefore outperforming current baselines. Our work highlights the promise of utilizing transfer and reinforcement learning in guiding de novo generation for spectra annotation.

## Third-party report of results

FOAM (docs/papers/full/foam.md, Table 1, "Structural elucidation performance on the MassSpecGym benchmark"; metrics "reproduced from corresponding works" unless noted) lists for OMG (ESP): top-1 accuracy 2.42%, top-1 MCES 55.43, top-1 Tanimoto 0.13; top-10 accuracy 5.53%, top-10 MCES 54.21, top-10 Tanimoto 0.18.
