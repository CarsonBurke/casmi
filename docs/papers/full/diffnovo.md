<!-- Stub: full text unavailable. Fetched/checked 2026-10-09. -->

# A Spectrum-to-Structure Diffusion Model for De Novo Small Molecule Generation (DiffNovo)

*Authors:* Guohao Zong, Jun Gao, Yuanyuan Qi, Haifeng Zhao, Weihua Feng, Bin Hu, Ji Ma, Lan Du, Jinsong Han. Affiliations listed on PubMed include Zhengzhou Tobacco Research Institute of China National Tobacco Corporation; School of Software Engineering, Jinling Institute of Technology, Nanjing; Department of Data Science & AI, Monash University. Analytical Chemistry 97(49):27325-27336, published 2025-11-24 (Crossref). DOI https://doi.org/10.1021/acs.analchem.5c05374 (PubMed 41283193). Code: https://github.com/GaoHoufu/DiffNovo (MIT license).

## Full-text status: unavailable

What was tried (2026-10-09):

- ACS PDF https://pubs.acs.org/doi/pdf/10.1021/acs.analchem.5c05374: HTTP 403 (subscription). Crossref lists only ACS standard (non-open) license policies.
- OpenAlex: `is_oa: false, oa_status: closed`, no repository copy. Semantic Scholar: no open-access PDF. Europe PMC: not open access, no PMC copy.
- Monash research portal record (https://research.monash.edu/en/publications/a-spectrum-to-structure-diffusion-model-for-de-novo-small-molecul/): no attached manuscript file.
- Web searches for an arXiv, bioRxiv, ChemRxiv or SSRN preprint (title, "DiffNovo", author names): none found. (Search hits for "DiffNovo" are mostly an unrelated peptide-sequencing model of the same name, Springer 2025.)
- Code repository cloned to ~/.cache/casmi-papers/raw/diffnovo/repo and used only to describe the implementation, labelled as such in docs/papers/diffnovo.md.

## Abstract (from PubMed)

Elucidating the structures of unknown small molecules from mass spectra is a fundamental yet highly challenging task in domains such as metabolomics, proteomics, and drug discovery. Although mass spectrometry provides rich fragmentation patterns critical for structural identification, interpreting these spectra to accurately reconstruct molecular structures remains a complex problem. To address this, we propose DiffNovo, a spectrum-to-structure diffusion framework designed to enhance small molecule identification. DiffNovo integrates a BART-based SMILES encoder-decoder, a high-resolution spectrum encoder, and a conditional diffusion model. The BART-based component captures intricate dependencies among SMILES tokens, while the spectrum encoder effectively leverages fine-grained spectral features. The conditional diffusion model includes a forward process that incrementally adds Gaussian noise and a reverse denoising process that reconstructs molecular structures, guided by fragmentation patterns from the spectra. This conditioning ensures that generated molecules remain faithful to the spectral data. Experimental results on the NIST20 dataset show that DiffNovo outperforms existing methods across multiple evaluation metrics, including SMILES-level accuracy, fingerprint-based similarity, and physicochemical property alignment. The code is available at https://github.com/GaoHoufu/DiffNovo.

## Repository README note (quoted)

"This project utilizes the commercial NIST dataset and cannot provide the complete code directly; subsequent updates will include data format samples for program integration as well as relevant code snippets."

"This code is based on https://github.com/XiangLi1999/Diffusion-LM and https://github.com/blender-nlp/MolT5 and https://github.com/CRIPAC-DIG/tgm-dlm"

## Third-party report of results

None found in the library's other entries.
