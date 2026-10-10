# DiffNovo: A Spectrum-to-Structure Diffusion Model for De Novo Small Molecule Generation

| | |
|---|---|
| Authors, venue, year | Guohao Zong, Jun Gao, Yuanyuan Qi, Haifeng Zhao, Weihua Feng, Bin Hu, Ji Ma, Lan Du, Jinsong Han (Zhengzhou Tobacco Research Institute; Jinling Institute of Technology; Monash University, per PubMed affiliations); Analytical Chemistry 97(49):27325-27336, Nov 2025 |
| Links | DOI 10.1021/acs.analchem.5c05374; PubMed 41283193; code https://github.com/GaoHoufu/DiffNovo (MIT license; no data, no checkpoints) |
| Full text | [full/diffnovo.md](full/diffnovo.md): stub, paywalled, no preprint found |
| Task | de novo generation |
| Input → output | MS/MS spectrum (peak list) → SMILES (continuous latent diffusion decoded by a BART SMILES decoder) |

**Source caveat.** Full text unavailable (ACS paywall, no preprint, no PMC copy). Only the abstract and the public code were read. No result numbers are known; none are reported here.

## Claim in one paragraph

(Abstract.) DiffNovo combines a BART-based SMILES encoder-decoder, a "high-resolution" spectrum encoder and a conditional Gaussian diffusion model that denoises a molecule representation guided by the spectrum. On NIST20 it is claimed to outperform existing methods on SMILES-level accuracy, fingerprint similarity and physicochemical-property agreement. No numbers in the abstract.

## Method

From the abstract plus the public code (code-derived statements labelled; not checked against the paper):

- Code: built on Diffusion-LM (continuous diffusion over token embeddings), MolT5 and TGM-DLM (text-guided molecule diffusion). The diffusion model generates a latent sequence of shape (128 positions x channels); a projection maps it to BART encoder outputs, and the pretrained BART SMILES decoder (frozen during diffusion training by default, `freeze_smiles_bart=True`) decodes it with `generate(num_beams=5, max_length=128)`, giving one SMILES per spectrum per diffusion sample.
- Code: the spectrum encoder (`spectraEncoder.py`) is a Casanovo/depthcharge-style transformer over (m/z, intensity) peaks with sinusoidal m/z encoding and a learned latent "spectrum" token. This is presumably the "high-resolution spectrum encoder" of the abstract.
- Code: no molecular formula, precursor mass or adduct input was found in the model or data loading code (grep for formula/precursor/adduct found nothing). So DiffNovo appears to be formula-unconditioned; unverified against the paper.
- Code: evaluation script `ev.py` reports MolT5-style text-generation metrics on a single output per spectrum: BLEU, exact match (full InChI string equality, so stereo-sensitive), Levenshtein distance, validity, MACCS / RDK / Morgan (r=2) Tanimoto, and FCD. No top-k metrics in the script.

## Data

- NIST20 (abstract; README: "This project utilizes the commercial NIST dataset"). Forbidden for us. Split type (random / scaffold / InChIKey-disjoint) unknown. Vocabulary file `vocab_NIST.txt`; data not released.
- Any checkpoint (none released) would be NIST-trained and unusable for us.

## Results

Unknown: the paper's tables could not be read. The abstract claims improvements over "existing methods" on NIST20 across SMILES-level accuracy, fingerprint similarity and physicochemical property alignment, without numbers. No NPLIB1/CANOPUS, MassSpecGym or CASMI results are known.

## Limitations and caveats

- Text unavailable; everything beyond the abstract is inferred from code.
- NIST20-only evaluation (per abstract) with MolT5-style single-sample metrics (per code) is not comparable with MassSpecGym / NPLIB1 top-k exact-match and MCES results reported by DiffMS-lineage papers.
- Apparently no formula constraint, so exact matches require the decoder to get the formula right on its own.
- No data or weights released (NIST licensing), so results cannot be reproduced without a NIST licence.

## Relevance to CASMI

Low. NIST-trained, no released weights, apparently formula-unconditioned, one sample per spectrum, and evaluated with text-generation metrics. The architecture pattern (continuous diffusion in a pretrained SMILES-autoencoder latent, conditioned on a peak-transformer spectrum encoder) is generic and could be trained on allowed data, but nothing here indicates it would beat formula-constrained graph diffusion (DiffMS-style) or analog generation around our retrieved candidates. Revisit only if a preprint or the full text with MassSpecGym/NPLIB1 numbers appears.
