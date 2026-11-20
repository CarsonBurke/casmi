# MARS: Mass-spectrometry agent with reflective tree search for structure elucidation

| | |
|---|---|
| Authors, venue, year | Anonymous; ICLR 2027 submission ("Under review"), OpenReview forum uOylNvSv5W, posted Nov 2026 |
| Links | https://openreview.net/forum?id=uOylNvSv5W ; no code link in the submission |
| Full text | [full/mars.md](full/mars.md) (PDF page edition incl. appendices) |
| Task | training-free LLM-agent de novo generation; also refinement of another generator's candidates |
| Input → output | MS/MS spectrum + formula (+ MIST-predicted fingerprint, retrieved KB analogs) → ranked SMILES |

## Claim in one paragraph

An LLM (DeepSeek-V3.2 or Qwen3-14B, no fine-tuning) can elucidate structures if it is given retrieved analogs and simulator feedback and searched over with MCTS. MIST predicts a fingerprint. A ~4M-molecule KB is filtered by heteroatom composition and searched by Dice similarity. "IP-CoT" has the LLM propose a first structure: a scaffold attachment when the best analog has similarity ≥0.6, otherwise a de novo build. "SD-CoT" has CFM-ID simulate each candidate's spectrum and lists MATCHED/EXTRA/MISSING peaks so the LLM can edit the structure. MCTS (UCT) expands these edits under the reward R = 0.5 × spectral cosine + 0.2 × formula score + 0.3 × fingerprint similarity. With DeepSeek-V3.2 it reports NPLIB1 Acc@1/@10 8.91/15.87%, MolPuzzle 25.86/66.35%, and a +1.5-point Acc@1 gain over FRIGID's own refinement when it refines FRIGID-base candidates on MassSpecGym (19.81 vs 18.29).

## Method

- **Perception.** A MIST fingerprint, thresholded at 0.2. The paper does not say which checkpoint or training data.
- **Knowledge base.** About 4M molecules: the MassSpecGym candidate library, with "all evaluation molecules strictly removed". The paper does not say whether removal is exact match or by similarity. Search is FAISS (~251-271 ms per query), with a hard heteroatom-composition filter and Dice ranking.
- **IP-CoT (initial proposal).** Has two branches. If the best similarity is ≥0.6, the LLM attaches substituents to the retrieved scaffold. Otherwise it builds a structure de novo from the formula and the fingerprint bits.
- **SD-CoT (simulation-driven reflection).** A CFM-ID spectrum for the candidate is compared with the observed spectrum. The LLM gets the lists of matched, extra and missing peaks and proposes an edit.
- **MCTS.**
  - UCT selection.
  - Reward R = 0.5 S_spec + 0.2 S_form + 0.3 S_fp.
  - Soft backup Q = 0.5 Q' + 0.5 Q.
  - Invalid SMILES are retried up to 3 times, with temperature 0 → 0.3 → 0.6. The base valid-edit rate is 93.8%.
- **Cost.** 372 s and 20.6k tokens per molecule sequentially; 12.4 s per molecule with 30 queries in parallel. For comparison: MS-BART 0.5 s, DiffMS 81.5 s.

## Data

- **Evaluation sets.**
  - NPLIB1.
  - MolPuzzle: spectra transcribed manually from images. They are [M]+ EI-like spectra, about 205 molecules (inferred from the percentages).
  - MassSpecGym: a molecular-weight-binned sample (~50 per bin implied) and an unstated-size subset for refinement.
- **Training.** None. The LLMs are used zero-shot through their APIs.
- **Flags.**
  - CFM-ID 4 (the verifier) was trained on METLIN-derived data, not NIST.
  - The MIST checkpoint is unspecified. If it is NPLIB1-trained, its provenance is disputed (possibly NIST).
  - The KB is MassSpecGym's candidate library, built from PubChem and allowed.
  - NPLIB1 provenance is disputed.
  - **Usable by us:** the method only (prompting + MCTS with a forward-model reward). Pretraining data of a closed or semi-open LLM may include literature reports of the test molecules, a leakage channel the paper does not control.

## Results

Table 1 (mean of 5 runs; Acc % / MCES / Tanimoto at top-1 and top-10; * = reproduced from MS-BART; MolPuzzle supervised baselines use MassSpecGym weights; DiffMS evaluated on a halogen-free MolPuzzle subset):

| Backbone | Model | NPLIB1 Top-1 | NPLIB1 Top-10 | MolPuzzle Top-1 | MolPuzzle Top-10 |
|---|---|---|---|---|---|
| – | Retrieval | 0 / 8.02 / 0.46 | 0 / 5.18 / 0.58 | 0 / 8.00 / 0.18 | 0 / 4.38 / 0.31 |
| – | MADGEN* | 2.10 / 20.56 / 0.22 | 2.39 / 12.69 / 0.27 | – | – |
| – | DiffMS* | 8.34 / 11.95 / 0.35 | 15.44 / 9.23 / 0.47 | 9.52 / 16.33 / 0.22 | 16.40 / 4.30 / 0.33 |
| – | MS-BART* | 7.45 / 9.66 / 0.44 | 10.99 / 8.31 / 0.51 | 3.90 / 7.39 / 0.22 | 5.85 / 6.43 / 0.30 |
| Qwen3-14B | Simple CoT | 0 / 25.03 / 0.13 | 0.12 / 24.32 / 0.14 | 4.88 / 5.98 / 0.24 | 11.71 / 4.97 / 0.33 |
| Qwen3-14B | Thinking | 0.24 / 23.48 / 0.13 | 0.37 / 22.80 / 0.14 | 8.78 / 6.33 / 0.27 | 12.68 / 5.58 / 0.34 |
| Qwen3-14B | MARS | 2.09 / 7.38 / 0.46 | 3.31 / 6.28 / 0.52 | 15.61 / 4.27 / 0.33 | 30.24 / 2.50 / 0.52 |
| DeepSeek-V3.2 | Simple CoT | 1.71 / 14.92 / 0.24 | 2.81 / 13.11 / 0.29 | 15.12 / 4.01 / 0.34 | 30.24 / 2.49 / 0.52 |
| DeepSeek-V3.2 | Thinking | 5.01 / 12.71 / 0.28 | 9.40 / 10.94 / 0.36 | 21.46 / 3.10 / 0.39 | 60.49 / 1.41 / 0.73 |
| DeepSeek-V3.2 | Chat+RAG | 2.34 / 13.85 / 0.27 | 3.92 / 11.78 / 0.34 | 15.12 / 4.47 / 0.32 | 29.27 / 2.99 / 0.49 |
| DeepSeek-V3.2 | Reflexion | 4.13 / 13.20 / 0.29 | 7.65 / 11.42 / 0.37 | 20.98 / 3.62 / 0.38 | 34.15 / 2.39 / 0.54 |
| DeepSeek-V3.2 | MARS | 8.91 / 7.43 / 0.47 | 15.87 / 5.64 / 0.58 | 25.86 / 3.01 / 0.42 | 66.35 / 1.17 / 0.76 |

MassSpecGym by molecular weight (Table 6, DeepSeek; Acc / MCES / Tanimoto; Table 2 repeats the 800-1000 row against DiffMS 0/38.54/0.24 and MS-BART 0/24.48/0.31 at top-1):

| MW (Da) | Top-1 | Top-10 |
|---|---|---|
| 200-400 | 0 / 15.20 / 0.19 | 2.00 / 13.98 / 0.25 |
| 400-600 | 0 / 13.98 / 0.24 | 0 / 12.72 / 0.30 |
| 600-800 | 8.00 / 14.87 / 0.36 | 8.00 / 13.19 / 0.61 |
| 800-1000 | 0 / 17.88 / 0.37 | 2.00 / 15.54 / 0.58 |
| All | 2.00 / 15.48 / 0.29 | 3.00 / 13.86 / 0.35 |

Refinement of FRIGID-base candidates, MassSpecGym (Table 3; Acc %; subset size not stated):

| Refinement | Top-1 | Top-10 |
|---|---|---|
| None (FRIGID-base) | 16.09 | 18.19 |
| K-MSE | 17.81 | 20.94 |
| FRIGID | 18.29 | 22.00 |
| MARS | 19.81 | 24.02 |

The baseline rows equal FRIGID's published numbers, so the comparison may mix the full test set with a MARS subset.

Reflection signal (Table 4, MolPuzzle, apparently 100 samples): reward-only 22.00 / 41.00 Acc@1/@10; no reflection 24.00 / 54.00; MARS 27.00 / 60.00.

Component ablations (Table 5, MolPuzzle; Acc@1 / Acc@10):

| Variant | Top-1 | Top-10 |
|---|---|---|
| w/o RAG | 24.88 | 61.95 |
| w/o IP-CoT | 24.39 | 60.98 |
| w/o SD-CoT | 21.95 | 54.15 |
| w/o MCTS | 19.02 | 36.59 |
| w/o all | 4.88 | 15.12 |
| full | 25.86 | 66.35 |

Reward weights (Table 8, MolPuzzle; Acc@1 / Acc@10): λSpec/λFP 0.7/0 → 24.88/66.35; 0.5/0.2 → 25.86/66.35; 0.2/0.5 → 20.98/66.35; 0/0.7 → 14.15/63.90.

Perception failures (Table 7, MolPuzzle subset with MIST fingerprint Tanimoto < 0.4): 20.90 / 59.32 vs 25.86 / 66.35 overall.

Table 10 covers the MolPuzzle samples that MARS eventually solved at top-1. For these, the initial references had an average retrieval similarity (to the predicted fingerprint) of 0.66, but their actual Tanimoto to the ground truth was only 0.38. Over the top-5 references the figures are 0.59 / 0.28, and over all references 0.62 / 0.32. So when MARS gets an exact hit, the search has moved far from the retrieved analog. The retrieval score overstates how close the analog really is. Error analysis: DeepSeek errors 48% retrieval, 50% evaluation; Qwen 64% retrieval.

## Limitations and caveats

- **On the strict benchmark, MARS is at the floor.**
  - MassSpecGym (MCES split): 2.0% Acc@1 and 3.0% Acc@10 on a ~200-spectrum MW-stratified sample.
  - NPLIB1: 8.91% Acc@1, against 2026 encoder+decoder systems at 20-27% (SOUR, FRIGID).
  - The large numbers are on MolPuzzle, which is small, EI-like, manually transcribed and taken from textbook or puzzle sources. Those molecules are likely in the LLM's pretraining text.
- **LLM memorisation is uncontrolled.** There is no check of whether DeepSeek can name the molecule from metadata alone. The jump from Thinking without tools (60.49 Acc@10 on MolPuzzle) to MARS (66.35) suggests the base LLM already knows most of the answers.
- **"Retrieval" scores 0 by construction**, because evaluation molecules were removed from the KB. It is a reach floor, not a competitive retrieval baseline.
- **The verifier is CFM-ID**, an older and weak forward model. Spectral cosine dominates the reward (Table 8): weighting toward the fingerprint costs Acc@1. The reflection signal adds only a few points over reward-only search.
- **Evaluation is mostly on subsets or samples.** Sizes are often only implied, and Acc@10 shares the 5-run averaging.
- **Cost.** About 6 minutes and 20k tokens per spectrum, sequentially. Over a full hidden set this is feasible only with heavy parallelism and an API budget. It cannot run offline inside a Kaggle notebook without a local LLM, and Qwen3-14B MARS is much weaker.

## Relevance to CASMI

- **Hardest honest split.** MassSpecGym MCES split: 2.0% Acc@1 and 3.0% Acc@10 on a MW-stratified sample. Refining FRIGID-base candidates: 19.81 vs 18.29 (FRIGID's own refinement), on an unstated subset.
- **Leakage and oracles.**
  - Exact evaluation molecules are removed from the KB.
  - There is no analog threshold, and no control of LLM pretraining.
  - The formula is given.
  - Ground truth is not used at test time. The CFM-ID reward is a test-time simulator rather than an oracle.
- **Does it address our losses?**
  - **Never-listed ~0.30.** In principle yes: the LLM writes outside the KB. In measured terms no: on the strict split the writes are almost never exact.
  - **Writing mechanisms worth ≤0.02 for us.** MARS does not change that picture. Its one transferable result is that forward-simulator-guided local edits on top of a strong generator add about 1.5 points top-1. That is the same size as our writing gains, and as SOUR's correction (+0.9 on MassSpecGym).
- **Reach versus verification.**
  - The paper's own error analysis splits failures about evenly between retrieval/proposal (reach, 48%) and evaluation (verifier, 50%) for DeepSeek.
  - The reward weights (Table 8) show the spectral verifier carries the top-1 ranking, while Acc@10 is insensitive to the weights. So candidates are often found, and the verifier picks wrongly among them. This matches toy-synth (RR 0.917 if found vs 0.388 measured, with 0.235 lost to the verifier).
  - CFM-ID cannot separate near isomers at replicate noise any better than our F does.
  - Net: no usable component beyond "MCTS over edits with a forward-model reward". We already have F, which is stronger than CFM-ID, so the open question for us is the verifier, which MARS does not improve.
