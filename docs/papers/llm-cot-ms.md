# LLM-CoT-MS: How well can off-the-shelf LLMs elucidate molecular structures from mass spectra using chain-of-thought reasoning?

| | |
|---|---|
| Authors, venue, year | Yufeng Wang, Wei Lu (equal), Lin Liu, Hao Xu, Haibin Ling (Stony Brook; Stanford; Brigham and Women's / Harvard Medical School); arXiv 2601.06289v1, 9 Jan 2026; no venue stated |
| Links | arXiv 2601.06289 (https://arxiv.org/abs/2601.06289); no code link in the paper |
| Full text | [full/llm-cot-ms.md](full/llm-cot-ms.md) |
| Task | benchmark: zero-shot LLM de novo generation with a chemist-style chain-of-thought prompt |
| Input → output | MS/MS peaks + molecular formula (+ instrument, adduct, collision energy) → 10 SMILES |

## Claim in one paragraph

A five-step chain-of-thought prompt (formula and DBE, key peaks, neutral losses, fragment assembly, SMILES hypotheses) was given zero-shot to Claude-3.5-Sonnet, GPT-4o-mini, Llama-3-8B and Llama-3-70B on the MassSpecGym MCES test split. No model ever returns the correct structure: top-1 and top-10 exact match are 0.00% for all four, in every molecular-weight bin. Top-1 Tanimoto is about 0.09-0.10. The reasoning traces contradict the final SMILES in 72.8-92.2% of cases. The authors conclude that text-only LLMs mimic expert reasoning without chemical grounding.

## Method

- Prompt: spectrum as m/z and intensity lists, molecular formula, instrument, adduct and collision energy. The model reasons inside `<think>` and returns 10 SMILES inside `<answer>` (Sec. 2.2, App. 8.1). No training, fine-tuning or tools.
- Metrics (Sec. 3.1):
  - think and answer rates, SMILES validity;
  - DBE accuracy (predicted vs true DBE);
  - formula consistency (atom counts match F);
  - top-k exact match (canonical SMILES);
  - top-k max Tanimoto (Morgan);
  - an MCES-derived "normalized edge overlap", defined as 1 - |MCES| / max edges but described as lower = more similar.
- CoT analysis (Table 2): DBE and formula correctness stated inside the trace, and a contradiction rate between the trace and the final SMILES (judged by manual inspection plus automatic checks; procedure not fully specified).

## Data

- MassSpecGym test fold, MCES >= 10 split following DiffMS. Evaluated on "the entire test set"; the number of spectra used is not stated.
- No training data, so no NIST/HMDB issue on the method side. The LLMs' pretraining corpora are unknown.

## Results

Table 1 (four LLMs, zero-shot CoT, MassSpecGym test):

| Metric | Claude-3.5-Sonnet | GPT-4o-mini | Llama-3-8B | Llama-3-70B |
|---|---|---|---|---|
| Think rate (%) | 100.00 | 97.07 | 68.34 | 97.83 |
| Answer rate (%) | 99.96 | 81.17 | 2.21 | 51.14 |
| SMILES validity (%) | 93.70 | 75.41 | 1.44 | 38.12 |
| DBE accuracy (%) | 3.94 | 3.91 | 4.22 | 4.10 |
| Formula consistency (%) | 0.00 | 0.02 | 0.00 | 0.02 |
| Top-1 accuracy (%) | 0.00 | 0.00 | 0.00 | 0.00 |
| Top-10 accuracy (%) | 0.00 | 0.00 | 0.00 | 0.00 |
| Top-1 Tanimoto | 0.09 | 0.09 | 0.09 | 0.10 |
| Top-10 Tanimoto | 0.10 | 0.12 | 0.10 | 0.12 |
| Top-1 MCES | 0.15 | 0.15 | 0.17 | 0.17 |
| Top-10 MCES | 0.14 | 0.07 | 0.16 | 0.14 |

Table 2 (CoT analysis): average CoT length 214.1 / 331.2 / 303.4 / 435.5 words; contradiction rate 72.8 / 92.2 / 92.0 / 82.3% (Claude / GPT-4o-mini / Llama-8B / Llama-70B).

Table 3 compares against baselines copied from DiffMS (DiffMS 2.30% / 4.25% top-1 / top-10; MADGEN 0.80 / 1.60 as quoted). All LLM rows are 0.00 / 0.00.

Figures 3-4: Tanimoto and MCES are best in the 200-400 Da bin and fall below 200 and above 400 Da.

## Limitations and caveats

- **The chemical-consistency numbers look like an evaluation bug.** In the paper's own worked example (Sec. 2.2, formula C4H11N), 8 of the 10 returned SMILES are C4H11N isomers (our count; CCN(CC)C and CCCN(C)C are C5H13N), and the trace computes DBE = 0 correctly. Yet Table 1 reports 0.00% formula consistency and 3.94% DBE accuracy for that model, although the formula is in the prompt. Possible causes are a comparison against the precursor-ion formula, a parsing error, or a canonicalization mismatch. The paper does not check. If the scorer is broken, the exact-match zeros are unverified too. The example's ground truth is not printed.
- The test-set size used, the prompt-level cost and the API dates are not given. Older, small models only (Claude 3.5 Sonnet, GPT-4o-mini).
- Contradicted by later work: with a frontier model (Claude Opus 5), [llm-tools-msms](llm-tools-msms.md) gets 52% top-1 tool-less on well-documented MassSpecGym analytes and 2% on undocumented ones. "LLMs never get it right" is not a property of LLMs in general. Whether the zeros come from the older models or from the scoring is not separable from this paper.

## Relevance to CASMI

- No usable mechanism, and the hardest-split result (0% on MCES-held-out MassSpecGym with the formula) is low-confidence because of the probable scoring bug.
- It does not touch reach versus verification: there is no candidate pool and no verifier.
- It agrees with [llm-tools-msms](llm-tools-msms.md) that LLM text reasoning is not a writer for undocumented structures. Our absent-from-every-DB truths are the extreme of that case. No toy follows from it.
