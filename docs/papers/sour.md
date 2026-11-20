# SOUR: Scaling synthetic data for small molecule structure elucidation via train- and test-time guidance

| | |
|---|---|
| Authors, venue, year | Anonymous; ICLR 2027 submission ("Under review"), OpenReview forum kNv8oDYazu, posted Nov 2026. Coley-lab lineage by content (GLACIER simulator, MIST, FRIGID/Wild authors' conventions; inferred, not stated) |
| Links | https://openreview.net/forum?id=kNv8oDYazu ; code https://anonymous.4open.science/r/MSReasoner-0B86 (anonymous mirror, not checked) |
| Full text | [full/sour.md](full/sour.md) (PDF page edition, 30 pages incl. appendices A-D) |
| Task | de novo generation (fingerprint-to-SAFE autoregressive decoder) + transductive encoder adaptation; also formula-known retrieval |
| Input → output | MS/MS spectrum + known formula + adduct/instrument (+ the whole unlabelled test set, for encoder adaptation) → 50 ranked SMILES |

## Claim in one paragraph

Random synthetic augmentation of the MIST spectrum-to-fingerprint encoder barely helps and is non-monotone (up to 10M GLACIER-simulated PubChem spectra: Tanimoto 0.264 → peak 0.328 at 5M → 0.291 at 10M). Selecting synthetic data around the *test queries* does help: for each test spectrum, PubChem structures within ±0.01 Da (MassSpecGym) of the precursor mass whose GLACIER spectrum best matches the query (Phase 1), then pseudo-labelling each query with the fingerprint medoid of the top retrieved structures and fine-tuning on the real query spectra (Phase 2). The adapted encoder (MIST_SOUR) reaches fingerprint Tanimoto 0.527 on MassSpecGym (0.264 unaugmented, 0.433 for the query-independent 4M-augmented MIST) and formula-known retrieval hit@1 43.04%. A 208M-parameter SAFE decoder pretrained on 1.17B SAFE-GPT molecules, mid-trained on 100M molecules with fingerprints corrupted at the encoder's calibrated per-bit error rates, and post-trained to revise a wrong neighbour given GLACIER fragment-level feedback, gives MassSpecGym de novo Acc@1/Acc@10 17.98/24.70% (NPLIB1 27.35/40.42%) with MIST_SOUR. With a query-independent encoder (MIST 4M-aug.) the same decoder gives 11.67/14.94% on MassSpecGym.

## Method

**Encoder adaptation (Sec. 3, App. A.2, B).** MIST (72.3M parameters, 4096-bit radius-2 Morgan target, corrected batch-padding mask per Wild).
- Phase 1, spectral-side retrieval: PubChem (~104M structures, all MassSpecGym and NPLIB1 validation and test IK14 removed in advance) filtered to |m(x) - m_i| ≤ δ (δ = 0.01 Da MassSpecGym, 0.1 Da NPLIB1), ranked by cosine of the query spectrum (0.1 m/z bins, precursor removed) against GLACIER's simulated spectrum under the query's adduct and instrument. Top K_qry = 64 (MassSpecGym) / 2048 (NPLIB1) per query are simulated at 10-50 eV, giving 2,538,635 spectra of 462,115 molecules (MassSpecGym) and 7,654,065 / 1,457,761 (NPLIB1). Plus D_nbr: ~1M PubChem Tanimoto-neighbours of the *training* molecules. Plus 10% real training spectra. Retrain from random init (80k steps MassSpecGym).
- Phase 2, fingerprint-side pseudo-labels: with the Phase 1 encoder E1, rank mass-window PubChem by soft Tanimoto to E1(y_i); fuse with the spectral ranking by reciprocal-rank fusion (κ = 60); choose the fingerprint medoid of the top 10 fused candidates (rank bonus 0.02) as pseudo-label z*_i; fine-tune 500 steps on (y_i, z*_i) for all test queries with 70% peak dropout, plus 2% real rehearsal.
- "Bulk-query" (pooled, transductive over all 17,556 MassSpecGym test spectra) is the main setting. A "single-query" variant adapts a fresh copy per test spectrum from MIST 4M-aug.; reported only on a 1,000-spectrum MassSpecGym subset.

**Decoder (Sec. 4, App. C).** 208M causal transformer (16 layers, width 1024), prefix = formula tokens + active-bit tokens of a 4096-bit fingerprint, target = SAFE string.
- Pretraining: 500k steps × 1,920 on SAFE-GPT v2 (ZINC20 + UniChem, ~1.17B), test/validation IK14 removed (exact match only).
- Mid-training: 100M molecules; with prob 0.8 each bit is resampled with per-bit calibrated retention α_rj / false-positive β_rj from the adapted encoder's real-spectrum errors (20 thresholds; validation retention ~0.49-0.54 and ~26-39 false-positive bits per molecule on MassSpecGym).
- Post-training (correction): from labelled training pairs, take a wrong neighbour x' (Tanimoto 0.2-0.98, formula need not match), simulate it with GLACIER, score each atom by matched minus unmatched fragment intensity, tokenise edit/keep cues and unexplained observed peaks, train two appended blocks to emit the true x. Contrastive margin loss against corrupted feedback.
- Inference: beam 50 (formula-matching preferred); SOUR-full revises the top 8 with 8 beams each, then ranks the union by a(x)/(K-1) + w_spec × JS spectral distance (GLACIER) + w_fp × (1 - Tanimoto to the predicted fingerprint) + b_rev; weights (0.2, 2.0, 0) MassSpecGym, (0.5, 0.5, -0.05) NPLIB1, selected on validation.

**Simulator.** GLACIER, one model per benchmark, trained only on that benchmark's training split (NPLIB1 version also retrieval-fine-tuned on decoys).

## Data

- MassSpecGym (194,119 / 19,429 / 17,556 spectra; official MCES split) and NPLIB1 (9,181 / 401 / 819). Formula given.
- PubChem (~104M) as the synthetic structure pool and query-retrieval library; SAFE-GPT 1.17B for the decoder.
- **Flags.** No NIST spectra. But MassSpecGym's sources include GNPS-NIST14-MATCHES (allowed per AGENTS.md) and HMDB.mgf (HMDB is allowed per the Oct 17 host clarification, AGENTS.md); SAFE-GPT's UniChem component includes HMDB structures (also now allowed). NPLIB1's provenance is disputed (cluster_denovo "Benchmarks"); treat its checkpoints as possibly NIST-tainted. Nothing released here is NIST-trained as far as the paper states. **Usable by us as a recipe**: GLACIER trained on our allowed spectra + PubChem/COCONUT/LOTUS as the pool + our own encoder; their checkpoints are not usable as-is until MassSpecGym/NPLIB1 provenance is settled.

## Results

All formula known; Acc = IK14 exact match; Tani = 2048-bit ECFP4 max over top-k; full test denominators.

Encoder fingerprint Tanimoto (Table 1; 4096-bit binary):

| Encoder | NPLIB1 | MassSpecGym |
|---|---|---|
| MIST No-aug. | 0.468 | 0.264 |
| + SOUR (single-query) | 0.495 | 0.352 † |
| + SOUR (bulk-query) = MIST_SOUR | 0.606 | 0.527 |
| MIST 4M/2M-aug. | 0.533 | 0.433 |
| + SOUR (single-query) | 0.563 | 0.535 † |

† 1,000-query subset.

Formula-known retrieval, MassSpecGym (Table 2, MassSpecGym candidate lists; baselines from Wild):

| Encoder | Hit@1 | Hit@5 | Hit@20 | MCES@1 |
|---|---|---|---|---|
| MVP | 13.96 | 36.88 | 68.12 | 10.36 |
| MVP_SOUR | 19.16 | 43.19 | 72.04 | 9.57 |
| FLARE | 22.66 | 50.00 | 75.15 | 9.00 |
| FLARE_SOUR | 23.74 | 49.82 | 77.23 | 8.57 |
| MIST No-aug. | 12.16 | 22.00 | 40.08 | 12.45 |
| MIST 4M-aug. | 40.87 | 59.27 | 73.43 | 7.18 |
| MIST_SOUR | 43.04 | 64.09 | 77.74 | 5.83 |

De novo (Table 3; † quoted from papers, others re-evaluated with the corrected MIST):

| Model | NPLIB1 Acc@1 | Tani@1 | Acc@10 | Tani@10 | MSG Acc@1 | Tani@1 | Acc@10 | Tani@10 |
|---|---|---|---|---|---|---|---|---|
| MIST + MSNovelist † | 5.40 | 0.34 | 11.04 | 0.44 | 0.00 | 0.06 | 0.00 | 0.15 |
| MADGEN † | 2.10 | 0.22 | 2.39 | 0.27 | 1.31 | 0.20 | 1.54 | 0.26 |
| MS-BART † | 7.45 | 0.44 | 10.99 | 0.51 | 1.26 | 0.23 | 1.28 | 0.28 |
| MSAnchor † | 8.51 | 0.38 | 16.90 | 0.49 | 2.68 | 0.32 | 4.67 | 0.41 |
| DiffMS † | 8.34 | 0.35 | 15.44 | 0.47 | 2.30 | 0.28 | 4.25 | 0.39 |
| *MIST 4M/2M-aug. encoder* | | | | | | | | |
| FRIGID-base | 12.94 | 0.50 | 18.93 | 0.56 | 8.21 | 0.37 | 9.82 | 0.42 |
| MS-GPT | 11.72 | 0.41 | 17.09 | 0.44 | 9.73 | 0.35 | 11.75 | 0.38 |
| SOUR-base | 14.77 | 0.53 | 27.11 | 0.59 | 10.87 | 0.42 | 14.56 | 0.45 |
| SOUR-full | 18.32 | 0.53 | 28.57 | 0.59 | 11.67 | 0.40 | 14.94 | 0.43 |
| *MIST_SOUR encoder (transductive)* | | | | | | | | |
| FRIGID-base | 20.17 | 0.56 | 27.65 | 0.63 | 12.14 | 0.45 | 14.79 | 0.50 |
| FRIGID | 20.51 | 0.58 | 34.31 | 0.65 | 12.82 | 0.45 | 17.48 | 0.49 |
| MS-GPT | 20.27 | 0.52 | 27.35 | 0.56 | 15.16 | 0.46 | 19.51 | 0.49 |
| SOUR-base | 23.20 | 0.61 | 37.36 | 0.67 | 17.09 | 0.52 | 24.06 | 0.56 |
| SOUR-full | 27.35 | 0.61 | 40.42 | 0.67 | 17.98 | 0.50 | 24.70 | 0.54 |

Note the re-evaluated FRIGID-base (8.21) and MS-GPT (9.73) on MassSpecGym with a corrected, query-independent MIST are far below their published 16.09 and 23.91 (cluster_denovo table); the authors say the original authors confirmed the reimplementation.

Scaling (Table 8, MassSpecGym, 30k-step Phase 1; SOUR-base Acc@1 %):

| Phase-1 pairs N | Random Tanimoto | Random Acc@1 | SOUR P1 Tanimoto | SOUR P1 Acc@1 | SOUR P1+2 Tanimoto | SOUR P1+2 Acc@1 |
|---|---|---|---|---|---|---|
| 0 | 0.264 | 0.006 | | | | |
| 62,500 | 0.242 | 0.000 | 0.345 | 3.321 | 0.417 | 6.943 |
| 1,000,000 | 0.297 | 0.461 | 0.415 | 9.552 | 0.478 | 12.298 |
| 5,000,000 | 0.328 | 1.077 | 0.441 | 11.711 | 0.507 | 15.448 |
| 10,000,000 | 0.291 | 0.325 | 0.442 | 11.626 | 0.505 | 15.379 |

(Random + Phase 2 reaches at most 0.374.) Real-neighbour test-time tuning (TTT-style, App. D.4) changes Tanimoto by ≤0.002.

Accuracy by similarity of the truth to the synthetic pool (Table 9, SOUR-base; ECFP4 max similarity of the true structure to the eligible decoder corpus / to Phase-1 synthetic sources; n = unique molecules):

| Max similarity | Decoder corpus Acc@1 / @10 (n) | P1 synthetic sources Acc@1 / @10 (n) |
|---|---|---|
| MSG < 0.5 | 1.0 / 1.0 (57) | 0.2 / 0.8 (300) |
| MSG [0.5, 0.7) | 5.7 / 9.2 (636) | 3.9 / 5.8 (968) |
| MSG [0.7, 0.9) | 7.0 / 13.8 (1,587) | 14.4 / 20.7 (1,420) |
| MSG ≥ 0.9 | 31.6 / 40.0 (717) | 36.5 / 50.1 (309) |
| NPLIB1 [0.5, 0.7) | 14.3 / 28.6 (99) | 3.4 / 8.0 (82) |
| NPLIB1 [0.7, 0.9) | 21.1 / 33.2 (352) | 19.2 / 29.7 (332) |
| NPLIB1 ≥ 0.9 | 29.1 / 46.1 (255) | 32.0 / 52.2 (294) |

Decoder mid-training (Table 10, MIST_SOUR fixed): Acc@10 27.72 → 37.36 (NPLIB1), 18.44 → 24.06 (MassSpecGym); Acc@1 21.86 → 23.20, 15.73 → 17.09.

Correction decomposition (Table 11, MIST_SOUR):

| Setting | NPLIB1 Acc@1 | Acc@10 | MSG Acc@1 | Acc@10 |
|---|---|---|---|---|
| SOUR-base | 23.20 | 37.36 | 17.09 | 24.06 |
| + GLACIER hybrid ranking only | 25.64 | 38.10 | 16.75 | 24.15 |
| + one-round refinement only | 25.15 | 39.19 | 17.77 | 24.48 |
| SOUR-full (one round) | 27.35 | 40.42 | 17.98 | 24.70 |
| + second round | 27.35 | 40.54 | 17.98 | 24.82 |

Cost (Table 12, s/spectrum, RTX PRO 6000): SOUR-full 4.41 MassSpecGym (inference+correction 3.61, synthetic generation 0.097, encoder training 0.70 amortised over 17,556 queries), 14.11 NPLIB1; FRIGID 232.68 / 162.40; MS-GPT 0.94 / 0.67; DiffMS 55.59 / 32.58.

## Limitations and caveats

- **Transductive over the test set.** The headline encoder sees all test spectra (Phase 1 retrieval keyed on them, Phase 2 trains on them with pseudo-labels). No test labels are used, and the paper excludes test IK14 from PubChem, the decoder corpus and GLACIER training. But the pooled setting shares information across replicate spectra of the same test molecule (17,556 spectra of 2,998 connectivities) and across test-set series; single-query numbers exist only for the encoder (0.535 on a 1,000-spectrum subset from the 4M-aug. start) and not end to end.
- **Analog leakage by construction.** Exact test structures are removed, but Tanimoto-near analogs in PubChem are the mechanism. Table 9: Acc@1 is 0.2% when no Phase-1 source molecule has ECFP4 ≥ 0.5 to the truth, 36.5% at ≥ 0.9. Wild recommends excluding pretraining molecules with Tanimoto ≥ 0.7 to any test molecule; SOUR does not. On a benchmark, PubChem containing ≥0.9 analogs of 309 of 2,997 test molecules is realistic only if the deployment library also does.
- **Simulator in the loop and the rank formula.** GLACIER scores both the synthetic training data and the final ranking; on MassSpecGym the selected spectral weight is small (0.2 vs 2.0 for fingerprint) and GLACIER-only reranking *lowers* Acc@1 (17.09 → 16.75). Correction gains are +0.9 Acc@1 on MassSpecGym and +4.2 on NPLIB1, and a second round adds nothing: the simulator-guided revision step is weak on the strict split. Decoy rates are not reported; the hybrid ranker's fingerprint term is what keeps decoys out.
- Ranking weights, mixture ratios, thresholds tuned on validation; no seeds/variance; retrieval CIs are per-spectrum bootstrap only.
- The re-evaluated FRIGID/MS-GPT numbers depart strongly from published ones; this is a claim about the earlier encoders' validity (consistent with Wild), but the comparison stack is the authors' own.

## Relevance to CASMI

- **Hardest honest split.** MassSpecGym MCES split, formula given, transductive encoder: 17.98% Acc@1 / 24.70% Acc@10. Query-independent encoder (closest to a per-query deployment that does not pool the test set): 11.67 / 14.94. By similarity to the retrievable pool (Table 9), truths with no ≥0.5 neighbour in the synthetic pool are essentially never recovered (0.2%), and truths with a ≥0.9 neighbour are recovered 36.5% top-1. The writer is an analog-completer.
- **Does it address our losses?** Our never-listed weight (~.30) is mostly truths whose close relatives exist (toy-unlisted: edit-reachable .13-.21, novel .09-.17). SOUR's encoder trick is a *retrieval-conditioned encoder*: it converts the DB's near-mass, spectrum-similar structures into extra training signal for the fingerprint predictor. For us the analog is to fine-tune the inverse model per test batch on F-simulated spectra of the DB structures our retrieval already pulls up (we have F, the forward model, and the 91M DB). It improves fingerprint prediction (0.433 → 0.527 here) and hence both retrieval and writing; the fingerprint is the bottleneck every 2026 writer reports. The hidden test set is available unlabelled at inference, so the transductive pooled mode is legal for us. The decoder side (error-calibrated mid-training) is a cheap, general fix for writer/encoder mismatch, and our c2 writer's anti-novel prior may partly be that mismatch.
- **Reach versus verification.** Gains come almost entirely from better conditioning (encoder) and decoder robustness; simulator-guided revision adds ≤1 point on MassSpecGym and GLACIER reranking alone hurts there. That matches toy-synth: verifier mismatch is large, and a learned forward model used as verifier among near isomers adds little. The paper is evidence that *reach is bought by conditioning quality* (Tanimoto of predicted fingerprint), not by search with an imperfect simulator.
- **Exploitability.** Pseudo-labels are medoids of DB neighbours, so the adapted encoder is pulled toward the DB's local consensus: it should help truths with dense DB neighbourhoods (Fig. 6: gain +0.44 Tanimoto with 100-999 query-retrieved neighbours vs +0.07 with none) and can bias novel truths toward their DB rivals, the same failure our c2 prior shows (anti-novel AUC .31). A toy should measure gain on novel_z truths separately from listed truths.
