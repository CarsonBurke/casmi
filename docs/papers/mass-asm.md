# Mass-ASM / SpectraForge / MassProof: Compiling Science into Generative Models for Mass Spectral Structure Elucidation

| | |
|---|---|
| Authors, venue, year | Anonymous; ICLR 2027 submission under double-blind review (OpenReview forum VMsOOEwJe4, submitted Sep 2026) |
| Links | https://openreview.net/forum?id=VMsOOEwJe4 ; no code link; the "Supplementary Information D1-D6" (vocabulary, state fields, hydrogen accounting, MassProof's fragment accounting) is not in the PDF and was not fetched. No arXiv version found (checked 2026-11-19) |
| Full text | [full/mass-asm.md](full/mass-asm.md) (PDF, 11 pages, read in full; reading-list `2026-anonymous-mass-asm-spectraforge-massproof.pdf`) |
| Task | de novo generation (fingerprint-conditioned autoregressive program decoding with hard formula/valence/mass guards) + physical reranking |
| Input → output | MS/MS spectrum + **true formula** → MIST 4096-bit fingerprint (thresholded, <= 256 active bits) → beam search (K up to 256) over Mass-ASM instruction programs → IK14-deduplicated pool → ranked by beam score + MassProof + MetFrag |

## Claim in one paragraph

Molecules are written as programs in a small instruction set (ATOM, BOND, PUSH/POP for branches, TAG/RING for ring
closures, HALT). A deterministic executor tracks element quotas, valence budgets, topology, and mass and
double-bond-equivalent ledgers for the target formula, and masks every inadmissible action before the softmax. A
generated program therefore always has exactly the target formula and valid valences. SpectraForge, a Transformer
pretrained on about 110M molecules with the formula only and then LoRA-adapted to MIST fingerprints, scores
actions; beam search fills a candidate pool, which is reranked by a weighted sum of beam log-likelihood,
"MassProof" (a rule-based fragment and complementary-mass explanation score) and MetFrag. On MassSpecGym with the
formula given, beam 256 gives top-1 25.8% and top-10 40.6%; with the true fingerprint, 49.5% and 70.6% (Table 4,
Fig. 4). The claimed state of the art comes with **NIST 20 in the spectrum training set** and a beam of 256, wider
than the baselines' 100-128 samples.

## Method

- **Mass-ASM (Sec. 2, Table 1, Fig. 2).** Depth-first compilation of a graph with fixed atom order gives a
  deterministic reference program. Executor state s_t = (element quota, valence budget, topology state: cursor,
  branch stack, open ring labels T1-T16; mass and DBE ledgers). Guards per instruction: ATOM (context, quotas,
  connectivity), BOND (context, valence), PUSH/POP (stack), TAG/RING (anchor, connectivity, valence), HALT
  (composition, hydrogen, mass, DBE, closure). Masked logits: z~(a) = z(a) if a in Pi(s_t; f), else -inf, so the
  support of the decoding distribution is within the admissible set. HALT requires exhausted heavy-atom quotas, a
  closed hydrogen ledger, mass and DBE within tolerance and no open branches/rings; acceptance then decompiles and
  re-validates (formula and RDKit). Vocabulary 2,048 tokens. A GPU executor keeps one state per beam branch.
- **Interpreter audit (Sec. 4.2, Table 3).** 61,906 / 61,907 structures round-trip to the same IK14 (one 17-ring
  outlier rejected); 4,657,064 / 4,657,064 reference actions admissible; 6,635,476 / 6,635,476 adversarial
  injections rejected. With masking bypassed, 3,629 of 360,391 forced continuations still reach an authorised HALT.
  All 1,000 uniform random walks over admissible actions reach a dead prefix (mean 4.929 steps): legality does not
  imply completability; the guards are not look-ahead complete.
- **SpectraForge (Sec. 3.1).** p(x | f, c) autoregressive over instructions, conditioned on formula f and a
  fingerprint prefix c: 4096-bit ECFP thresholded, at most 256 highest-probability active bits, sorted by index,
  embedded with dedicated embeddings. Pretraining uses the formula alone. Adaptation first trains the ECFP
  embedding, then the ECFP embedding plus Q/V LoRA with the base frozen. Training uses true ECFP; inference uses
  MIST probabilities. Model size of the main model not stated (the random-weight control is 13.15M parameters,
  6 layers, hidden 384).
- **Search (Sec. 3.2).** Beam search with width K in 1-256 (256 = GPU memory limit). Pool C = Dedup_IK14(Accept[BeamSearch_K]).
  Empty pool = miss.
- **Reranking (Sec. 3.3).** Min-max normalise each score within the pool; S = 1 x beam + 0.5 x MassProof + 0.5 x
  MetFrag ("three-channel"); two-channel = beam + 0.5 MassProof. **MassProof** "evaluates spectral coverage,
  complementary fragment masses, and structure-gated fragmentation events": removing a bridge e splits G into
  components A_e and B_e with m(A_e) + m(B_e) = M(G) (original hydrogens retained); charge/adduct/hydrogen-transfer
  corrections map neutral masses to ions (SI D6, not available). In the CASMI 2016 setting it combines
  cascade-fragment coverage, precursor-mass gating, kinetic bridge evidence and an SCScore tie-break. It uses only
  the candidate structure and the query spectrum; there is no sign it uses truth information. Both physical scores
  have "near-zero mean within-pool Spearman correlation" with the beam score.

## Data

- **Spectrum training set (Table 2): Spectraverse + NIST 20 minus molecules with MCES < 10 to validation/test:
  1,050,092 spectra, 52,637 molecules.** NIST 20 is forbidden for us; the MIST used at inference was also trained
  on this fold ("a larger MIST predictor on the prescribed training fold"). Nothing here is usable as-is.
- Validation/test: MassSpecGym folds after their preprocessing (>= 5 peaks, <= 125 peaks, peaks within 0.02 Da of
  precursor removed, peaks < 1% base removed, single-component carbon-containing structures): **test 13,702
  spectra / 2,903 molecules**, fewer than MassSpecGym's full test (the DiffMS count is 17,082 instances). The
  baselines in Table 4 were evaluated on the full test, so the comparison is on different spectrum sets.
- Pretraining: 110,223,235 molecular records (source not named), excluding validation/test matches by IK14 or
  canonical SMILES only. The authors state the MassSpecGym-recommended MCES < 2 neighbour exclusion was
  "computationally infeasible", so close analogs of test molecules are in the pretraining set.
- CASMI 2016 (127 positive-ion queries, ChemSpider candidate lists) for the MassProof standalone test.

## Results

Table 4 (MassSpecGym, formula-conditioned bonus protocol; baselines "as published", cross-checked against the
audited leaderboard; SpectraForge at beam 256, three-channel ranking; last two rows use oracle fingerprints):

| System | Decoding and conditioning | Top-1 (%) | Top-10 (%) |
|---|---|---|---|
| MS-BART | SELFIES decoding, MIST-predicted fingerprint | 1.07 | 1.11 |
| DiffMS | Graph diffusion, spectrum | 2.30 | 4.25 |
| MBGen | Edge diffusion, spectrum and formula | 7.58 | 12.54 |
| MIST + MolForge, corrected | SMILES decoding, MIST-predicted fingerprint and formula | 10.73 | 14.48 |
| FRIGID | SAFE-masked diffusion, MIST-predicted fingerprint and formula | 18.29 | 22.00 |
| DualLGD | Line-graph diffusion, spectrum and formula | 23.89 | 33.08 |
| MS-GPT | SAFE decoding, MIST posterior and formula | 23.91 | 28.65 |
| SpectraForge (this work) | Mass-ASM decoding, MIST-predicted fingerprint and formula | 25.8 | 40.6 |
| MIST + MolForge, ground-truth fingerprint | SMILES decoding, ground-truth fingerprint and formula | 46.00 | 59.28 |
| SpectraForge, Oracle conditioning | Mass-ASM decoding, ground-truth fingerprint and formula | 49.5 | 70.6 |

(MS-GPT's 23.91 is its v1 number; see [ms-gpt.md](ms-gpt.md) for the v2 revision.)

Beam sweep (Sec. 4.4, Fig. 4; numbers from text and figure labels):
- Beam 256: Any-Hit (truth anywhere in the pool) 47.7% MIST, 76.7% oracle. Three-channel top-1/3/10: MIST
  25.8/34.3/40.6; oracle 49.5/61.5/70.6. Three-channel MRR 0.3114 (MIST), 0.5683 (oracle) (Fig. 4G). Best-of-pool
  Tanimoto 0.5013 vs 0.7236 (Fig. 4F).
- Beam 32 to 256: Any-Hit +12.8 (MIST) and +19.6 (oracle) points; MIST beam-only top-1 +0.7; three-channel top-1 /
  top-10 +2.9 / +6.6. Beam 128 to 256 still adds 4.1 (MIST) and 4.9 (oracle) points of coverage.
- Three-channel gain over beam-only top-1: +0.3 at beam 32, +2.5 at beam 256 (MIST); +5.0 to +7.0 (oracle).
- Physical scores alone at beam 256: MassProof 2.4%, MetFrag 2.5%, MassProof + MetFrag 3.3% top-1 (MIST); 3.5 /
  4.9 / 6.0% (oracle). Adding MetFrag to beam + MassProof adds 0.9 (MIST) / 1.0 (oracle) point.
- Oracle-MIST gap: 23.7 points (three-channel, 49.5 vs 25.8), 23.6 (two-channel, 48.5 vs 24.9).
- Implied: MIST beam-only top-1 at beam 256 is about 23.3% (25.8 - 2.5), and conditional on the truth being in
  the pool, three-channel top-1 is 25.8/47.7 = 54% (MIST) and 49.5/76.7 = 65% (oracle).

Random-weight control (Sec. 4.3; 500 test spectra, 432 IK14, beam 8): 0 successful terminations, 0 hits; 3,888 of
3,902 trajectories hit the 224-token length limit, 14 dead prefixes; top trajectories are 96.92% PUSH/POP on
average.

Table 5 (CASMI 2016, 127 positive-ion queries, fixed ChemSpider candidate pools, 184,036 entries; query counts):

| Method | Strict Top-1 | Top-3 | Top-10 | MRR |
|---|---|---|---|---|
| MetFrag 2.3 | 15 (11.81%) | 33 | 61 | 0.2393 |
| MS-FINDER 1.62 | 32 (25.20%) | 49 | 58 | 0.3381 |
| MAGMa | 14 (11.02%) | - | - | - |
| CFM-ID (Machine Learning) | 27 (21.26%) | 52 | 78 | 0.3462 |
| CSI:FingerID (Machine Learning) | 70 (55.12%) | 90 (cell shifted in PDF) | | 0.6488 |
| CSI:IOKR (Machine Learning) | 53 (41.73%) | 78 | 90 | 0.5332 |
| MassProof | 33 (25.98%) | 45 | 72 | 0.3472 |

The CSI:FingerID row has only one of the Top-3/Top-10 values printed (90).

## Limitations and caveats

- **NIST 20 in training** for both the generator's fingerprint adaptation and MIST. Non-comparable with
  NIST-free MassSpecGym entries and unusable for us.
- Test set is the authors' filtered 13,702-spectrum subset; baselines are on the full set. Beam 256 against
  baselines' ~100 samples.
- Pretraining excludes only exact test matches; MCES/Tanimoto-neighbour exclusion was skipped.
- MassProof is a hand-built rule scorer whose definition is in an unavailable supplement; its CASMI 2016 standalone
  MRR (0.347) equals CFM-ID's and is far below CSI:FingerID (0.649). Fusion weights (1 : 0.5 : 0.5) were chosen
  without a stated validation procedure.
- The generator's beam is near-saturated in top-1: wider beams add coverage but the beam's own ranking barely
  improves (+0.7 from 32 to 256). Coverage grows faster than selection.
- No variance, no per-class or novelty-stratified results, no runtime numbers.

## Relevance to CASMI

- **Hardest honest split.** MassSpecGym MCES-disjoint (with the MCES >= 10 filter applied to NIST 20 as well):
  25.8% top-1 / 40.6% top-10, but on a filtered test subset, with NIST in training and a beam of 256. There is no
  natural-product or out-of-database stratification. Treat as unverified and NIST-tainted.
- **Leakage / oracle use.** True formula at test time (as for all bonus-track entries). MassProof does not appear
  to use the truth. No retrieval DB, so no target-in-DB leak. The 49.5% is an oracle-fingerprint ceiling, not a
  deployable number.
- **Does it address our losses?** Partly, as evidence. The mechanism is an exact-formula, valence-safe writer:
  every emission is a same-formula isomer, which is what our grammar and holder edits also guarantee. Its reach
  statistic is the useful one. With a good fingerprint, a 256-beam formula-guarded writer puts the truth in the pool
  for 47.7% (MIST) to 76.7% (oracle) of MCES-held-out queries. That is not comparable with our writers' reach
  (toy-synth: .45 after 6 edit rounds on clean-z truths absent from every DB), because MassSpecGym test molecules
  are mostly catalogued compounds whose analogs sit in the 110M pretraining set. The transferable claim is the
  shape: reach is set by fingerprint quality and beam width, and does not saturate at 256.
- **Reach vs verification.** Coverage 47.7% vs top-1 25.8%: about half of reached truths are lost in ranking.
  Physical verification (MassProof + MetFrag) adds +2.5 points at MIST quality and +7.0 with oracle fingerprints;
  alone it is near useless (2-3%). This matches toy-synth: verification loss is large once reach is there. A
  physics-rule verifier is a weak fix; a learned forward model or a better fingerprint is the lever.
- **Near isomers.** Not addressed; ranking among same-formula isomers is done by beam likelihood plus rule scores.
- **What we could take.** (1) Hard formula/valence/DBE masking inside an autoregressive writer: it removes the
  validity burden at zero cost and makes every emission a candidate isomer. Our writers already preserve formula by
  construction, so the gain for us is small. (2) The Any-Hit vs top-1 decomposition (P(Top1) = P(AnyHit) x
  P(Top1 | AnyHit)) is the right reporting for our writer toys. (3) Coverage still rising at beam 256 says wider
  search pays when conditioning is good.
