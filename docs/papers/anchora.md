# Anchora: Retrieval-Guided AEMS Completion for Molecular Structure Elucidation from Tandem Mass Spectra

| | |
|---|---|
| Authors, venue, year | Anonymous; ICLR 2027 submission under double-blind review (OpenReview forum g4n0Jwuo0x, submitted Sep 2026). AEMS, the problem framing and the MSAnchor citation (Qin et al., AAAI 2026) suggest the MSAnchor group's successor (inferred, not stated) |
| Links | https://openreview.net/forum?id=g4n0Jwuo0x ; code in an "anonymous supplement" (not fetched). No arXiv version found (checked 2026-11-19) |
| Full text | [full/anchora.md](full/anchora.md) (PDF, 21 pages, read in full including appendices A-G; reading-list `2026-anonymous-anchora-retrieval-guided-aems-completion.pdf`) |
| Task | retrieval-augmented de novo generation (retrieve a reference structure, keep its anchored scaffold, regenerate side chains, then refine whole molecules with ICEBERG feedback) |
| Input → output | MS/MS spectrum + **true formula** + structure DB (CSU-MS2-DB, 672,681 structures, **target not removed**) → top reference's AEMS prefix → completed SAFE strings → up to 100 ranked SMILES |

## Claim in one paragraph

Anchora ranks the exact-formula structures of a 672k-structure database by cosine between a MIST-predicted
fingerprint and each candidate's Morgan fingerprint. It reduces the top-ranked structure to its anchor-extended
molecular scaffold (AEMS: the Murcko scaffold plus the atoms where side chains attach) and serialises it as a
canonical SAFE prefix. A masked-diffusion SAFE decoder (initialised from FRIGID-base, pretrained on 2.66M AEMS
completions) regenerates only the side chains. Three rounds of FRIGID-style ICEBERG-guided remasking then edit
whole molecules, so they can leave the prefix. Headline: top-1 38.98% on CANOPUS/NPLIB1 and 23.50% on MassSpecGym
with the formula given (Table 1), above FRIGID's 25.03% and 18.29%. With the target's own (oracle) AEMS, top-1 is
64.38% and 52.94%. **The retrieval database is not target-excluded.** 81.44% of CANOPUS and 57.35% of MSG targets
are in it, and returning the top retrieved structure alone already gives top-1 52.50% and 40.81% (Table 10), more
than Anchora's output. On targets absent from the database, Anchora's top-1 is 1.06% (CANOPUS) and 0.65% (MSG)
(Table 12). The headline is therefore mostly retrieval-with-the-truth-present, degraded by regeneration.

## Method

- **Retrieval (Sec. 3.2, App. D.1).** Database: CSU-MS2-DB molecular records (672,681 deduplicated structures from
  23 databases; Xie et al. 2025; its encoder is not used). Recall exact-formula candidates with non-empty Murcko
  scaffolds, broadening to mass-compatible candidates "when necessary". Score by cosine distance between the
  dataset-specific, frozen "full-molecule MIST" fingerprint prediction z-hat = E(s, f) and the candidate's Morgan
  fingerprint. Take the argmin d*. The paper does not say which MIST checkpoint (DiffMS-released, FRIGID's, or
  retrained); Table 8 says only "dataset-specific full-molecule MIST, frozen".
- **AEMS extraction and AEMS-SAFE grammar (Sec. 3.3).** Murcko scaffold of d*; cut every bond with exactly one
  scaffold endpoint; SAFE paired closures mark the cuts. Canonicalisation: canonically rank atoms, root at the
  lowest-ranked scaffold atom, re-encode the anchored scaffold, and enumerate scaffold automorphisms to relabel
  closure digits so the full string decodes to the input graph. Grammar: [BOS] P_AEMS . C_sidechain [EOS]
  (aspirin: prefix `c1ccc2c3c1.`, completion `O3C(C)=O.C2(=O)O`).
- **Completion diffusion (Sec. 3.4).** Masked discrete diffusion over SAFE tokens (log-linear schedule). Prefix
  tokens are restored after every forward corruption and reverse step; the loss covers completion positions only.
  Conditioning by cross-attention to a set encoder of active fingerprint bits and an elemental-composition
  encoder. An NGBoost length model q(L | f, a) sets the number of completion mask tokens (completion-only length:
  RMSE 5.33 to 3.18 tokens, AEMS pass 62.92% to 74.99%, Acc@1 42.71% to 42.84%; Table 7, CANOPUS oracle).
- **Curriculum (Sec. 3.5, Table 8).** (1) General SAFE initialisation = FRIGID-base. (2) AEMS completion
  pretraining, 200k steps, batch 256, on 2,659,168 / 54,271 records from HMDB, DSSTox, COCONUT, MOSES (the DiffMS
  corpus) with structure fingerprints. (3) Dataset adaptation on CANOPUS (6,119) or MSG (161,939) training
  structures, structure fingerprints, 10k steps. (4) Joint spectrum-decoder adaptation with predicted
  fingerprints, L_joint = L_comp + 0.1 L_FP, 5k (CANOPUS) / 10k (MSG) steps.
- **Refinement (Sec. 3.6).** Frozen FRIGID-base editor (full-molecule, not prefix-constrained) and a
  dataset-specific frozen ICEBERG. For each retained predicted peak, the discrepancy is the distance to the nearest
  observed peak (both spectra max-normalised, intensity >= 0.05); the up to 3 most discrepant predicted peaks give
  the fragment atoms to edit, each token masked with p = 0.5. K = 16 top molecules x M = 4 variants per round, 3
  rounds; each round adds 64 completions plus up to 64 edits (budget up to 512 generation attempts). Ranking:
  formula-and-AEMS-compatible candidates first, then formula-compatible, then the rest; Tanimoto to the jointly
  adapted encoder's predicted fingerprint within each tier. At most 100 returned.
- **Cost (Table 17, RTX 5090).** Retrieval 0.05-0.07 s/spectrum; initial generation 5.57 s (CANOPUS) / 9.44 s
  (MSG); three refinement rounds 19.2 / 25.1 s. FRIGID (extrapolated from logs) 71.4 / 120.4 s.

## Data

- Benchmarks: CANOPUS/NPLIB1 (DiffMS split; 803 test spectra) and MassSpecGym (17,082 test instances, the DiffMS
  count). Formula given to all methods.
- Zero-shot: five GNPS libraries exported 20 Sep 2026 (ECRFS, Pesticides, MIADB, IQAMDB, WineDB), 1,066 spectra
  after filtering and removing CANOPUS-train overlaps by InChIKey connectivity block.
- Pretraining structures: HMDB, DSSTox, COCONUT, MOSES. **HMDB is in the pretraining corpus.** Our AGENTS.md now
  allows HMDB per the Oct 17 host clarification, so this is not a blocker for us. Exclusion of test structures is
  exact-connectivity only; App. C.3 reports nearest-neighbour Morgan Tanimoto from test to pretraining corpus with
  median 0.789 (CANOPUS) and 0.657 (MSG), so close analogs remain (MassSpecGym-in-the-Wild recommends excluding
  >= 0.7).
- Inherited components: FRIGID-base (SAFE-GPT/UniChem pretraining), ICEBERG per dataset (for MSG presumably the
  FOAM/FRIGID MassSpecGym ICEBERG, whose collision-energy labels came from a NIST-trained ICEBERG; not stated
  here). NPLIB1 provenance is disputed (may contain NIST spectra; see cluster_denovo.md). No direct NIST use stated.
- Retrieval DB: CSU-MS2-DB, 672,681 structures from 23 databases; composition not listed here. Contains the test
  target for 81.44% (CANOPUS) / 57.35% (MSG) of queries.

## Results

Table 1 (formula given; Anchora uses 128 initial attempts + 3 refinement rounds; baselines copied from their
papers; Prior quality = exact Murcko-scaffold / strict AEMS-signature accuracy of the top reference; "Reference" =
retrieved AEMS, "Oracle" = target's AEMS):

| Dataset | Model | Scaf. (%) | AEMS (%) | Top-1 Acc (%) | Top-1 MCES | Top-1 Sim | Top-10 Acc (%) | Top-10 MCES | Top-10 Sim |
|---|---|---|---|---|---|---|---|---|---|
| CANOPUS | MADGEN | 17.70 | - | 2.10 | 20.56 | 0.22 | 2.39 | 12.69 | 0.27 |
| CANOPUS | DiffMS | - | - | 8.34 | 11.95 | 0.35 | 15.44 | 9.23 | 0.47 |
| CANOPUS | MSAnchor | - | - | 8.51 | 11.12 | 0.38 | 16.90 | 8.95 | 0.49 |
| CANOPUS | FRIGID | - | - | 25.03 | 7.10 | 0.58 | 33.37 | 5.56 | 0.64 |
| CANOPUS | Anchora-Base (Reference) | 66.53 | 59.78 | 36.86 | 5.54 | 0.64 | 39.85 | 4.69 | 0.68 |
| CANOPUS | Anchora (Reference) | 66.53 | 59.78 | 38.98 | 5.42 | 0.65 | 41.72 | 4.63 | 0.68 |
| CANOPUS | Anchora-Base (Oracle) | 100.00 | 100.00 | 60.27 | 2.39 | 0.83 | 68.74 | 1.47 | 0.89 |
| CANOPUS | Anchora (Oracle) | 100.00 | 100.00 | 64.38 | 2.22 | 0.85 | 70.86 | 1.48 | 0.89 |
| MSG | MADGEN | 13.20 | - | 1.31 | 27.47 | 0.20 | 1.54 | 16.84 | 0.26 |
| MSG | DiffMS | - | - | 2.30 | 18.45 | 0.28 | 4.25 | 14.73 | 0.39 |
| MSG | MSAnchor | - | - | 4.73 | 13.92 | 0.37 | 6.16 | 12.53 | 0.46 |
| MSG | FRIGID | - | - | 18.29 | 13.49 | 0.43 | 22.00 | 11.65 | 0.47 |
| MSG | Anchora-Base (Reference) | 45.14 | 43.27 | 21.63 | 10.70 | 0.49 | 22.95 | 9.45 | 0.53 |
| MSG | Anchora (Reference) | 45.14 | 43.27 | 23.50 | 10.57 | 0.50 | 25.04 | 9.42 | 0.54 |
| MSG | Anchora-Base (Oracle) | 100.00 | 100.00 | 49.33 | 3.52 | 0.81 | 54.75 | 2.36 | 0.86 |
| MSG | Anchora (Oracle) | 100.00 | 100.00 | 52.94 | 3.30 | 0.82 | 58.37 | 2.31 | 0.87 |

The MSAnchor MSG row (4.73 / 6.16) differs from MSAnchor's own published Table 1 (2.68 / 4.67; see
[msanchor.md](msanchor.md)); the paper does not explain the discrepancy.

Table 10 (retrieval alone; returning d* directly is the Top-1 column; non-stereo graph identity):

| Dataset | Target in database | Top-1 | Top-5 | Top-10 |
|---|---|---|---|---|
| CANOPUS | 81.44 | 52.50 | 67.28 | 72.16 |
| MSG | 57.35 | 40.81 | 51.52 | 55.72 |

Table 12 (Acc@1 / Acc@10 by target membership in the structure DB, reference priors; 803 CANOPUS and 17,082 MSG spectra):

| Dataset | Membership | Anchora-Base | Anchora |
|---|---|---|---|
| CANOPUS | In database | 42.59 / 46.04 | 45.04 / 48.20 |
| CANOPUS | Outside database | 1.03 / 1.09 | 1.06 / 1.10 |
| MSG | In database | 32.98 / 35.00 | 35.93 / 38.16 |
| MSG | Outside database | 0.80 / 0.84 | 0.65 / 0.89 |

Table 13 (queries whose reference AEMS is wrong: 298 CANOPUS, 9,544 MSG; recovered counts in parentheses):

| Dataset | Queries | Acc@1 Base | Acc@1 Anchora | Acc@10 Base | Acc@10 Anchora |
|---|---|---|---|---|---|
| CANOPUS | 298 | 3.02 (9) | 3.36 (10) | 3.36 (10) | 4.36 (13) |
| MSG | 9,544 | 2.94 (281) | 3.03 (289) | 3.46 (330) | 3.66 (349) |

Table 11 (Acc@1 when the retrieved AEMS is correct): CANOPUS 64.79 to 68.85 (+4.06); MSG 46.82 to 51.01 (+4.19).

Refinement rounds (Table 5, Acc@1, Base / R1 / R2 / R3): CANOPUS reference 36.86 / 38.73 / 38.98 / 38.98; CANOPUS
oracle 60.27 / 63.64 / 64.01 / 64.38; MSG reference 21.63 / 22.65 / 23.11 / 23.50; MSG oracle 49.33 / 51.87 / 52.48 /
52.94. Target-AEMS top-1: CANOPUS 57.49 to 59.51, MSG 39.72 to 41.98.

Sampling-only control (Table 14, generation requests matched; "supplementary evaluation cohorts", whose Base
numbers differ from Table 1, e.g. MSG Base 25.06 vs 21.63; cohort definition not given):

| Dataset | Method | Acc@1 | Acc@10 | AEMS@1 |
|---|---|---|---|---|
| CANOPUS | Anchora-Base | 36.74 | 39.85 | 51.68 |
| CANOPUS | Sampling-only | 38.36 | 41.59 | 53.42 |
| CANOPUS | Anchora | 39.10 | 42.59 | 54.05 |
| MSG | Anchora-Base | 25.06 | 26.59 | 42.66 |
| MSG | Sampling-only | 26.62 | 27.09 | 44.53 |
| MSG | Anchora | 27.38 | 28.89 | 45.87 |

Curriculum ablation (Table 4, CANOPUS, before refinement, B = 128; Acc@1/Acc@10 reference, Acc@1/Acc@10 oracle,
AEMS pass reference/oracle): standard 33.25/36.49, 52.55/62.76, 64.30/62.37; joint only 35.74/38.48, 57.78/64.38,
67.45/65.84; large AEMS only 33.13/37.86, 53.67/63.39, 74.19/72.43; both 36.86/39.85, 60.27/68.74, 75.69/73.77.

MADGEN given the same CSU-MS2 source (Table 3): CANOPUS scaffold 37.46%, top-1 5.59%, top-10 9.97%; MSG
scaffold 36.67%, top-1 2.36%, top-10 4.89%. Fig. 4c: the CSU-MS2 contrastive retriever's scaffold/AEMS accuracy is
41.84/33.87 (CANOPUS) and 33.91/30.94 (MSG), against Anchora's MIST-cosine retrieval 66.53/59.78 and 45.14/43.27.

Zero-shot, frozen CANOPUS models, no refinement (Table 2; Scaf./AEMS are of the generated top-1):

| Library (n) | Model | Scaf. | AEMS | Top-1 Acc | Top-1 MCES | Top-1 Sim | Top-10 Acc | Top-10 MCES | Top-10 Sim |
|---|---|---|---|---|---|---|---|---|---|
| ECRFS (56) | FRIGID-base | 32.14 | 19.64 | 14.29 | 7.09 | 0.39 | 21.43 | 5.50 | 0.48 |
| ECRFS (56) | Anchora-Base (Ref.) | 60.71 | 51.79 | 25.00 | 5.43 | 0.48 | 30.36 | 4.57 | 0.55 |
| Pesticides (90) | FRIGID-base | 37.78 | 35.56 | 25.56 | 9.00 | 0.47 | 28.89 | 7.26 | 0.53 |
| Pesticides (90) | Anchora-Base (Ref.) | 84.44 | 83.33 | 34.44 | 6.02 | 0.63 | 36.67 | 4.61 | 0.69 |
| MIADB (239) | FRIGID-base | 0.84 | 0.00 | 0.00 | 15.03 | 0.23 | 0.00 | 13.01 | 0.27 |
| MIADB (239) | Anchora-Base (Ref.) | 27.20 | 25.52 | 13.81 | 10.06 | 0.43 | 14.23 | 8.93 | 0.45 |
| IQAMDB (269) | FRIGID-base | 7.43 | 1.86 | 1.12 | 11.08 | 0.33 | 1.12 | 9.86 | 0.37 |
| IQAMDB (269) | Anchora-Base (Ref.) | 67.29 | 43.49 | 28.25 | 3.28 | 0.70 | 37.17 | 2.50 | 0.74 |
| WineDB (412) | FRIGID-base | 30.10 | 13.11 | 8.50 | 13.11 | 0.34 | 10.44 | 9.92 | 0.40 |
| WineDB (412) | Anchora-Base (Ref.) | 51.46 | 26.21 | 13.59 | 7.99 | 0.44 | 16.99 | 6.89 | 0.49 |

The zero-shot retrieval DB is the same non-excluded CSU-MS2 set; target membership on these libraries is not
reported, so the zero-shot gains may also be retrieval of present targets. MIADB (indole alkaloids) and IQAMDB
(isoquinoline alkaloids) are natural-product libraries.

Retrieval-only comparisons (Table 15, top-1, each on its own split and candidate set): ESP 23.69 / 11.05, MIST
27.96 / 9.57, JESTR 45.76 / 11.85, Anchora 38.98 / 23.50 (CANOPUS / MSG). GEMS (Table 16, target-excluded PubChem
starts): CANOPUS 29.64 / 50.81 top-1 / top-10 vs Anchora 38.98 / 41.72; MSG 30.22 / 41.33 vs 23.50 / 25.04.

## Limitations and caveats

- **Target leakage through the retrieval DB.** The DB is not target-excluded and the comparison against FRIGID
  (which has no DB) is not like-for-like. The paper's own Table 10 shows plain retrieval (top-1 52.50 / 40.81)
  beats the full system (38.98 / 23.50). Generation removes correct answers that retrieval had: of MSG queries
  with the target in the DB, retrieval top-1 is 40.81/57.35 = 71% conditional, Anchora 35.93%.
- Out-of-DB top-1 is about 1% on both benchmarks (Table 12): the de novo route barely works when the reference is
  only an analog. When the reference AEMS is wrong, top-1 is about 3% (Table 13) and refinement recovers +1
  (CANOPUS) and +8 (MSG) queries.
- The 23.50% MSG number is not comparable with GEMS's 30.22%, which excludes the target from its PubChem starts
  (the paper concedes the protocol difference in App. F.2).
- Pretraining exclusion is exact-match only; median test-to-pretraining nearest-neighbour Tanimoto 0.789 / 0.657.
- MIST checkpoint unspecified. Baselines copied, not re-run; one copied number (MSAnchor MSG) disagrees with its
  source.
- The "best baseline" margins (+13.95 CANOPUS, +5.21 MSG) are against FRIGID v2's 25.03 / 18.29. FRIGID v3
  (25 Oct 2026) retracted those numbers: its v2 MassSpecGym MIST was trained on augmentation molecules chosen near
  the test structures. Clean reruns are 14.16 / 9.05 (FRIGID v3 Table 12). Anchora initialises from FRIGID-base
  and uses FRIGID's ICEBERG and a "dataset-specific" MIST. If that MIST is the v2 release, which is likely for a
  submission that predates v3 but not stated, its own numbers inherit the same test information
  (lit-denovo, 2026-11-19).
- Refinement's gain over matched extra sampling is small (+0.74 / +0.76 Acc@1) and measured on an undefined cohort.
- Single runs, no variance reported.

## Relevance to CASMI

- **Hardest honest split.** None in the paper is honest for de novo: every headline row has the target in the
  retrieval DB for most queries. The honest de novo numbers are Table 12's out-of-DB rows: top-1 0.65% (MSG) and
  1.06% (CANOPUS), top-10 under 1.1%. That is the slice that maps onto our ~.30 hidden weight absent from every DB.
- **Does it address our losses?** No. It is retrieval (which we already do with a larger DB and better scorers)
  followed by side-chain regeneration that mostly destroys correct retrievals and rarely writes absent truths. Its
  out-of-DB rate agrees with our measurement that writing mechanisms are worth <= .02: scaffold-anchored
  completion from the nearest DB analog does not reach novel truths at useful rates when the scorer is a
  fingerprint cosine.
- **Reach vs verification.** With the correct AEMS (oracle), completion reaches 52.94% top-1 on MSG; with the
  right reference structure in hand, completion reaches 46.82% to 51.01% (Table 11). So given the right scaffold
  and attachment sites, the side-chain space is small enough for a fingerprint-conditioned decoder. The loss is in
  choosing the scaffold (prior quality 43% AEMS on MSG), i.e. reach of the anchor, not side-chain verification.
  ICEBERG refinement adds about 2 points with a reference prior and 4 with an oracle prior, and only about 0.75
  over compute-matched resampling, so forward-model verification is a weak lever here.
- **What we could take.** (1) The canonical anchored-prefix SAFE grammar with completion-only diffusion is a clean
  way to do "keep the core, rewrite substituents" if we ever test holder-anchored side-chain writing. (2) The
  completion-length model (completion-only length beats full length on AEMS pass). (3) Their diagnostic of
  stratifying by target-in-DB is exactly the split we should demand of every paper.
- **Prediction for us.** As a competitor component, an Anchora-like system would score like its retriever on
  listed truths (worse, if generated candidates displace the retrieved one) and near 0 on unlisted truths.
