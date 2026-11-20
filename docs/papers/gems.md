# GEMS: Molecular structure elucidation as learned search over isomer graphs

| | |
|---|---|
| Authors, venue, year | Utku Umur Acikalin, Yingheng Wang, Goncalo J. Gouveia, Tyler J. Schwertfeger, Frank C. Schroeder, Carla P. Gomes (Cornell; Boyce Thompson Institute). arXiv preprint, 16 Oct 2026 (v1, only version as of 2026-11-19). The same paper is an ICLR 2027 submission (OpenReview BnxBls3w8x, under review). |
| Links | arXiv 2610.23617 (https://arxiv.org/abs/2610.23617). Code and checkpoints "upon publication": not released yet. |
| Full text | [full/gems.md](full/gems.md) |
| Task | De novo generation as local search: edit retrieved or generated candidates into nearby isomers |
| Input → output | MS/MS spectrum + known formula + up to 5 same-formula start structures (PubChem by MIST agreement, truth's InChIKey14 removed; or generator outputs) → ranked InChIKey14 list |

> **Encoder caveat (lit-denovo, 2026-11-19).** GEMS v1 (16 Oct 2026) uses the FRIGID-released
> `mist_msg.pt` / `mist_canopus.pt` (App. D.1). Those are FRIGID v2's checkpoints. Nine days later FRIGID v3
> (25 Oct 2026, App. B.2.3 "MIST in arXiv v2") retracted the MassSpecGym one and replaced both. For MassSpecGym, their ICEBERG augmentation molecules were
> chosen for close structural similarity to the test molecules. Rerun on the clean MIST 2M/4M-aug encoders,
> FRIGID falls from 25.03 to 14.16 (NPLIB1) and from 18.29 to 9.05 (MassSpecGym) top-1 (FRIGID v3 Table 12).
> GEMS uses the encoder for start selection, navigation and ranking alike. Its MassSpecGym 30.22 / 41.33 and
> the "beats every baseline" comparison against FRIGID-v2 numbers are therefore confounded by test-informed
> fingerprints. FRIGID v3 names only MassSpecGym as test-informed, but its NPLIB1 checkpoint was replaced too, so
> treat NPLIB1 as unverified as well. The *relative* findings (one-edit reach, the ranking loss and the oracle
> fingerprint gap) are measured inside one encoder and are less affected. They are also flattered, because a
> test-informed fingerprint makes the truth's neighbourhood look better than it would with a clean one.

## Claim in one paragraph

Retrieval and de novo candidates that miss the target are often a few bond edits from it. GEMS edits them with
formula- and valence-preserving "2-switch" bond edits. A frozen MIST encoder predicts a 4096-bit Morgan
fingerprint q once per spectrum. A Graphormer-style policy scores every valid edit of a candidate in one forward
pass, using cross-attention between the candidate's atoms and bonds and the fingerprint bits they generate
(supported, unsupported and missing bits). Multi-start beam search runs from 5 starts at width 16 and depth 3.
Candidates are ranked by Bernoulli log likelihood of their fingerprint under q plus a consensus term
16·log(1 + number of starts whose search reached the candidate). The truth's InChIKey14 is removed from the
PubChem starts, so every hit needs at least one edit. Under that protocol GEMS reports Hit@1/Hit@10 of
29.64/50.81 % on NPLIB1 and 30.22/41.33 % on MassSpecGym, above FRIGID (25.03/33.37 and 18.29/22.00). It takes
0.25 s per spectrum on an H100 plus 32 CPU cores, against 26.2 h for the authors' FRIGID run over NPLIB1. The
paper's own diagnostics say the gain is mostly reach from PubChem near-neighbours of the truth. Recovery is
51.6 % (NPLIB1) and 43.3 % (MassSpecGym) of queries at one edit from a start. The authors identify the
fingerprint, not the search, as the limit: exact-fingerprint ranking of the same pools takes Hit@1 to 56.7 / 45.1 %.

## Method

- **State.** Heavy atoms, an integer bond-order matrix and per-atom H counts; neutral, connected, no stereo.
- **Edits (Sec. 3.1, App. A.1).** Two 2-switch types. Each affected atom loses one bond unit and gains one, so
  the formula and every atom's total valence are invariant.
  - Type-A: remove one unit from heavy bonds (u,v) and (w,z), add (u,w) and (v,z), or the other pairing. Example:
    exchange the OH and NH2 attachment sites in one step.
  - Type-B: the same with one hydrogen endpoint. Remove u–H, lower v–w by one, add a u–v unit, put the H on w.
    Examples: keto–enol, ring formation, moving a substituent.
  - Valid products need bond orders ≤ 3, non-negative H counts and a connected graph. There are no chemistry
    filters such as forbidding O–O or N–N bonds or 3- and 4-rings.
  - Fan-out is O(E²) + O(nE). For a 32-heavy-atom molecule: 1,904 one-edit connectivities, and 1.72 M more at
    two edits (App. K.3).
  - Valence preservation means some same-formula isomers are mutually unreachable.
- **Policy (Sec. 4.2–4.3, App. C–D).**
  - 128 fingerprint tokens: 48 high-q bits missing from the candidate, 48 present bits with low q, 32 present
    bits with high q. Each token carries q, x, q(1−x), (1−q)x, qx, q−x and the Bernoulli entropy.
  - Present bits are linked to every radius-0/1/2 environment that generates them. Atom and directed-bond
    tokens cross-attend to fingerprint tokens with relation biases (centre, member, outside).
  - Each edit is scored from its atom and bond representations, averaged over equivalent endpoint orderings.
    A softmax runs over all valid edits. The policy is Markovian, with no depth index.
  - Width 256, 8 heads; 6 + 2 molecule layers, 2 fingerprint layers.
- **Training (Sec. 4.4, App. B, D).**
  - Loss: −log Σ p(a) over all edits that begin a shortest path to the target (multi-positive).
  - Pretraining uses PubChem isomer pairs 1–2 edits apart, with the exact target fingerprint as input (no
    spectra). 986.7 M mined pairs, 125 M sampled, 4 H100s. The checkpoint at 37.5 M examples was chosen.
  - Half the pretraining examples are contrast groups (one source, several targets), which forces use of the
    fingerprint.
  - Fine-tuning pairs benchmark training targets with same-formula PubChem sources 1–3 edits away, using MIST
    predicted fingerprints of the target's spectra. D3 sources are kept by MIST agreement. NPLIB1 has 314k
    observations, MassSpecGym 13.4 M.
  - Validation and test connectivities of both benchmarks, and intermediates passing through them, are removed
    from all PubChem pair mining.
- **Search (Sec. 4.5, App. E).** Algorithm 1: per start, a beam of B trajectories scored by cumulative policy
  log-probability. The top P actions per state are materialised and fingerprinted. Each start keeps a visited
  set. The pool is the starts plus every beam state at every depth: at most 245 states and 165 policy calls
  per query at K = 5, P = B = 16, D = 3.
- **Ranking (Sec. 4.6).** R(m) = s(m;q) + 16·log(1 + c(m)). s is Σ_i [x_i log q_i + (1−x_i) log(1−q_i)]. c is
  the number of distinct starts whose retained pool contains m. λ = 16 was chosen on MassSpecGym validation.
- **Initialization (Sec. 4.1).** All PubChem molecules with the query formula, ranked by s(m;q). Keep the best
  per InChIKey14, drop the truth's InChIKey14 and take the top 5. Generator pools (FRIGID, MS-GPT) can be used
  instead.
- **Encoders (App. D.1).** The FRIGID-released MIST encoders: `mist_canopus.pt` for NPLIB1 and `mist_msg.pt`
  for MassSpecGym (the vFRIGID lineage, i.e. the FRIGID-v2 checkpoints retracted in FRIGID v3; see the caveat above). Peak annotation and MIST use the true formula. The padding-mask bug is
  fixed for sodiated inference.

## Data

- **Benchmarks.**
  - NPLIB1 on the FRIGID split: 803 protonated test spectra.
  - MassSpecGym on the MCES split: all 17,556 test spectra, 14,066 [M+H]+ and 3,490 [M+Na]+. One policy serves
    both adducts.
  - Queries without starts count as misses: 17 on NPLIB1, 200 on MassSpecGym.
- **PubChem.** The seed library, and the pretraining corpus of isomer pairs.
- **Forbidden-source flags.**
  - MassSpecGym is filtered against NIST but includes GNPS-NIST14-MATCHES and HMDB-derived spectra (see
    [massspecgym](massspecgym.md)).
  - NPLIB1's provenance is disputed (cluster_denovo.md: possibly includes NIST20).
  - The vFRIGID MIST checkpoints are trained on those benchmarks.
  - The ICEBERG reranking checkpoints come from FRIGID. They follow the FOAM lineage of collision-energy labels
    imputed by a NIST-trained ICEBERG; see [foam](foam.md).
  - The method itself needs only PubChem structures plus spectra to fine-tune on, so a retrain on our allowed
    data is feasible.
- **Usable by us.** The idea and the supervision recipe. PubChem pretraining needs no spectra, so the 986 M
  pair mining is reproducible on PubChem/COCONUT/LOTUS isomer sets. No checkpoint has been released.

## Results

Table 1 (main text; Tables 3 and 4 in App. F.2 add more baselines). Formula known. Starts are up to 5
MIST-ranked PubChem isomers with the target's InChIKey14 removed. K = 5, P = B = 16, D = 3, λ = 16. Hit@k on the
first k ranked connectivities. Every test query counts. Baselines come from FRIGID Table 1 and Wild Table 9.
† marks the authors' same-split MS-GPT reproduction, with the masking bug corrected and the model retrained.
"Generator → GEMS" starts from MIST-selected generator outputs, which may contain the target.

| Method | NPLIB1 H@1 | NPLIB1 H@10 | Tani@10 | MSG H@1 | MSG H@10 | Tani@10 |
|---|---|---|---|---|---|---|
| DiffMS | 8.34 | 15.44 | 0.47 | 2.30 | 4.25 | 0.39 |
| FOAM (DiffMS + PubChem) | – | – | – | 1.50 | 10.28 | 0.53 |
| MIST + MolForge (corrected) | 2.24 | 5.11 | 0.47 | 10.73 | 14.48 | 0.41 |
| FRIGID-base | 19.80 | 24.41 | 0.61 | 16.09 | 18.19 | 0.46 |
| FRIGID | 25.03 | 33.37 | 0.64 | 18.29 | 22.00 | 0.47 |
| MS-GPT (published, Tables 3–4, context only) | 29.76 | 41.07 | 0.67 | 23.91 | 28.65 | 0.54 |
| MS-GPT† | 21.05 | 28.64 | 0.54 | 23.23 | 27.70 | 0.50 |
| MS-GPT† → GEMS | 26.28 | 42.22 | 0.60 | 25.56 | 34.07 | 0.52 |
| FRIGID-base → GEMS | 28.02 | 43.34 | 0.64 | – | – | – |
| GEMS (PubChem, starts Tani < 0.7) | 27.90 | 46.45 | 0.67 | 23.93 | 31.75 | 0.55 |
| GEMS (one-edit starts excluded, Tables 3–4) | 25.53 | 42.22 | 0.66 | 22.44 | 29.57 | 0.55 |
| GEMS | 29.64 | 50.81 | 0.71 | 30.22 | 41.33 | 0.61 |

Reach and its decomposition (App. I.2, Table 14). Share of queries whose pool holds the target, by depth, with
MIST guidance and up to 5 MIST-ranked starts:

| Dataset | Guidance | D1 | D2 | D3 | D5 | D10 |
|---|---|---|---|---|---|---|
| NPLIB1 | MIST | 51.56 | 56.66 | 57.78 | 58.78 | 59.90 |
| NPLIB1 | Exact FP (oracle) | 59.03 | 69.49 | 72.85 | 77.96 | 84.93 |
| MassSpecGym | MIST | 43.30 | 45.94 | 46.88 | 47.30 | 47.82 |
| MassSpecGym | Exact FP (oracle) | 48.18 | 53.86 | 56.07 | 58.40 | 65.03 |

- Hit@1 by depth (App. H.2): D1/D2/D3 = 27.02/29.39/29.64 on NPLIB1 and 30.09/30.43/30.22 on MassSpecGym.
  Almost all of the headline is reached at **one edit**. On MassSpecGym, depth 2–3 adds nothing to Hit@1.
- From D3 to D5, MassSpecGym reach rises 46.88 → 47.30 while Hit@1 falls 30.22 → 29.88 (App. I.2). Extra
  candidates add decoys about as fast as hits.

Fingerprint interventions (App. J.1, Table 15; same starts and checkpoint, K = 5, P = B = 16, D = 3):

| Navigation | Ranking | λ | NPLIB1 H@1 | H@10 | Reach | MSG H@1 | H@10 | Reach |
|---|---|---|---|---|---|---|---|---|
| MIST | MIST | 0 | 28.02 | 50.56 | 57.78 | 29.47 | 40.94 | 46.88 |
| MIST | MIST | 16 | 29.64 | 50.81 | 57.78 | 30.22 | 41.33 | 46.88 |
| MIST | Exact FP | 16 | 56.66 | 57.53 | 57.78 | 45.12 | 46.79 | 46.88 |
| Exact FP | MIST | 16 | 33.25 | 61.89 | 72.85 | 33.82 | 49.74 | 56.07 |
| Exact FP | Exact FP | 16 | 68.99 | 72.73 | 72.85 | 53.09 | 55.94 | 56.07 |

- **Ranking.** With MIST ranking, only 51 % (NPLIB1) and 64 % (MassSpecGym) of reached targets come out first.
  An exact-fingerprint ranker puts nearly all of them first: the exact 4096-bit Morgan fingerprint
  distinguishes almost every isomer in these pools.
- **Navigation.** Better navigation raises reach by 9–15 points but Hit@1 by only 3.6 points, because the
  ranker cannot place what navigation newly finds.
- **Reranking.** Adding an ICEBERG spectral score to the top 10 gives +2.24 [0.62, 3.96] Hit@1 on NPLIB1 and
  +1.38 [0.40, 2.80] on MassSpecGym (Table 16).

Start sensitivity (App. H.2, Table 8; up to 5 MIST-ranked starts after the exclusion, P = B = 16, D = 3):

| Starts removed | NPLIB1 H@1 | H@10 | Reach | MSG H@1 | H@10 | Reach |
|---|---|---|---|---|---|---|
| Target only (reported) | 29.64 | 50.81 | 57.78 | 30.22 | 41.33 | 46.88 |
| Tanimoto ≥ 0.9 | 29.39 | 50.44 | 57.04 | 29.94 | 40.62 | 46.07 |
| Tanimoto ≥ 0.8 | 29.27 | 49.07 | 55.79 | 28.49 | 38.29 | 42.61 |
| Tanimoto ≥ 0.7 | 27.90 | 46.45 | 52.18 | 23.93 | 31.75 | 34.64 |
| Tanimoto ≥ 0.6 | 25.16 | 42.84 | 47.95 | – | – | – |
| Tanimoto ≥ 0.5 | 21.92 | 36.36 | 40.10 | – | – | – |
| One edit from target | 25.53 | 42.22 | 46.58 | 22.44 | 29.57 | 32.03 |

- At a Tanimoto cut of 0.5, NPLIB1 Hit@1 by depth is 9.34 (D1), 19.05 (D2) and 21.92 (D3). Depth matters only
  when close starts are removed.
- Raising starts from 5 to 20 adds 0.75 Hit@1 unfiltered and 2.12 at the 0.5 cut, with reach +8–9 points.

Start sets and depth (App. H.1, Table 7; NPLIB1; MIST navigation and ranking; the exact-fingerprint column is
an oracle):

| Initialization | D | H@1 | H@10 | Reach | Exact-FP H@1 | Exact-FP reach |
|---|---|---|---|---|---|---|
| Full-catalogue MIST, up to 5 | 3 | 29.64 | 50.81 | 57.78 | 68.99 | 72.85 |
| | 10 | 29.64 | 50.81 | 59.90 | 79.45 | 84.93 |
| Sampled-250 MIST, up to 5 | 3 | 26.15 | 43.46 | 50.44 | 61.15 | 64.51 |
| Random, up to 5 | 3 | 11.83 | 18.93 | 22.17 | 29.76 | 32.63 |
| | 10 | 22.29 | 35.24 | 40.85 | 68.62 | 72.60 |
| Random, up to 100 | 3 | 25.53 | 43.96 | 57.66 | 66.63 | 69.74 |
| | 10 | 28.89 | 49.07 | 66.00 | 85.43 | 89.91 |

- With an exact fingerprint, 100 random same-formula PubChem starts reach 89.9 % of targets in 10 edits, and
  85.4 % are ranked first.
- Under MIST, deeper search keeps raising reach (66.0 %) but not Hit@1 (28.9 %).

Learned versus brute-force search (App. G.2, Table 6). E&S, which builds every one-edit product and keeps the
top B by fingerprint likelihood, already beats every published baseline:
- NPLIB1: E&S at B = 4 gets 26.03/49.07, reach 54.17, in 2,525 s. GEMS at P = B = 16 gets 29.64/50.81, reach
  57.78, in 200 s.
- MassSpecGym: E&S at B = 4 gets 28.16/39.05, reach 44.24. GEMS gets 30.22/41.33, reach 46.88, and is 21× faster.
- A random-weight policy gives 4.61 ± 2.90 NPLIB1 Hit@1.

Policy training (Table 5, NPLIB1 H@1 / H@10 / reach):

| Policy | H@1 | H@10 | Reach |
|---|---|---|---|
| RL from scratch (REINFORCE, exact-FP reward) | 24.78 | 42.59 | 47.20 |
| Supervised from scratch | 28.02 | 47.45 | 52.80 |
| PubChem pretraining only, no spectra | 28.89 | 46.82 | 50.06 |
| Pretrained + fine-tuned | 29.64 | 50.81 | 57.78 |

Generator starts (App. H.3, Tables 9–11):
- At least one of the 5 selected FRIGID-base starts lies within D edits of the target for 23.91 % (D0),
  39.73 % (D1), ≥ 52.30 % (D2) and ≥ 60.27 % (D3) of NPLIB1 queries.
- GEMS from the FRIGID-base pool reaches 28.02/43.34 (reach 46.20). The authors' FRIGID run with 24 ICEBERG
  rounds reaches 24.03/33.13. The same pool under exact-fingerprint guidance gives 57.91 H@1.
- MassSpecGym from FRIGID-base: 11.60 → 18.12 H@1. From MS-GPT†: 23.23 → 25.56.

Runtime (App. K): NPLIB1 end to end 200 s (0.249 s/spectrum), MassSpecGym 0.233 s/spectrum, each on one H100 +
32 cores. ICEBERG top-10 reranking adds 17 GPU-min (NPLIB1) and 79 GPU-min (MassSpecGym).

## Limitations and caveats

- **The truth's dense neighbourhood is left in the seed library.** The protocol removes only the truth's
  InChIKey14 from PubChem. NPLIB1 and MassSpecGym truths are registered, well-studied compounds whose positional
  isomers, tautomers and series members sit in PubChem. Over half of NPLIB1 queries and 43 % of MassSpecGym
  queries have a PubChem isomer **one** valid edit from the truth. GEMS's D1 Hit@1 (27.0 / 30.1) is almost its
  whole result.
  - This is "retrieve-then-move-one-bond around a catalogued compound". It is not evidence about structures
    whose neighbourhood is uncatalogued.
  - The Tanimoto-0.7 and one-edit-excluded rows bound the effect: MassSpecGym Hit@1 falls to 23.9 and 22.4.
  - Removing a whole series (all PubChem structures within MCES k or sharing the scaffold) is not tested.
- **The formula is the truth's.** It is used for seeds, peak annotation and MIST.
- **Encoders are trained on the benchmark train split.** These are the FRIGID MIST checkpoints. MassSpecGym's
  MCES split keeps train and test structures apart. NPLIB1 is in-distribution.
- **Metric conventions.** InChIKey14 with stereo removed; FRIGID's canonicaliser for MCES and Tanimoto.
- **MS-GPT comparison.** The authors' reproduction (23.23 on MassSpecGym) closely matches the published 23.91,
  but on NPLIB1 it gives 21.05 against the published 29.76. They note the published NPLIB1 used a different split
  and that MS-GPT's released code carries the batched-MIST padding bug, whose effect is unmeasured.
- **Variance.** Single training seed. Hyperparameters (λ, checkpoint) were chosen on validation.
- **Cost accounting.** Runtimes use 32 CPU cores plus an H100. The 26.2 h FRIGID figure is the authors' own run,
  including 24 ICEBERG rounds.
- **Representation limits.** Valence-preserving edits cannot connect every pair of same-formula isomers, and
  tautomers stay distinct in search keys.
- **Code is unreleased.**

## Relevance to CASMI

- **Hardest honest split.**
  - The hardest split reported is MassSpecGym MCES with every start one edit from the truth removed: 22.44 /
    29.57 Hit@1 / Hit@10.
  - With starts at Tanimoto ≥ 0.7 removed: 23.93 / 31.75.
  - Unfiltered: 30.22 / 41.33. Every row assumes the true formula and a full PubChem formula bucket minus the
    truth.
  - None of these holds out the truth's series from the seed library, so none matches our "absent from every
    DB" bucket.
- **Leakage and oracle use.**
  - No truth in the starts. The true formula is used throughout.
  - The vFRIGID MIST checkpoints are not the greyed-out DiffMS one, but they are the FRIGID-v2 checkpoints that
    FRIGID v3 retracted as test-informed (MassSpecGym augmentation pool chosen near test structures). This is the
    main leakage, and the paper predates the retraction.
  - PubChem pretraining excludes test connectivities, but not their analogs, which stay as pretraining pairs.
    This is the Wild Sec. 4.1 pretraining-analog issue, unquantified here.
  - The main protocol artefact is seed-library density around catalogued truths, as above.
- **Could it address our losses?**
  - **Never-listed .30.** toy-unlisted puts (b) "absent but edit-reachable" at .13–.21 and (c) "novel" at
    .09–.17.
    - GEMS is a better-built version of our holder/isomer editing: one policy call scores all edits; the
      supervision is multi-positive shortest paths; ranking adds multi-start consensus.
    - Its benchmark reach (43–52 % at one edit) reflects PubChem's density around famous compounds.
    - Our measured equivalents are much lower: toy-holders found a one-exchange holder at hit@1 .12 / @10 .34;
      toy-synth's round-1 reach from A's top 8 is .158. GEMS's D1 reach should not be expected to transfer.
  - **Reach versus verification.** The paper is a direct analogue of toy-synth.
    - In both, an exact verifier converts reach into rank-1 almost perfectly: GEMS 56.66 / 57.78 on NPLIB1;
      toy-synth found-first .81 and RR-if-found .917.
    - In both, the learned verifier halves it: GEMS 29.64 of 57.78 reached; toy-synth RR .388 → .153 with the
      cross verifier.
    - Exact guidance also buys reach that predicted guidance cannot: NPLIB1 72.9 → 84.9 % from D3 to D10 with
      the exact fingerprint, against 57.8 → 59.9 % with MIST. toy-synth: verifier reach .45 against the
      Tanimoto beam's .483.
    - So GEMS agrees that both losses are real. On benchmark data where seeds are dense, verification (ranking)
      is the larger loss. In our sparse-seed setting toy-synth found reach larger.
  - **Near isomers.**
    - GEMS's exact-fingerprint oracle separates isomers that are spectrally confusable. That is a structure
      oracle, not a spectral ceiling, so it does not bound what a spectrum-side verifier can reach.
    - On real spectra, GEMS's ranker is MIST, which loses about half the reached truths to the near isomers
      the search itself produced.
    - D3 → D5 lowers MassSpecGym Hit@1: decoys accumulate as in FOAM.
- **Move set compared with ours and FOAM's.**
  - `casmi.generate.isomers` (`move:any`, `rewire:ring`, `shift:CC`) is a chemistry-filtered subset of Type-B
    2-switches: break a–b, form a–c, move c's H to b. `move:oxo` is a multi-unit move.
  - GEMS adds Type-A (two heavy bonds swapped at once, e.g. an OH/NH2 site exchange in one step) and an
    unfiltered Type-B, which allows heteroatom–heteroatom bonds and small rings.
  - So GEMS's one-edit neighbourhood is larger than ours, and some of our two-edit exchanges are its one-edit.
  - FOAM's 7 mutation operators plus subformula crossover are not restricted to valence-preserving single
    swaps. They reach further per step, with no learned proposal.
  - GEMS's useful finding for move-set design: brute-force one-edit enumeration with a fingerprint score (E&S)
    already beats every generator. The learned policy adds +3.6 H@1 and 12–21× speed at matched or better reach.
- **What to adopt.**
  1. Shortest-path multi-positive supervision on structure pairs only, as a cheap proposal model for any
     editor. It needs no spectra and can be mined from our structure store.
  2. Multi-start consensus as a ranking feature: +1.6 / +0.8 H@1.
  3. Measuring reach and rank-given-reach separately, with an exact-structure oracle, as toy-synth does.
- **What it predicts for us.**
  - Editing from our top candidates should gain mostly where a catalogued near neighbour exists (our C3
    "absent" truths with close relatives).
  - Its value on truly novel truths is bounded by holder reach, which we measured as low.
  - The verifier, not the editor, decides how much of the reach becomes MRR.
