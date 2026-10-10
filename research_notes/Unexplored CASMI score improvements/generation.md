# Unexplored candidate generation: spectrum-guided structural search

## Which generation approaches are genuinely absent from the documented work?

### Takeaway
The strongest absent approach is formula-constrained, spectrum-scored graph search that changes the molecular skeleton, not another fixed menu of analog edits. A more ambitious related extension uses predicted-but-unobserved fragments to identify and selectively repair the wrong subgraph. These are related options, not independent uplift sources that should be added together.

### Cited Findings
- The actual generator receives masses, ppm, workers, and optional evaluation truth, with no spectral input. It finds NP seeds at query mass minus an edit mass, applies each edit independently, and keeps products. [pipeline.py:69](/home/marvin/Documents/repositories/casmi/src/casmi/generate/pipeline.py:69), [pipeline.py:133](/home/marvin/Documents/repositories/casmi/src/casmi/generate/pipeline.py:133).
- Seed retrieval explicitly requires COCONUT or LOTUS membership. It cannot start from arbitrary same-formula PubChem candidates. [pipeline.py:85](/home/marvin/Documents/repositories/casmi/src/casmi/generate/pipeline.py:85).
- Current operators attach/detach fixed groups, alter oxidation states, and move six groups; there are no skeletal ring-closure, ring-fusion, heteroatom relocation, or crossover operators. [edits.py:204](/home/marvin/Documents/repositories/casmi/src/casmi/generate/edits.py:204).
- The documented generation plan is analog-driven positional-isomer and two-step edits. [ABLATIONS.md:733](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:733). Positional edits already exist in implementation despite that plan's older phrasing.
- A generic learned generator was considered explicitly; DiffMS and scaffold-conditioned MADGEN were also catalogued. Those are excluded from the novel shortlist. [DESIGN.md:36](/home/marvin/Documents/repositories/casmi/docs/history/design-before-2026-10-09.md:40), [external_data_sources.md:255](/home/marvin/Documents/repositories/casmi/docs/history/external_data_sources.md:255).
- No implementation or documented consideration of FOAM, genetic/evolutionary search, score-directed graph search, crossover, BRICS recombination, or spectrum-inconsistent-subgraph repair was found in repository Markdown or Python searches. This establishes absence of recorded evidence, not absence of private consideration. [generation implementation](/home/marvin/Documents/repositories/casmi/src/casmi/generate/pipeline.py:1), [documented plans](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:729).

### Inferences
- Best opportunity: replace the separation between generation and scoring with an iterative loop. Existing scoring improvements cannot recover a truth that generation never proposes.
- Generic diffusion generation does not meet the user's strict novelty criterion. Formula-preserving graph optimization and error-directed repair are materially more specific strategies than the generic generator already named.

### Gaps
- No verified history search of every prior branch or abandoned unpublished discussion; novelty claims apply to current source and recorded repository documentation.

## What are the strongest concrete proposals and their evidence?

### Takeaway
Prioritize graph evolutionary search using our current scorers. Fragment-directed subgraph repair is a higher-cost extension with stronger localization but requires a repair proposal model or carefully designed replacement library.

### Cited Findings
- FOAM searches molecular graphs under a fixed formula, ranks proposals with a forward spectral simulator, and accepts seeds from libraries or other generators. Its operators include ring creation/deletion, bond-order compensation, relocating heteroatoms in rings, ring fusion, and formula-matched fragment crossover. [FOAM paper](https://arxiv.org/html/2602.07709v1), [author implementation](https://github.com/coleygroup/foam).
- The FOAM MassSpecGym experiment excludes the true structure from PubChem seeds, retains any correct DiffMS proposal, and allows 1,500 simulator calls per spectrum. This supports the paradigm's relevance to absent structures, but the DiffMS seed dependency prevents treating the experiment as a clean forecast for our generator. The paper also has a separate prohibited-data benchmark; use neither its data nor weights. [FOAM methods](https://arxiv.org/html/2602.07709v1).
- FRIGID uses a forward model's peak-to-atom attribution to locate spectrum-inconsistent fragments, selectively remasks those regions, and generates repairs. This is a correction loop rather than more unconditional samples. [FRIGID paper](https://arxiv.org/html/2604.16648v1), [author implementation](https://github.com/coleygroup/FRIGID).
- Current evidence supplies matched-fragment atom sets and complementary atom states; current forward modeling also enumerates molecule-derived fragment hypotheses. These give a starting point for attribution, although neither implements generative feedback. [ABLATIONS.md:340](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:340), [DESIGN.md:27](/home/marvin/Documents/repositories/casmi/docs/history/design-before-2026-10-09.md:31).

### Inferences
1. **Formula-constrained evolutionary skeleton search.** Start from a diverse set of high-scoring same-formula PubChem/NP/generated candidates, not NP membership alone. Mutate connectivity and ring topology while preserving atom counts, valence, and overall hydrogen count; exchange formula-compatible pieces between candidates. Score offspring first with cheap retrieval/fragment evidence, then the cross head or forward model. Maintain diversity across skeletons so search does not collapse onto one scorer exploit. Cache atom/fragment representations and deduplicate by official metric key. A candidate with the right composition and broad scaffold but a wrong ring closure, nitrogen position, fusion, or linker can evolve toward a structure our substitution-only generator cannot reach. Main target is C3, with possible improvements on existing C2 candidates from better search shortlists. It needs no new pretrained model to prototype and can use only our competition-trained scorer and allowed structure database.
2. **Forward-error-directed subgraph repair.** Freeze strongly supported regions of a high-scoring candidate and replace unsupported regions. A particularly useful signal is a candidate predicting intense fragments never observed across the available spectra, alongside unexplained observed fragments. A from-scratch repair model could learn masked-subgraph completion from PubChem/COCONUT/LOTUS structures; conditioning combines supported fragment embeddings, the residual formula, and unexplained peaks. A simpler first test replaces the unsupported subgraph with formula-compatible fragments mined from allowed structures. This differs from ModiFinder-style locating modifications using a known analog's aligned peaks: it uses the candidate's own forward-model residuals and does not need a close analog. It targets C3 and wrong skeletal connectivity. It overlaps with proposal 1; compare as alternative search policies rather than assume additive gains.
- Fragment repair is mechanistically attractive because most of a nearly correct molecule may already be supported; global random graph mutations waste that evidence.
- Use our trained models; released FOAM/FRIGID/MIST/ICEBERG assets require provenance verification and cannot be assumed allowed. DiffMS's released decoder has explicitly recorded HMDB pretraining, so it is unusable here. No prohibited data or models were loaded for this research.

### Gaps
- No CASMI-specific quantitative gain estimate is warranted. The original fragmentation gain is +0.0177 validation sum MRR, not a measured leaderboard delta. [ABLATIONS.md:373](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:373).
- I predict graph search has a plausible ceiling larger than fragmentation because it can turn currently zero-score absent truths into candidates, but success probability is uncertain. Existing scorer generalization outside database chemistry and useful graph-search gradients have not been measured.
- FRIGID's novel repair principle is stronger evidence than a blanket recommendation to adopt its architecture. Clean retraining, required GPU-hours, and repair quality on obscure natural products remain unknown.

## How should we validate these ideas and contain their failure modes?

### Takeaway
Separate new truth recall from ranking among found truths. Start with a fixed-budget graph-search experiment on currently missed C3 structures; a scorer improving its own optimum is not sufficient evidence.

### Cited Findings
- Calibrated leaderboard composition assigns roughly 0.35–0.5 to structures current systems never find. This is inferred from observed submissions, not proof that every one is generatable. [ABLATIONS.md:97](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:97).
- C3 recall in the public-spectrum pool declines substantially for remote relatives; nearest-seed 0.5–0.6 has recall 0.31, compared with 0.86 at similarity at least 0.9. [DESIGN.md:109](/home/marvin/Documents/repositories/casmi/docs/history/design-before-2026-10-09.md:113).
- Held-out derivative seeds and alternate tautomer identities were removed because they recreate known truths through routes genuinely novel molecules would not have. New fragment libraries and search initialization must respect these exclusions. [ABLATIONS.md:233](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:233), [pipeline.py:105](/home/marvin/Documents/repositories/casmi/src/casmi/generate/pipeline.py:105).
- Pipeline comparisons require paired bootstrap and leaderboard-composition uncertainty, with changes under about 0.03 calibrated difference treated cautiously. [ABLATIONS.md:103](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:103), [ABLATIONS.md:301](/home/marvin/Documents/repositories/casmi/ABLATIONS.md:301).

### Inferences
- First experiment: fixed allowed seeds and a fixed scorer-evaluation budget; compare existing edits, planned two-step edits, and formula-constrained graph search. Report added metric-key recall, oracle MRR@25, actual merged-pool MRR@25, per-pool/class changes, and novelty bands below 0.6, 0.6–0.7, and 0.7–0.8. Use scaffold-held-out and non-NP stress cells, and exclude truths, derivatives, and metric-equivalent forms from seeds/replacement libraries where required by the simulation.
- Include C1/C2 queries to detect harm from plausible new decoys displacing correct known structures. Retrain the ranker on search-produced negatives; otherwise the comparison is not a valid production estimate.
- Validate search with an independent score: e.g., search using inverse+fragment evidence, assess final ranking using forward+ranker and exact structural identity. Search using the same scorer for discovery and evaluation can manufacture confident incorrect molecules.
- Preserve candidate diversity and broad source coverage; strict natural-product plausibility filters could suppress real non-NP truths. Formula uncertainty requires multiple plausible formulas, not an oracle formula unavailable at test time.
- Runtime is likely thousands of new score calls per query, multiplied by spectra count. Batch score calls, use deterministic caps, and spend larger search budgets on queries with low calibrated candidate confidence. First show a useful recall-vs-compute curve before building large-scale repair training.
- Main failures: scorer exploitation, enormous formula-isomer spaces, wrong initial formula, search trapping, chemically valid but implausible skeletons, fragment ambiguity, false absence penalties from instrument/adduct shifts, and sparse spectra with inadequate structural evidence.

### Gaps
- No experiment was run. Clean score uplift, runtime on T4, and scaffold leakage resistance must be demonstrated before adoption.
