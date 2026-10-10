# Literature: index and synthesis

Reviewed 2026-10-09. These are agent-friendly notes on the published work behind each part of our pipeline.
Each paper has a note `<slug>.md` that follows [TEMPLATE.md](TEMPLATE.md): claim, method, data (with
forbidden sources flagged), results copied with their table or section, caveats, and relevance to CASMI.
The fetched text is in `full/<slug>.md` (converted HTML or PDF, references removed; each file's first line
states its provenance). The cluster pages compare papers; this page answers our own questions. Numbers are
quoted from the notes; the load-bearing ones were re-checked against `full/`.

## Cluster pages

- [cluster_inverse.md](cluster_inverse.md): spectrum-to-fingerprint/embedding retrieval, MassSpecGym and
  its audit, spectral pretraining, SIRIUS/CSI:FingerID, and the CASMI contest record.
- [cluster_forward.md](cluster_forward.md): structure-to-spectrum models used to rank candidates.
- [cluster_denovo.md](cluster_denovo.md): de novo generation, conditioning (formula, scaffold, seeds),
  and generation used for local search.

## Index

| Area | Notes |
|---|---|
| Benchmarks and audits | [massspecgym](massspecgym.md), [massspecgym-leaderboard](massspecgym-leaderboard.md), [massspecgym-wild](massspecgym-wild.md), [spurious-evals](spurious-evals.md), [casmi-challenges](casmi-challenges.md), [formula-structure-comparison](formula-structure-comparison.md), [denovo-review-2026](denovo-review-2026.md) |
| Inverse / retrieval | [mist](mist.md), [mist-cf](mist-cf.md), [sirius-csifingerid-cosmic](sirius-csifingerid-cosmic.md), [jestr](jestr.md), [mvp](mvp.md), [flare](flare.md), [retrieval-loss-tradeoff](retrieval-loss-tradeoff.md), [dreams](dreams.md), [specbridge](specbridge.md) (withdrawn), [genret](genret.md) |
| Forward | [glacier](glacier.md), [iceberg](iceberg.md), [iceberg2](iceberg2.md), [scarf](scarf.md), [fragnnet](fragnnet.md), [marason](marason.md), [fiora](fiora.md), [sparc](sparc.md), [molspecflow](molspecflow.md), [esp](esp.md), [cfm-id-4](cfm-id-4.md), [massformer](massformer.md), [3dmolms](3dmolms.md), [graff-ms](graff-ms.md) |
| De novo: fingerprint / spectrum to structure | [frigid](frigid.md), [ms-gpt](ms-gpt.md), [diffms](diffms.md), [linegraph-diffusion](linegraph-diffusion.md), [core-gen](core-gen.md), [mbgen](mbgen.md), [flowms](flowms.md), [msflow](msflow.md) (withdrawn), [ms-bart](ms-bart.md), [mist-molforge](mist-molforge.md), [marlin](marlin.md), [testtime-tuning](testtime-tuning.md), [msnovelist](msnovelist.md), [spec2mol](spec2mol.md), [massgenie](massgenie.md), [ms2mol](ms2mol.md) |
| De novo: scaffold, seed or reference conditioned | [madgen](madgen.md), [msanchor](msanchor.md), [foam](foam.md), [sitgen](sitgen.md), [metgenx](metgenx.md), [omg](omg.md), [msgo](msgo.md), [diffnovo](diffnovo.md) (paywalled; no numbers) |
| Structure priors from chemical language models | [deepmet](deepmet.md), [nps-skinnider](nps-skinnider.md) |

## Cross-cutting facts

- **The benchmark numbers are fragile.** The MassSpecGym audit ([massspecgym-wild](massspecgym-wild.md))
  found evaluation problems in at least 17 of the 26 papers it checked: SMILES-canonicalisation shortcuts,
  a batched-MIST padding bug, an unreproducible MIST checkpoint, pretraining-analog leakage, and the true
  formula leaking into the mass track. Use its corrected tables and treat unaudited claims as unverified.
- **A popularity prior alone is competitive.** PubChem's default order, which ignores the spectrum, gets
  49.98 % HR@1 on the MassSpecGym formula track. Only MIST vFRIGID (53.76) beats it at HR@1. In CASMI 2016,
  the ChemSpider reference count alone got 143 top-1, against the category winner's 146. Our C2 reliance on
  popularity is the same effect, and the literature treats it as real signal for library-like truths.
- **MassSpecGym is not usable under AGENTS.md as distributed.** No NIST spectra are included, but NIST20/23
  filtered it, `GNPS-NIST14-MATCHES.mgf` and `HMDB.mgf` are among its inputs, and the TSV has no source
  column to drop them ([massspecgym](massspecgym.md)). Training or validating on it is the user's decision.
  The same applies to nearly every released checkpoint: most are NIST-trained or pretrained on corpora that
  include HMDB (UniChem, the DiffMS 2.8M set, SAFE-GPT). Anything we adopt has to be retrained on allowed data.
- **Forward-model numbers live on a subset.** GLACIER's 49.88 % (same-formula, ≤256 candidates) is on the
  MassSpecGym simulation subset: [M+H]+ with collision energy. The data-safe ICEBERG on the full test,
  formula known, gets 36.18 %. Do not compare these with each other or with the inverse leaderboard.

## Answers to our three questions

### 1. If local search around our top candidates were perfect, what would we score?

"Perfect search" means the truth is always proposed whenever it lies near our top candidates. Our current
scorer then still has to rank it among the search's own products. Our numbers (W1, posterior loss budget in
[ABLATIONS.md](../../ABLATIONS.md)): truth absent from the pool costs 0.036 in C3; the novel bucket Z holds
0.296 of the weight and is not identified separately from C3 (posterior correlation −0.91). Within-formula
isomer RR is 0.85 / 0.71 / 0.36 for C1 / C2 / C3.

- **Literature on encounter vs rank.**
  - FOAM, a formula-preserving GA around PubChem seeds with ICEBERG as the oracle (NIST'20), generates the
    truth in 68.1 % of searches. Only 11 % end top-1 and 31 % top-10. Searches find decoys that outscore the
    truth 95.2 % of the time, and top-1 similarity peaks at generation 2–3, then decays as decoys accumulate.
  - On MassSpecGym, FOAM raises top-10 from 4.25 % to 10.28 % but lowers top-1 from 2.30 % to 1.50 %.
  - Seed distance decides success: top-10 is 31.5 % when the nearest seed has Tanimoto 0.4–0.6 to the truth,
    against 8.1 % at 0.2–0.4. For the pub C3 truths missing from our pool, the median Tanimoto to the nearest of W1's top 20 is 0.64 (ABLATIONS.md, "Repair reach").
  - FRIGID's forward-guided remasking beats compute-matched random remasking by 3.5 points top-1 on NPLIB1
    (25.03 vs 21.54, Table 5): directed search is worth something, but only a few points.
- **Estimate.**
  - C3-absent: 0.036 × about 0.36 (our C3 isomer RR) ≈ +0.013.
  - Z: 0.296 × encounter about 0.5 × RR 0.25–0.36 ≈ +0.04 to +0.05, if Z truths sit near our candidates as
    C3 truths do.
  - Decoys: subtract a loss from those decoys. Every generated near-isomer is a new competitor for the truths
    we already rank first (C1/C2), which is FOAM's top-1 drop.
  - **Net: roughly +0.01 to +0.06 over 0.484, i.e. about 0.50 to 0.54.** The spread is the unknown size of Z.
  - The literature agrees with our own diagnosis: proposal is not the limit, the scorer's isomer
    discrimination is. Search quality scales with the oracle (FOAM: top-10 reaches 53.4 % when the forward
    model's similarity for the truth is ≥ 0.8).

### 2. How good is de novo generation, and can we do better under our constraints?

- **State of the art (formula known).**
  - MassSpecGym's MCES split: FRIGID 18.29 % / 22.00 % top-1/top-10 is the best audited number. MS-GPT
    (23.91 %) and DualLGD (23.89 %) claim more but are unreproduced, and DualLGD uses the flagged DiffMS
    encoder.
  - NPLIB1, closer to our natural products and in-distribution: FRIGID 25.03 / 33.37, MS-GPT 29.76 / 41.07.
  - Retrieval on the same benchmark is far ahead: 53.76 % HR@1. De novo matters only for truths absent from
    every database.
- **What limits it.**
  - Fingerprint quality: FRIGID top-1 is 60 % when the predicted fingerprint has Tanimoto ≥ 0.75 to the
    truth and 0–6 % below 0.5.
  - Distance from training chemistry: CoRe-Gen drops to 2.3 % when the truth's nearest training molecule is
    below Tanimoto 0.4.
  - Ranking the samples, again: MSNovelist's rescoring adds 6 points over its own sampler's ranking.
- **Where our constraints help.** They are stronger conditioning than any benchmark gives:
  - a known formula (98–100 % top-1);
  - one instrument;
  - 2.18M spectra, about 10× MassSpecGym's training set;
  - most importantly, retrieved candidates that usually share the truth's scaffold.
  The literature says conditioning dominates architecture:
  - an oracle scaffold multiplies MADGEN's top-1 8–10× (MassSpecGym 1.31 → 10.5 %, CANOPUS 2.10 → 18.7 %,
    NIST23 4.6 → 49.0 %);
  - MetGenX, generating from retrieved templates with mean best-template Tanimoto 0.65 (0.64 for our missing pub C3 truths), reaches
    21.7 % top-1 database-free on NIST20;
  - a chemical-language-model structure prior multiplied by a spectrum score beats either alone
    (DarkNPS: 51 % vs 38 % prior-only vs 1 % spectrum-only).
  **So yes, a seed- or scaffold-conditioned generator should do much better than the unconditioned SOTA
  on our problem.** Its yield is still capped by question 1: whatever it proposes, our scorer must rank.
- **Cost and data.** No usable checkpoint exists (HMDB or NIST in every corpus), so we would train our own
  decoder on PubChem/COCONUT/LOTUS. Published speeds are 1–7 s per spectrum on RTX 6000-class GPUs for 100
  samples. No T4 timings are reported.

### 3. What does our spectrum scorer need?

Ordered by evidence strength and cost. Items marked "tested" have a result in ABLATIONS.md.

1. **Scoring rule, before any retraining.**
   - Our `fwd_ll` is a sqrt-intensity-weighted peak density
     ([data_model.md](../data_model.md#5-forward-model-can-this-structure-produce-these-peaks)): it rewards
     predicted ions at observed peaks. Predicted ions that are absent from the observed spectrum cost it
     only through normalisation.
   - In the literature, the scoring rule alone moves retrieval a lot. FraGNNet's top-1 goes 25.4 (cosine) →
     35.7 (sqrt cosine) → 36.0 (own loss) with the same model (Table 9). ICEBERG's entropy-loss switch is its
     largest single gain (0.214 → 0.288). FRIGID localises errors with exactly the "hallucinated peak"
     signal: predicted fragments with no observed peak.
   - **Cheap test:** from fwd-v2's existing predictions, compute an entropy similarity and a predicted-but-
     unobserved mass feature per candidate. Add them to stage 2 and measure the same-formula isomer RR. No
     training is needed.
2. **Charge-retention vs charge-migration split of ion items**, keeping the ±3 H window. It is the one
   ion-state change with a measured retrieval gain (+2.8 points top-1, ICEBERG 2025 ablation). Widening the H
   window or fragment depth has no supporting evidence (FraGNNet depth 4 ≈ depth 3), and our own vocabulary
   extensions hurt.
3. **Ranking-aware training against our own near-isomers** (tested in part). GLACIER/ICEBERG contrastive
   fine-tuning gains +13.5 points on NIST but only +1.4 on the MassSpecGym formula track. Our
   "joint-rank-mined" head tied fwd-v2, with likelihood and ranking gradients opposed on a shared head. The
   untested variant matches our failure mode: soft-rank or hinge fine-tuning against edit-generated decoys,
   keeping the likelihood term. Negatives drawn from the inference distribution beat PubChem hard negatives
   even at n = 1024 (retrieval-loss-tradeoff Table 5).
4. **Fragment-set attention in the forward model.** GLACIER's +4.1 over ICEBERG 2.0 probably comes partly
   from attention across fragments, which our per-formula pooling lacks. No isolated ablation exists.
5. **Structure prior for candidates without popularity.** Generated and obscure candidates have no
   popularity signal. A CLM likelihood trained on COCONUT/LOTUS/PubChem is the published fix for exactly
   that (DarkNPS, DeepMet). It is a cheap stage-2 feature that matters most for Z/C3, where our popularity
   features are silent.
6. **Inverse model.**
   - Forward-simulated augmentation is the largest lever in the literature (MIST 9.57 → 53.76 HR@1), but it
     came from a 194k-spectrum base. We tested it at 2.18M real spectra: np +0.011, under the gate.
   - Consensus spectra per query (MVP, +2.9 HR@1).
   - Decoys drawn from stage-1 output.
   - A peak-atom MaxSim feature from the cross head (FLARE).
7. **Select checkpoints on ranking, never on likelihood.** GLACIER and ICEBERG fine-tuning improves ranking
   while lowering spectral similarity, and our dropout run had better likelihood but worse ranking.

**Benchmarking our scorer externally** needs MassSpecGym, which is blocked by the data rule above. Without
it, we cannot say how fwd-v2 compares with GLACIER or ICEBERG. Our same-formula shortlist statistics are a
different setting.
