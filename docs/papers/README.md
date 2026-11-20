# Literature: index and synthesis

Reviewed 2026-10-09; forward/inverse/data rows updated 2026-11-19. The critique of our own scorers against this
literature, with ranked replacements, is [critique-2026-11.md](critique-2026-11.md). A whole-codebase read of ms-pred (ICEBERG, GLACIER, MARASON, SCARF) at e2fc3a9, compared with F / fwd-v2 / c2 / W1, is [ms-pred-code-2026-11.md](ms-pred-code-2026-11.md). These are agent-friendly notes on the published work behind each part of our pipeline.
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
| Inverse / retrieval | [mist](mist.md), [mist-cf](mist-cf.md), [sirius-csifingerid-cosmic](sirius-csifingerid-cosmic.md), [jestr](jestr.md), [mvp](mvp.md), [flare](flare.md), [retrieval-loss-tradeoff](retrieval-loss-tradeoff.md), [dreams](dreams.md), [specbridge](specbridge.md) (withdrawn), [genret](genret.md), [msalign](msalign.md), [separability-alignability](separability-alignability.md), [ms-cher](ms-cher.md), [uncertfp](uncertfp.md), [csu-ms2](csu-ms2.md), [cross-instrument-dg](cross-instrument-dg.md), [ms2metgan](ms2metgan.md), [bin-or-not](bin-or-not.md) |
| Spectrum encoders and similarity | [lsm-ms2](lsm-ms2.md), [iona](iona.md), [ms2deepscore2](ms2deepscore2.md) |
| Forward | [glacier](glacier.md), [iceberg](iceberg.md), [iceberg2](iceberg2.md), [scarf](scarf.md), [fragnnet](fragnnet.md), [marason](marason.md), [fiora](fiora.md), [sparc](sparc.md), [molspecflow](molspecflow.md), [esp](esp.md), [cfm-id-4](cfm-id-4.md), [massformer](massformer.md), [3dmolms](3dmolms.md), [graff-ms](graff-ms.md), [fera-ms](fera-ms.md), [deepms2reasoner](deepms2reasoner.md), [flexms](flexms.md), [gif](gif.md), [activems](activems.md) |
| Data, calibration and confidence | [enveda-180](enveda-180.md), [spectraverse](spectraverse.md), [selective-retrieval](selective-retrieval.md), [conformal-retrieval](conformal-retrieval.md) |
| De novo: fingerprint / spectrum to structure | [frigid](frigid.md) (code audit: [frigid-code-2026-11](frigid-code-2026-11.md)), [ms-gpt](ms-gpt.md), [diffms](diffms.md), [linegraph-diffusion](linegraph-diffusion.md), [core-gen](core-gen.md), [mbgen](mbgen.md), [flowms](flowms.md), [msflow](msflow.md) (withdrawn), [ms-bart](ms-bart.md), [mist-molforge](mist-molforge.md), [marlin](marlin.md), [testtime-tuning](testtime-tuning.md), [msnovelist](msnovelist.md), [spec2mol](spec2mol.md), [massgenie](massgenie.md), [ms2mol](ms2mol.md), [sour](sour.md), [mass-asm](mass-asm.md), [esdm](esdm.md), [denims](denims.md) |
| De novo: scaffold, seed or reference conditioned | [madgen](madgen.md), [msanchor](msanchor.md), [foam](foam.md), [sitgen](sitgen.md), [metgenx](metgenx.md), [omg](omg.md), [msgo](msgo.md), [diffnovo](diffnovo.md) (paywalled; no numbers), [gems](gems.md), [anchora](anchora.md), [mars](mars.md) |
| De novo: synthesis and benchmarks (2026-11) | [denovo-2026-11](denovo-2026-11.md) (synthesis for the de novo decision), [critical-mass](critical-mass.md), [nn-fp-baselines](nn-fp-baselines.md), [llm-tools-msms](llm-tools-msms.md), [llm-cot-ms](llm-cot-ms.md) |
| Structure priors from chemical language models | [deepmet](deepmet.md), [nps-skinnider](nps-skinnider.md) |

## Cross-cutting facts

- **The vFRIGID MIST checkpoint is retracted (added 2026-11-19).** FRIGID v3 (25 Oct 2026) states that its v2
  MassSpecGym MIST was trained on ICEBERG spectra of PubChem molecules selected to resemble the test molecules.
  - On clean encoders, FRIGID falls to 9.05 % (MassSpecGym) and 14.16 % (NPLIB1) de novo top-1; MS-GPT v2 is 10.22
    and 17.09.
  - Wild v2 rebuilds its tables on MIST 4M-aug (retrieval hit@1 40.31 %). The 53.76 % vFRIGID figure and the
    de novo figures quoted below from FRIGID v2 and MS-GPT v1 are therefore test-informed.
  - See [denovo-2026-11.md](denovo-2026-11.md) for the corrected picture.

- **The benchmark numbers are fragile.** The MassSpecGym audit ([massspecgym-wild](massspecgym-wild.md))
  reviewed 34 papers. Of the 26 that report results, at least 17 had evaluation problems:
  SMILES-canonicalisation shortcuts, a batched-MIST padding bug, an unreproducible MIST checkpoint,
  pretraining-analog leakage, and the true formula leaking into the mass track. Use its corrected tables and
  treat unaudited claims as unverified.
- **A popularity prior alone is competitive.**
  - PubChem's default order ignores the spectrum, yet gets 49.98 % HR@1 on the MassSpecGym formula track. In the October
    record only MIST vFRIGID (53.76) beat it at HR@1; that row was withdrawn as test-informed (Wild v2), and the
    clean leaders are MIST 4M-aug 40.31 and GLACIER 39.47, both below it.
  - MassSpecGym's audit treats this as a benchmark shortcut. CASMI, whose truths are known compounds, has
    rewarded it: in CASMI 2016 the ChemSpider reference count alone got 143 top-1, against the category
    winner's 146.
  - Our C2 reliance on popularity is the same effect.
- **MassSpecGym is not usable under AGENTS.md as distributed.**
  - No NIST spectra are included, but NIST20/23 filtered it.
  - `GNPS-NIST14-MATCHES.mgf` and `HMDB.mgf` are among its inputs, and the TSV has no source column to drop
    them ([massspecgym](massspecgym.md)).
  - Training or validating on it is the user's decision.
- **The same applies to nearly every released checkpoint.** Most are NIST-trained or pretrained on corpora
  that include HMDB: the DiffMS 2.8M set, and SAFE-GPT/UniChem. The UniChem-includes-HMDB point is our own
  check of UniChem's source list, not stated in the papers. Anything we adopt has to be retrained on allowed
  data.
- **Forward-model MassSpecGym numbers are probably on a subset.**
  - GLACIER's 49.88 % (same formula, ≤256 candidates) does not name its protocol. Its baseline rows equal
    MassSpecGym's simulation-challenge table ([M+H]+ with collision energy), so it is most likely that subset
    (inferred).
  - The data-safe ICEBERG on the full test, formula known, gets 36.18 %.
  - Do not compare these with each other or with the inverse leaderboard.

## Answers to our three questions

### 1. If local search around our top candidates were perfect, what would we score?

**Our numbers.** From the W1 posterior loss budget in [ABLATIONS.md](../../ABLATIONS.md). These are LB points
at the posterior-mean composition, where W1 is 0.453. The observed LB is 0.484, so treat the gains below as
deltas.
- Truth absent from the pool costs 0.036 in C3.
- The novel bucket Z holds 0.296 of the weight (5–95 %: 0.15–0.40). It is not identified separately from C3
  (posterior correlation −0.91).
- Isomer RR when the truth is shortlisted is 0.85 / 0.71 / 0.36 (C1 / C2 / C3). Pub C3 MRR when present is 0.41.

**Two bounds.**
- **Oracle proposer, current scorer.** Every unreachable truth (about 0.33: Z plus C3-absent) is proposed
  and then ranked as well as a present pub C3 truth: 0.33 × 0.41 ≈ +0.13. This is a ceiling, not a forecast.
- **Local search, reach-limited.** ABLATIONS' "Repair reach" multiplies the test's unreachable share (0.30)
  by the eval reach and by 0.41:
  - moves from W1's top 10: about +0.015;
  - vocabulary edits up to 2: about +0.023;
  - generic 1–2 mapped edits: at most +0.05.
  These bounds are optimistic. Eval's missing truths are database structures with close relatives held out,
  while the test's Z also holds truly novel ones. Only 42 % of missing pub C3 truths are within 4 MCS
  changes of a top-20 candidate, and 12.4 % within one edit.
- **Decoy cost (not quantified).** Each generated near-isomer also competes with truths we already rank
  first. In FOAM, a formula-preserving GA around PubChem seeds, top-1 fell on MassSpecGym from 2.30 % to
  1.50 % while top-10 rose from 4.25 % to 10.28 %.

**Answer.** Perfect local search with today's scorer is worth roughly +0.01 to +0.05, i.e. about 0.49 to
0.53 against 0.484. The spread comes from reach (how far from our candidates the missing truths sit) and the
unmeasured decoy cost. A perfect proposer is worth up to about +0.13. The gap between those two figures is
the payoff from search reaching further. The payoff from a better scorer is separate, and it multiplies
everything.

**Literature.**
- FOAM (NIST'20 random split, in-distribution ICEBERG oracle, close analogs left among the seeds):
  - The truth is encountered in 68.1 % of searches by the end.
  - After 3 generations it ranks 11 % top-1 and 31 % top-10. At the end of the 7,500-call search, about
    28 % are top-10.
  - In 95.2 % of searches some decoy scores at least as high as the truth.
  - Success depends on seed distance: top-10 is 31.5 % when the nearest seed has Tanimoto 0.4–0.6 to the
    truth, against 8.1 % at 0.2–0.4.
  - It also depends on the oracle: top-10 is 53.4 % when the forward model's similarity for the truth
    is ≥ 0.8.
- FRIGID's forward-guided remasking beats compute-matched random remasking by 3.5 points top-1 on NPLIB1
  (25.03 vs 21.54, Table 5). Directed search is worth a few points.
- **Where the limit is.** For truths we already propose, the scorer is the limit. For Z, proposal is,
  and it is the single largest loss line. But proposal pays only at the scorer's isomer RR.

### 2. How good is de novo generation, and can we do better under our constraints?

**State of the art (formula known).**
- MassSpecGym MCES split:
  - FRIGID, with refinement, gets 18.29 % / 22.00 % top-1 / top-10. It is the best audited number.
  - MS-GPT (23.91 %) and DualLGD (23.89 %) claim more but are unreproduced. DualLGD uses the flagged DiffMS
    encoder.
- NPLIB1, closer to our natural products and in-distribution: FRIGID 25.03 / 33.37, MS-GPT 29.76 / 41.07.
- Retrieval on MassSpecGym gets 40.31 % HR@1 (clean v2; the earlier 53.76 was test-informed) among ≤256 formula-matched candidates that contain the truth.
  De novo only matters for truths absent from every database.

**What limits it.**
- Fingerprint quality. FRIGID's top-1 on NPLIB1 is 60 % when the predicted fingerprint has Tanimoto ≥ 0.75
  to the truth, and 0–6 % below 0.5. On MassSpecGym the figures are 42.4 % and 0.2–3 %.
- Distance from training chemistry. CoRe-Gen falls to 2.3 % on NPLIB1 when the truth's nearest training
  molecule is below Tanimoto 0.4.
- Ranking the samples. MSNovelist's rescoring adds 6 points over its sampler's own ranking on GNPS, and 3.9
  on CASMI 2016.

**Conditioning helps only when it is right.**
- An oracle scaffold multiplies MADGEN's top-1 8–11× (MassSpecGym 1.31 → 10.5 %, CANOPUS 2.10 → 18.7 %,
  NIST23 4.6 → 49.0 %).
- With predicted scaffolds or retrieved templates, the published conditioned generators fall below
  unconditioned FRIGID on MassSpecGym:
  - MADGEN 1.31 % (its scaffold predictor is right 13 % of the time);
  - MSAnchor 2.68 %;
  - MetGenX 2.50 % without its reranker.
- MetGenX's 21.7 % database-free top-1 comes from a NIST20 identity-disjoint split where close analogs stay
  in the template library. It covers only the 1,388 of 1,500 spectra that got a template, with a mean
  best-template Tanimoto of 0.65.
- A chemical-language-model prior times a spectrum score beats either alone (DarkNPS: 51 % vs 38 % prior
  only vs 1 % spectrum only, n = 79, designer drugs). The gain over the prior is inflated by a very weak
  spectrum scorer (CFM-ID).

**Our constraints are stronger than any benchmark's:**
- a known formula (98–100 % top-1);
- one instrument;
- 2.18M spectra, about 11× MassSpecGym's 194k training spectra;
- retrieved candidates that are often close.
"Often" needs qualifying:
- For the pub C3 truths missing from our pool, the median Tanimoto is 0.43 to the top-1 candidate and 0.64
  to the nearest of the top 20.
- The largest band of wrong winners is structurally unlike the truth (Tanimoto < 0.4).
- We have no measured scaffold-sharing rate.

**Answer.** A seed- or scaffold-conditioned generator *could* beat the unconditioned SOTA on our problem,
when the seed or scaffold is right. The published evidence with predicted conditioning is negative, so this
is a hypothesis to test, not an expectation. Its yield is capped by question 1: whatever it proposes, our
scorer must rank.

**Cost.** No usable checkpoint exists (HMDB or NIST in every corpus), so we would train a decoder on
PubChem/COCONUT/LOTUS.
- Unrefined samplers take 0.9–7 s per spectrum for 100–128 samples: MS-GPT 0.93 s, CoRe-Gen about 2 s,
  FRIGID-base 6.58 s.
- FRIGID with refinement takes 86 s, DiffMS 131 s.
- No T4 timings are reported.

### 3. What does our spectrum scorer need?

Constraint from our own work: E0 showed that a readout over fwd-v2's per-peak densities cannot rank better,
even in sample. So a forward gain has to change the densities, or use information the densities at observed
peaks do not carry. Items are ordered by cost, with the strength of evidence stated for each. "Tested" means
there is a result in ABLATIONS.md.

1. **Predicted-but-unobserved ions (tested 2026-10-09: no gain).**
   - `fwd_ll` is a sqrt-intensity-weighted peak density
     ([data_model.md](../data_model.md#5-forward-model-can-this-structure-produce-these-peaks)). Ions the model
     predicts at m/z values with no observed peak affect it only through normalisation. E0 saw only densities
     at observed peaks, so this signal is outside what E0 ruled out.
   - FRIGID uses exactly this "hallucinated peak" signal to localise errors.
   - The scoring-rule evidence transfers poorly to us:
     - FraGNNet's 25.4 → 35.7 → 36.0 (NIST20 [M+H]+, 50 Tanimoto-similar candidates, not same-formula)
       comes from adding sqrt to cosine. Its own likelihood only ties the best cosine, and our `fwd_ll` is
       already a sqrt-weighted likelihood.
     - ICEBERG's 0.214 → 0.288 is a new training loss, not a new score.
   - **Test:** from fwd-v2's predicted ion distribution, compute the predicted mass at unobserved m/z and an
     entropy similarity per candidate. Add them to stage 2 and measure isomer RR. This is a rescoring pass
     with no training.
   - **Result** (ABLATIONS.md, "Track B E1"): the entropy similarity ranks isomers about as well as the
     per-peak readout and becomes stage 2's top feature, but the posterior judge gives +0.000 [−0.005,
     +0.005]. It is the same information. Scoring rules over fwd-v2 are closed.
2. **Ranking-aware forward training against our own near-isomers (partly tested; mixed evidence).**
   - GLACIER's contrastive fine-tuning: +13.5 (NIST random), +7.6 (scaffold), +1.4 (MassSpecGym formula,
     inside the CIs). ICEBERG's own: +0.6.
   - Ours: "joint-rank-mined" tied fwd-v2, with likelihood and ranking gradients opposed on a shared head.
   - Untested: soft-rank or hinge fine-tuning of the densities themselves against edit-generated decoys,
     keeping the likelihood term.
   - On the formula track, MassSpecGym-matched negatives match PubChem hard negatives at n = 1024 (14.17 vs
     14.10) and beat them at small n. "Use the inference distribution" is the authors' explanation, not a
     tested claim.
3. **Structure prior for candidates without popularity (our proposal).** Generated and obscure candidates
   carry no popularity signal. DarkNPS and DeepMet rank by CLM sampling frequency; DeepMet trains on HMDB.
   A CLM trained on COCONUT/LOTUS/PubChem is our adaptation. It would matter most for Z/C3, where popularity
   features are silent.
4. **Fragment-set attention in the forward model (no isolated evidence).** GLACIER beats ICEBERG 2.0 by
   +4.1 without fine-tuning (+5.5 with) on the probable simulation subset. The paper does not decompose the
   gain. Attention across fragments is one plausible source, and our per-formula pooling lacks it.
5. **Charge retention vs migration (probably already covered).** ICEBERG 2025 measures +2.8 points top-1,
   single seed, NIST'20, cumulative ablation order. Our ion items already distinguish
   proton/deprotonation from adduct carriers. The check is whether Na+/K+ precursors can emit protonated
   fragments in our item set.
   - Nothing supports widening the H window or the fragment depth. FraGNNet depth 4 adds 0.5 points
     retrieval in v1, and only cosine (0.721 → 0.736) in v2.
   - Our vocabulary extensions lowered a reach-ratio diagnostic. That was not a ranking ablation.
6. **Inverse model.**
   - Forward-simulated augmentation is the literature's largest lever (MIST 9.57 → 40.31 HR@1 clean, with 78M
     GLACIER-simulated pairs, from a 194k-spectrum base; the earlier 53.76 was test-informed). Tested at our scale: np +0.011, under the gate.
   - Stage-1-mined decoys: tested (`v3_mined8`, stage 1 +0.011, stage 2 −0.001).
   - Untested: per-query consensus spectra (MVP +2.9 HR@1, formula track, oracle grouping) and a
     peak-atom MaxSim feature from the cross head (FLARE).
7. **Select forward checkpoints on ranking, not likelihood.** GLACIER's fine-tuning lowers spectral
   similarity while raising ranking (NIST cosine 0.821 → 0.802), and our F1a had the best likelihood but
   worse ranking.

**External benchmarking** of our scorer needs MassSpecGym, which the data rule above blocks. Without it we
cannot place fwd-v2 against GLACIER or ICEBERG. Our same-formula shortlist statistics are a different setting.
