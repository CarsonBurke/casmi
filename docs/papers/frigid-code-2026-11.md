# FRIGID and MIST: code audit against our writers (2026-11-19)

This note comes from reading the released code and checkpoint configurations. No FRIGID or MIST model was run for
it, apart from one MIST CPU read made before the scope change (§4.1). The paper-level summary and tables are in
[frigid](frigid.md) and [mist](mist.md). For our side, see [one](../one.md) and
`data/tmp/toys_20261119/astra/challenge_write_budget/RESULT.md`. Scratch, scripts and outputs are in
`data/tmp/frigid_audit_20261119/`.

| | |
|---|---|
| FRIGID code | github.com/coleygroup/FRIGID @ `5adba44b643e444b5b28e54645ce8dde11df2437` (2026-10-21), Apache-2.0, a fork of NVIDIA GenMol. The clone is in `data/external/FRIGID/` (gitignored, untrusted). The `ms-pred` submodule, which holds ICEBERG, was not checked out; ICEBERG belongs to the ms-pred audit |
| MIST code | github.com/coleygroup/MIST @ `48e339be6535546c87ba4f6b81a0f787c2e4ac40` (2026-10-21), MIT. Clone in `data/external/MIST/` |
| Checkpoints | FRIGID: Zenodo **23543494** (Apache-2.0, 2.61 GB): `DLM.ckpt` and four ICEBERG checkpoints. MIST: Zenodo **23303289** (MIT): `mist_{msg,canopus}_{aug,noaug}.ckpt`, GLACIER checkpoints and compact data. Zenodo 19685145, which `frigid.md` cites, is the **deprecated v2 record** (CC-BY-NC-4.0; its v2 encoders were trained on test-informed augmentation) |
| Downloads | Downloaded on 2026-11-19 and inspected as data only, through a restricted unpickler. **Deleted the same day** under the lead's scope change, together with the audit venv. They were never registered in `docs/data.md` and are not used anywhere |

File references are `repo/path:line` at the pinned commits. "Code" means what runs; "paper" means the v3 text.

## 0. Provenance and the data rules

Verdict: the released components trace to no NIST data. One judgement call is flagged: vendor structure
catalogues inside UniChem and ZINC are structures, not spectral libraries.

| Component | Trained on | Traces to NIST? |
|---|---|---|
| Decoder `DLM.ckpt` | SAFE-GPT (HF `datamol-io/safe-gpt`): ZINC20 (~1.0B) plus UniChem (~188M) structures, no spectra | No. UniChem's EBI source list has no NIST source. It includes PubChem, ChEMBL, HMDB (allowed since the Oct 17 clarification, so the "HMDB forbidden" lines in `frigid.md` and `mist.md` are stale), NMRShiftDB and commercial structure catalogues |
| `mist_msg_aug` | MassSpecGym train real spectra (75 per rank per step) plus 78,450,500 GLACIER-msg spectra of the MSG 4M molecules, which are MCES > 2 from test (`MIST/docs/data.md`, `configs/aug/msg.yaml`). The saved config says dataset `msg_all`, step 430,965 | No. MassSpecGym is allowed, and GLACIER-msg was trained on the MSG training split |
| `mist_canopus_aug` | NPLIB1 train plus GLACIER-canopus spectra of 2M PubChem molecules (40M spectra) | No |
| ICEBERG msg/canopus | Each benchmark's training split (the ms-pred audit owns this) | No |

**`DLM.ckpt` as saved** (restricted unpickler; the globals are omegaconf, `typing.Any` and torch rebuild only):

- It is the run "train-final-XXL-11", dated 2026-04-17. Hidden 896, 14 heads, FFN 3584, 12 layers, vocab 1880.
- Training: global batch 1920 for 520,000 steps (≈1.0B samples), lr 1.3e-4, warmup 6000, cosine T_max 520k.
- The state dict has 249.5M parameters by key. 78.9M of them are aliases (the FP conditioner's saved copies of the
  shared cross-attention), so about 170.6M are unique. The paper's "247.0M" matches the alias-counting figure. The
  EMA shadow holds 157.07M parameters, the backbone only.
- Data config: **`exclude_inchikeys_file: null`** and **`remove_stereo: false`**, with FP dropout .25 and formula
  dropout 0.
  - The paper's leakage control covers 40,884 MSG and NPLIB1 val/test IK14s (`FRIGID/data/exclude_inchikeys.csv`).
    Matching molecules get formula and FP nulled (`utils_data.py:144-152, 159, 186`), and `model.py:821-827`
    multiplies the attention mask, which is also the loss mask, by the exclusion mask. So excluded molecules leave
    training entirely.
  - The repo's `configs/fp2mol_pretraining.yaml:27` sets `exclude_inchikeys_file: /path/to/data/exclude_inchis.csv`,
    a placeholder path with a different filename. The recipe intends exclusion.
  - The checkpoint's saved config says null, and I found no other exclusion path in the code.
  - Unless the file was applied by a run whose config was not saved, the released decoder trained on the benchmark
    test molecules wherever SAFE-GPT contains them.
  - This affects their benchmark numbers, not our data rules. The checkpoint is deleted, so this cannot be
    re-verified here; the Zenodo record can be re-read if needed.

## 1. What the code does where it differs from the paper

Decoder (FRIGID-base).

1. **Released config and released checkpoint are different models.**
   - `configs/fp2mol_pretraining.yaml` is the 182.2M model: d 768, 12 heads, batch 2048, 500k steps, lr 3e-4,
     warmup 50k, `remove_stereo: True`.
   - `DLM.ckpt` is the d 896 model above, with lr 1.3e-4, warmup 6k, T_max 520k and stereo kept. The paper's 1.0B
     row (B.2.1) gives batch 1024, 1M steps and T_max 400k. Neither shipped artefact matches it exactly.
   - Retraining from the repo does not reproduce the checkpoint.
2. **The fingerprint set encoder corrupts the active set whenever rows of a batch differ in on-bit count.**
   - `src/dlm/model_components.py:798-816` calls `torch.topk(scores, k=max_active, sorted=False)` and then keeps
     the first `num_active` positions returned. That assumes the active bits come first, which `sorted=False`
     does not guarantee.
   - CPU check, one batch with on-bit counts 40, 80, 120 and 250:

     | Mode | True bits kept | Inactive bits filled in |
     |---|---|---|
     | eval | 4, 42, 95, 250 | 36, 38, 25, 0 |
     | train (`scores + rand*0.5`, :804-806) | 10, 25, 118, 250 | 30, 55, 2, 0 |

   - Pretraining batches mix on-bit counts, so the decoder trained on partly wrong sets. That works as an
     accidental noise augmentation.
   - At inference every row holds the same expanded fingerprint (`sampler.py:706-719`), so the set is intact.
   - CUDA's topk ordering was not checked.
3. **Conditioning dropout is decided per batch, not per sample.** At `src/dlm/model.py:562-566, 582-587` one
   `torch.rand(1)` decides for the whole batch.
   - EMA (0.9999) covers backbone parameters only (:232, :481). The formula and fingerprint sequence encoders are
     not averaged.
   - The forward pass forces `autocast('cuda', float32)` (:726), in training as well as inference.
4. **Sampling unmasks one token per step.**
   - Code: `sampler.py:287, 339`, using bionemo-moco 0.0.2.1 `mdlm.py:287-350`.
   - At every step a token is sampled at every masked position, and the most confident position is kept.
     Confidence = log p + Gumbel × randomness × (1 − step/steps). With randomness 10 the early order is near random.
   - The number of steps is the batch's maximum mask count.
   - The conditioning encoders (3 set-attention layers, cross-attention K/V in 12 layers) are recomputed at every
     step.
5. **Decoding keeps the longest `.` fragment** (`sampler.py:349`), which silently changes the formula of a
   multi-fragment decode. SAFE decoding with `fix=True` also drops fragments it cannot decode.
6. **`unified_conditioned_generation` forces a minimum length** of `min_add_len + 2` tokens
   (`sampler.py:505-570`). The default is 40; the scaling path passes 2.
7. **The length model draws on test formulas.**
   - `token_models/generate_training_data.py` builds the "_pubchem" length pool from PubChem molecules whose formula
     equals a NPLIB1 or MSG val/test formula, with the exact test IK14 removed.
   - NGBoost samples N(mu, sqrt(scale·1.55)) with scale already a standard deviation (`utils/benchmark_utils.py`).
   - The length model is not in the release.
8. **The benchmark path and the scaling path rank differently.**
   - `scripts/spec2mol_benchmark.py` stops at 10 formula-matched uniques and pads with non-matches.
   - `scripts/spec2mol_scaling.py:631-703` ranks formula matches first, then by Tanimoto to the binarised MIST
     fingerprint.

Refinement (FRIGID proper).

9. **The README recipe is not the paper's configuration.**
   - In what follows, K = molecules refined per round (`num_unique_to_refine`), M = masks per molecule and R =
     rounds.
   - `scripts/spec2mol_scaling.py:166-243` defaults: K 16, M 4, R 3, mask .5, CE 10-50, NCE off,
     `--masking-strategy simple`.
   - The paper: B 128, K 8, M 12, R 11, p_max .75, CE 10-90, score-based masking.
   - The dataclass `iceberg_sampler.py:84-96`, which the script overrides, matches the paper except R. It has
     `num_rounds = 50`.
10. **`--top-k-halluc-peaks` is ignored under score-based masking.** `create_masking_strategy` takes `top_k_peaks`
    as a named parameter (`utils/masking_utils.py:1500`), so `kwargs.get('top_k_peaks', 10)` at :1553 always gives
    10. The default `simple` strategy honours the flag (default 3).
11. **Refinement feeds SMILES to a SAFE-trained decoder.** `create_masked_inputs` tokenises canonical SMILES with
    the SAFE tokenizer (`masking_utils.py:435, 1399`; call site `iceberg_sampler.py:884`), so remasked inputs are
    off the training distribution. GenMol's own remasking converts to SAFE first (`sampler.py:681-704`).
    - With no atom scores, every token is maskable, BOS and EOS included.
12. **Atom scores are min-max normalised to [-1, 1]** (`masking_utils.py:1366-1370`), so the least-supported atom
    is always -1. Intensity weighting is on by default (:1556), whereas the paper describes ±1 per fragment.
13. **The character-to-atom map mis-parses thioaryls** (`_map_smiles_chars_to_atoms`, :1567+). Unbracketed `Sc`
    is read as scandium, which shifts every later index.
14. **Refinement cannot change token length** (one-for-one replacement).
    - Candidates are deduplicated by stereo-free IK14.
    - The top-K for refinement is chosen by Tanimoto with no formula priority (`iceberg_sampler.py:372-418`).
    - ICEBERG never ranks.

MIST (spectrum to fingerprint).

15. **The input is subformula identity, not m/z.**
    - `featurizers.py:123-181` assigns each peak the single best subformula of the precursor formula: same adduct,
      20 ppm relative to max(m/z, 200), H bounded by RDBE.
    - Only the 10 most intense assigned peaks enter, plus a CLS token for the precursor formula (:255-259).
    - Merged intensities are the sqrt of max-normalised values, with at most 60 peaks (:59-96).
    - The model sees no m/z, no CE, and no instrument (the instrument embedding is off by default).
16. **Synthetic spectra carry oracle peak formulas.** `data/atlas.py:239-303` recovers each GLACIER peak's formula
    from its atom mask, while real spectra get the ambiguous best match. This is a train/test mismatch in what the
    encoder learns to trust.
17. **One global threshold** is calibrated on validation so that the predicted on-bit count matches the truth's
    (`train_scaled.py:247-288`). FRIGID uses .187, .172 or .1879 in different places.
18. **Supported ions** are `[M+H]+ [M+Na]+ [M+K]+ [M-H2O+H]+ [M+H3N+H]+ [M]+ [M-H4O2+H]+`
    (`utils/chem_utils.py:42-50`). Synthetic training covers only `[M+H]+` and `[M+Na]+`, and there is no negative
    mode.

## 2. What they do that we don't, ranked by expected final-score gain

Each entry gives their evidence, what our reads (§4) say about transfer, and the read that would decide it. The
ranking applies to the idea as it would run on our components, not to their implementation of it.

**1. Inference-time compute with a forward model steering generation (FRIGID refinement, as an idea).**
- What they do: they spend more compute after the first draws (R rounds × K molecules × M masks), with ICEBERG
  agreement choosing what to regenerate. We draw once and rerank a fixed set with F.
- Their evidence: refinement adds +0.85 pt top-1 and +2.4 to +5.1 pt top-10 in v3, with the compute-matched
  control removed. The released mechanism has defects 9-14.
- What our reads say (§4.3, §4.4):
  - The 564 truths A did not write sit mid-distribution among A's own writes under A's canonical q (median
    percentile .46 for z_np, .56 for z_other). Canonical q does not price A's chance of sampling the molecule over
    all its spellings, so this does not mean A nearly samples them; that probability is unmeasured for A.
  - F places the same truths high among A's writes (median percentile .76 for z_np, .98 for z_other). Inserted
    into A's write list, 322 of 563 would sit in F's top 25 and 172 strictly first.
  - A's q and F are nearly independent here (Spearman .11 on percentiles). So F carries information that the
    sampling does not.
- The idea is not theirs alone: generation steered by F or with F in the loop, such as F-weighted resampling,
  F-guided search, or distilling F into the writer.
- Caveats:
  - Those truths compete only with A's ~228 writes, while a larger generated set brings more rivals.
    `RESULT.md` measured F losing net RR from 64 to 256 proposals (−.0017).
  - T-C (§4.4) answered the structure-prior question: with a dissimilar same-formula donor spectrum the truths'
    preference disappears (mean percentile .74-.84 falls to .44-.47), so F's preference is spectral.
  - That is shown on frozen, complete graphs only. It does not show that F-guided generation helps: that needs the
    matched-budget run (§5, T-D), which must beat a second incumbent draw of A at matched raw draws and verifier
    calls, with its own rivals competing for the 25 slots.
- Expected gain: the largest of the measured items on this panel. Deciding read: T-D.

**2. A conditional computable from structure, so the decoder pretrains on any structure corpus.**
- What they do: p(structure | fingerprint, formula) trains on 1B structures with no spectra. The spectrum enters
  only through the encoder's predicted fingerprint.
- Their evidence (Table 13, NPLIB1 with refinement, encoder fixed): top-1 went from 10.38% at 25.1M structures to
  14.16% at 1.0B. Of that, +0.73 pt came between 112.8M and 1.0B, so returns are diminishing.
  - Caveats: the released checkpoint's test exclusion is off (§0). The 1.0B row also changes model size (182.2M to
    the d896 model).
- Ours: the writers condition on spectra. Structures without spectra enter only as formula-only rows or through
  fwd-v2 simulation.
- Transfer:
  - A's written rate is 0/13 when the truth's nearest prior neighbour is below .4, and .13-.23 above that.
  - The per-atom q of unwritten truths is −1.40 below .4 and flat at −.63 to −.81 from .4 up (§4.3).
  - So prior coverage matters at the low end. Above about .5, proximity alone does not sharpen the conditional.
  - The interface pays off only if a condition predicted from the spectrum narrows A's wide tail. MIST's .26
    Tanimoto on our spectra (§4.1) does not.
- Expected gain: large ceiling, uncertain expectation. It is bounded by how good a fingerprint we can predict
  (item 3) and needs a writer retrain to measure. The cheap proxies are T-A and T-B.

**3. A dense fingerprint target as the spectrum-to-structure bottleneck (MIST).**
- MIST's head is `FPGrowingModule`: it predicts the fingerprint at increasing fold sizes with a loss at each stage
  (cosine, Tanimoto and iterative terms).
- Their evidence (Table 8, v3): the decoder recovers truths only above Tanimoto .5. MSG top-1 by bin is
  0 / 0.06 / 8.50 / 63.05%.
- Measured on our panel (§4.1): MIST-msg-aug reaches mean Tanimoto .264 on our clean-z spectra, against .431 on MSG
  test. Only 16 of 652 queries reach .5.
- Ranking A's proposals by MIST Tanimoto gives RR@25 .0093, against .0796 for F (§4.2).
- Expected gain: about zero for the shipped encoder. Whether such a target would help as an auxiliary loss on our
  encoder is unmeasured; T-A gives a lower bound on what our space already carries.

**4. Simulated spectra at very large scale for the encoder.**
- MIST trains on 78.45M GLACIER spectra (about 50 passes). Our `synth2` has 8.38M prior rows, and a
  fwd-v2-pretrained inverse was killed at −.0097.
- Their v2→v3 retraction prices pool choice: a test-similar pool was worth +9 to +11 pt top-1. The repo ships
  `noaug` checkpoints, but I found no v3 aug-vs-noaug number.
- The legitimate version for us is a pool built from DB neighbourhoods of our own candidates (argued in
  `frigid.md`).
- Expected gain: moderate if the pool is the lever, unknown for volume alone.

**5. Masked diffusion over SAFE with confidence-ordered unmasking.**
- The paper shows an MDLM can be sharp at this scale. It does not show that any decoding order beats AR at equal
  data.
- Our reads locate the loss in a wide tail plus missing verifier steering, not in left-to-right decoding.
- Expected gain: low.

**6. Conditioning dropout as an unconditional mode** (FP dropout .25), which would permit classifier-free
guidance. FRIGID never uses it for guidance, and nobody has tested it. CFG sharpens toward the conditional, which
is what the wide tail lacks, but our writer has no unconditional mode. Expected gain: low and unmeasured.

**7. Ranking by Tanimoto to the predicted fingerprint, formula matches first.** Measured in §4.2: far below F.
Expected gain: none at MIST's quality. F + Tanimoto was tried only at weight 1, which on F's scale (within-query
std ≈ 1.3) acts as a tie-breaker.

## 3. What we do better, or what does not apply

- **Spectrum read.** MIST sees 10 subformula labels per spectrum, positive mode only, with no m/z and no CE, one
  spectrum at a time. Our writer reads up to 118 peak tokens with m/z, losses, all CEs and negative mode.
  - 36 of the 688 panel queries have no spectrum under a MIST ion.
  - MIST's own Tanimoto by domain is orbitrap .309, timsTOF .276 and QTOF .213. `[M+Na]+` gets .180.
- **Formula.** Our decoder masks infeasible tokens and allows EOS only at zero remaining counts
  (`denovo/fast_decode.py:61-66`). FRIGID filters after decoding and keeps the longest fragment.
- **Verifier.** F reads the spectrum; fingerprint Tanimoto ranks writes about eightfold worse (§4.2).
- **Not applicable to us:**
  - E2E spectrum fine-tuning of their decoder (Table 9: 5.13% vs 14.16%). It is weak evidence that
    spectrum-conditioning a structure-pretrained MDLM is hard.
  - BUDDY formula sampling (W1 serves the formula).
  - The NGBoost length model (an AR decoder has EOS).

## 4. Reads made (CPU only, 2026-11-19)

**Setup.**
- The panel is the 688 known-formula clean-z queries (171 z_np, 517 z_other) in
  `data/tmp/toys_20261119/astra/challenge_write_budget/per_query.parquet`, with holdout
  `data/aligned/holdouts/novel_z.parquet`.
- Writer A is novel-z A at step 15k, with 512 draws per query.
- "A's writes" means the metric-key-deduplicated w_rank ≤ 256 prefix in
  `data/tmp/basin_20261119/l2/written.parquet`: median 228-244 keys per query for unwritten truths. All 124
  written truths fall inside it. `RESULT.md` records 15,326 further structures beyond the prefix on 267 queries.
- Scores q (A's canonical conditional log-likelihood) and F come from the cached stores, through
  `scripts/toys/challenge_writer.candidates`.

### 4.1 MIST fingerprint quality on the panel

This read was made before the scope change and is kept as a measurement.

- Model: `mist_msg_aug` EMA, MIST's merged-spectrum featurisation, threshold .1879 (`mist_fp.py`).
- Featurisation check: on 1,500 random MSG 1.5 test spectra the mean Tanimoto is .431; the paper gives .433.
- The query fingerprint is the mean probability over the molecule's spectra under a supported ion (1,815 of 2,637
  spectra).

| Subset | n | mean | median | [0,.25) | [.25,.5) | [.5,.75) | [.75,1] |
|---|---:|---:|---:|---:|---:|---:|---:|
| all readable | 652 | .264 | .253 | 311 | 325 | 15 | 1 |
| z_np | 144 | .281 | .238 | 77 | 54 | 12 | 1 |
| z_other | 508 | .259 | .255 | 234 | 271 | 3 | 0 |
| MSG-absent | 632 | .259 | .251 | 307 | 316 | 8 | 1 |

- 7 of the 13 z_np queries at or above .5 are MSG train/val molecules.
- Reading Table 8's top-10 rates (MSG: 0, 0.35, 17.99 and 69.97% by bin) through this distribution predicts about
  4-5 FRIGID truths in the top 10 across the panel. Writer A places 77 within rank 25.
- This is an extrapolation from their calibration, not a run.

**Exposure of the panel to their training data.**
- MassSpecGym 1.5 holds 15 panel molecules in train (14 of them z_np), 4 in val and 1 in test; 668 are absent.
- FRIGID's exclusion list holds 5.
- The MSG 4M pool (3,922,527 rows) and UniChem (by key and by connectivity) hold none. ZINC20 was not checked.

### 4.2 Fingerprint ranking of our writer's proposals (item 7)

- Script `fp_rank.py`, output `fp_rank.parquet`. It reads the cached T1 probabilities, so no model was run.
- It computes Morgan r2/4096 in-script for 143k writes, since no 4096-bit cache exists (8 CPU-s and 1.18 GB anon
  for the whole read).
- The contest is writes only, as in the "writes alone" columns of `RESULT.md`. Truths that were not written, or that
  MIST cannot read, score 0.

| Ranking of A's writes | RR@25, K=64 | RR@25, K=256 | Top-1 at K=256 |
|---|---:|---:|---:|
| F (forward verifier) | .0817 | .0796 | 36 |
| F + 1.0 × MIST Tanimoto | .0815 | .0786 | 35 |
| A's own order | .0311 | .0311 | 10 |
| MIST Bernoulli log-likelihood of the candidate's bits | .0228 | .0136 | 4 |
| MIST Tanimoto (FRIGID's ranking) | .0139 | .0093 | 1 |

- The F rows reproduce `RESULT.md` exactly (.0817 / .0796), which checks the join.
- Among the 123 written truths MIST can read, mean RR given reach is .445 under F against .052 under Tanimoto.
- Caveat: this tests MIST's fingerprint on our spectra, not a fingerprint of the quality Table 8 needs.

### 4.3 Where do the truths A missed sit in A's own distribution?

- Script `pct.py`, output `pct.parquet`. For each query it gives the fraction of A's writes, truth excluded, that
  score below the truth.
- 300 writes with null q and 671 with null F are left out; the 2 truths with null F are dropped from the F columns.
- `q_gap.py` writes the per-query size and pool columns that `pct.py` reads. It also compares the truth only with
  A's best write, giving "0 of 564 above". That statistic is selection-inflated, because A's best write is the top
  of A's own samples, so it is not used.

| Truth | n | q percentile, median | q above median write | F percentile, median | F rank among writes ≤ 25 | F strictly first |
|---|---:|---:|---:|---:|---:|---:|
| unwritten, z_np | 157 | .46 | 73 | .76 | 67 | 23 |
| unwritten, z_other | 407 (406 F) | .56 | 234 | .98 | 255 | 149 |
| written, z_np | 14 | .96 | 14 | .98 | 11 | 5 |
| written, z_other | 110 (109 F) | .92 | 102 | .99 | 97 | 31 |

- Unwritten truths sit inside A's sampled q band. The medians agree: truth q −27.0 against the median write −30.8
  for z_np, and −21.9 against −21.4 for z_other. The top write is about −6.
  - Under its canonical score, A does not rank these truths far below everything it drew.
  - This does not say A nearly samples them. Canonical q prices neither the chance of drawing the molecule over all
    its spellings nor the value of a partial edit. A's real sampling probability is unmeasured: the symmetrised
    exact likelihood in `docs/one.md` belongs to the graph writer, not to A.
- F separates them: unwritten truths sit at percentile .76 (z_np) and .98 (z_other) under F. Spearman between
  the q and F percentiles is .11.
- By size, unwritten truths sit at these median percentiles:

  | Heavy atoms | q percentile | F percentile | F rank ≤ 25 |
  |---|---:|---:|---:|
  | ≤20 | .31 | .79 | 12/30 |
  | 21-30 | .47 | .98 | 185/282 |
  | 31-40 | .56 | .56 | 29/110 |
  | >40 | .64 | .99 | 97/142 |

- Written rate by size (z_np / z_other): ≤20 heavy atoms .07 / .45, 21-30 .21 / .29, 31-40 .02 / .03, >40 0 / 0.
- By the truth's nearest prior neighbour (nn_prior, holdout file):

  | nn_prior | ≤.4 (n 13) | .4-.5 | .5-.6 | .6-.7 | >.7 |
  |---|---:|---:|---:|---:|---:|
  | Written rate | 0 | .13 | .19 | .23 | .21 |
  | Per-atom q of unwritten truths | −1.40 | −.81 | −.70 | −.63 | −.66 |

- Caveats:
  - q scores one canonical spelling, while A trains on randomised SMILES and ranks by summed sampled-spelling
    mass. Percentiles compare molecules of one formula, so the spelling bias is shared to first order, but it
    differs with symmetry.
  - F was trained separately but warmed up on four holdout-adjacent molecules (`RESULT.md`).

### 4.4 T-C: is F's preference for the missed truths spectral?

- Scripts `tc_build.py`, `tc_read.py`, `tc_analyse.py`, outputs in `tc/` (`result.parquet` one row per query).
- Donor: for each query, one other corpus molecule of the truth's formula (different metric key). Each of the
  query's own spectra gets that molecule's spectrum matched on library, acquisition domain and adduct (1,388 of
  1,581), relaxed to domain + adduct (36) or adduct (157), nearest mean CE.
- 470 of 686 queries have a donor: 357 unwritten (80 z_np, 277 z_other) and 112 written (13 / 99), after dropping
  1 for an unscored row.
- Scored structures: the truth, F's top 25 of A's writes (own spectra) and 16 writes drawn uniformly from the rest.
  "Own" sums the cached f0 GPU log-likelihoods over the own spectra that got a donor; "donor" sums f0 on the donor
  spectra (CPU fp32).
- Numerics: on 1,581 truth × own-spectrum pairs read both ways, CPU fp32 differs from cached GPU bf16 by a median
  .0012 nats (p99 .0085), against a median |ll| of 1.06.
- Structure-only reference: A's `writer_prior` (spectrum-free) on the same rows.

Mean percentile of the truth among the 16 random writes, with bootstrap 95% intervals:

| Truth, donor similarity | n | own spectra | donor spectra | A's prior | F first of 26: own → donor |
|---|---:|---|---|---|---:|
| unwritten z_np, all donors | 80 | .73 [.66, .80] | .53 [.46, .61] | .47 [.41, .54] | 9 → 3 |
| unwritten z_other, all donors | 277 | .84 [.81, .88] | .56 [.52, .60] | .50 [.47, .53] | 109 → 32 |
| unwritten z_np, donor Tanimoto ≤ .3 | 54 | .75 [.66, .83] | .44 [.35, .52] | .50 | 7 → 2 |
| unwritten z_other, donor Tanimoto ≤ .3 | 212 | .84 [.80, .89] | .47 [.43, .51] | .50 | 76 → 8 |
| unwritten, donor Tanimoto > .5 | 74 | .83 | .86 | .48 | 30 → 22 |
| written z_other, donor Tanimoto ≤ .3 | 93 | .98 | .50 [.45, .55] | .69 | 26 → 2 |

- With a dissimilar donor (Tanimoto ≤ .3, the bulk: median donor Tanimoto .17), the truth's advantage disappears:
  it falls to chance or slightly below. F's preference for the missed truths reads the spectrum, not a structure
  prior.
- With a similar donor (> .5) it survives. That is expected when isomers share fragments, so it does not show a
  structure prior. 31 donors have Morgan Tanimoto ≥ .99 to the truth (a different metric key, the same 2D
  fingerprint) and fall in this stratum.
- Overall survival, (mean donor − .5)/(mean own − .5), is .14 (z_np) and .17 (z_other). All of it comes from the
  similar-donor stratum.
- A's structure prior puts unwritten truths at chance (.47-.50) and written truths at .68-.72. A writes what its
  prior favours, and the spectral evidence for the truths it misses is in F, not in A's prior.
  - Spearman (unwritten) between the prior and donor percentiles is −.05, and between the prior and own
    percentiles .01.
- Scope:
  - Measured on frozen complete graphs among A's own writes, for the 470 queries with a same-formula corpus donor.
    z_np coverage is 80 of 157 unwritten.
  - F's top-25 rivals were chosen on the own spectra, so "first of 26" is biased toward own; the random-sample
    percentile is the unbiased read.
- Cost: read 11,188 CPU-s (3.1 CPU-h, 8 threads, 2,535 s wall, load average 57-81), anon peak 3.7 GB. Predicted
  2.4 CPU-h, 1,900 s and 2.5 GB.
  - The miss: the profile's bucket mix came from an earlier plan, so buckets 2-3 (large molecules) took 68 batches
    against 31 predicted.
  - The 1.2 GB RSS excess is undiagnosed.
  - The same 46,832 instances are about 2 s of GPU at the f0 read's 26k instances/s. The CPU route was used as
    instructed.

## 5. Cheap tests on our models for the open items

- **T-C** is done (§4.4): F's preference is spectral.
- **T-D. Steered generation against a second incumbent draw (item 1, deciding).**
  - Arms, from A's archived 512 draws per query:
    - I: plus 512 fresh A draws.
    - S: plus 512 draws steered by F.
  - The cheapest steering that changes which keys appear is partial-edit completion from F's top writes. Take F's
    top 8 writes, randomise each one's spelling, keep a random 30-80% prefix and let A complete it (64 completions
    each). A's sampler (`denovo/sample.py`) has no forced-prefix entry, so this needs one.
  - Alternative: F's top writes as A's relatives, if A's checkpoint conditions on relatives
    (`model.config.relatives`). Unchecked.
  - Matched: raw draws (512 each), and F calls capped at I's distinct-key count, keeping S's keys in A's order.
  - Score: in each arm, A's first-batch writes, the arm's own new keys and the catalogue bucket compete under F for
    25 slots.
  - Report natural (metric) keys reached and RR@25, by z_np and z_other, against the frozen panel.
  - Cost, to be profiled before asking:
    - A forced-decoded 142k rows in 54 GPU-s (`l2/writerA/scores/writer.json`), so 512 sampled draws on 200
      queries (about 100k sequences) are about 1 GPU-min.
    - F on about 40k new keys × 3 spectra is about 5 s at 26k instances/s, plus compile.
    - About 2 GPU-min per arm on a 200-query stratified subset (all z_np unwritten with an F-ranked write, plus
      z_other). I is computed once; each S variant is one more slice.
  - GPU, so it needs the lead's approval.
- **T-A. Fingerprint content of our spectrum encoder (items 2-3).**
  - Unblocked by T-C; not run.
  - Fit a ridge or logistic probe from inverse `v3_frag` structure embeddings to Morgan r2/2048 bits. Apply it to
    the same tower's spectrum embedding (scale × mean spec) of the 688 panel queries.
  - Compare with MIST at 2048 bits on the same queries, recomputing Tanimoto at 2048 on both sides. Bit folding
    4096 → 2048 is exact for RDKit Morgan, since the bit is the hash mod fpSize. The probability fold
    p = 1 − (1 − p_i)(1 − p_{i+2048}) assumes independence.
  - The holders R1 `world_emb.npy` was deleted. Re-embedding its 324,191 molecules took 1,081 model-seconds
    (`holders/inverse/run.log`), so a 50k-molecule probe set is about 3 CPU-min. The spectrum tower on 2,637
    spectra takes about a minute.
  - Morgan r2/2048 bits come through `chem.morgan_cache()`, which fills lazily; check its coverage of the probe
    set first.
  - Outcomes:
    - Probe at or above MIST: our space already carries MIST's bit content (a lower bound), and the shipped
      encoder adds nothing.
    - Probe below MIST: a fingerprint auxiliary loss becomes a candidate, but this is not proof that it would help.
- **T-B. Does a fingerprint-like condition carry F's information? (item 2 proxy).**
  - Use the §4.3 percentile read with the T-A probe's Tanimoto as the score. Compare its median percentile and
    rank-≤25 count on unwritten truths with F's (.76 and .98; 322 of 563).
  - This measures a condition's power as a verifier, not as a generation condition. It is a necessary check, not
    a sufficient one: a condition that cannot rank the truth will not steer generation to it.
  - Cost: seconds after T-A, plus Morgan bits for A's ≈143k writes through the cache.

## Open questions

- Whether `exclude_inchikeys.csv` was applied to the released decoder by a run whose config was not saved. This
  matters for their benchmark claims, not for us.
- Whether CUDA's topk ordering also corrupts the fingerprint set (defect 2).
- Whether GLACIER's synthetic intensities are on MIST's sqrt scale for real spectra (ms-pred audit).
- How wide A's tail is: the expected number of draws to hit an unwritten truth whose q percentile is about .5.
