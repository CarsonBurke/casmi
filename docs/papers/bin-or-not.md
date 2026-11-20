# Bin or not: To Bin or not to Bin: Alternative Representations of Mass Spectra

| | |
|---|---|
| Authors, venue, year | de Jonge, van der Hooft, Probst (Wageningen University & Research); arXiv preprint 2502.10851v1, 15 Feb 2025 (4 pages, "Preprint"; workshop-length) |
| Links | arXiv https://arxiv.org/abs/2502.10851 ; code https://anonymous.4open.science/r/massgraph-C84F |
| Full text | [full/bin-or-not.md](full/bin-or-not.md) |
| Task | spectrum representation for property regression (QED from MS/MS) |
| Input → output | MS/MS peak list (m/z, intensity, precursor as a peak) → QED scalar |

## Claim in one paragraph

Three spectrum encodings are compared on one task, regressing the RDKit QED drug-likeness score of the
molecule from its MS/MS spectrum: (1) MS2DeepScore-style binned vector into an MLP, (2) set of
(m/z, intensity) pairs into a Set Transformer, (3) a graph whose vertices are peaks (intensity attribute)
and whose edges join neighbouring peaks with the m/z difference as edge attribute, into a GAT. The GAT is
best on every metric (R2 0.709 vs 0.572 set vs 0.437 binned; Table 1). The authors read this as "graphs are
a favourable representation". The evidence is one surrogate task, untuned and unmatched baselines, and no
structure-identification experiment.

## Method

**Data handling (Sec. 3).** Only m/z (including precursor) and intensity are used; all other metadata in the
dataset (adduct, instrument, CE, polarity) are ignored. Intensities "normalized" (method not stated; no
sqrt/log mentioned). The precursor m/z is added as an ordinary peak with intensity 2.0 (above the
normalised maximum of 1, so it is marked by intensity).

**Binned + MLP.** MS2DeepScore protocol (Huber et al. 2021b) but bins over 0-10,000 rather than 10-10,000
(as written; MS2DeepScore v1 used 10,000 bins over 10-1000 m/z, so the stated range may mean the bin
count). MLP 1,024 → 512, ReLU, dropout 0.5. 11.0 M parameters.

**Set + Set Transformer.** (m/z, intensity) pairs as a TensorDataset, no binning, no peak cap stated.
"Two hidden layers (32 and 16 neurons)". 0.4 M parameters. How raw m/z is embedded (scalar input, no
Fourier/sinusoidal features stated) is not described.

**Graph + GAT.** One vertex per peak, intensity as vertex attribute; edges to "neighboring peaks" with the
m/z difference as edge attribute (from the description and the analogy to mRNA codon sequences, this reads
as a chain over m/z-sorted peaks; the exact neighbourhood is not specified). An extra vertex at m/z 0,
intensity 0 is added so the first peak's absolute m/z appears as an edge delta. Absolute m/z is therefore
not a node feature; it is recoverable only by summing deltas along the chain. GAT with 8 message-passing
layers, 1,024 hidden channels, global mean pooling; 12.6 M parameters, sized to match the MLP and not tuned.

**Loss.** Regression (MAE/MSE not stated). No contrastive or ranking component.

## Data

"Data and splits provided by de Jonge et al. (2025)": the MS2DeepScore 2 cross-ionisation dataset (see
[ms2deepscore2.md](ms2deepscore2.md)): GNPS, MassBank EU, MoNA, MSnLib; about 520 k positive and 146 k
negative spectra; InChIKey-14-disjoint 90/5/5 split. Which polarities and subsets were used here is not
stated. No NIST stated. All sources allowed for us. Target QED computed by RDKit.

## Results

**Table 1 (QED regression; ± presumably over repeated runs, number not stated).**

| Model | Params | MAE (lower better) | RMSE (lower better) | Pearson r | R2 |
|---|---|---|---|---|---|
| MLP (binned) | 11.0 M | 0.145 ± 0.008 | 0.200 ± 0.008 | 0.736 ± 0.011 | 0.437 ± 0.043 |
| SetTransformer (peak set) | 0.4 M | 0.134 ± 0.002 | 0.174 ± 0.001 | 0.758 ± 0.004 | 0.572 ± 0.006 |
| GNN (GAT, peak graph) | 12.6 M | **0.110 ± 0.006** | **0.144 ± 0.006** | **0.843 ± 0.015** | **0.709 ± 0.025** |

No other experiments, ablations or figures.

**MassSpecGym / inverse SOTA comparability.** None. No retrieval, fingerprint, de novo or similarity task;
no comparison with MIST, JESTR, MVP, FLARE, DreaMS or MS2DeepScore on their tasks.

**Inference cost.** Not reported.

## Limitations and caveats

Author concessions: QED is a simple surrogate task; other tasks (similarity, structure prediction) are
future work.

Our doubts:
1. **Unmatched capacity and tuning.** The Set Transformer has 0.4 M parameters and 32/16 hidden units; the
   MLP and GAT are about 11-13 M. The set-vs-graph gap may be capacity, not representation. No baseline was
   tuned.
2. **No strong set baseline.** A properly sized transformer over peak tokens with a Fourier m/z encoding
   (the DreaMS/MIST/our-trunk design) is absent. The binned MLP is a 2021-era baseline without the
   MS2DeepScore 2 improvements (sqrt intensity, wider first layer, tanh).
3. **QED is a global, mostly composition/size-driven property.** Precursor mass plus coarse peak statistics
   go a long way; m/z-difference edges expose neutral-loss-like spacings between adjacent peaks, which may
   matter for QED differently than for structure identification. Nothing transfers directly to ranking
   same-formula isomers.
4. **Underspecified:** intensity normalisation, edge neighbourhood, loss, number of runs, which data subset.

## Relevance to CASMI

Answers to the brief's questions:
- **Loss and negatives:** plain regression on QED; no negatives.
- **What part of the spectrum is read:** all peaks (no binning or top-k for set/graph), plus the precursor as
  a peak with intensity 2.0. Intensity transform unstated.
- **Instrument/CE conditioning:** none (metadata deliberately dropped).
- **Protocol vs MIST/JESTR/MVP/FLARE on MassSpecGym:** not comparable.

What it bears on for a spectrum trunk:
- **Weak support for "read all peaks, do not bin".** Both unbinned encoders beat the binned MLP. This
  matches our concern that truncating evidence (first CE only; about 68% of sqrt-intensity weight) loses
  signal, but on a task far from ours and with confounded baselines. Treat as weak.
- **Pairwise m/z differences are the candidate idea.** The GAT's only m/z input is the difference between
  neighbouring peaks, and it wins. Neutral losses between peaks carry structure information that a set
  model with independent per-peak m/z embeddings must learn through attention. Our trunk can expose this
  directly: an attention bias (or edge feature) from a learned function of m/z_i − m/z_j, ideally matched
  against a table of formula differences, plus precursor − m/z_i losses. This is a cheap addition to a
  peak-token transformer; the paper does not test it against such a model, so its value for us is a
  hypothesis to test on our retrieval task, not a result.
- **Precursor as a distinguished token** (here via intensity 2.0) is already standard; a dedicated
  precursor token with formula embedding is the stronger form.
- **No guidance on caps, intensity transform or m/z encoding** beyond the above; the paper does not vary
  them. For those, DreaMS, MIST and MS2DeepScore 2 (sqrt intensity, 0.1 Da bins no better than finer bins)
  are better evidence.
