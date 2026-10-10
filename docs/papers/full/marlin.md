<!-- Source: https://arxiv.org/abs/2607.04774v1 (v1, 6 Jul 2026; latest version as of fetch), converted from https://arxiv.org/html/2607.04774v1 with arxiv2md.py; fetched 2026-10-09; venue: submitted to IEEE (per title footnote), not yet published; references removed. Multirow table headers repaired by hand; numbers unchanged. Algorithm 1 not available as text. -->

# MARLIN: De Novo Molecular Structure Elucidation from Tandem Mass Spectra without a Ground-Truth Formula

*Title footnote:* This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice, after which this version may no longer be accessible.

*Authors:* Xujun Che (1,3), Xiuxia Du (2,3), Depeng Xu (1,3). (1) Department of Software and Information Systems, (2) Department of Bioinformatics and Genomics, (3) Center for Environmental Monitoring and Informatics Technologies for Public Health; University of North Carolina at Charlotte, Charlotte, NC 28223. xche@charlotte.edu, xdu4@charlotte.edu, dxu7@charlotte.edu

## Abstract

Untargeted tandem mass spectrometry (MS/MS) detects thousands of small molecules per biological sample, yet most go unidentified because they are absent from spectral libraries. These uncharacterized metabolites and natural products are precisely the compounds that matter for drug discovery, biomarker research, and exposomics. Computational de novo structure elucidation could close this gap, but almost all state-of-the-art methods assume the ground-truth molecular formula is known, an oracle that does not exist for genuinely novel compounds and is itself predicted with substantial error. We present MARLIN, a de novo method that elucidates structures directly from a spectrum with no molecular formula at any stage. A self-supervised encoder predicts a molecular fingerprint from the raw peaks, and a block-diffusion language model generates candidate structures conditioned only on the fingerprint and the instrument-measured precursor mass. A provably safe mass-shell constraint keeps every candidate consistent with the measured mass without fixing the atom inventory, and candidates are accepted by exact parts-per-million mass agreement. A symmetric noise objective absorbs encoder error, and a candidate-diversity mechanism keeps the candidates from collapsing to a single structure. On the NPLIB1 benchmark, MARLIN is the strongest method evaluated without a ground-truth formula across exact-match accuracy, structural distance, and fingerprint similarity, and it recovers the correct molecular formula as a byproduct about as often as a dedicated predictor without ever using one. MARLIN enables reliable de novo structure elucidation in the realistic discovery regime where the molecular formula is unavailable.

###### Index Terms:

tandem mass spectrometry, de novo structure elucidation, block diffusion, metabolomics, molecular fingerprint

## I Introduction

*[Fig. 1: Overview of MARLIN, a fully formula-free spectrum-to-structure pipeline, illustrated on a representative NPLIB1 spectrum (acacetin). (1–2) A tandem mass spectrum is turned by a neural encoder into a predicted Morgan fingerprint. (3) Conditioned only on this fingerprint and the measured neutral precursor mass `M`, a mass-shell constrained block-diffusion decoder assembles a molecule block by block: a provably non-destructive heavy-atom prune (Proposition 1) keeps the committed mass within the mass shell, so the mass budget climbs toward `M` and the structure is completed without ever specifying a molecular formula. (4) A validity gate accepts a candidate only when it parses to a valid molecule whose exact mass agrees with `M` within `\tau` ppm. (5) Accepted candidates are ranked by Tanimoto similarity to the predicted fingerprint. No molecular formula is computed or consumed at any stage.]*

Tandem mass spectrometry (MS/MS) is the workhorse of untargeted metabolomics [1], natural-product research, and exposomics [2], detecting thousands of small molecules per biological sample. Translating a spectrum into a chemical structure, however, remains the central bottleneck of the field: most detected features go unannotated because they are absent from spectral libraries [3, 4, 5], and these uncharacterized molecules are precisely the novel compounds that matter most for drug discovery, clinical biomarker studies [6], and environmental screening. Computational structure elucidation directly from the spectrum is therefore essential.

Two paradigms dominate. Database search predicts a molecular fingerprint from the spectrum and retrieves the closest known structure, as in CSI:FingerID, SIRIUS, and MIST [7, 8, 9]. It is accurate but bounded by database coverage and so cannot, by construction, identify a genuinely novel molecule. De novo generation instead builds a structure from scratch, from early encoder-decoder models [10, 11, 12] to recent deep generative networks [13, 14, 15, 16, 17, 18], removing the coverage limit and, in principle, reaching unknown chemistry.

Almost every recent state-of-the-art de novo method, however, shares a hidden assumption: it is given the ground-truth molecular formula [13, 14, 15, 16, 17, 18]. The formula fixes the exact atom inventory (e.g., DiffMS [13] generates only the bonds over an atom set fixed by the formula), acts as a hard candidate filter, supplies a length prior, and re-ranks outputs. This is an oracle that does not exist in the discovery regime that motivates the task. Formula prediction is itself error-prone [19, 20]: on difficult benchmarks the top-1 formula is correct only about half the time, and a wrong formula propagates directly into a wrong atom set. Evaluating de novo accuracy with the formula supplied therefore overstates performance on genuinely unknown compounds.

We present **MARLIN**, a system for the realistic formula-unknown setting. Prior methods give the molecular formula two roles: a conditioning input to the model and the hard constraint on the output atom set. MARLIN hands both to the measured precursor mass instead. Its mass-shell constrained block-diffusion decoder conditions on the mass together with a predicted fingerprint, and a provably safe heavy-atom prune constrains sampling to the mass shell set by that mass, so every candidate is on-mass by construction and is accepted by exact parts-per-million (ppm) mass agreement, never by a formula. We train the decoder to tolerate realistic encoder error with a symmetric fingerprint-noise objective and restore the candidate diversity that block decoding otherwise collapses by perturbing the conditioning per candidate. Figure 1 gives an overview of the full pipeline.

MARLIN is fully formula-free: a self-supervised spectral encoder (DreaMS [21]) predicts the fingerprint directly from the raw peaks, so the entire pipeline, from spectrum to ranked candidate structures, never computes or consumes a molecular formula. MARLIN is thus directly applicable in the discovery regime where the formula is genuinely unknown, and it sidesteps the error-prone formula-prediction step on which prior systems rely. On the NPLIB1 benchmark [22], MARLIN achieves strong de novo accuracy in this harder formula-unknown setting and is the strongest among methods evaluated without a formula. Although MARLIN never uses a molecular formula, the mass-shell constraint makes it recover the correct formula as a byproduct about as reliably as a dedicated formula predictor, evidence that a measured mass and a predicted fingerprint can stand in for an explicit formula. Our contributions are:

- **De novo structure elucidation without a ground-truth formula.** We target the realistic formula-unknown setting, define a clean evaluation contract in which candidates are accepted only by ppm mass agreement, and present MARLIN, which performs de novo elucidation without any molecular formula and is the strongest among methods evaluated in this setting.

- **A mass-shell constrained block-diffusion decoder.** The decoder generates a variable-length molecule conditioned on the predicted fingerprint and the measured precursor mass, while a heavy-atom mass prune keeps every partial molecule within the mass shell set by that precursor mass. We prove this prune never excludes the true molecule.

- **Conditioning diversity for candidate generation.** Decoding each candidate from an independently perturbed fingerprint produces a diverse candidate set instead of one repeated structure.

## II Related Work

### II-A Fingerprint Prediction and Database Search

The dominant approach to identifying a molecule from its MS/MS spectrum predicts a molecular fingerprint from the spectrum and searches a structure database for the closest match. CSI:FingerID established this spectrum-to-fingerprint-to-database pipeline [7], SIRIUS couples it with fragmentation-tree analysis [8], and MIST is a strong neural fingerprint predictor [9]. These methods are accurate on cataloged compounds but cannot identify a molecule absent from the database, the very case that matters in discovery. MARLIN reuses a learned fingerprint predictor but generates the structure rather than retrieving it, and fine-tunes the predictor for that generative task.

### II-B De Novo Structure Generation from Spectra

De novo methods synthesize a structure directly from the spectrum. Early systems translate spectra or fingerprints into molecular strings with encoder-decoder networks (Spec2Mol [10], MSNovelist [11]) or invert fingerprints to structures (Neuraldecipher [12]). Recent work raises quality with graph diffusion over a formula-determined atom set (DiffMS [13], MBGen [14], MSAnchor [15], MADGEN [16]) or with sequence models (MS-BART [17], FRIGID [18]). A common assumption runs through nearly all of this recent work: the ground-truth molecular formula is given, where it fixes the atom inventory, hard-filters candidates, bounds the output length, and re-ranks predictions. As formula prediction is itself unreliable [19, 20], this assumption fails in genuine discovery. MARLIN targets the formula-unknown setting: it conditions on the measured precursor mass rather than a formula and accepts candidates by ppm agreement, and with the DreaMS encoder it requires no molecular formula at all.

### II-C Generative Models for Molecules

MARLIN’s decoder builds on general generative machinery. Molecules are written as SAFE strings amenable to left-to-right generation [23]. Denoising diffusion [24] has discrete counterparts for sequences and graphs (D3PM [25], masked diffusion language models [26], and DiGress for graphs [27]), and block-diffusion language models interpolate between autoregressive and diffusion decoding [28] on a Transformer backbone [29]. We adopt a block-diffusion decoder for its left-to-right, commit-and-freeze sampling. Our contribution is the mass-shell constrained sampler and the conditioning-diversity mechanism built upon it, not the underlying generative model.

## III Method

MARLIN turns a tandem mass spectrum into a ranked list of candidate structures with an encoder that predicts a molecular fingerprint and a decoder that generates molecules matching that fingerprint and the measured precursor mass. Its distinguishing choice is the stoichiometric signal the decoder relies on: prior de novo methods rely on the molecular formula (given or predicted, used both to fix the atom multiset and as a model input) and so inherit the errors of a formula-prediction step, whereas MARLIN relies only on the precursor mass `M` read from the instrument, as both the sole stoichiometric input and the sole sampling constraint, with no molecular formula ever used. We next set up the problem and describe the encoder, the decoder and its conditioning, the sampling-time mass constraint and its safety guarantee, and two components that make the system effective: noise-robust training and a candidate-diversity mechanism.

### III-A Problem Setting and Notation

We observe a tandem mass spectrum `\mathcal{S}=\{(m_{i},I_{i})\}_{i=1}^{P}` of `P` peaks with positions `m_{i}` and intensities `I_{i}`, together with the neutral precursor mass `M=z\,m_{\mathrm{prec}}-\Delta_{a}`, where `z` is the charge, `m_{\mathrm{prec}}` the measured precursor mass-to-charge ratio, and `\Delta_{a}` the known adduct ion mass. We do not observe the molecular formula. The goal is to return a ranked set of candidate molecules `\{\hat{y}_{1},\dots,\hat{y}_{n}\}` that contains the true molecule `y^{\star}` and ranks it highly.

MARLIN factorizes into an encoder and a decoder. The encoder `E_{\phi}` maps the spectrum to per-bit fingerprint probabilities `\hat{\mathbf{f}}=E_{\phi}(\mathcal{S})\in[0,1]^{B}` with `B{=}4096`, which we binarize at threshold `\eta` to a Morgan fingerprint [30] `\mathbf{f}=\mathds{1}[\hat{\mathbf{f}}>\eta]\in\{0,1\}^{B}`. We instantiate `E_{\phi}` with the DreaMS encoder [21], which reads raw peaks only, so no molecular formula enters the pipeline. For comparison we also evaluate the MIST encoder [9], `\hat{\mathbf{f}}=E_{\phi}(\mathcal{S},\tilde{F})`, in which `\tilde{F}` is a predicted top-1 formula from MIST-CF [20] used only to compute peak-to-subformula features, never as a ground-truth formula. The decoder `D_{\theta}` is a generative model over SAFE [23] token sequences `\mathbf{x}=(x_{1},\dots,x_{L})\in\mathcal{V}^{L}`, where `\mathcal{V}` is the finite SAFE token vocabulary and `L` the sequence length. A deterministic decoding map `g:\mathcal{V}^{*}\!\to\!\mathcal{M}\cup\{\bot\}` (with `\mathcal{V}^{*}` the set of token strings of any length) sends a string either to a molecule in the space `\mathcal{M}` of valid structures or to the invalid symbol `\bot` when the string does not decode. Throughout, the decoder is conditioned on `(\mathbf{f},M)` and never on a formula.

### III-B Conditioning on Mass, Isotopes, and Fingerprint

The decoder reads a conditioning sequence assembled from measurable quantities, `Z=[\,\mathbf{z}_{M};\,\mathbf{z}_{\mathrm{iso}};\,\mathbf{z}_{\mathbf{f}}\,]\in\mathbb{R}^{(2+n_{\mathrm{on}})\times d}`, injected at every layer by cross-attention, where `d` is the decoder hidden width. Here `\mathbf{z}_{M},\mathbf{z}_{\mathrm{iso}}\in\mathbb{R}^{d}` are single conditioning tokens for the precursor mass and the isotope pattern, and `\mathbf{z}_{\mathbf{f}}\in\mathbb{R}^{n_{\mathrm{on}}\times d}` is a set of `n_{\mathrm{on}}\leq B` tokens, one per on-bit of `\mathbf{f}`; the three are concatenated along the token axis. The scalar precursor mass is lifted to a vector by a Fourier feature map, `\mathbf{z}_{M}=\mathrm{MLP}(\gamma(M))` with `\gamma(M)=[\sin(\omega_{k}M),\cos(\omega_{k}M)]_{k=1}^{n_{\omega}}` with `n_{\omega}` fixed geometrically spaced frequencies `\omega_{k}`, so that a single scalar is not ignored by attention. An optional isotope token `\mathbf{z}_{\mathrm{iso}}` encodes the `M{+}1` and `M{+}2` abundance ratios and is enabled during training but disabled by default at inference. The fingerprint term `\mathbf{z}_{\mathbf{f}}` is a set encoding of the on-bits. The decoder is thus driven by a continuous mass target rather than by an element multiset: where prior de novo decoders inject a given or predicted molecular formula as a conditioning input, MARLIN injects only the precursor mass, so no molecular formula enters the conditioning.

### III-C Block-Diffusion Decoder

The decoder is a masked discrete-diffusion language model [24, 25, 26] over SAFE strings, built on a Transformer [29] and made block-causal [28]. In masked diffusion, a forward process progressively replaces tokens with a special absorbing state `\mathsf{m}` and the model learns to reverse it by predicting the absorbed tokens; generation then starts from an all-`\mathsf{m}` input and recovers a sequence by iterative unmasking. Block diffusion applies this reverse process within blocks. We partition the `L` positions into `K` contiguous blocks `\mathcal{B}_{1},\dots,\mathcal{B}_{K}` of width `w` and make attention block-causal: positions inside a block attend to one another bidirectionally, but across block boundaries a block sees only the earlier blocks. A block is therefore denoised jointly, as in diffusion, while the molecule as a whole is produced one block at a time from left to right, as in an autoregressive model. This hybrid lets the length grow during decoding and lets each finished block act as clean left-context for the next.

Concretely, within block `k` a continuous time `t_{k}\sim\mathcal{U}(0,1]` masks each of its tokens independently with probability `t_{k}`, and block `k` is denoised conditioned on the clean prefix `\mathbf{x}_{<k}` and the conditioning `Z`. Writing `\mathbf{x}^{t}` for the noised sequence, the continuous-time absorbing negative evidence lower bound (NELBO) is

`\mathcal{L}_{\mathrm{dec}}=\mathbb{E}_{\mathbf{x},Z,k,t_{k}}\!\Bigg[\frac{1}{t_{k}}\!\!\sum_{\begin{subarray}{c}j\in\mathcal{B}_{k}\\ x^{t}_{j}=\mathsf{m}\end{subarray}}\!\!-\log p_{\theta}\!\big(x_{j}\,\big|\,\mathbf{x}^{t}_{\leq k},Z\big)\Bigg].` (1)

Here `\mathbf{x}^{t}_{\leq k}=(\mathbf{x}_{<k},\mathbf{x}^{t}_{k})` is the clean committed prefix (blocks `1,\dots,k{-}1`) concatenated with the noised current block `\mathbf{x}^{t}_{k}`; the inner sum runs over the positions `j\in\mathcal{B}_{k}` that the forward process has absorbed to `\mathsf{m}`; and the outer expectation draws a block index `k\sim\mathcal{U}\{1,\dots,K\}` and its time `t_{k}\sim\mathcal{U}(0,1]` jointly with `(\mathbf{x},Z)` from the training set. Two mechanisms make this practical. In training, the loss over all `K` blocks is obtained in a single forward pass over a two-stream input `[\mathbf{x}^{0};\mathbf{x}^{t}]` under a block-causal mask: the clean stream `\mathbf{x}^{0}` supplies each block’s left-context while the noised stream `\mathbf{x}^{t}` holds the tokens to be denoised, so the per-block objectives are computed jointly rather than in a loop. In sampling, the molecule is built one block at a time from left to right; each block is initialized fully masked and completed by a short sequence of denoising steps that, at every step, score all masked positions and unmask only the most confident ones [26]. A completed block is then committed and frozen, and its keys and values are cached so later blocks reuse them instead of recomputing.

We adopt this block-by-block scheme because it suits de novo generation on two counts. It is naturally variable-length (blocks are appended until the molecule ends, so the token length need not be fixed in advance), and because blocks are committed in order, at every step a finalized prefix is available over which the decoder can track the partial molecule’s accumulated mass. That running prefix is precisely what the constraint of the next subsection uses to hold every candidate to the measured precursor mass, while freezing and caching committed blocks keeps inference fast.

### III-D Mass-Shell Constrained Decoding

Nothing in the block-diffusion process ties the growing molecule to the measured precursor mass. Mass-shell constrained decoding adds this tie at sampling time; Algorithm 1 states the full procedure for generating one candidate, and the mechanisms below annotate its individual steps. Its goal is to keep every partial molecule inside the mass shell, the set of molecules whose total monoisotopic mass lies within a parts-per-million tolerance of `M`, and to do so without ever committing to a specific element multiset, that is, without a molecular formula. The constraint is applied by masking the decoder logits at each unmasking step, so it composes directly with the confidence-based sampling of the block-diffusion decoder.

**Mass budget.** We precompute a mass table `\boldsymbol{\mu}\in\mathbb{R}_{\geq 0}^{|\mathcal{V}|}` that assigns every token the summed monoisotopic mass of its heavy atoms, excluding hydrogens and setting the special tokens (BOS, EOS, PAD, MASK) to `0`; we write `\mu_{v}` for the entry of `\boldsymbol{\mu}` at token `v`. As tokens are committed we accumulate the committed heavy-atom mass `h=\sum_{j}\mu_{x_{j}}`, and, letting `\tau` denote the mass tolerance in parts per million (ppm), we write `\delta=\tau\cdot 10^{-6}M` for the tolerance band around the target mass `M`.

**Heavy-atom prune.** At each step we set to `-\infty` the logit of any token whose commitment would push the heavy-atom mass past the upper edge of the shell (Algorithm 1, line 6),

`\text{logit}(v)\leftarrow-\infty\quad\text{if}\quad h+\mu_{v}>M+\delta.` (2)

Heavy-atom mass is a lower bound on total monoisotopic mass, because the omitted hydrogens can only add mass, so a prefix whose heavy mass already exceeds `M+\delta` can never be completed on-mass. Pruning these tokens therefore removes only dead ends. A single scalar comparison enforces the mass constraint without enumerating formulas, and Proposition 1 shows it never removes the true molecule.

**Hydrogen-aware valence interval.** Because `\boldsymbol{\mu}` omits hydrogens, `h` underestimates the eventual total mass by the mass of the hydrogens the finished molecule will carry. To reason about the reachable total mass we bound the hydrogen count from the valence budget of the committed atoms: a connected molecule with `n` committed heavy atoms spends at least `2(n-1)` valence on its heavy-atom skeleton, and the remaining valence is available for hydrogens. This yields a reachable-mass interval `[\,h,\;h+H_{\max}\,m_{\mathrm{H}}\,]`, where `H_{\max}` is the valence-implied hydrogen capacity (with a small slack `h_{\mathrm{slack}}`) and `m_{\mathrm{H}}` is the mass of hydrogen. The interval sharpens the constraint by telling us, in particular, when a prefix is still provably too light to reach the shell even after maximal hydrogen filling.

**EOS coupling.** Termination is coupled to this interval so a trajectory neither stops short of the shell nor overshoots it (Algorithm 1, line 7). We forbid the [EOS] token while the molecule is provably too light and enable it once the mass can reach the shell,

`\displaystyle\text{forbid [EOS]}\quad\text{if}\quad h+H_{\max}\,m_{\mathrm{H}}<M-\delta, ; \displaystyle\text{boost [EOS]}\quad\text{if}\quad h+\mu_{\min}>M+\delta,`

where `\mu_{\min}` is the smallest nonzero token mass. Generation thus grows toward `M` and is allowed to stop as soon as, but not before, an on-mass structure becomes reachable.

**Grammar and validity masks.** A grammar mask and a forbidden-token mask further restrict the support to syntactically valid SAFE at every step, so each committed prefix decodes to a well-formed fragment.

**Validity gate and acceptance.** Rather than terminating at the first sampled [EOS], we parse as we go: after each committed block we decode the current prefix with RDKit and finalize the candidate (Algorithm 1, line 12) the moment it is a valid molecule whose exact, hydrogen-resolved monoisotopic mass satisfies `|\Delta m|/M\leq\tau\cdot 10^{-6}`, where `\Delta m=\mathrm{mass}(y)-M`. A trajectory therefore keeps growing until it reaches a structure that is both valid and mass-exact instead of halting on an invalid or off-mass one, and this ppm test is the exact correctness criterion applied to every returned candidate. The central guarantee of the heavy-atom prune is the following.

**Proposition 1 (Mass-shell safety).** Assume the precursor mass is accurate to the tolerance band, `|\mathrm{mass}(y^{\star})-M|\leq\delta` with `\delta=\tau\cdot 10^{-6}M`. Then, while the SAFE encoding of the true molecule `y^{\star}` is decoded from left to right, the heavy-atom prune in (2) never masks the correct next token. Constrained decoding therefore cannot eliminate `y^{\star}` through this prune.

Proof. The token masses `\boldsymbol{\mu}` are non-negative, and the hydrogen atoms omitted from `\boldsymbol{\mu}` also contribute non-negative mass, so the summed heavy-atom mass of any molecule is a lower bound on its total monoisotopic mass. Let `x_{1},\dots,x_{T}` be the tokens of the true SAFE sequence and let `h_{t}=\sum_{j\leq t}\mu_{x_{j}}` be the committed heavy-atom mass after `t` tokens. Every prefix then satisfies

`h_{t}\leq\sum_{j=1}^{T}\mu_{x_{j}}\leq\mathrm{mass}(y^{\star})\leq M+\delta,`

where the first inequality drops later tokens, the second adds the omitted hydrogens, and the third is the tolerance assumption. At the step that appends the correct next token `x_{t+1}`, the same chain gives `h_{t}+\mu_{x_{t+1}}=h_{t+1}\leq M+\delta`. The prune masks a token `v` only when `h_{t}+\mu_{v}>M+\delta`, so it cannot mask `x_{t+1}`. As this holds at every position, the true continuation is available throughout decoding. `\square`

A single measured scalar `M` therefore keeps generation on-mass without ever specifying an element multiset, and the prune provably preserves the true molecule. Only the hydrogen-aware valence interval is approximate, and it is set conservatively so as not to violate this guarantee. Figure 2 shows this behavior on real spectra: the committed heavy-atom mass climbs and plateaus just below `M`, the fraction of pruned tokens rises as the budget tightens, and EOS coupling enables termination once the mass can reach `M`.

*[Fig. 2: Mass-shell constrained decoding on representative NPLIB1 spectra at four precursor masses `M`. As blocks are committed and frozen, the committed heavy-atom mass `h` climbs and plateaus just below `M`. The heavy-atom mass is a lower bound on the total mass, so the small remaining gap is the hydrogen contribution, resolved at the valence-aware acceptance step. The shell prune in (2) forbids any token that would push `h` past the ceiling `M+\delta` (shaded region), and the fraction of the vocabulary it prunes (dashed, right axis) rises as the budget tightens. EOS coupling enables termination (stars) once the committed mass can reach `M`, which happens earlier for lighter molecules.]*

*[**Algorithm 1**  Mass-shell constrained block decoding (one candidate)]*

### III-E Symmetric Fingerprint-Noise Training

A predicted fingerprint is never exact, so during training we corrupt the conditioning fingerprint symmetrically with probability `p_{c}`. We drop a fraction `\rho_{c}\sim\mathcal{U}(\rho_{\min},\rho_{\max})` of the on-bits and add an equal number of random off-bits, which gives an expected Tanimoto of `(1-\rho_{c})/(1+\rho_{c})`. Corrupting in both directions teaches the decoder to tolerate missing true bits and spurious false bits alike, which matches the error profile of a real encoder better than dropping bits alone.

### III-F Conditioning Diversity

Commit-and-freeze decoding together with the mass-shell constraint makes repeated samples from the same `(\mathbf{f},M)` converge to a single reconstruction. To obtain a diverse candidate set, we perturb the conditioning rather than the sampler: candidate `c` is decoded from `\mathbf{f}^{(c)}=\mathbf{f}\odot\mathbf{b}^{(c)}`, where `\mathbf{b}^{(c)}` applies an independent random dropout to the on-bits. Each perturbed fingerprint commits to a different skeleton, so the `n` candidates cover distinct structures. We keep the candidates that pass the ppm acceptance test and rank them by Tanimoto similarity to the predicted fingerprint `\mathbf{f}`.

## IV Experiments

### IV-A Setup

We evaluate on the NPLIB1 dataset [22] for de novo molecular structure generation from MS/MS. Following the standard protocol, we report exact Top-1 and Top-10 accuracy, the myopic maximum common edge subgraph distance (MCES, lower is better), and the Morgan [30] Tanimoto similarity of the Top-1 and Top-10 candidates. The methods fall into two settings. Formula given: prior systems that receive the ground-truth molecular formula, which fixes the atom inventory and/or hard-filters candidates. Formula unknown: FRIGID and MARLIN, which never receive a ground-truth formula. MARLIN uses the fully formula-free DreaMS [21] encoder, which takes raw peaks only. We also evaluate a MIST encoder featurized with a MIST-CF predicted top-1 formula. In all cases the decoder conditions only on `(\mathbf{f},M)` and candidates are accepted by ppm mass agreement (`\tau{=}10`). All MARLIN and FRIGID numbers are produced by a single inference pipeline with saved per-spectrum predictions. Table I lists the hyperparameters.

TABLE I: MARLIN hyperparameters.

| Component | Setting |
|---|---|
| Block-diffusion decoder |  |
| Hidden size / layers / heads | `896` / `12` / `14` |
| SAFE vocabulary | `1880` |
| Block width `w` | `8` |
| Conditioning |  |
| Morgan fingerprint | `4096` bits, radius `2` |
| Decoder training |  |
| Initialization | warm-start from FRIGID |
| Fingerprint noise `p_{c}` / `\rho_{c}` | `0.5` / `\mathcal{U}[0.1,0.3]` |
| Learning rate (AdamW) | `5{\times}10^{-5}` |
| Batch size / EMA decay | `256` / `0.9999` |
| Mass-shell decoding (inference) |  |
| ppm tolerance `\tau` | `10` |
| Hydrogen-aware valence slack | `4.0` |
| Candidates per spectrum `n` | `384` |
| Conditioning-diversity dropout | `0.3` |

TABLE II: De novo molecular generation from mass spectra on NPLIB1 [22]. Among formula-unknown methods, the best value per column is **bold** and the second best underlined. ^†Reproduced from DiffMS. Tanimoto and MCES are averaged over spectra that produced a candidate.

| Model | Top-1 Accuracy ↑ | Top-1 MCES ↓ | Top-1 Tanimoto ↑ | Top-10 Accuracy ↑ | Top-10 MCES ↓ | Top-10 Tanimoto ↑ |
|---|---|---|---|---|---|---|
| Formula given (ground-truth formula provided to the model) |  |  |  |  |  |  |
| Spec2Mol^† [10] | 0.00% | 27.82 | 0.12 | 0.00% | 23.13 | 0.16 |
| MIST + Neuraldecipher^† [12] | 2.32% | 12.11 | 0.35 | 6.11% | 9.91 | 0.43 |
| MIST + MSNovelist^† [11] | 5.40% | 14.52 | 0.34 | 11.04% | 10.23 | 0.44 |
| MADGEN | 2.10% | 20.56 | 0.22 | 2.39% | 12.69 | 0.27 |
| DiffMS | 8.34% | 11.95 | 0.35 | 15.44% | 9.23 | 0.47 |
| MS-BART | 7.45% | 9.66 | 0.44 | 10.99% | 8.31 | 0.51 |
| MSAnchor | 8.51% | 11.12 | 0.38 | 16.90% | 8.95 | 0.49 |
| MBGen | 12.20% | 7.72 | 0.41 | 22.29% | 6.71 | 0.50 |
| Formula unknown (no ground-truth formula) |  |  |  |  |  |  |
| FRIGID | 13.95% | 12.56 | 0.46 | 23.29% | 9.94 | 0.52 |
| MARLIN (DreaMS) | 16.94% | **6.79** | **0.55** | 23.54% | **5.83** | **0.60** |
| MARLIN (MIST) | **19.18%** | 8.59 | 0.51 | **26.65%** | 7.40 | 0.57 |

### IV-B Main Results

Table II compares MARLIN against prior de novo methods on NPLIB1. The prior methods are listed in their most favorable configuration, in which the ground-truth molecular formula is handed to the model, fixing the atom inventory and supporting hard filtering and re-ranking. Even with that oracle, every prior baseline reaches at most `12.20\%` Top-1 accuracy (MBGen), which MARLIN surpasses without ever using a formula, at `16.94\%` with the fully formula-free DreaMS encoder and `19.18\%` with the MIST encoder. Re-evaluating these baselines in the formula-unknown setting is feasible, by supplying a MIST-CF predicted top-1 formula exactly as we do for FRIGID, but it would only lower them further, so we report each in its favorable formula-given configuration and evaluate MARLIN and FRIGID without any ground-truth formula.

Among the formula-unknown methods, MARLIN holds the top accuracy and Tanimoto ranks. **MARLIN with the DreaMS encoder** is fully formula-free, with no formula predicted or supplied anywhere in the pipeline, and it reaches the highest structural Tanimoto (`0.55` at Top-1), so even when it misses the exact structure its top candidate stays close to the reference. The MIST encoder, featurized with a predicted top-1 formula, instead gives the highest exact accuracy. Both configurations improve on FRIGID in the same formula-unknown setting, most clearly on Top-1 accuracy and on structural quality (MCES and Tanimoto).

### IV-C Ablations

We ablate MARLIN with the formula-free DreaMS encoder in Table III; the same trends hold for the MIST encoder. Removing conditioning diversity, the per-candidate fingerprint perturbation, causes the largest single drop (Top-1 `16.94\%\!\to\!12.83\%`, Top-10 `23.54\%\!\to\!14.94\%`). The cause is intrinsic to block decoding: once a block is committed and frozen, repeated draws from the same `(\mathbf{f},M)` retrace the same skeleton, so the candidate set collapses to essentially one molecule, and with diversity off Top-10 adds little over Top-1. Decoding each candidate from an independently perturbed fingerprint breaks this tie. The same perturbation does nothing for FRIGID: applied there it leaves Top-1 essentially unchanged (`13.95\%\!\to\!14.07\%`) and lowers Tanimoto (`0.46\!\to\!0.40`), because FRIGID already samples each candidate independently, so the perturbation only discards useful signal (Table III, lower group). The collapse is thus specific to the block-diffusion decoder, the same design that affords the mass-shell budget and key/value caching, and conditioning diversity is the fix it needs. Removing mass conditioning (fingerprint only) costs accuracy (`16.94\%\!\to\!14.69\%`): the precursor mass carries usable signal. Removing only the mass-shell constraint while keeping mass conditioning barely changes accuracy (`16.94\%\!\to\!16.44\%`). The constraint is a correctness and efficiency mechanism, not an accuracy lever: it keeps every candidate on-mass and wastes fewer trajectories, but the final ppm acceptance already removes any off-mass candidate. Noise-augmented decoder training (symmetric fingerprint corruption) helps at a matched training step (`13.20\%\!\to\!15.19\%` Top-1), and the MIST encoder gains similarly. One pattern runs across the table: some lower-accuracy configurations reach a higher Tanimoto (fingerprint only peaks at `0.62` at Top-1), because dropping diversity or mass leaves fewer but structurally sharper candidates.

TABLE III: Ablation studies on NPLIB1. Each labeled group removes or adds a single component.

| Configuration | Top-1 Acc. ↑ | Top-1 Tanimoto ↑ | Top-10 Acc. ↑ | Top-10 Tanimoto ↑ |
|---|---|---|---|---|
| MARLIN (DreaMS): remove one component |  |  |  |  |
| full | **16.94%** | 0.55 | **23.54%** | 0.60 |
| w/o conditioning diversity | 12.83% | 0.57 | 14.94% | 0.59 |
| w/o mass conditioning | 14.69% | 0.62 | 19.18% | 0.66 |
| w/o mass-shell constraint | 16.44% | 0.56 | 23.04% | 0.60 |
| Decoder training (matched step) |  |  |  |  |
| without noise augmentation | 13.20% | 0.54 | 16.19% | 0.58 |
| with noise augmentation | 15.19% | 0.57 | 20.42% | 0.61 |
| Conditioning diversity applied to FRIGID |  |  |  |  |
| FRIGID | 13.95% | 0.46 | 23.29% | 0.52 |
| + conditioning diversity | 14.07% | 0.40 | 23.04% | 0.48 |

*[Fig. 3: Qualitative de novo predictions from the fully formula-free DreaMS encoder on NPLIB1. Top: exact Top-1 recoveries spanning the mass range, from a flavone (`284` Da) to a chlorinated coumarin conjugate (`443` Da), with the MARLIN structure identical to the reference. Bottom: representative near-misses, where the Top-1 candidate is a distinct isomer that is essentially fingerprint-equivalent to the reference (Tanimoto near `1`, MCES `2` to `6`). The differences are a lactone position, a ring regiochemistry, and a dipeptide sequence permutation, all classic ambiguities that a tandem mass spectrum does not resolve. Such errors explain why MARLIN attains high structural similarity even when an exact match is missed.]*

### IV-D Further Analysis

**Qualitative examples.** Figure 3 shows representative DreaMS predictions. MARLIN recovers diverse scaffolds exactly across the mass range, and its characteristic failure mode is informative: in the closest cases the Top-1 candidate is a distinct isomer that is nearly fingerprint-equivalent to the reference, differing only by a positional detail such as a lactone or ring regiochemistry, a double-bond position, or a residue order. These are degeneracies that a tandem mass spectrum does not determine, so they bound exact-match accuracy while the predicted structure stays close to the reference. This is the same fingerprint bottleneck that the ablation identifies, now visible at the level of individual molecules.

**Error analysis.** The model rarely returns a wholly unrelated structure. Across the non-exact Top-1 predictions, the candidate remains in the structural neighborhood of the reference, with a median MCES of `6` and roughly `70\%` within an MCES of `10`. The closest of these are the near-identical isomers in Figure 3, and the remainder are close analogues. Errors thus concentrate on fine structural disambiguation rather than gross identity, consistent with the encoder fingerprint, rather than the decoder, being the binding constraint.

**Formula recovery.** The DreaMS variant of MARLIN never uses a molecular formula, yet the correct formula emerges as a byproduct of mass-shell decoding. Its Top-1 candidate carries the true molecular formula for `76.7\%` of all spectra, rising to `96.9\%` on the spectra for which MARLIN returns a candidate. This is comparable to a dedicated formula predictor, MIST-CF, which reaches `82.3\%` top-1 formula accuracy on the same test set. The MIST variant recovers the formula for `72.2\%` of spectra and FRIGID for `32.6\%` in the same formula-unknown setting. Conditioning on the precursor mass and the encoder representation therefore recovers the molecular formula about as reliably as predicting it explicitly, without ever committing to one.

**Performance by molecular mass.** Table IV breaks Top-1 accuracy down by neutral precursor mass into three bins (`<`300, 300–500, and `\geq`500 Da, holding 259, 395, and 149 spectra respectively). The `\geq`500 Da regime is the hardest for every method, and accuracy is generally lower at higher mass, consistent with the larger search space and the looser hydrogen budget for big molecules. The MIST encoder is strongest on small molecules (`<`300 Da), whereas the fully formula-free DreaMS encoder is the most robust at high mass (`11.4\%` at `\geq`500 Da, versus `9.4\%` for MIST and `6.7\%` for FRIGID). The sharp drop above 500 Da motivates a larger-molecule decoder as future work.

TABLE IV: Top-1 accuracy by neutral precursor mass on NPLIB1.

| Method | `<`300 | 300–500 | `\geq`500 |
|---|---|---|---|
| FRIGID | 18.5% | 13.7% | 6.7% |
| MARLIN (DreaMS) | 17.4% | 18.7% | 11.4% |
| MARLIN (MIST) | 27.8% | 17.2% | 9.4% |

**Decoding efficiency.** The block-diffusion decoder is also faster than the full-sequence diffusion decoder it replaces. With the same MIST encoder and a matched budget of `384` decodes per spectrum, on a single NVIDIA L40S, MARLIN decodes a spectrum in `34.1` s on average against `55.8` s for the full-sequence FRIGID decoder, a `1.6\times` speedup that isolates the decoder. Block-causal decoding caches the keys and values of committed blocks instead of recomputing the whole sequence, and the validity gate often finalizes a candidate before the maximum length, so the per-spectrum cost is lower despite the added mass-shell bookkeeping. These times measure the decoder alone and exclude the MIST-CF top-1 formula prediction and the peak-to-subformula assignment that both MIST-CF and the MIST encoder require, a substantial additional cost. The fully formula-free DreaMS encoder reads raw peaks and avoids this dependency entirely, so its end-to-end efficiency advantage is larger than the decoder-only comparison suggests.

## V Conclusion

We presented MARLIN, a system for de novo molecular structure elucidation from tandem mass spectra that operates without a ground-truth molecular formula. MARLIN predicts a molecular fingerprint from the spectrum and generates structures with a mass-shell constrained block-diffusion decoder conditioned on the fingerprint and the measured precursor mass, accepting candidates by exact ppm mass agreement. The mass-shell constraint keeps generation on-mass without an element multiset and provably never excludes the true molecule, and a self-supervised spectral encoder lets the entire pipeline run with no formula anywhere. On the NPLIB1 benchmark MARLIN is the strongest among methods evaluated without a ground-truth formula. By elucidating structures directly from the spectrum, MARLIN addresses a practical bottleneck in untargeted metabolomics and natural-product discovery, where the molecular formula is often unavailable. Promising directions include scaling the mass-shell decoder to larger molecules through a hydrogen- and formula-aware mass budget, and further improving encoder fingerprint quality, which most directly governs end-to-end accuracy.

## Code and Data Availability

All experiments use the public NPLIB1 benchmark. Code and trained models will be made available upon publication.
