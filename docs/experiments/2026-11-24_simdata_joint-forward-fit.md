---
date: 2026-11-24
line: simdata
arm: joint-forward-fit
status: running
result: "Matched library-free acquisition and rearrangement fits queued from the guard-v2 compact inputs."
topics: forward-model, np-chemistry, training-recipe, spectrum-density, likelihood-q, compute-infra
---

## 2026-11-24: joint-forward-fit (simdata)

Two fresh fits share guard-v2, compact training owners, schedule, and acquisition augmentation. Train both graph forward models without library tags. The cuts arm retains the original cut/H-shift/water-loss support. The rearrangement arm adds the graph/acquisition-conditioned palette with a learned mixture share inside the same Gaussian observation law. The 20%/10%/70% cap mixture trains one-, two- and up-to-four-scan bags. In a quarter of scans apply an intensity floor drawn log-uniformly between .5% and 10% of the base peak. Hide CE in 15% of scans, or retain one of the actually observed stepped CEs in another 25%. Validation uses untouched spectra. [Prior sparse evidence](2026-11-23_omni-scale_w1-rank-losses-predicted-support.md) · [Support](2026-11-24_simdata_rearrangement-support.md)

**Prediction before the CUDA fits.** Both runs should improve internal selection LL by more than .5 nats per scan from their first reads. On matched np500 candidate lists, the acquisition arm should read .55 [.48,.62], and rearrangement minus acquisition +.010 [-.012,+.044]. H1 acquisition arm MRR@25 .175 [.10,.25], with the additional residual head around +.010 [-.025,+.060]. Expect higher cosine and entropy similarity on held measured NP spectra, especially where the palette reaches a peak outside bond-cut support. The formal promotion gate remains +.05 over both incumbent likelihoods on np500, a clear H1 lift, and independent fidelity on np500/clean z. The fixed formula-only behavior of the palette must be checked separately before crediting isomer separation.

**Cost.** Existing native admission `24801` achieved 129.2 ms per full step with 6.7 ms device collation, 2.8 GiB host anon and 14.7 GiB VRAM peak. Cold compile left 14% busy over the qualification lease. For these 30-epoch arms the useful minimum is ~75 GPU-s for the sampled acquisitions and selection reads at the earlier archived native compute rate. Forecast ~140 GPU-s (acquisition) and ~170 GPU-s (rearrangement) combining actual compact shape rates and measuring cold compile, dispatch and I/O separately. Declare 4 GiB host and 18 GiB VRAM for acquisition. Rearrangement adds 142 MiB query-independent resident records plus the head/matching tensors, forecasting 15.7 GiB VRAM and 3.0 GiB peak host anon, declare 20 GiB and 4 GiB. Minimum about 11 GiB device and 0.8 GiB host. CPU minimum .02 CPU-h for scheduling and checkpointing, forecast .06–.09 CPU-h including compilation. Use two CPUs and 16-minute job caps to allow graceful 14-minute slices. No training or geometry construction outside the audited inputs.

### 2026-11-24 · admission audit before either fit started

Cancelled `24819` before start after independent source review. The current launcher requires the actual guard-v2 manifest rather than the weaker forward-refit format alone. Native capacity checks split a batch if the one-scan sampler discovers wider windows than the original census. Missing geometry remains fatal. The likelihood reduction handles empty groups with zero gradients and preserves invalid numerics. Same scientific predictions and caps apply to the reviewed snapshot.

Test run `24816` left CUDA visible inside its CPU lease. Several existing GPU-marked tests ran and a CPU AdamW test detected the visible accelerator and tripped the test harness. Rechecked with CUDA hidden and `-m 'not gpu'` in `24818`; keep accelerator tests on declared GPU leases.

Jobs `24820` (acquisition-only) and `24821` (rearrangement), both `8f16c54139f6`, wait on the fresh cuts-only fit. The held scoring replay checks the palette receipt against the training geometry before scoring any residual checkpoint.

`24802` peaked at 12.4 GiB VRAM. Updated `24820` to 16 GiB and `24821` to 17.5 GiB while queued, using the measured training peak plus margin for the augmentation and residual buffers. `24834` is the three-arm H1 score and held-spectrum fidelity job.

The cuts-only checkpoint retains the archived recipe's library embedding. The acquisition arm changes library input as well as the acquisition sampler and augmentation. The rearrangement-versus-acquisition comparison holds library input fixed and estimates the added residual emission effect under that recipe.

### 2026-11-24 · terminal checkpoint handoff correction

Caught a launcher defect before either treatment fit started. The native trainer emits exit 3 when autocull selects a terminal checkpoint (as in the cuts-only run). The treatment wrapper would have treated that as a failure and skipped all downstream reads. Match the guarded refit wrapper's handling of that exact exit and require a completed or culled run receipt with `best.pt`, so a paused or failed fit cannot open the gate. Cancel the untouched queued fits and rebind their dependents. The scientific predictions, fit inputs, numerical implementation, and resource limits above apply to the replacement commands.

Replacement fits `24850` (acquisition) and `24851` (rearrangement) share snapshot `1288a3620af9`. The untouched attempts `24820` and `24821` were cancelled before start.
