---
date: 2026-10-04
line: legacy
arm: inverse-model-static-batches-packed-spectra-muon
status: completed
result: inverse engineering: static graphs + packed spectra 35 -> 28.0 ms/step (1.25x), recipe costs 6%; plain Muon without weight decay diverged after ~7 epochs, so decoupled decay (muon_wd .05) added
topics: inverse, speed, training-recipe
moved_from: ABLATIONS.md line 2473 at b2b89c7b
---
### Inverse model: static batches, packed spectra, Muon (engineering + recipe)

The inverse trainer moved to the forward model's machinery (`casmi.cuda_graph`, `casmi.training`):
static `InverseShape` batches in one flat buffer, the whole step (forward, loss, backward, clipping,
optimisers, EMA) as one CUDA graph, the evaluation forward graphed in the same pool. Captured and eager
steps agree bitwise for Muon and NorMuon (test). Changes that are not pure engineering:

* **Dense first layer.** The fingerprint EmbeddingBag became a dense GEMM over densified log1p counts
  (identical in float64, test). The bag gathered about 8 GB per batch and its backward was
  atomics-bound; the GEMM is deterministic.
* **float32 contrastive logits.** bf16 quantised scale * cosine in steps of up to 0.4 at scale 100.
* **Packed spectra.** Spectra are packed first-fit-decreasing into 136-token rows (one capped
  spectrum, or several small ones) with attention restricted to each spectrum. Training spectra average
  88 of 129 tokens (half are capped at 128 peaks), so a third of the padded layout was padding; packed
  rows are 90 % full. Longer rows pack no better and cost more attention: at 264 tokens, linear work is
  0.72x the padded layout but attention is 1.4x. At 136 both are 0.74x. Embeddings match the old padded encoder
  to 1.5e-7 on real spectra with the v1 weights. A spectrum that fits no row of a training batch leaves
  the loss; the row budget is the most any of 256 sampled batches needs, 189 rows.
* **Muon on hidden matrices, AdamW on the rest, EMA.** AdamW-only is gone; the optimizer is `muon`
  (default) or `normuon`.

* **The forward model's transformer recipe.** Both models now share one block
  (`casmi.transformer.TransformerBlock`): QK RMS-norm, zero-initialised residual output projections
  and ReLU² MLPs, all on by default. The inverse block applies dropout to the attention weights and to
  both residual branches. The old torch layer also applied it inside the MLP, which this drops. Older
  inverse checkpoints were migrated to the block's parameter names with the recipe flags off. That
  reproduces the old layer exactly (test), and their embeddings match the old code to 1.5e-7. Job
  11101 (`runs/inverse/v2`) is the v2 baseline without the recipe. `runs/inverse/v2_recipe` is the
  same run with it, so the pair isolates the bundled recipe. The logit soft cap does not carry over:
  inverse logits are scale * cosine, already bounded by scale <= 100. The recipe costs 6 % in step
  time (29.7 ms, against 28.0 ms without it).
* **Per-module gradient norms** (`grad/spec`, `grad/mol`, `grad/log_scale`) are logged as in the
  forward model.

**Muon needs weight decay.** The first v2 inverse run (job 11083, plain Muon, no decay) diverged
after about 7 epochs: gradient norm 2.4 to 75, loss rising, isomer MRR falling. Every hidden matrix had
grown about 10x in RMS. An orthogonalised update has a fixed size whatever the weight's norm, so without
decay the norms drift up without bound. Decoupled decay (`muon_wd` 0.05, lr-scaled) now applies to
plain Muon as well as NorMuon (cautious there), for the forward model too.

Throughput (256 spectra, 15 decoys each, compute-bound): 35 ms/step padded, 28.0 ms packed (1.25x),
3.3 GiB reserved. The loader manages 222 batches/s. Masked attention backward is the largest kernel
(17 %): the memory-efficient kernel, because attention dropout rules out flash. Flash varlen attention
over a flat token stream would remove the mask and the row slack, but only without attention dropout,
which is a recipe change to ablate first.

