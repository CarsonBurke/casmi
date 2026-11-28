---
date: 2026-11-27
line: specworld
arm: generator-v1
status: completed
result: One-shot graft menu limited W1 disjoint @16/@48 to 19.6%/21.0% vs V5 54.4%/64.5%; NP500 5.4%/5.8% vs 10.2%/15.4%; z_np 1.0%/1.0% vs 1.0%/1.5%.
topics: writer, generation, metric-key, c3-absent-truth, training-recipe, eval-protocol
scratch: data/tmp/specworld_generator_20261127
---

## 2026-11-27: generator-v1 (specworld)

`records find 'SpecWorld Editor'` found the [local editor preregistration](2026-11-27_specworld_editor-v1.md), whose training and held read remain unrun. This arm samples full structures in one pass and trains with supervised marginal exact-key likelihood. Measure the action-menu reach ceiling before comparing the learned policy to V5 SFT. A low ceiling attributes misses to legal-action support before testing network depth. Use the same frozen blind formula menus and raw prefix budgets on W1 disjoint (439), NP500 (500), and z_np (204), with one-shot distinct offers reported separately. Count missing or unreachable queries as misses. H2 stays sealed.

Condition four residual blocks on seed atom, peak-shift, atom-error and signed unexplained-spectrum evidence. Fit the sum of probability across every formula-valid path to the training truth rather than supervising an arbitrary path. One grouped categorical race emits up to 24 distinct admissible keys without replacement before a single joint judge pass. Export measured V4 fit offers with the generator's parameters frozen, then train the judge confidence heads on exact metric-key correctness and Morgan Tanimoto. Raw 16/48 measurement uses IID draws from one frozen logit slate, matching the old baseline's draw accounting.

The required unified upstream fit reached update 2,000 in 28063 and failed on a reversed checkpoint serializer call before creating a checkpoint. Retry the identical admitted training workload with the verified formatter fix. Analytic work is 4,000 forward/backward updates on signed eight-query, up-to-16-candidate bags, including matched wrong controls. The real profile measured 54 ms median GPU time and 0.48 ms mean wait at the same width. The interrupted fit's dynamic shapes reached about 18 GiB CUDA use and 4 GiB host anon. Expect 170–260 GPU lease seconds plus checkpoint IO and declare 20 GiB VRAM and 6 GiB host. The generator profile and fit require the resulting shared-latent checkpoint and measured linked seed roles.

Shared fit 28068 wrote the 4,000-update shared checkpoint in 279.6 s, with 49.0 ms median GPU time, 17.31 GiB allocator reserve and 4.13 GiB host anon. Its step-2,000 checkpoint round-tripped. The generator read uses the native signed drawing for each seed so the graft site uses the exact cached atom index.

Prepare 1,024 measured pairs and the fixed 1,143 held queries. Cap complete action paths at 128 per query. This bounds the product work at 277,376 eligible slots before policy scoring, with one native graph cut pass per source drawing and key lookup per distinct product. Expected compute is 0.5–2 CPU-hours with four workers, declared at 10 GiB host, including shared packed input mmap views and Zstd output batches. Treat exact-hit menu coverage as an intermediate result. If it falls below the archived SFT reach, model depth cannot bridge that support gap for this arm.

The 32-update profile reads batches of up to four reachable signed queries. Each update needs at most 16 seed encodes and one forward/backward pass through the generator on at most 512 action paths. The shared trunks and physics run forward only. The measured upstream 49 ms per update on up to 128 candidates puts the expected kernel work at 0.5–5 GPU seconds, plus signed input loading, launch and collation time. Declare 6 GiB host and 8 GiB VRAM for the real profile. The held read uses the archived blind formulas and up to nine acquisitions, but the generator can condition on up to four admitted analogs per query. The archived writer uses one.

Signed preparation 28081 produced all 2,167 query menus, using 0.689 CPU-h and 4.01 GiB host anon. The fit has 21,865 legal paths after vetoing 55 embargoed paths. Its exact key is legal for 346/1,024 queries. Fit on that reachable subset for eight complete passes, 696 updates at batch four, with the full denominator preserved for rollout export. Held W1, NP500, and z_np menus contain 4,486, 5,952, and 2,346 paths, respectively. One NP500 query lacks an admitted analog.

Profile 28121 completed all 32 GPU updates but hit an existing `profile/` from a concurrent experiment before writing its receipt. Preserve those files. Use the dedicated `guarded_graft/` subdirectory for the retry, fit, held read, and confidence export.

Profile 28123 verified menu reachability on all 128 sampled rows. The updates took 4.30 s, 134 ms per batch including collation, at 2.95 GiB CUDA reserve and 1.79 GiB anon. At this rate the 696-update fit needs about 93 s in its batch loop. The paired read needs at most 287 frozen encodes, one scoring pass per minibatch, and both samplers on the resulting logits. The 1,024-query rollout export needs 256 frozen encodes and one signed Morgan label per sampled offer. Budget 35–80 GPU lease seconds for the held read and 40–150 for export including fingerprint IO; the lower bound from the profile throughput is 34–39 s before startup at comparable batch width.

## 2026-11-27: supervised fit and blind read

Fit 28124 ran all 696 updates on 346 distinct reachable fit pairs, for 2,768 supervised row visits. The batch loop took 48.46 s with 4.30 GiB CUDA reserve and 1.87 GiB host anon. Mean marginal exact-key NLL went from 1.79 in the first 50-update block to 1.42 over the last 46 updates. [Fit receipt](../../data/tmp/specworld_generator_20261127/guarded_graft/fit/fit.json)

Held read 28127 used frozen acquisitions and top-three formula menus from the archived blind V5 SFT read. Paired intervals resample queries. Reported milliseconds per query include collation and both samplers over the prebuilt legal menu.

| Panel | n | V5 R@16 / @48 | Graft R@16 / @48 | Paired Δ@16 [95% CI], pp | Paired Δ@48 [95% CI], pp | Menu ceiling | Mean issued keys | ms/query |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| W1 disjoint | 439 | 54.44% / 64.46% | 19.59% / 20.96% | −34.85 [−40.09, −29.83] | −43.51 [−48.75, −38.50] | 22.10% | 5.60 | 15.78 |
| NP500 | 500 | 10.20% / 15.40% | 5.40% / 5.80% | −4.80 [−7.40, −2.40] | −9.60 [−12.60, −6.60] | 6.00% | 5.06 | 15.00 |
| z_np | 204 | 0.98% / 1.47% | 0.98% / 0.98% | 0.00 [−1.96, +1.96] | −0.49 [−2.45, +1.47] | 0.98% | 4.78 | 13.27 |

One-shot distinct recovery reached the entire menu ceiling on all three panels before DB novelty filtering. Only 63.78%, 44.20%, and 45.10% of raw slots were filled on W1, NP500, and z_np, respectively. The finite grammar and action cap bind coverage even under perfect ranking. The timing excludes action-menu construction, and the read measures standalone candidate recall before joint judging. [Held receipt](../../data/tmp/specworld_generator_20261127/guarded_graft/eval/report.json)

Export 28126 stopped before sampling because the autocast helper requires an explicit `fp32` argument. The retry uses the same checkpoint, plan, and seed, with BF16 selected explicitly for both export and confidence fitting.

For the confidence fit, visit each export row group once. The analytic work is one cached molecular graph and two-cut fragment read per distinct offered structure, at most 16 admitted database rows plus 24 generated rows per query in the joint bag, and one Judge optimizer update per group. The shared fit measured 49 ms of GPU work per update on at most 128 candidate rows and includes more trainable modules. With up to 160 rows here, reserve 15–35 s for core GPU work and measure the separate host cost of packing and first-time cache fills. Declare 12 GiB VRAM and 6 GiB host for the joint confidence path.

## 2026-11-27: detached confidence training data

Export 28130 wrote 8,867 distinct-per-query offers in 253 nonempty row groups from the 1,024 signed fit queries. Of 748 queries that emitted an offer, 333 emitted their exact truth key. The 8,534 wrong-key offers averaged Morgan Tanimoto 0.443 to the measured truth, and some reached 1.0. No offer failed the export embargo recheck. Export took 156 s and 202 CPU-s with 1.83 GiB peak anon. [Export manifest](../../data/tmp/specworld_generator_20261127/guarded_graft/rollouts/manifest.json)

Confidence fit 28138 visited all 253 groups once and wrote a native joint-model checkpoint. Mean training rank loss was 2.3849 and the bag-balanced Morgan MSE plus exact Brier loss was 0.1501. The fit used 209 s wall, 285 CPU-s, 2.08 GiB anon and 21.2 GiB peak device memory, above the 12 GiB forecast. Use the measured device peak for any repeat of this workload. CPU verification 28141 checked the checkpoint digest, strictly loaded the native model, and verified finite confidence weights. This run measures the training path only. Held calibration, joint ranking gains, and spectrum-shuffled controls remain unevaluated. H2 stayed sealed. [Confidence manifest](../../data/tmp/specworld_generator_20261127/guarded_graft/confidence/manifest.json)

## 2026-11-27: integration rebase

Rebased onto `4654e5ff`. The typed editor contract takes the shared states and signed action menu directly. The end-to-end test verifies that sampled proposals enter the joint judge while generator parameters receive no gradient from judge scoring. The joint model defaults to exact-only confidence when enabled and loads the measured two-target confidence checkpoint by its stored head width. CPU job 28150 loaded both signed checkpoints on the rebased code without changing provider custody. All 81 focused tests passed in job 28149. The GPU results above are from the original measured run.
