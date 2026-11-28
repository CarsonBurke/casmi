---
date: 2026-11-27
line: specrefine-rl
arm: grpo-v1
status: completed
result: "Kill v1. W1 disjoint blind top-three raw R@16 .5444→.4624 and R@48 .6446→.6082 (paired 95% Δ [−.1230,−.0410] and [−.0683,−.0046]) despite valid distinct keys@48 25.62→32.37. NP500 R@16/.48/.100 .102/.154/.202→.098/.144/.186. Fixed W1 disjoint three-engine union 304→297/439, and equal-budget re-edit 20→21/43 strict near misses (CI crosses zero). W1 gated treatment rescore cancelled."
topics: writer, training-recipe, generation, metric-key, c3-absent-truth, eval-protocol
scratch: data/tmp/specrefine_rl_20261127
---

## 2026-11-27: grpo-v1 (specrefine-rl)

### Prior findings searched

`records find GRPO` found the 2026-11-21 edit-search brief, which describes GRPO as untested. The [V5 record](2026-11-27_writer-analog_analog-v5-24k.md) distinguishes NP500 oracle-formula flat draws from blind W1 formula routing. The [W1 rescue](2026-11-27_writer-analog_w1-c3-rescue-v5-24k.md) ranks unique candidates after 512 draws, so its candidate-rank read cannot serve as a raw 16/48-draw control.

### Predictions and fit

Four spectra per update, 16 draws each. Use the measured subset of the original guarded V5 fit and its clean analog bank, with V5 acquisition augmentation. The lead directed a measured-only GRPO update to keep synthetic targets and isomer analogs outside the new fit; the shared V5 initializer has synthetic ancestry. The population preflight checked 1,677,389 measured training scans, 248,758 measured training owners and 248,602 clean analog owners. W1/NP500/H1 readout keys have zero overlap with these owners. The measured owner keys are contained in the WPack2 population excluded by the sealed split's published exposure proof. The pack and analog manifests bind the original scan guard and copy closure. No sealed split files are inputs, and the measured preflight does not independently compare sealed scan-copy IDs.

Divide all positive credit for a chemical identity by its group multiplicity. Include exact formula, metric-key hits and dense Morgan Tanimoto. Fit two token-level PPO passes per group on the sampled nucleus at temperature .95 and top-p .95. Anchor the legal-token distribution to the frozen reference by exact reverse KL at .03. Freeze the evidence and context encoders together with FormulaHead, so the blind formula path has identical weights in both arms.

Predict more distinct valid formula identities per draw. Recall may lag if the reward mainly increases low-value diversity or draws similar compounds weakly constrained by the spectrum. The paired blind read decides whether to promote. Check @16 and @48 on W1 parent-absent disjoint and NP500 with the same draw order, prompt routes and scoring rules for both arms. Report W1 strict, pruned and present controls, and NP500 @100. The independently defined 204-query clean-z natural-product panel is a separate diagnostic.

### Compute prediction

The work per update is 64 KV draws, one frozen encoder pass over four prompts, and one reference plus two policy teacher reads with two backward/optimizer passes. At the archived Q32 throughput of 120–160 draws/s, decode alone implies an optimistic 400–533 GPU ms/update (480–640 GPU-s for 1,200 steps); the new shape and smaller batch require direct measurement. On the CPU, 64 uncached decoys at the registered mean of 30 ms/key cost up to 1.9 CPU-s/update before spelling reuse, shared key hits or overlap with reference scoring. Profile 20 representative updates after all three length buckets warm. Forecast 5.5 GiB peak host anon and 8 GiB VRAM including compilation, with 7 GiB host and 10 GiB VRAM declared. Two fp32 model states require 0.46 GiB; the remaining floor is decoder optimizer, KV and backward activations plus worker and compiler state. Reprice the full fit from measured update phases and peaks before queuing.

### GPU profile

Job 27870 completed 20 timed updates at 1,127 ms/update after compiling all three buckets. It measured 4.1 GiB host anon and 4.22 GiB reserved CUDA memory. Formula validity was 84.69%, distinct keys averaged 8.63/16, and measured-fit pass@16 was 73.75%. These describe the four-prompt online batches during profiling. The decisive fit uses 1,000 updates for a projected 1,127 GPU-s plus warmed startup variance, at 6 GiB host and 6 GiB VRAM.

### Blind read protocol and compute

W1 uses the archived hybrid library/isomer routes with six draws per slice and round-robin draw prefixes. Each top-one or top-three view has exactly 48 draws and shares overlapping slices with the other view. NP500 fixes a blind V5 FormulaHead menu for both arms. The separate z_np diagnostic uses the three leading formulas from its signed fitted menu. Each NP slate assigns the 100 draws in formula-rank round-robin order (34/33/33). Both arms use matched sampling seed and temperature 1.0.

Use the common frozen V5 writer score for the 16-slot W1 issue gate on both arms. This isolates generator-induced displacement at p_absent ≥ .45 and a strict score margin above K128. Report expected-tie MRR with the original present-control expansion by scope. W1 promotion requires a positive paired 95% recall interval and increased unique-key count at both raw budgets on the disjoint parent-absent scope and NP500, with no increased present-truth displacement. The fixed three-engine comparison assigns 16 draws each to V4, V5 or GRPO, and the archived W1 CoreDecorator route.

Per W1 arm the minimum is 58,872 raw draws across 892 queries and 11 shared routes, compared with the published 628k-draw 287.5 GPU-s baseline. Linear extrapolation is 27 GPU-s for decoding, plus context assembly, seed simulation and first-use kernel compilation. Forecast 4.5 GiB host anon and 7.0 GiB reserved CUDA, declare 6 GiB/9 GiB. NP500 and z_np together use 70,400 draws per arm and one frozen formula-menu computation, with optimistic decode cost 32 GPU-s at W1's historical throughput. Formula and analog encoders, different width buckets and compile add overhead. Forecast 3.5 GiB host anon and 4.5 GiB reserved CUDA, declare 5 GiB/6 GiB.

### Re-edit diagnostic protocol

Use the highest V5-scored admissible candidate from the first 16 W1 blind top-three draws as a draft. Freeze every draft before reading truth similarity. Condition the unchanged V5 writer on that draft at the identical formula, with a V4 forward simulation supplying standard isomer-slot alignment. Replace the remaining 32 independent draws with 32 same-formula re-edits. Read the parent-miss subgroup where the initial 16 missed and the chosen draft has Morgan Tanimoto ≥ .60. Compare re-edit recovery with the original one-shot continuation under the same 48-draw budget.

The re-edit minimum is one cached graph per distinct draft, two forward spectra per covered draft, and up to 16,992 KV draws. Use the W1 SFT rescore results already needed by the promotion gate. The historical 287.5 GPU-s per 628k draws implies an optimistic 8 GPU-s for decode, plus one small forward batch, context assembly and graph startup. Declare 5 GiB host and 6 GiB VRAM for that stage.

### Decisive fit

Job 27874 completed 1,000 updates in 717 seconds (717 ms/update) at 3.7 GiB peak host resident and 4.15 GiB reserved CUDA memory. The last 20 updates showed 91.17% exact-formula validity, 9.76 distinct keys per 16 draws, 72.50% pass@16, and legal-token reverse KL .0901. First-pass cached-rollout vs teacher logp differed by .0077 nats per sampled token on average, and .77% of active tokens crossed the PPO clip range. The checkpoint retains the frozen FormulaHead and its evidence/context path.

### Re-edit measured read

Jobs 27893, 27897 and 27902 froze 528 of 531 admissible W1 parent-miss drafts and completed every second-pass draw, with no truth filtering in draft selection. At 48 total draws, the re-edit recovered 21/43 strict scored-draft near misses versus 20/43 for one-shot continuation. The paired difference was +2.33 pp [−11.63, +16.28]. On disjoint near misses it recovered 17/37 versus 16/37, +2.70 pp [−10.81, +16.22]. The read leaves the direction of the effect unresolved.

### Blind measured read and decision

The paired raw-draw ledger is `data/tmp/specrefine_rl_20261127/eval/paired_prefix.json`. Arrows show SFT → GRPO. Formula-validity and distinct-key columns below are at 48 draws. The ledger also records both at 16 draws, counts distinct keys before formula filtering, and includes the 91-query disjoint pruned read.

| Panel | n | Recall@16 | Recall@48 | Recall@100 | Formula-valid rate | Distinct formula-valid keys |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 parent absent, disjoint, top one | 439 | 58.09% → 49.43% | 64.92% → 62.41% | | 82.89% → 92.26% | 21.45 → 26.49 |
| W1 parent absent, disjoint, top three | 439 | 54.44% → 46.24% | 64.46% → 60.82% | | 75.75% → 88.70% | 25.62 → 32.37 |
| W1 parent absent, strict, top three | 531 | 54.99% → 47.27% | 65.35% → 61.02% | | 76.28% → 88.91% | 25.54 → 32.07 |
| W1 K128-pruned, strict, top three | 111 | 7.21% → 4.50% | 9.91% → 10.81% | | 64.13% → 81.01% | 27.75 → 33.41 |
| NP500, blind FormulaHead top three | 500 | 10.20% → 9.80% | 15.40% → 14.40% | 20.20% → 18.60% | 56.12% → 75.91% | 24.88 → 33.76 |
| z_np, signed fitted top three | 204 | 0.98% → 1.47% | 1.47% → 2.94% | 3.92% → 3.92% | 49.58% → 65.96% | 22.21 → 29.75 |

W1 disjoint top-three recall differences were −8.20 pp [−12.30, −4.10] at 16 and −3.64 pp [−6.83, −0.46] at 48. NP500 differences were −0.40 pp [−2.80, +1.80], −1.00 pp [−3.60, +1.60], and −1.60 pp [−4.60, +1.40] at 16, 48 and 100. Both NP denominators include one unreadable prompt as zero. The V4 + writer + CoreDecorator portfolio at up to 48 raw draws fell from 304 to 297 hits on 439 disjoint misses and 370 to 362 on 531 strict misses.

The exact recall gate failed. The lead cancelled the treatment's frozen-V5 W1 rescore (27907) before dispatch, leaving gated MRR and present-truth displacement unmeasured. The report represents both as null. Draw jobs were 27875, 27878, 27884, 27886, 27889 and 27892. Exact-key jobs were 27881, 27901, 27903 and 27904. Portfolio read 27915 and focused regression job 27887 succeeded (62 tests).

The v1 reward can rank a wrong singleton above repeated truth draws before normalization. Eight copies of the exact truth each receive 4.5/8 = .5625. A formula-correct wrong singleton at .60 Tanimoto receives 1.10. The measured validity and diversity improvements alongside lower exact recall are consistent with redistributing mass this way. This comparison binds the joint measured continuation and objective. It does not isolate the split credit, similarity term, or measured-only continuation individually.
