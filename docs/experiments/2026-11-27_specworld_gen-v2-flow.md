---
date: 2026-11-27
line: specworld
arm: gen-v2-flow
status: completed
result: All three two-evaluation student conditions and the four-field teacher reached 0/768 exact keys at 16 draws on locked V4 development. Student connected formula-valid yield was 0.54–0.60% versus 1.07% for the teacher and 763/768 exact oracle reconstructions. Spectrum plus analog student averaged 0.70 ms neural and 294 ms with chemistry per query.
topics: generation, architecture, training-recipe, writer, eval-protocol
scratch: data/tmp/specworld_gen_v2_20261127
---

## 2026-11-27: learn the signed conditional molecular latent prior

[Gate 1](2026-11-27_specworld_gen-v2-gate1.md) passed with 2,764/2,773 exact and connected formula-valid locked reconstructions. Freeze the selected encoder and decoder, and materialize each signed molecular target latent once. All prior arms reuse the same atom slots, true formula hypotheses, latent cache and projected whole-graph readout. The internal V4 development key split excludes all 3,740 held key/owner roles and every held copy root from gradient acquisition and donor roles. The first analog condition uses the archived measured K32 rankings from a formula-conditioned retrieval procedure. A guard filters all ineligible donors before taking eight. The reference includes measured query/donor peaks and same-adduct shifts. Report coverage and any shortlist that exhausts after filtering. At this gate no held-label analogue lookup, pretrained substructure signal, or gradient flow reaches the frozen autoencoder. H2, W1, NP500 and z_np remain sealed.

Fit an eight-block 192-wide vector field onto the 32-wide atom latents using supervised straight-line rectified-flow matching. Reuse one SpecAnalogTrunk for peak, query and analog-shift states. Uniform train modes supply formula only, formula plus spectra, and formula plus spectra and signed analogs. For distillation, freeze the teacher and shared trunk, generate four-step endpoints under the same evidence and regress the student's one-pass endpoint to those endpoints. The served student uses one vector-field evaluation and one neural graph decode. A budgeted all-pair projection handles missed exact formula and connectivity constraints.

Fit a maximum of 24,000 teacher and 12,000 student updates at B32 on the signed gradient set. Look every 800 updates on the 967 selection owners using fixed latent noise, times and mode assignments. Select minimum held objective. Stop after four looks with less than .2% improvement, following minimum counts of 6,000 for the teacher and 4,000 for the student. Profile both paths first using representative real-data batches. Compare oracle, formula-only, spectrum, and spectrum-plus-analog under identical formulas and 16 paired noise draws on 768 locked development owners stratified by atom size and cycle rank. Report exact metric-key reach, validity, distinct valid keys, support and full measured latency. Prediction is that formula-only can learn a molecular prior, with spectrum-conditioned lift on exact reach when spectral evidence identifies an attachment mode. The 99.7% oracle result establishes readout capacity. It places no lower bound on the sampled prior's accuracy.

### Analytic compute before queueing

The latent cache requires one four-block encoder forward on each of 240,400 signed owners. At 26 heavy atoms per owner this is about 10 TFLOP of encoder matmuls including local graph projections and attention. Packed FP16 atom latents plus uint8 elements require roughly 388 MiB at that atom count, plus 1.84 MiB of offsets. Keep one resident batch, the 8.1 MiB frozen checkpoint and the signed mmap views. Gate-1 model/profile host anon was 2.35 GiB. Admit the cache build under 4 GiB host, 2 GiB VRAM and four CPUs, with a three-minute limit based on the observed cold profile plus about 1,880 encoder-only batches and one sequential hash of the outputs.

At B32, A26 and P144 the field and shared trunk linear layers need about 17.7 and 87 GFLOP per teacher update, including backward. The student's four teacher forwards add about 23.6 GFLOP to one student update. The frozen trunk read removes its backward cost. Use a 12-warm/20-measured profile to set fit declarations and quantify actual padding, time and memory. The development read writes at most 37,632 real-slot decoder rows. Its CPU floor is one certification per raw graph plus the projection work for failed ones. Keep disk I/O outside serving latency and report fallback misses at the 10 ms budget.

### Frozen cache and guarded role preflight (28228, 28232)

The frozen cache contains 5,824,513 slots over all 240,400 signed owners, with 372,768,960 bytes of FP16 latents, 5,824,641 bytes of element slots and 1,923,336 bytes of offsets. One admitted build took 30.54 wall seconds and peaked at 1.89 GiB host anon. The latent digest starts `a431e5818aa9`.

The role audit retains 236,586 fit owners after excluding 74 with archive evidence that shares held physical copies. It verified 967 selection and 2,773 locked owners. Measured signed donors cover 135,913 fit owners (666,127 slots), 539 selection owners (2,605 slots), and 1,628 locked owners (7,946 slots). Eight real batches per split validated acquisition collation and the guarded donor peaks. Warm fit collation was 8.96 ms median on the checked B32 batches. Initial CPU preflight used 7.66 CPU-s and peaked at 1.04 GiB anon. Profile 28233 verifies the whole training path under the recorded bindings.

### Teacher update profile (28239)

The initial path sent `cuda:0` tensors through blocking spectral uploads. Stop 28233 after diagnosing the per-field host wait and use pinned nonblocking transfers for indexed CUDA devices as well. The corrected profile measured 12.61 ms median CUDA and 32.24 ms median synchronized wall, with 0.045 ms median loader wait. A new shape compiled during the recorded warm window, taking 22.14 seconds. The largest other wall observation was 52.63 ms under shared load. Median unpadded/padded matmul estimates were 110.23/111.77 GFLOP. Peak host anon was 2.05 GiB and CUDA reserved was .482 GiB. Optimizer and EMA state floor is 143,012,480 bytes. At 24,000 steps the median implies 303 device seconds and 774 synchronized wall seconds. The 24-minute cap covers 1,263 seconds at the largest noncompile observation plus observed setup, additional shapes, held checks and variance. Fit admission is 4 GiB host, 2 GiB VRAM and four CPUs.

The locked development draw also includes the four-field spectrum-plus-analog teacher as an offline diagnostic. It uses the same 16 noise draws per query as the student and separates teacher sampling from distillation loss. The 768-query panel covers 22 heavy-atom by cycle-rank strata and 18,778 atom slots. Three student arms and one oracle draw require 37,632 predictions, about 8.77 TFLOP of unpadded Transformer work and 522 MB of compact FP32 logit storage. The teacher adds 12,288 predictions, about 9.3 TFLOP and 171 MB. With the 10 ms per-draw fallback cap, the CPU budget is up to about 500 CPU-s of solving plus direct chemistry checks and I/O. Use four bounded forkserver workers reading shared mmaps. Report latency per serial query, including every draw.

### Teacher fit (28243)

The teacher used 24,000 updates and 767,566 owner visits, selecting the last EMA at held flow loss .392059 (first look .762423). The last look exceeded the significant-gain threshold, so this is a budget-limited teacher. The checkpoint digest starts `fe08f5003b73`. The fit used 966 CPU-s, 912 wall seconds, and 2.99 GiB host anon. Warm medians were 12.18 ms CUDA and 34.97 ms wall with shared workloads. CUDA peak reserved was .615 GiB. Student profile 28244 binds the frozen teacher, shared trunk and atom latent cache before measuring the endpoint objective.

### Distillation update profile (28244)

The student path measured 15.41 ms CUDA and 24.93 ms wall at the warm medians. The maximum other than a 62.45 s new-shape compile was 35.54 ms wall. The profile took 126.3 wall seconds including compilation, peaked at 2.56 GiB host anon and .336 GiB CUDA reserved, and carried 77,415,040 bytes of trainable optimizer and EMA state. Median unpadded/padded matmul estimates were 67.08/70.55 GFLOP. At 12,000 updates this budgets 299 median synchronized wall seconds. Use a 12-minute cap covering 427 seconds at the observed noncompile maximum, 126 seconds observed setup/compile, and the margin for additional shapes and selection. Admit under 5 GiB host, 2 GiB VRAM and four CPUs. The dependent locked neural read uses 5 GiB host, 2.5 GiB VRAM and a nine-minute cap for the five fresh compiled arms and signed tape I/O.

### Student fit (28274)

The student used 12,000 updates and 383,861 owner visits. The selected EMA at step 10,400 reached .049854 held endpoint loss (first look .067390), with two stale looks at the cap. The checkpoint digest starts `917331face27`. The fit used 263 CPU-s, 235 wall seconds, 3.08 GiB host anon and .369 GiB peak CUDA reserved. Warm medians were 5.84 ms CUDA and 8.85 ms wall. Locked paired decode job 28276 reads this exact student, its teacher and the frozen Gate 1 decoder.

The first locked decode wrote the arrays but failed to publish its receipt. The numeric frame digest rejected the string metric-key column. Replace it with an ordered mixed-schema IPC digest and bind it before decoding. Replay the same paired draws from the same checkpoints under a six-minute cap. The previous decode's host anon peak was 2.8 GiB and it reused less than three minutes of wall for the full tape before publication failed. The CPU reader waits for a completed bound receipt.

Replay 28290 completed the signed 49,920-row tape. Admit the CPU chemistry read at 5 GiB and four workers, with a six-minute limit. This covers 125 wall seconds for the nominal 500 CPU-s solver budget at four workers, plus direct RDKit validation, imports, 694 MB of mmap and checksum I/O, and shared-host variance.

### Locked development result (28290, 28293)

| Condition | Exact-key hits / 768 | Valid / attempted draws | Mean unique valid keys per query | Projection timeouts | Mean full ms/query |
|---|---:|---:|---:|---:|---:|
| Frozen oracle, one draw | 763 | 763 / 768 | .9935 | 5 | 5.05 |
| Student, formula only | 0 | 74 / 12,288 | .0938 | 12,214 | 293.91 |
| Student, spectrum | 0 | 70 / 12,288 | .0885 | 12,218 | 294.07 |
| Student, spectrum and analogs | 0 | 66 / 12,288 | .0833 | 12,222 | 294.25 |
| Teacher, spectrum and analogs | 0 | 132 / 12,288 | .1693 | 12,156 | 294.24 |

The student uses one vector-field and one graph-decoder evaluation. In the spectrum-plus-analog arm the warm neural path with uploads and download was .700 ms/query. Native chemistry projection dominated the measured serial latency, with p95 436 ms/query. The 10 ms solver allowance is per fallback draw and supplies a request to the native solver. The actual measured duration includes model construction, scheduler and solver overhead. The same paired noise was used across arms. Spectrum-to-analog gains were zero exact hits both overall and on the 452 donor-covered queries. This read provides no evidence of a spectral or analog advantage at the observed valid-yield floor.

The teacher, which had continued improving at its fit cap, roughly doubled valid yield versus the matching student arm. It also reached zero exact keys. Joint projection issued 18, 23, 21 and 20 additional valid draws in the four sampled arms and recovered zero exact truths. It is too weak and expensive to compensate for these samples. Coverage was complete. W1, NP500, z_np and H2 stayed sealed. The CPU read used 918 CPU-s and 3.43 GiB host anon. The GPU replay took 89.05 wall seconds including warmup and I/O, with 2.46 GiB host anon and .148 GiB CUDA reserved.

Observed total-card mean power and peak memory while the respective jobs were visible to pmon were 405 W and 20.37 GiB for cache 28228, 329 W and 23.60 GiB for profile 28239, 245 W and 22.72 GiB for teacher 28243, 179 W and 20.55 GiB for student profile 28244, 227 W and 23.27 GiB for student fit 28274, and 176 W and 16.93 GiB for replay 28290. These values include concurrent workloads.

### Raw topology diagnostic (28304)

Reuse the signed logits to count positive-presence edges and connected components with no new generation or chemistry reads. The floor is one pass over the 693 MB tape and one adjacency/component read per graph. It used 1.53 CPU-s and 0.145 GiB host anon. Target mean edge count was 26.24. The oracle averaged 26.24 and disconnected 1/768 raw graphs. Student formula, spectrum and analog arms averaged 24.61–24.62 edges and disconnected 9,110, 9,068 and 9,076 of 12,288 raw graphs, respectively. The corresponding counts with fewer than N−1 edges were 2,367, 2,418 and 2,409. The analog teacher averaged 25.75 edges and disconnected 6,379/12,288, with only 763 below N−1. Many failures therefore involve edge arrangement rather than total edge count alone. Clean latents demonstrate decoder capacity. At this fit and distillation budget the sampled prior still gives the decoder edge patterns that violate connectivity or chemistry, and the projection rarely rescues them.

### CPU flow role preflight

Verify the signed acquisition and archived nomination guards with one full role-only census of fit, selection and locked owners, plus the first eight actual B32 batches of each split. Opening the data verifies the existing V4 receipts and lazy signed arrays. The in-memory role work is one traversal of 1,601,698 signed scan ordinals, a sort of metric-key and copy-root pairs, and at most 7.69 million visited archived candidates. The raw acquisition-to-owner and acquisition-to-root arrays require about 25 MiB, the key-root CSR at most 14.1 MiB, and a full B32 peak batch below 0.3 MiB, besides cached spectra and mmaps. Predict 1.1–1.5 GiB peak host anon and under 30 CPU-s using two threads, with a 2.5 GiB admission cap to cover Numba warmup and mmap metadata. The role census does not read peaks or graph latents. The shape sample packs the actual signed query and measured donor spectra, with at most 4,608 query peaks and 12,288 donor peaks kept per B32 batch. Store the binding and measurements in `flow-role-audit.json`.

Job 28232 used 7.66 CPU-s and 1.04 GiB peak host anon. The 3,740 held owners have 24,303 distinct copy roots. Keeping whole-owner nominations requires removing 74 gradient owners with 190 scans in those roots, leaving 236,586 gradient owners and 70,248 eligible donor aggregates. The receipt binds the signed donor roles (`ece06852b702…`), copy components (`e2a76cb79356…`), gradient-owner, held-key and held-root sets, and all eight writer archive inputs. The archive provides full-owner K32 nominations. Eligibility, same-adduct scan support, distinct metric keys and the full query/donor key copy-root unions are checked before taking up to eight real measured scans.

| Role | Owners | Owners with donors | Donor slots | Warm median CPU collation ms |
|---|---:|---:|---:|---:|
| Gradient fit | 236,586 | 135,913 | 666,127 | 8.96 |
| Selection | 967 | 539 | 2,605 | 9.90 |
| Locked | 2,773 | 1,628 | 7,946 | 6.45 |

The fit role census took 0.161 wall seconds after opening the data. The first fit batch had 32 owners, 24 atom slots, 144 query peak slots and an analog array of 32 × 8 × 48. Its 527 ms CPU collation included cold Numba startup. Every nominated slot in the 24 sampled batches retained live peaks. [Flow role audit](../../data/tmp/specworld_gen_v2_20261127/flow-role-audit.json)

### 2026-11-27: throughput comparison

| Fit | Updates | Signed owner passes | Warm median CUDA ms/update | Warm median wall ms/update | Fit wall ms/update | Mean attributed SM busy | Whole-card GPU utilization |
|---|---:|---:|---:|---:|---:|---:|---:|
| Oracle autoencoder (28200) | 16,200 | 8.729 | 7.55 | 13.87 | 11.03 | 36.7% | 84.9% |
| Flow teacher (28243) | 24,000 | 3.244 | 12.18 | 34.97 | 38.01 | 12.5% | 69.5% |
| Distilled student (28274) | 12,000 | 1.623 | 5.84 | 8.85 | 19.60 | 21.8% | 67.3% |

Owner passes divide signed owner visits by the eligible gradient roster (236,660 for the autoencoder and 236,586 for each flow fit). Fit wall includes compile and held selection measured in the training receipt. GPU percentages are duration-weighted over the windows in which the job appeared in `gpu.jsonl`'s per-job pmon SM map (180, 930 and 250 sampled seconds respectively). These are shared-card observations. Attributed SM busy measures activity credited to the run, while whole-card utilization includes its neighbors.
