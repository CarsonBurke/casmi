---
date: 2026-11-27
line: specworld
arm: gen-v2-flow
status: running
result: unknown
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

### CPU flow role preflight

Verify the signed acquisition and archived nomination guards with one full role-only census of fit, selection and locked owners, plus the first eight actual B32 batches of each split. Opening the data verifies the existing V4 receipts and lazy signed arrays. The in-memory role work is one traversal of 1,601,698 signed scan ordinals, a sort of metric-key and copy-root pairs, and at most 7.69 million visited archived candidates. The raw acquisition-to-owner and acquisition-to-root arrays require about 25 MiB, the key-root CSR at most 14.1 MiB, and a full B32 peak batch below 0.3 MiB, besides cached spectra and mmaps. Predict 1.1–1.5 GiB peak host anon and under 30 CPU-s using two threads, with a 2.5 GiB admission cap to cover Numba warmup and mmap metadata. The role census does not read peaks or graph latents. The shape sample packs the actual signed query and measured donor spectra, with at most 4,608 query peaks and 12,288 donor peaks kept per B32 batch. Store the binding and measurements in `flow-role-audit.json`.

Job 28232 used 7.66 CPU-s and 1.04 GiB peak host anon. The 3,740 held owners have 24,303 distinct copy roots. Keeping whole-owner nominations requires removing 74 gradient owners with 190 scans in those roots, leaving 236,586 gradient owners and 70,248 eligible donor aggregates. The receipt binds the signed donor roles (`ece06852b702…`), copy components (`e2a76cb79356…`), gradient-owner, held-key and held-root sets, and all eight writer archive inputs. The archive provides full-owner K32 nominations. Eligibility, same-adduct scan support, distinct metric keys and the full query/donor key copy-root unions are checked before taking up to eight real measured scans.

| Role | Owners | Owners with donors | Donor slots | Warm median CPU collation ms |
|---|---:|---:|---:|---:|
| Gradient fit | 236,586 | 135,913 | 666,127 | 8.96 |
| Selection | 967 | 539 | 2,605 | 9.90 |
| Locked | 2,773 | 1,628 | 7,946 | 6.45 |

The fit role census took 0.161 wall seconds after opening the data. The first fit batch had 32 owners, 24 atom slots, 144 query peak slots and an analog array of 32 × 8 × 48. Its 527 ms CPU collation included cold Numba startup. Every nominated slot in the 24 sampled batches retained live peaks. [Flow role audit](../../data/tmp/specworld_gen_v2_20261127/flow-role-audit.json)
