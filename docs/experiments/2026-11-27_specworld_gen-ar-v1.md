---
date: 2026-11-27
line: specworld
arm: gen-ar-v1
status: running
result: unknown
topics: writer, generation, metric-key, c3-absent-truth, training-recipe, eval-protocol
scratch: data/tmp/specworld_gen_ar_20261127
---

## 2026-11-27 · Hypothesis and comparison

A connected graph autoregressor can compete with the graph bridge when given the same formula hypotheses, signed spectra, 8,192-bit fingerprint posterior, and top three admitted structural analogs. Compared with the [single-graft menu](2026-11-27_specworld_generator-v1.md), it should cover multi-site changes and structures unrelated to any one donor. The gen-v2 latent flow's graph autoencoder had high oracle reconstruction, while unconditional graph generation from sampled latents remained the bottleneck. The graph teacher tapes should remove that latent decoding burden at a cost of serial actions at serve time.

The [gen-v1 read](2026-11-27_specworld_generator-v1.md) reports archived V5 raw-prefix exact-key recall of 54.44% / 64.46% for W1 disjoint (439), 10.20% / 15.40% for NP500 (500), and 0.98% / 1.47% for z_np (204). Before seeing held results, predict AR raw-draw recall of **53% / 61%** for W1 disjoint and **10.5% / 15.8%** for NP500 at 16 / 48 draws, allowing about five points in either direction on W1 @16. Recompare after metric-key dedupe with matched unique offer caps and at the matched time budget. Keep original draw order for both engines and report coverage of the paired timing comparison.

Fit a six-layer width-256 decoder on signed V4 owners after removing both internal development splits and their copy closure. Expect about 240k owners before the development exclusion and grammar support check. Visit the complete eligible population at each epoch, targeting 128 owners / update and roughly 1,850 updates per pass. Use a 120-update linear warmup and constant AdamW learning rate 0.0003. Check EMA token NLL after each pass on the selection split with fixed graph order and conditioning. Run until three complete passes after the last >=0.5% relative held NLL improvement (minimum four passes). The locked split stays outside this rule and all upstream conditioner gradients. Resume a fit that reaches its administrative step limit while still improving. No capped checkpoint enters a held read.

Train with cumulative graph inventory masking and sample with exact hydrogen and element inventory, connectivity and integer-valence masks. Use 5% formula-only, 5% formula+spectrum, 25% formula+spectrum+posterior and 65% full conditioning to support the locked ladder. Predictor and analog spectral/structural roles are ablated together where required to prevent donor leakage. Use the archived blind formula menus and held queries, counting unsupported input and failed draws in the original denominators. Report reason-coded failures, formula and parse validity, unique keys, graft-menu reach and warm inference timing for 48 draws. No sequence likelihood is passed to the judge.

### Resource prediction before profiling

Each packed update must encode its signed spectral views, read at most three analog atom sequences per owner and execute a decoder pass over live graph tokens. At 240k owners × 45 actions as a provisional census, that is about 10.8M epoch tokens. Six width-256 layers at roughly 18 dense projections including the output and backward need approximately 480 TFLOPs per epoch. This excludes trunk, segmented attention, weight updates and memory movement. The dense FLOP floor at an assumed 100 TFLOPs/s is roughly 5 GPU-s. The resident owner and graph pack, trunk evaluation and dynamic attention traffic are expected to dominate. Initial target is 300–720 GPU-s per pass. Measure exact token census, wall and CUDA ms per step and GPU-active kernel union on the real path before committing the full fit. Initial footprint prediction is 3 GiB anonymous host and 8 GiB CUDA reserve, with resident scan/graph/target bytes to be taken from pack receipts. Per-fixture CPU validation only precedes the signed profile.

### Signed target and conditioner preparation budget

The [gen-v2 oracle record](2026-11-27_specworld_gen-v2-gate1.md) found that the existing SpecWorld substructure checkpoint had seen the internal held owners. Refit the 8,192-bit Module-1 posterior with the shared architecture and cached V4 fingerprint supervision from scratch, using the FlowData fit owner roster. Keep the 3,740 selection and locked owners, their metric keys and copy roots out of both gradients and donor nomination. The measured flow audit found 74 additional gradient owners connected to held roots and retained 236,586 fit owners. Read the same capped scan bank and retrieve three donors in archive order after V4 donor, key, adduct and full owner-copy guards. The decoder atom memory uses native atom features and exact indexed bond codes with a learned decoder projection, avoiding graph pretraining on extra roles.

For bank preparation the work floor is one packed graph read and one integer bond-order conversion per aromatic drawing, four linear graph serializations (about 50 million int16 tokens, around 100 MiB) and four signed scan and donor role passes. Predict 60–190 CPU-s and 1.0–1.5 GiB peak anon. Admit with 2.5 GiB and two CPUs for six minutes including first-use Numba compilation. Graphs outside the token vocabulary remain in the signed development denominator.

The independent conditioner fit visits 236,586 signed measured owners four times at B192 (4,932 updates), with 25% of complete donor contexts dropped. Its matrix floor is about 2.3 PFLOP based on the [V3 families fit](2026-11-27_specworld_substructure-v3-families.md), or about 15–40 device seconds at 60–150 effective TFLOP/s. The preceding fit took 120 wall seconds, with 1.54 GiB anon and 3.93 GiB VRAM. Predict 90–165 replay seconds plus compilation, 2.2 GiB peak anon and 5 GiB reserved VRAM. Declare 3 GiB host, 6 GiB VRAM and four CPUs with a six-minute attempt cap. This is an upstream conditioning fit rather than the generator plateau selection.

Pack 28329 wrote 50,233,864 int16 tokens across four traversals in 35.35 CPU-s at 1.065 GiB peak anon. The token grammar represented 236,582 gradient owners and all 3,740 development owners. Four fit graphs have unsupported atom valence states. The posterior refit retains these owners because their fingerprint objective has no graph-token constraint. The packed tape and signed views occupy 135 MiB. [Role receipt](../../data/tmp/specworld_gen_ar_20261127/roles/roles.json)

The CUDA correctness check runs two isolated fixture shapes (BF16 and FP16) against the same exact-inventory graph replay and exercises workspace reuse when the formulas change. Its minimum is 32 total decoder positions over eight tiny rows. Expect under one GPU-second after CUDA and Python initialization, less than 1 GiB reserve and 1.5 GiB host anon. This check supplies no model-quality or throughput evidence.

CUDA replay job 28341 passed both precision fixtures. The initial attempts exposed a missing pytest GPU marker and memory pressure during first CUDA library initialization at a 1.5 GiB cap. The successful run used 1.7 GiB peak anon under a 2.5 GiB cap. Its sampler issued exact formulas across two replayed inputs from the same workspace.

Conditioner 28332 finished four signed epochs (4,932 updates, 946,344 owner visits). It took 169 scoped wall seconds, 177.4 CPU-s and 2.243 GiB peak anon, with 3.23 GiB CUDA reserved. The 4,929 warm replays averaged 29.50 wall ms and 29.50 CUDA ms per update. Pmon attributed 32.54% GPU busy over 180 sampled seconds on a card averaging 99.99% whole-card utilization across concurrent jobs. The final batch summed prior and posterior BCE to 0.14018. [Conditioner receipt](../../data/tmp/specworld_gen_ar_20261127/conditioner/conditioner.json)

### Decoder profile

The signed production profile (28339) ran 184 actual packed updates, 0.0996 epoch. At B128 the 32-step steady window averaged 26.04 wall ms/update with 25.99 median CUDA span ms/update. CUPTI kernel interval union was 19.30 ms/update against 25.64 profiled wall ms/update, or 75.27% GPU busy. The 1,849-update projected pass is 48.15 wall seconds. Peak anon was about 3.2 GiB; the 4 GiB allowance incurred reclaim during startup. The profile makes no held quality claim. [Profile receipt](../../data/tmp/specworld_gen_ar_20261127/profile/train.json)

Continue with a first administrative lease of eight complete epochs, at most 14,792 updates. The exact packed tape contributes about 12.36 million live supervised tokens per pass after EOS positions are excluded. At the measured 19.30 kernel-active ms/update, the initial lease needs about 285 cumulative GPU kernel seconds plus selection evaluations. Budget about 385 warm training wall seconds using the profile rate, plus first-shape compilation, selection, checkpoint writes and measured shared-host contention. Declare 5 GiB host, 9 GiB VRAM and four CPUs for an 11-minute attempt. Continue from the last fully written epoch if still improving at the cap.

### Held evaluation, serving comparison and rollout budgets

Run the four conditioning arms on the fixed 768-key, atom-count-by-ring-stratified V4 panel from [gen-v2](2026-11-27_specworld_gen-v2-flow.md), with 16 draws each and deterministic paired sampling. Match each locked acquisition and K3 donor list to the frozen resident tape before decoding. Query fingerprints enter held conditioning only as predicted posterior probabilities. The stored fingerprint lookup addresses admitted donor owners. Use one copy-closed donor bank throughout. Open W1 disjoint, NP500 and z_np only after the locked report and draw-tape receipt exist for the plateau checkpoint. The blind arms share the archived V5 formula menus. AR uses its fit caps of three scans, 64 peaks per scan and 48 analog peaks. H2 remains sealed.

The dense decoder floor at six 256-wide layers is about 11 MFLOP per live action, including self and cross query/output projections and the feed-forward layers. At 45 actions per draw, predict 24 TFLOP for the 49,152 locked draws, 36 TFLOP for the 73,152 blind attempts across 16- and 48-draw budgets, 3 TFLOP for the 6,144 FP16 attempts on 128 locked queries, and 110 TFLOP for the 221,184 Judge-export attempts at 4,096 fit and 512 selection owners. Each arm needs one decode per action, one conditioning read per query and prompt formula, and one chemistry certification per finished draw. The observed CUDA replay fixture checks correctness. The real locked run measures actual decode time, completed-action tails and chemistry. Budget the runs from 0.3–3 ms per distinct completed drawing for validation and up to 4 ms per 32-action graph replay on a shared GPU. The FP16 benchmark disables flash and cuDNN attention on the 5090. Scale its observed end-to-end ms by the existing [conservative 12× T4 estimate](2026-11-27_specworld_e2e-v1.md), including CPU work in that upper estimate.

| Stage | Predicted wall s including setup and variance | Peak anon / CUDA prediction | Host / CUDA admission | Attempt cap |
|---|---:|---:|---:|---:|
| Locked decode, four arms | 90–390 | 2.4 / 3 GiB | 4 / 5 GiB | 8 min |
| Blind decode, 16 and 48 attempts | 140–550 | 2.4 / 4 GiB | 4 / 6 GiB | 11 min |
| 5090 FP16, 48 attempts | 20–140 | 2.4 / 4 GiB | 4 / 6 GiB | 4 min |
| V5 fixed-budget replay | 170–600 | 3.2 / 5 GiB | 5 / 8 GiB | 12 min |
| Blind ledger read and outside-menu comparison | 20–200 CPU-s | 2 / 0 GiB | 4 / 0 GiB | 5 min |
| Fit and calibration rollout export | 360–1,550 | 2.6 / 4 GiB | 4 / 6 GiB | 28 min |

The AR decode memory floor is the resident signed training acquisition and fingerprint arrays (under 1 GiB), the shared conditioner and decoder weights, and one KV cache per live shape class. For B8, 48 draws, cap 256 and six layers, raw self KV is 576 MiB at FP16 or BF16. The served blind route count spreads draws over multiple formulas, reducing per-route KV, while retaining a bounded cache of captures. The CPU role check opens the already signed arrays and reads the 768 locked source and donor ordinals once plus one B8 resident conditioning fixture. It needs about 1.4 GiB anon and 10–30 CPU-s. Admit with 3 GiB and two workers.

For V5 latency, replay its signed checkpoint, formulas, prompts and exact query rosters at 16 and 48 draws. W1 uses eight rounds of formula/donor routes with DB-seed spectra simulated only for referenced seeds. NP500 and z_np allocate each prefix to its original round-robin formula ranks. Include acquisition preparation, graph setup, generation and chemistry in wall ms, and compare to the largest separately decoded AR budget that fits the same measured mean panel cost. Use the archived frozen V5 draws for the equal-K recall comparison and the separately timed ledgers for equal-time recall. Report unmatched time budgets. The earlier V5 replay measured 222 s on the broader W1 cohort at 66 draws and 181/106 s for NP500/z_np at 100 draws before chemistry (27875, 27889, 27884). Reuse its V5 graph decode and chemistry utilities. Bounded read work is one parse/key lookup per distinct spelling across 54,864 archived V5 attempts and one join per frozen AR attempt. Export the 48-draw tape in the existing Judge schema, with a maximum of 24 issued unique keys per query, a V4 key embargo on training issuance, and no raw sequence likelihood.

### Full fit admitted

Job 28346 completed its first 236,582-owner pass in 70.51 s with 12,125,692 supervised tokens and 1,849 updates. Its first steady sampling window measured 76.00% GPU busy, 32.44 ordinary wall ms/update and 31.96 median CUDA ms/update under contention. This passes the throughput gate on the leakage-compatible gradient roster. Selection token NLL was 0.77785 after the first pass. The registered plateau remains pending.

### Continuation budget

Selection NLL fell from 0.77785 to 0.49949 by pass seven and improved 2.92% on the last completed pass. No run can satisfy the three-pass plateau rule by pass eight after that improvement. Resume the exact fit from its atomic epoch-eight optimizer, EMA and CUDA RNG checkpoint. Allow passes 9–24 as the next administrative lease, at most 29,584 updates and 194.0 million supervised tokens. The measured 8.32–25.71 kernel ms/update implies about 246–761 GPU kernel seconds, with warm wall of 22.2–70.5 s/pass under varying contention. Declare 5 GiB host and 5 GiB VRAM with four CPUs and a 21-minute attempt cap, covering the observed upper rate, setup, held checks and checkpoint I/O. The locked read still requires the registered plateau receipt.

After the shared SpecWorld training layer landed, its packed-row view gained an exact ragged gather and the AR loader switched to it. Verify byte parity on one B128 signed group per traversal against the archived tape, without any fit or held decode. The check touches about 26,000 tokens after mapping the existing roles and spectrum bank. Expect under 20 CPU-s and 1.8 GiB resident anon. Declare 3 GiB and two CPUs.

Shared gather job 28367 reproduced every token and offset on B128 batches from all four signed traversals. Peak anon was 993 MiB. The fit continuation was already loaded against the equivalent pre-merge gather. The integration changes the normal loader path and keeps the same signed input format.

By pass 23 the best held selection NLL reached 0.42547. Its 0.86% improvement over the pass-21 plateau anchor reset patience, so pass 24 cannot give a completed plateau. Continue with the same optimizer, EMA, CUDA RNG and signed tapes through at most pass 48. The new lease can execute 44,376 updates on 291.0 million supervised tokens. Recent continuation windows measured 8.6–22.2 CUDA kernel-active ms/update and 25.5–43.1 completed wall seconds/pass, about 380–986 GPU kernel seconds and 612–1,035 pass wall seconds if all 24 are needed. Allow 22 minutes including setup, evaluation, checkpoint writes and contention. Keep the same 5 GiB host and 5 GiB VRAM caps; the shared packed-row loader is byte-verified against the preceding gather.

### Fit reached plateau

Jobs 28346, 28364 and 28387 completed 34 passes (62,866 updates, 8,043,788 owner visits, 412,273,528 supervised tokens). The anchored 0.5% threshold was last cleared on pass 31 at selection token NLL 0.41466. Passes 32–34 stayed within the threshold (0.41416, 0.41376, 0.41582). Use the minimum-NLL EMA from pass 33 (61,017 updates). Training loops used 1,084.74 wall seconds in total, with 22.23–70.51 s/pass. Measured ordinary wall/CUDA span ranged from 11.08–34.30 / 10.81–33.29 ms/update over the sampled windows. CUPTI kernel-active fraction varied from 44.69% to 76.00% under instrumentation and shared contention. The admitted first pass and additional sampled passes cleared 70%. The final lease reached 3.56 GiB host anon and 3.01 GiB CUDA reserve. Fit selection never read the locked panel. [Fit receipt](../../data/tmp/specworld_gen_ar_20261127/fit/train.json)

The locked preflight (28350, third attempt) verified all 768 archived owner acquisitions and K3 donor lists against the signed resident tape, with 452 donor-covered owners and 1,102 donor slots.

### Locked V4 conditioning ladder

Job 28403 opened the fixed 768-query gate with the selected checkpoint and processed all 49,152 attempts. Both formula validity and chemical parse validity equalled the completion rate in each arm. Exact recall is per query after metric-key dedupe.

| Condition | Exact hits at 16 | Valid attempts | Mean unique valid keys | Warm 5090 ms/query |
|---|---:|---:|---:|---:|
| Formula | 5/768 | 84.20% | 13.46 | 43.36 |
| Formula and spectrum | 4/768 | 83.55% | 13.36 | 43.92 |
| Plus substructure posterior | 13/768 | 84.13% | 13.42 | 41.10 |
| Full with analog spectra and atoms | 29/768 | 84.68% | 13.43 | 38.77 |

The full branch adds both analog spectral evidence and structural donor memory. This comparison measures their joint effect. The presentation order reuses captured graph shapes and runs under shared-5090 contention, so the elapsed times are an end-to-end cost read, with cold capture reported separately. [Locked receipt](../../data/tmp/specworld_gen_ar_20261127/locked/locked-report.json)
