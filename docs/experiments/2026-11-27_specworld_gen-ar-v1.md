---
date: 2026-11-27
line: specworld
arm: gen-ar-v1
status: completed
result: Blind paired R@16/@48 after metric-key dedupe AR vs V5 W1 disjoint 1.14%/2.05% vs 59.68%/64.46% (n=439), NP500 0.20%/0.60% vs 12.40%/15.40% (n=500), z_np 0%/0% vs 1.47%/1.47% (n=204).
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

Blind job 28404 faulted at CUDA graph replay on a serving shape absent from the locked BF16 run. The FP16 sample, which restricts attention backends, completed. Retry the same blind checkpoint and tape budget with cuDNN SDPA disabled for the AR sampler, retaining PyTorch's other enabled backends and logging failing panel/query ordinals if the fault recurs. Resource predictions remain as registered because the grammar, model dimensions and workload are identical.

FP16 timing job 28405 processed 128 fixed locked queries, 48 attempts each, on the 5090 using the T4-compatible attention scope. Mean wall was 104.93 ms/query including captures, with 79.79 ms over the 96 warm queries and 180.35 ms over 32 capture queries. The preregistered conservative 12× multiplier estimates 503.7 seconds for 400 queries on one T4. The run used 2.26 GiB CUDA reserve. [FP16 receipt](../../data/tmp/specworld_gen_ar_20261127/fp16/fp16-report.json)

The cuDNN-free blind retry reproduced the illegal address at W1 48 draws for the eight-query group beginning qid 397. Run the bound production shape under Compute Sanitizer with 16 draws followed by two 48-draw replays. This checks the exact replay lifetime and kernel path. The minimum is approximately 45,000 decoder actions on this group, plus one load of the signed conditioning and role data. Predict less than 120 wall seconds under instrumentation, with 4.5 GiB host and 5 GiB VRAM caps. The diagnostic does not replace the blind metric read.

The isolated Compute Sanitizer job reached the offending group's inputs and hit its diagnostic time limit before finishing even the first instrumented read. The next production attempt keeps the same BF16 checkpoint, draws, graph grammar and random stream, using portable math SDPA inside the saved CUDA replay and the equivalent CDF threshold count in place of batched searchsorted. This removes both specialized fused attention dispatch and segmented search from the replay. Treat the original illegal access's kernel attribution as unresolved unless it is isolated by a follow-up. The registered caps cover the MATH path's small attention matrices at these sequence widths.

## 2026-11-28 · Locked donor coverage check

Compared with spectrum plus posterior, full conditioning rescued 19 locked queries and lost three. The paired gain was 2.08 pp (query bootstrap 95% CI +1.04 to +3.26 pp). The net lift came from the 452 donor-covered queries (10 to 26 exact hits). The 316 without an admitted donor stayed at three hits. This localizes the gains to the arm receiving donor evidence and leaves the relative share of donor peaks, fingerprint transfer and atom memory unresolved.

### 2026-11-28 · V5 replay stages

The first V5 timing submission (28417) recovered its module import and shared teacher path. The third attempt completed the W1 GPU routes at both budgets. The W1 chemistry reader took the combined process to 4.9 GiB anon under a 5 GiB cap. Cancelled at memory pressure above 60%. The attempt had published no signed tape.

Run the V5 GPU decode and CPU keying separately. The neural leg does 73,152 attempts at the six existing panel and draw-budget pairs. The W1 route setup simulates 1,765 drawing-backed seed structures under two registered carriers once for both budgets. W1 used 42 s of writer decode at each budget in 28417. Including shared setup, NP500 and z_np, predict 155–325 wall seconds and 2.3–3.5 GiB peak anon. Admit 5 GiB host, 8 GiB VRAM and four CPUs with an eight-minute cap. The minimum durable transfer is one uint8 token tape per budget and cohort, plus completion masks and formula rows.

The CPU job reads the six signed raw tapes and certifies one key per distinct completed spelling with the shared exact-input key cache. The cancelled run used about 60 wall seconds for W1 at 16 draws, including worker startup and cache access. Predict 95–400 wall seconds for all six chemistry reads and 3–4.2 GiB anon with four workers after releasing the GPU process. Admit 5 GiB host and four CPUs for nine minutes. Sum measured GPU-side setup and decode with measured CPU chemistry at each budget. Bind the CPU ledger to the neural tape digests and keep the same locked checkpoint and blind rosters.

Portable math SDPA and dense CDF thresholding reproduced the fault on the same W1 group and exact shape B8 × 16 per formula, 192 cache positions. The earlier fault therefore survives both attention dispatch and segmented-search changes. Compare a fresh replay of just those eight W1 rows against the corresponding synchronized eager steps. Each diagnostic performs at most 49,152 positions before early exits. The startup and timing evidence from prior runs support 4 GiB host / 4 GiB VRAM and a 90-second cap per diagnostic. The metrics remain gated on full blind evaluation.

The isolated synchronized diagnostics completed identically in graph and eager modes (28450/28451, 294/384 exact-formula completions). The replay fault requires history absent from those isolated checks. The next run keeps all workspaces for each panel and draw budget live until synchronization, so CUDA graph pools cannot be recycled partway through a panel. It also explicitly drains the device around cold capture and graph eviction. A frozen role-shape census bounds persistent self KV at 2.21 GiB for the largest panel-budget pair (NP500 @48, 28 shapes) and 1.20 GiB for the failed W1 @48 case (13 shapes), before replay workspaces, conditioner and CUDA context. The declared 6 GiB VRAM and 4 GiB host caps cover that census plus observed startup and measured working sets.

The V5 CUDA replay published all six fixed-budget tapes (28447). CPU certification took 167 ms/query at W1 @48 and 405 ms/query at NP500 @48 on the admitted four-CPU lane. The archived-key report needs a separate 48-attempt tape for each panel, with different attempts from the newly timed tapes. Allow 8 minutes for job 28460, covering those measured panel costs, the z_np read, receipts and paired bootstrap. Keep the 4 GiB CPU-only declaration.

V5 decoder 28447 finished in 125 wall seconds with 2.72 GiB host anon and 3.82 GiB CUDA reserved. CPU certification 28448 took 407 wall seconds, 1,557 CPU-s and 3.08 GiB anon. All 73,152 attempts are present in the certified ledger. Measured mean panel ms/query at 16/48 draws, including prompt setup, 5090 generation and CPU chemistry, were W1 **95.55/167.17**, NP500 **187.83/405.30**, and z_np **186.88/407.99**. Timing reflects the admitted hosts and cache state of these sequential stages. [GPU receipt](../../data/tmp/specworld_gen_ar_20261127/v5-decode/v5-decode.json) and [CPU receipt](../../data/tmp/specworld_gen_ar_20261127/v5-timing/v5-timing.json).

The certified V5 times in the preceding budget note include CUDA setup and decode. The CPU-only parts at 48 were 88.81 ms/query for W1 and 362.50 for NP500. The same 8-minute report cap covers the independent archived attempt tape. [V5 timing receipt](../../data/tmp/specworld_gen_ar_20261127/v5-timing/v5-timing.json)

Repeat the fixed 128-query FP16 timing on the scoped replay path after the blind receipt. The work is the same 6,144 attempts already timed in job 28405. Retain the 4 GiB host / 6 GiB VRAM declaration and four-minute cap to cover graph workspace staging and shared-GPU variation.

At ten scoped wall minutes the portable-math blind replay had finished both W1 and NP500 budgets and z_np @16, with z_np @48 publishing its final staged row groups. The original 11-minute estimate preceded the portable attention change. Extend only this attempt to 13 minutes to cover the observed last-panel rate and receipt publication. The workload and panels are unchanged.

## 2026-11-28 · Blind paired recall and serving cost

The scoped replay completed all 73,152 attempts in job 28404 (612 scoped wall s, 3.48 GiB peak anon, 5.96 GiB reserved CUDA). Job 28460 certified the matched query and draw ledgers. K is the first K unique metric keys available from the fixed 48 raw attempts. The 48-draw parse and exact-formula rates were equal for AR, with no RDKit rejection after a completed tape.

| Panel | n | AR unique K16 / K48 | V5 unique K16 / K48 | AR valid draws | Mean AR / V5 unique keys | AR exact outside archived graft menu K16 / K48 |
|---|---:|---:|---:|---:|---:|---:|
| W1 disjoint | 439 | 1.14% / 2.05% | 59.68% / 64.46% | 81.98% | 39.25 / 25.62 | 4 / 6 |
| NP500 | 500 | 0.20% / 0.60% | 12.40% / 15.40% | 63.81% | 30.58 / 24.88 | 1 / 3 |
| z_np | 204 | 0% / 0% | 1.47% / 1.47% | 63.96% | 30.70 / 22.21 | 0 / 0 |

At 48, paired AR minus V5 differences were −62.41 pp [−66.98, −57.86] W1, −14.80 pp [−18.00, −11.60] NP500 and −1.47 pp [−3.43, 0.00] z_np. The raw 16-attempt W1 prediction missed by over 50 points (1.14% measured vs 53% predicted); NP500 yielded 1/500 and 3/500 hits at the raw 16/48 budgets. The mean AR distinct keys outside the frozen graft menu were 39.23, 30.58 and 30.67. Broad support and high yield among completed tapes coexist with weak exact structure selection under blind prompts. The comparison jointly varies training corpus, target representation and V5 donor routes. It isolates the control recipe's deficit, with the learned conditional distribution and representation still coupled. [Blind report](../../data/tmp/specworld_gen_ar_20261127/report/blind-report.json)

AR 5090 panel elapsed ms/query at 16/48 draws were 102.74/179.63 for W1, 206.95/467.93 for NP500 and 205.39/501.97 for z_np. Warm 48-draw times were 158.08, 471.77 and 491.35 ms/query. FP16 with the same scoped replay measured 126.63 ms/query including captures and 96.68 ms/query warm over 128 fixed gate queries. The registered 12× multiplier estimates 607.8 s for 400 T4 queries. [Scoped BF16 receipt](../../data/tmp/specworld_gen_ar_20261127/blind/blind-draw-receipt.json) and [scoped FP16 receipt](../../data/tmp/specworld_gen_ar_20261127/fp16-scoped/fp16-report.json)

The two original AR budgets bracket the V5 48-draw costs and exceed the V5 16-draw costs. Verify two supplementary AR budgets, 8 and 32, on the same signed cohorts and checkpoint. Those budgets use only observed timings as selection inputs. The 45,720 attempts require approximately 23 TFLOP of decoder work at 45 live actions and 11 MFLOP/action, plus CPU chemistry for completed graphs. The paired 64-attempt benchmark took 612 s at the same B8 and replay arithmetic. Expect about 320–480 wall seconds including short-budget captures. Admit 4.5 GiB host, 6 GiB VRAM and four CPUs for 10 minutes, then rerun the signed CPU report to select the largest measured AR budget under each V5 cost.

For the blind donor-coverage diagnostic, reconstruct the three signed role lists and join to existing 48-draw key hits. No neural work or new chemistry is needed. Open one resident owner view and three cached shortlist slices. Predict under 20 CPU-s, about 1.4 GiB anon, with 3 GiB and two CPUs admitted.

Blind donor audit 28475 found K3 admission for 187/439 W1 (6 exact hits among covered and 3 among uncovered), 430/500 NP500 (all three hits covered), and 192/204 z_np (zero hits). W1 donor coverage changes the comparison's available evidence. High donor availability on NP500 and z_np still accompanies low conditional exact recall, so the evidence also points to weak use of the available cues.

Verify the final export through the downstream Judge reader and recompute blocked-key intersection for its issued fit and source-calibration roles. This reads the two bound Parquet products and one signed embargo list, with no rendering or GPU work. Expect under 15 CPU-s and about 1 GiB peak anon. Admit two CPUs and 2.5 GiB.

Job 28459 exported 48 attempts each for 4,096 signed fit owners and 512 source-calibration owners, with 97,621 and 12,204 issued distinct-key offers and 218 and 26 exact-positive queries, respectively. It also carries the complete 54,864 blind attempts, for 276,048 ledger rows. Job 28482 opened all rows with the downstream Judge reader and verified the signed embargo intersection is zero for issued training offers. The ledger contains one identity per issued key and no sequence likelihood. Export used 404 CPU-s and 2.42 GiB peak anonymous host memory. [Ledger receipt](../../data/tmp/specworld_gen_ar_20261127/rollouts/generator-rollout-receipt.json)

The exact eight-query replay tools are retained with this record's [sanitizer diagnostic](../../data/tmp/specworld_gen_ar_20261127/cuda_fault.py) and [synchronized eager/graph diagnostic](../../data/tmp/specworld_gen_ar_20261127/cuda_trace.py).

### Matched serving budgets

Jobs 28472/28473 closed the time comparison. For each V5 budget, select the largest measured AR draw count with mean panel wall time at or below V5. The tested AR counts were 8, 16, 32 and 48. This selected 8 and 32 against V5 16 and 48 on all panels. Compare the exact metric keys from the separate timing runs. The published V5 cost sums the separately measured 5090 and CPU stages.

| Panel | Mean AR / V5 ms at lower budget | Paired R AR / V5 | Mean AR / V5 ms at higher budget | Paired R AR / V5 |
|---|---:|---:|---:|---:|
| W1 disjoint | 82.77 / 95.55 | 1.14% / 53.08% | 137.99 / 167.17 | 1.37% / 64.92% |
| NP500 | 137.53 / 187.83 | 0.40% / 9.80% | 309.71 / 405.30 | 0.40% / 16.60% |
| z_np | 124.57 / 186.88 | 0% / 0.49% | 324.89 / 407.99 | 0% / 2.94% |

Higher-budget paired differences were −63.55 pp [−67.88, −59.23] W1, −16.20 pp [−19.60, −13.00] NP500 and −2.94 pp [−5.39, −0.98] z_np. The supplementary job completed all 45,720 attempts in 417 scoped wall seconds at 3.47 GiB peak anon. [Final time-matched comparison](../../data/tmp/specworld_gen_ar_20261127/report-timed/blind-report.json)
