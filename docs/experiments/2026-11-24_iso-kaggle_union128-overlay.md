---
date: 2026-11-24
line: iso-kaggle
arm: union128-overlay
status: stopped
topics: kaggle-serving, speed, architecture
code: kaggle/overlay_s2o/src/casmi/submit.py, src/casmi/isoformer/kaggle_serve.py
result: "Stage 2 checkpoint withdrawn for formula-padding leakage. Guarded shadow overlay passed 169 regression tests and five final ledger cases. Retained a label-free 2,048-row visible-16 fixture for clean FP16 qualification."
---

## 2026-11-24: union128-overlay (iso-kaggle)

The [shared FP16 profile](2026-11-24_iso-unified_serve-shared.md) measured 9.38 GiB device peak on NP500 K64 and a native residual difference in one of three checked batches. Use the live Kin2, joint inverse, withheld analog, library and forward channels to nominate 128 distinct metric keys from the incumbent Stage 2 shortlist. Kin2 is a nomination input. The incumbent reads the full shortlist first, then the union head reads the retained graphs, acquisitions and kinetic counts in one pass over the selected rows. The candidate scoring policy is opt-in. Shadow mode preserves the incumbent submission. The rerank experiment reassigns only the slots occupied by the selected candidates, with the incumbent order as the tie break.

## 2026-11-24 · CPU fixture registration

Run the frozen overlay, IsoFormer, staging and Omni serve test files through `cpujob` with two CPU slots and a 4 GiB memory cap, no GPU. Forecast 150–265 s wall, 155–285 CPU-s, 1.4–2.1 GiB peak host RSS, 0 GiB VRAM and 0% GPU busy. The lower bound is approximately 125 CPU-s and 0.65 GiB for the repeated frozen-source and model imports, small packed graph fixtures and subprocess round trips. Check keyed nomination, output coverage and order, incumbent fallback, retained raw spectra, the packaged checkpoint binding and the existing focal regression suites.

## 2026-11-24 · Local release staging registration

Assemble a local shadow bundle from `casmi-overlay-v10-guided`, the Mk/nbl/EM1 five-fold S2o artifact, source `73ebb3a9` for the T4-safe native model and `e4264acd` for the shared reader, and immutable Stage 2 weights `ema_s3_step10355.pt` from update 10,355. The checkpoint's recorded Kin2 weight file must match S2o's `ema_2822.pt` by content. Stage the bundle under `data/tmp/iso_kaggle_20261124/`. Use the normal builder and skip its larger duplicate scoring smoke. Forecast 8–40 s wall, 7–25 CPU-s from module imports and roughly 300 MB of snapshots and receipts, 1.1–1.9 GiB peak host RSS, 0 VRAM and 0% GPU busy. Allow 3 GiB and two CPUs through `cpujob`. The minimum is about 5 CPU-s, 0.6 GiB for import and weights metadata, and one sequential scan of the content-addressed release.

## 2026-11-24 · First fixture and staging receipts

CPU 25300 passed 148 tests in 153.50 s at 2.1 GiB peak RSS and 2.0 GiB peak anon. CPU 25303 staged the local shadow bundle at 1.0 GiB peak RSS and anon. Both requested zero VRAM. The staged 29,480,625-byte head hashes to `f83d6675232d8f4b70e2c7445cf0ef7a333d33f255ca6402c5070e94a58daea0` and its 28,156,847-byte Omni backbone hashes to `a8080551edb8dbe8f2802fd99456336f1a5f770794d8fd44c3cbda50ebff8b52`.

## 2026-11-24 · Held FP16 K128 registration

Replay the eight widest distinct NP500 queries and eight widest distinct H1 queries from the registered counted slate inputs. Select one whole bag per query by width and stable identifiers. Compare every physical row against `casmi.isoformer.eval.score_bags` at FP16 with the SM75 attention dispatch forced, no IsoFormer Inductor graph compilation, one unit per batch, identical staged head and backbone, and the same raw packed spectra, counted physical rows and nominated bag. Record each channel's float32 bit mismatches and exact per-query physical rank mismatch. This uses a 5090, so T4 wall remains unmeasured. The visible online fixture is separate.

Both panels together forecast 32–95 s wall, 24–65 CPU-s, 2.5–3.7 GiB peak host RSS, 11–16.6 GiB peak process VRAM and 40–70% lease GPU busy including process setup (target at least 75% busy in forward intervals). Counted inputs and warmed dense graphs imply a minimum of about 5 GPU-s for 32 native/joint query forwards, 4 CPU-s for imports/loading, about 1.1 GiB host and 5 GiB device working set. Declare 5 GiB host, 17.5 GiB device, two CPUs and 155 s with priority 2. The native K128 diagnostic hit 16.6 GiB in job 25256. For the staged path alone reject an observed peak above T4's available memory. Retest the final frozen overlay and native counted-pack fixture changes in a separate CPU lease, forecast 30–65 s wall, 30–75 CPU-s, 1.4–2.1 GiB peak RSS, 0 VRAM, 0% GPU busy. Its minimum is 25 CPU-s and 0.65 GiB host.

## 2026-11-24 · Single-source runtime and visible replay registration

Cancelled queued GPU job 25304 before it started after the model line published `05d57bcb`, which masks padded formula rows in both the native and shared paths. Bind the full runtime to that one source revision. Run the existing staging command with `--omni 05d57bcb`, `--overlay casmi-overlay-isoformer-shadow-valid`, and the same backbone and head. Forecast the original staging envelope, 8–40 wall s, 7–25 CPU-s, 1.1–1.9 GiB host, and zero GPU. The minimum is 5 CPU-s and 0.6 GiB host. Use two CPUs and a 3 GiB cap.

The archived visible-16 dump `data/tmp/kaggle_stress/fsifix-base/stage2/640666-0.parquet` holds all five live channels. Its ordered 8,000 physical candidate rows match the previous repeatability experiment's counted pack. Augment that pack's table with formulas from the dump and reuse its graphs and exact kinetic counts. Verify the original shortlist and spectra bytes, run live nomination over the dumped scores, and construct label-free native bags from its query indices. Forecast 8–27 s wall, 6–24 CPU-s, .9–1.7 GiB RSS, zero VRAM and 0% GPU busy for the fixture prep. The minimum is 4 CPU-s, 0.5 GiB host and a sequential key scan. Use 2.5 GiB and two CPUs.

Run the visible and held reads with a 13.5 GiB PyTorch allocator cap on the 5090 to probe the T4 memory envelope. Expect 10–14.5 GiB process VRAM with CUDA context, or an explicit failed allocation. Held budget otherwise stays as registered. Visible-16 forecast 20–65 s wall, 13–38 CPU-s, 2.1–3.5 GiB host RSS and 35–65% lease busy. Its lower bound is 5 GPU-s, 3 CPU-s, 0.8 GiB host and 5 GiB device. The leases each request 14.8 GiB device, 5 GiB host, two CPU slots and priority 2. This visible replay covers archived real Stage 2 inputs and the staged head, with writer and rerun wall outside its scope.

## 2026-11-24 · Held retry

CPU 25305 passed 24 final targeted tests in 30.59 s at 1.3 GiB peak RSS and anon. CPU 25312 staged single-source revision `05d57bcb` at 1.0 GiB RSS and anon. Visible CPU 25313 reached the 75 s limit while resolving cold metric keys (1.6 GiB peak RSS and 53,271 memory.high reclaims), so GPU 25314 was skipped. Held 25315 failed during setup after 9 s and 10 CPU-s, with .5 GiB anon, 0 VRAM and 0% GPU busy. The fixture set an allocator cap before configuring expandable segments. Fix initialization order both in the fixture and the live CLI. Retry the same held measurement under its registered cap and forecast.

## 2026-11-24 · Cold nomination retry

Metric-key equivalence implies shared heavy-atom skeleton under `casmi.structure.skeleton`. Start from that persistent digest and run the exact tautomer key function only where a query contains more than one row with the same skeleton, or an unresolved skeleton. Singleton and canonical labels use disjoint namespaces. Break final RRF ties by the selected drawing's physical key. Compare the legacy nomination unit suite and the new alias fixture. Forecast 7–30 s wall, 7–37 CPU-s (minimum 4 CPU-s to load cached columns and scan 8,000 rows), 1.4–2.2 GiB peak RSS (minimum .8 GiB), zero VRAM and 0% GPU busy for the focused CPU fixture plus visible prep. Use two CPUs, 3 GiB and 90 s. Restage the finalist source revision with a separate CPU staging lease under the prior staging envelope.

## 2026-11-24 · Match the native hit dimension

Job 25319 scored 1,024 NP500 rows at K128 with exact ranks on 8/8 queries. Total score bits differed on 501 rows, with maximum absolute delta .000499. The shared reader used the actual counted hit width (27), while native used its default 32. Recheck both paths at the exact counted width. H1's archived geometry omits formulas, so the first read refused it before scoring. Bind those formulas by physical key from the frozen native list, with repeated graph and peak files referenced in place. This prep adds under 1 CPU-s after imports to the next staging lease, below its forecast variance. Job 25319 as a whole used 33 wall s, 33 CPU-s, 3.0 GiB RSS, 2.9 GiB anon, 3.0 GiB process VRAM and 3% lease busy. The next 16-query held read uses the original CPU and wall forecasts with a 7 GiB VRAM declaration to allow for H1's larger input query geometry. The visible read keeps its independent declaration until a measured peak exists.

## 2026-11-24 · Visible CPU fixture correction

CPU 25323 passed its six focused tests in 4.66 s, then reached its limit in the prep driver. The scratch driver lacked a main guard around its forkserver work. Both earlier visible CPU attempts used that driver. Add the guard, log each step, and rerun under the same CPU fixture forecast without rerunning the six tests. The production CLI already enters its worker code under a main guard.

## 2026-11-24 · Deterministic FP16 qualification

CPU 25331 nominated 2,048 candidates from the verified visible 8,000 rows (16 queries, K128), with a 1.6 GiB RSS and 1.5 GiB anon peak. Seven queries had at least one nominated key with multiple physical drawings. The experiment's rank-slot policy keeps those queries on the incumbent. CPU 25326 verified and staged the updated runtime and bound 19,703 H1 formulas to 76,600 archived counted rows at 1.0 GiB peak RSS and anon.

Use the [Omni repeatability protocol](2026-11-24_hwopt_scorer-repeatability.md) in the isolated IsoFormer process. Match counted hit widths between it and native. The exact NP500 candidate row IDs, acquisition lists and batch order were cross-checked after 25319. The new code supersedes queued 25333. Restage with the prior staging forecast, then qualify visible-16 and both small held panels under the prior wall/CPU forecast with 7 GiB declared VRAM and a 6.25 GiB allocator cap. This tight cap reflects 3.0 GiB measured in the first NP500 read and leaves headroom for wider held queries. Upon a genuine allocator overflow, report that threshold before increasing it. Exactness requires zero candidate score-bit mismatches and zero rank mismatches.

## 2026-11-24 · Stage 2 weights withdrawn

The [padding audit](2026-11-24_iso-unified_serve-shared.md) found a query-placement shortcut from unmasked formula rows pooling into molecule slot zero. Main retracted all five Stage 2 identities, including the immutable 10,355-step checkpoint used here. The model-dependent outcomes above describe the withdrawn weights. They do not support parity validation, promotion or a leaderboard gain. Both queued strict GPU runs (25342 and 25343) were cancelled before start. CPU 25338 built the last scratch bundle at 1.0 GiB RSS before the retraction. The local packaged copies were retired and their hashes are bound by `data/tmp/iso_kaggle_20261124/RETRACTED.json`. The source, counted geometries and independently nominated visible slate can be reused for a fresh qualification.

Advance the worktree to the main revision containing the checkpoint retraction. Enforce its content and path check in local bundle construction and in the serving adapter. Repeat the frozen S2o, IsoFormer, shared serve, staging, native Omni and nomination test files through `cpujob`. Forecast 155–245 s wall, 140–245 CPU-s, 1.7–2.5 GiB peak RSS, zero VRAM and 0% GPU busy, with a minimum of 125 CPU-s and .65 GiB. Use two CPUs and a 3.5 GiB cap. The rerank arm remains experimental and the builder defaults to shadow.

The Kaggle kernel rejects commit ledgers with a served-stage fallback. A failed shadow read leaves Stage 2 as the intended served arm, so log it separately. Test valid and malformed scorer output in both modes. The focused five-case check should take 29–51 wall s, 26–47 CPU-s, and 1.2–1.7 GiB RSS, with a lower bound of 23 CPU-s and .65 GiB. Use two CPUs, 2.5 GiB, zero VRAM and 0% GPU busy.

CPU 25331 took 22.27 wall s and 33.24 CPU-s with zero MemoryHigh events on the visible fixture. The final pre-withdrawal staging lease, CPU 25338, used 11.11 wall s and 9.50 CPU-s and reached 1.0 GiB RSS. No GPU resources were reserved for either job. The native inputs remain under `data/tmp/iso_kaggle_20261124/visible-fixture/` and `data/tmp/iso_kaggle_20261124/packed-h1/`. Four staged copies of the withdrawn head were removed. The immutable original is owned by the model line.

CPU 25350 passed 169 tests across the six files in 230.47 pytest seconds. The attempt used 233.12 wall s, 192.80 CPU-s, 2.09 GiB resident, 2.06 GiB anon and 6,494 MemoryHigh events. CPU 25355 passed five final ledger cases in 41.09 pytest seconds. Its attempt used 41.54 wall s, 40.01 CPU-s, 1.18 GiB resident, 1.17 GiB anon and 66 MemoryHigh events. Both reserved zero VRAM. Board promotion and physical T4 timing require a clean, audited and ancestry-compatible checkpoint.
