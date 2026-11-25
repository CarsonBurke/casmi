---
date: 2026-11-25
line: iso-kaggle
arm: trainer-prefetch-order
status: stopped
topics: architecture, speed, compute-infra
code: src/casmi/isoformer/train.py, src/casmi/isoformer/train_s3.py
result: "The two incumbent GPU repeats diverged in final state despite identical inputs. Ready-first and ready-first plus CPU active rows averaged 221.07 and 234.34 ms/update against incumbent 215.31, so neither is promoted."
---

## 2026-11-25: trainer-prefetch-order (iso-kaggle)

Both training loaders currently dequeue the following CPU batch before yielding the already copied one. The ordered DataLoader workers already prepare and pin inputs ahead. Use the transfer ordering of `casmi.batchring.BatchRing.uploads`: enqueue the copy when the caller next requests a batch, after it has enqueued the preceding update's work. Deliver it as soon as its copy dependency is installed. Retain device tensor lifetime tracking for all Stage 3 metadata, including nested library features. The tradeoff is less speculative VRAM and earlier delivery if the following CPU batch is slow, at the cost of losing H2D overlap if the preceding compute queue runs dry. Keep the existing shapes, seeds, sequence identity, model and optimizer steps.

Use a mocked copy/compute stream fixture to check that neither training loader requests the next CPU item before yielding the current one, all three nested payload tensors are recorded, and order and exhaustion are exact. Exercise the fixed-fit checkpoint and Stage 2 resume fixtures. Forecast 5–15 wall s, 5–16 CPU-s, .5–.95 GiB RSS, zero VRAM and 0% GPU busy. Lower bounds are 4 CPU-s and .45 GiB for the import and fixture path. Use `cpujob` with two CPUs, 2.5 GiB and 40 s. Same-work GPU throughput and numeric confirmation require a paired profile before promoting the transfer policy.

CPU 25612 passed all 10 cases in 7.08 wall s, 5.94 CPU-s and .52 GiB peak RSS with zero VRAM, GPU busy and MemoryHigh. Both trainers preserve stream order and retain every nested tensor until its consumer finishes.

## 2026-11-25 · Paired training profile registration

Compare the original uploader from frozen `790bda7e9d27` and this uploader in A/B/B/A order in one admitted lease after Stage 2 phase profile 25604. Each arm reinitializes the same donor-order fit and executes the same 12 updates. Compare all final parameters, optimizer state and EMA byte digests, and check initial score and batch-order receipts. Report both arm windows and co-tenancy. A/A establishes the solve's determinism on this setup. Lower bound is about 12 GPU-s and 50 CPU-s across 96 microbatches and four real pack initializations, with 2.5 GiB host and 7 GiB device working-set floors. Forecast 90–260 wall s, 110–420 CPU-s, 3.7–6.0 GiB host RSS, 8.5–12.5 GiB VRAM and 20–65% whole-lease busy. Use 7.5 GiB host, 12.75 GiB VRAM, four CPUs, 420 s and priority 2. [Registered driver](../../data/tmp/iso_kaggle_20261124/profile-trainer-prefetch.py)

GPU 25614 uses snapshot `8bd75fee37c0` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`. It requests no resources until 25604 succeeds.

## 2026-11-25 · Qualify both trainer changes in one lease

Replace unstarted 25614 to cover the additional CPU active-row handoff, which its snapshot predates. Keep A as the original uploader with GPU active-row discovery, B as the ready-first uploader alone, and C as B plus the CPU active rows. Measure A/B/C/C/B/A in one lease. Use 12 updates per arm on the same ordered plan. Compare full model, optimizer and EMA digests across all six arms. Each arm's profile reports its batch-order and initial-score digest. Forecast 125–390 wall s, 155–610 CPU-s, 3.7–6.2 GiB peak RSS, 8.5–12.5 GiB peak VRAM and 20–65% whole-lease busy. The minimum for 144 real microbatches and six initializations is approximately 18 GPU-s and 75 CPU-s, with the original 2.5 GiB host and 7 GiB device working-set floors. Use the same 7.5 GiB host, 12.75 GiB VRAM and four CPUs, with 540 s and priority 2. [Active-row fixture receipt](2026-11-25_iso-kaggle_trainer-active-rows.md)

GPU 25622 uses snapshot `3feb7d3ab685` and queues after successful 25604. Jobs 25614 and 25621 were cancelled before admission, with no resource usage.

## 2026-11-25 · Paired result

GPU 25622 completed all 72 scheduled updates. Every arm reported the same initial score and ordered batch hashes. All six final model, optimizer and EMA hashes differed, including the A/A control. This platform/run therefore did not establish exact training-state equivalence or identify a variant-specific deviation. Warm wall ms/update were A 199.28 and 231.34, B 217.41 and 224.72, C 231.82 and 236.86. The mean was 215.31, 221.07 and 234.34 ms/update respectively. The control spread implies limited timing precision. Neither proposed path showed a throughput gain on these inputs.

The attempt used 97.4 wall s, 129.19 CPU-s, 5.25 GiB peak RSS (4.85 GiB anonymous) and 9.57 GiB peak process VRAM. It saw 104,725 MemoryHigh events and 16.8 memory-full seconds. The wrapper attributed 11.5% GPU busy over the full lease and gpulog attributed 13.8% over 100 seconds. Both include six initializations and CPU-side state hashing. Restore the existing uploader and active-row discovery on the working branch. Keep the candidate commits and exact negative receipt for provenance. [State receipt](../../data/tmp/iso_kaggle_20261124/trainer-prefetch-parity.json) · [GPU log](../../.snap/logs/trainer-prefetch-active-abc.log)
