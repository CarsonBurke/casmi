---
date: 2026-11-25
line: iso-kaggle
arm: w1-beam-regenerated-donor-evidence
status: completed
result: "Archived Stage 3 v2 reads agree bitwise with native FP16 across all six channels and every rank on 1,024 W1 control and 1,024 mixed candidates with fresh guarded R4 sidecars."
topics: kaggle-serving, library-matching, c3-absent-truth, eval-protocol
scratch: data/tmp/iso_kaggle_20261125/w1-beam-regenerated-donor-evidence
---

## 2026-11-25: w1-beam-regenerated-donor-evidence (iso-kaggle)

The [beam shadow adapter](2026-11-25_iso-kaggle_kaggle-beam-shadow-adapter.md) reproduced the W1 top-5% mixed slot ledger exactly. Prepare a donor-enabled read without opening labels or regenerating counts. Choose the first eight gate-ordered changed bags that have fresh counts from 25937 and at least one donor surviving the live raw-copy predicate. Quarantine those prospective donor rows against every physical scan in the archived W1 gate population. Treat all donors as analogs in this intervention so the comparison does not depend on the historical exact-reference allowances.

Project original and mixed K128 rows against their independently counted physical graphs. Verify candidate, formula, graph-row and scan order, and prove the existing count keys cover every requested physical pair. Reuse only matching count values. Use the current live packer with the same guarded donor order and raw acquisitions in both arms, and sign separate sidecars that bind each arm's exact candidate order. Require the donor, peak and scan arrays to agree exactly across the two packs. Candidate–donor pairs are specific to each slate. The local CPU result establishes reference and counted geometry readiness for eight signed W1 bags. It does not measure ranking lift or physical T4 throughput.

Expect two 1,024-candidate ledgers with no uncovered pairs. The CPU minimum is one projected roster scan, copy closure over the W1 acquisitions and prospective donors, two sparse count slices and two candidate projections, about 5 CPU-s and .75 GiB RSS. Forecast 10–50 wall s, 10–55 CPU-s and 1.0–2.7 GiB peak RSS, zero VRAM and GPU busy. Use two CPUs and a 4 GiB host cap with 80 s through cpujob. A subsequent model read needs a separate device declaration.

CPU 26026 covered all 3,712 physical pairs per arm from already measured counts, after screening 6,759 W1 acquisitions and vetoing 52 prospective donor rows. The new sidecars sign separate ordered candidate ledgers. All eight checked donor, peak, scan and bag arrays matched bit for bit across slates. The CPU job took 10 attempt wall s and 2.53 scoped CPU-s, with .86 GiB RSS and 3.80 GiB inclusive peak. [Preparation and digest receipt](../../data/tmp/iso_kaggle_20261125/w1-beam-regenerated-donor-evidence/prepare.json) · [Preparation driver](../../data/tmp/iso_kaggle_20261125/w1-beam-regenerated-donor-evidence/prepare_w1_mixed_donors.py)

### 2026-11-25 · FP16 qualification

Read the two signed eight-bag arms with the admitted Stage 3 v2 checkpoint and independent frozen backbone. For each arm compare archived native and shared serving with eager FP16 and the IsoFormer SM75 head forced on the 5090. Demand identical ordered candidate coverage and exact bits and ranks within each arm. Report the shared score wall and memory separately from the native probes. Mixed-versus-control scores can differ and are used here only to check that the replacement geometry and regenerated sidecar are scoreable. The four eight-bag reads need about 5 GPU-s and 7 CPU-s at minimum. Forecast 15–60 wall s, 15–75 CPU-s, 1.6–3.1 GiB RSS, 2.0–4.5 GiB process VRAM and 25–75% mean process SM busy. Use priority 2, two CPUs, 4 GiB host, 5.25 GiB VRAM with a 4.5 GiB allocator cap and 80 s. Zero label reads. Physical T4 timing remains separate.

Device job 26027 is queued from snapshot `79a893d9f184`. It uses the staged V2 shadow release's actual archived Python source. [Qualification driver](../../data/tmp/iso_kaggle_20261125/w1-beam-regenerated-donor-evidence/qualify_w1_mixed_donors.py)

Job 26027 passed both signed arms. Each arm scored 1,024 candidates, with identical native and shared FP32 output bits in all six channels and zero rank differences across its eight bags. The control and mixed shared reads took 9.98 s and 4.57 s in cold-first order, with 2.68 and 3.19 GiB PyTorch reservations. The whole comparison took 30 attempt wall s and 31 scoped CPU-s. It used 2.6 GiB peak anon, 3.8 GiB inclusive memory and 4.0 GiB process VRAM, at 44% lease busy. These device measurements cover the archived Stage 3 v2 stack on the 5090 with its IsoFormer head forced to SM75. A donor-enabled MRR read and physical T4 measurements remain open. [FP16 parity and digest receipt](../../data/tmp/iso_kaggle_20261125/w1-beam-regenerated-donor-evidence/fp16.json)
