---
date: 2026-11-20
line: legacy
arm: macro-d0-c2-on-astra-s-reference-fidelity-panels
status: legacy
result: c2 on reference-fidelity panels: far cross-collection raw pair error .059 (one contest, pregabalin), pmi .097; near raw .179 vs measured .344; pmi never better than raw; all in-sample (89.7% exposed); inconclusive
topics: forward-model, library-matching
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 15987 at b2b89c7b
---
### Macro · D0: c2 on Astra's reference-fidelity panels (2026-11-20, GPU seconds)

The question was whether c2 already closes the far cross-collection gap that Astra's f0 pilot found for simulated
references (measured .005, f0 .131 pair error). If it does, a simulated-reference channel has no system target there.
D0 re-scores Astra's 160 frozen two-energy panels (`challenge_reference_fidelity/reader/f0_blind_l8`) with
production c2 (`runs/aligned/c2/best.pt`). Each (query scan, candidate) pair is read as a singleton bag under the
panel formula. Raw = log p(spelling | scan, formula); pmi = raw minus c2's formula-only prior. The two views add. The
score replaces the cosine in Astra's assay unchanged. Only margin signs enter err and RR, so the substitution is exact
there; the shift columns and mixed arms are not read. Reads are in bf16 (production) and full fp32. The fp32 numbers
below are the decision arms. Predictions registered in `docs/macro-2026-11-20.md` §4: far cross-collection error .02
to .06, near cross-collection ≤ .30, pmi below raw on near.

- Far cross-collection (< .5; 11 targets, 30 pairs): raw .059 [−.02, .18 change against measured], pmi .097.
  - Raw's error is a single contest. Pregabalin loses to 8-aminooctanoic acid by 5.1 nats over the two views; the
    other 97 directed views win.
  - The gate (≤ .02 drop D0b and D1; ≥ .08 run D0b) is met by neither arm. It did not name an arm. Inconclusive.
- Near cross-collection (≥ .7, 8 targets): raw .179 against measured .344 and f0 .432; the interval spans 0.
- Public within-collection ≥ .7: raw .208 against measured .014 and f0 .465.
- e180 ≥ .7: raw .188 against .313 and .250.
- pmi is never better than raw on a near or mid cell. It is clearly worse on e180 .5-.7 (.418 against .080, interval
  excludes 0), public within ≥ .7 (.323 against .208) and public cross ≥ .7 (.548 against .179). The registered
  "pmi below raw on near" is falsified on this sample.
- Exposure (c2 training pack wpack2, train role, mirror groups; membership, not observed optimizer use):
  - Query and truth exposure coincide on 89.7% of contests; rivals are 95.1% exposed.
  - e180 is fully exposed, each public regime has 2 unexposed targets, and the all-unexposed subset is empty.
  - Every c2 number above is in-sample.
- bf16 against fp32: per-score differences are median .14 / p99 .99 / max 1.49 nats (raw) and .18 / 1.11 / 1.65
  (pmi). One cell flips (raw public cross .5-.7, .086 → .156, one target); no conclusion moves.
- W1 stage-2 support: 0 of 1,790 contest views lie in an eval bag (2 of 42 truths are eval truths, with other
  scans). No W1 score was manufactured.
- Reading: D0 cannot decide its question. D0b (analogue-conditioned f0, ≤ 15 GPU-min) is not run on this cell,
  because a .06 effect sits inside an interval about ±.15 wide. The channel's promotion moves to D1 (eval rows by
  band). "pmi-centred" becomes an open D4 arm rather than a design premise.
- An independent red team found one defect: subset summary.tsv, by_acquisition.tsv and panel_results.parquet were
  full-sample tables under subset names. They are now removed from subset directories; pair_bands.tsv was always
  correctly split. It also found the forking-path issue in the gate and the one-contest dependence.

Cost: build, the c2 read scopes (13.7 and 62.2 CPU-s) and the assay (22.1 CPU-s). c2 reads of 2,025 pairs: 7.5 GPU-s
(bf16) and 38.5 GPU-s (fp32), 1.28 GB peak, mlq jobs 21869 and 21876. A first job (21853) failed on the machine's
NVML driver/library mismatch; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` works around it.
[Script](scripts/macro/d0_c2.py) · [Assay summary](data/tmp/macro_20261120/d0/assay.json) ·
[fp32 bands](data/tmp/macro_20261120/d0/c2_cond32/all/pair_bands.tsv) · [W1 support](data/tmp/macro_20261120/d0/support.json)

