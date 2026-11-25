---
date: 2026-11-24
line: spec2fp
arm: held-roster-packs
status: completed
topics: inverse, eval-protocol, shortcut-leakage
code: scripts/spec2fp/eval_pack.py
result: Built signed selection, H1, np500, W1 and clean-z evidence and 3,593,121 held candidates, with 766 independent calibration identities.
---

## 2026-11-24: held-roster-packs (spec2fp)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

## 2026-11-24 · Held-out ranking inputs

The [guarded fit](2026-11-24_spec2fp_guarded-inputs.md) withholds the joint key, series, and acquisition components. The [matched forward read](2026-11-24_simdata_matched-forward-read.md) identifies the frozen compact panels. Read the native np500 and H1 full shortlists, W1's 2,750 query roster, and full clean-z formula buckets, including the injected absent truths. Expect 303,162 np500, 76,600 H1, 1,371,319 W1 and 1,842,040 clean-z candidates. Attach the exact available metric key and audit compact isomer physical ordinals. Use query truth chemistry only to bind the benchmark's already fixed formula in np500 and clean-z. In H1 and W1 every distinct served formula gets its own spectral hypothesis. Extract raw peaks once per unique physical scan and annotate under the candidate formula before using the reader. Compare archived np500 permutations on the same rosters. Internal selection uses the signed selection identity partition only. Multi-acquisition evidence uses all scans in blocks of at most three.

**Compute forecast.** Use four CPUs and no GPU. Stage internal selection, H1 and np500 first. Their physical floor is below 0.12 CPU-h to cache missing extras and process distinct scan hypotheses. Expect 0.09–0.30 CPU-h, 1.5–4 GiB anon, about .6 GiB candidate and evidence stores, and a 350 s attempt with 7 GiB capped total. Stage full W1 and clean-z separately. They have about 2.8M distinct drawings before cross-panel cache hits. The additional cached family construction and stored fingerprint gather give an analytic floor of 0.65 CPU-h and about 3.6 GiB packed candidates. Forecast 0.75–1.35 CPU-h, 3–6 GiB anon (at least about 1 GiB for compact dictionary, mapped gathers and workers) and 8.5 GiB with file cache active. Set a 1,500 s attempt with a 10 GiB cap. New fingerprint misses are SMILES keyed. No GPU process parses structures, annotates spectra, or joins rosters.

## 2026-11-24 · Small packs measured

CPU job 25067 completed in 115 s with 2.47 GiB peak anon and about 320 CPU-s in the three builders. The 766 calibration identities bind all 13,895 signed physical scans. H1 holds 76,600 candidates, 1,769 query/formula hypotheses, and all 1,997 physical acquisitions. np500 holds all 303,162 frozen candidates and all 500 query/formula hypotheses. Right vs permuted annotation support is .8454 vs .7521 of square-root-intensity weight. The calibration read selected 64 peaks from the raw signed acquisition rows and reannotated them at the same tolerance.

CPU job 25080 reached the physical W1 roster and stopped in the first additional fingerprint batch. W1 contains unparsable archived drawings. Keep each physical row, cache the same empty representation all shared fingerprint builders use, and mark wholly empty fingerprints as unscored. The expected-tie evaluator keeps full query denominators and uses the incumbent for a missing fusion contribution. Retry the unchanged full buckets and resource forecast.

## 2026-11-24 · Full roster results

CPU job 25085 completed both large packs. W1 has 1,371,319 physical rows, 1,252,264 drawings, and 44,887 candidate formulas across 2,749 nonempty query slates. The 2,750-query denominator is retained. Its 112,211 scan/hypothesis pairs reuse 6,758 physical acquisitions. The pack used 1,002.6 CPU-s and 2.88 GiB peak anon. Full clean-z has 1,842,040 rows, 1,579,449 distinct drawings and all 688 queries. It used 968.5 CPU-s and 2.96 GiB peak anon. Peak combined cgroup memory was 8.68 GiB with file cache. The complete held pack is 4.2 GiB. The shared extra fingerprint store is 654 MiB after all four held rosters are staged.

The measured small job reannotated the signed internal calibration subset once after its audit. Future pack builds gather the existing 128-peak annotations from the two physical archives and select strongest peaks from those arrays. The measured scoring receipts remain bound to the original sealed arrays.
