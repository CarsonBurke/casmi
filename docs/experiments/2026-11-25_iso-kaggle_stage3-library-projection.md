---
date: 2026-11-25
line: iso-kaggle
arm: stage3-library-projection
status: completed
topics: kaggle-serving, library-matching, eval-protocol
code: src/casmi/isoformer/serve.py, tests/test_isoformer_serve.py
result: "Signed shared serving binds an independent backbone and 32 selected bags across W1, NP500, H1 and held-native (3,584 candidates, 20,608 counted instances). Routing matches native CPU bits. Trained-model FP16 pending."
---

## 2026-11-25: stage3-library-projection (iso-kaggle)

The [native held reader](2026-11-24_iso-rag_held-native.md) uses signed per-peak `LibraryEvidence`. The in-flight clean Stage 3 v2 recipe also uses separate measured alignments. Extend the packed FP16 reader to bind the same library manifest, exact candidate/formula roster, physical scan assignments and graph/spectrum stores. Reuse `LibrarySidecar.open`, `project_library` and its padded maps. Keep candidate order and copy/dtype semantics. Test with nonzero separate-alignment evidence and an ABSENT output, and reject candidate and scan mismatches before projection. This is the signed offline qualification path. Live hidden-query sidecar building and the v2 checkpoint remain outside this test.

Run the touched serving, library data and library model fixtures through `cpujob`. Forecast 7–27 wall s, 6–24 CPU-s, .6–1.35 GiB peak RSS, zero VRAM and 0% busy. Lower bounds from the held fixtures are 5 CPU-s and .45 GiB for model imports and packed tests. Use two CPUs, 3 GiB and 55 s. Stage 3 checkpoint parity requires its trained artifact and registered GPU comparison.

CPU 25714 passed 25 tests in 8.09 wall s, 6.63 CPU-s and .58 GiB peak RSS. Zero GPU, VRAM and MemoryHigh. Review tightened two native contracts before shipping. Library evidence requires scalar candidate evidence to be disabled, and the signed candidate order must be preserved. Add explicit `bag_id` routing for held native rows where multiple bags share an original `qid`. Repeat with the original CPU resource forecast and reservation.

CPU 25717 passed 26 tests. It took 7.07 wall s, 6.30 CPU-s and .59 GiB peak RSS with zero MemoryHigh, GPU or VRAM. The Stage 3 packed fixture runs separate-alignments library inputs with nonzero learned contribution, compares all score and ABSENT values exactly, and detects omission of the library features. The binding fixture rejects missing or misordered candidates and incorrect acquisitions, and accepts two native `bag_id` rows that share original owner `qid`. Production weight activation remains subject to the trained-model audit and a live signed evidence producer.

## 2026-11-25 · Carry the exact separate v2 backbone

The clean Stage 3 v2 recipe (25685) reads `runs/omni/omni-np/v2-clean/ema_9627.pt`, while incumbent S2o reads Kin2. They share all 22 adduct vocabulary entries in the same order and both use kinetic emission. Config values differ in `floor` and `neutral_domain`. Allow an explicit, independently SHA-bound copy of the head's frozen backbone in the release manifest. Keep this option distinct from the incumbent override. Match the bound geometry vocabulary and keep the existing old manifest path working. A library-enabled checkpoint may be staged for offline qualification and requires signed live inputs before Kaggle reranking. No real weights are activated by these tests.

CPU tests cover the build asset binding, runtime weight selection, legacy manifests, mismatch errors and the frozen overlay handoff. Forecast 50–115 wall s, 47–120 CPU-s, 1.15–2.1 GiB peak RSS, zero GPU busy and VRAM. The packed and process fixtures need at least 40 CPU-s and .8 GiB RSS. Use two CPUs, 3.5 GiB and 160 s through `cpujob`.

CPU 25723 reached 100 of 119 broad cases without a reported test failure, then hit its 160 s attempt budget. It used 141.09 CPU-s and 2.08 GiB peak RSS with zero MemoryHigh, VRAM and GPU busy. Limit the retry to the IsoFormer cases in the three files. Forecast 42–94 wall s, 39–95 CPU-s, 1.05–1.9 GiB RSS, zero VRAM and 0% GPU busy. The seven frozen-overlay subprocess cases and packed reader fixtures need at least 35 CPU-s and .7 GiB. Keep two CPUs and the 3.5 GiB cap with 125 s.

CPU 25725 passed all 22 targeted cases (98 deselected), including the legacy format and the separate frozen weight file with the correct SHA, an incompatible adduct vocabulary rejection, and the runtime gate for absent library evidence. It used 51.47 wall s, 49.59 CPU-s and 1.37 GiB peak RSS, with zero MemoryHigh, VRAM and GPU busy. The Stage 3 fit stays external to this package check.

## 2026-11-25 · Compare both FP16 paths on signed bags

The [signed held geometry](2026-11-24_iso-rag_held-native.md) assigns independent bag IDs to some views of the same original query. Sample once in the appropriate namespace and give both readers the same physical bags. Leave the signed candidate and scan files intact for the native reader. Bind its explicit checkpoint path to the same frozen backbone used by the shared reader and require both ABSENT channels when either output has them. The CPU fixtures exercise both namespaces, preserve original native paths, and reject absent or changed manifest bindings. A structural preflight of the available W1, NP500, H1 and held-native inputs tests that the widest eight bags on each panel can all map to matching ordered packed rows and acquisitions. No trained score or evidence arrays are read.

Forecast 10–32 wall s, 8–38 CPU-s, .7–1.75 GiB RSS, zero VRAM and 0% GPU busy for the focused tests and four-panel structural preflight. The tests and metadata reads need at least 6 CPU-s and .5 GiB RSS. Use two CPUs, 3 GiB and 65 s through `cpujob`. CPU tests also repeat the new and legacy iso-only adapter calls after review.

CPU 25738 passed 19 focused tests and mapped 1,024 signed W1 rows. It stopped on the NP500 whole-roster check because that input has 975 physical bags across 500 shared query IDs. H1 also has sibling bags. Pass the explicit signed bag IDs into the packed reader and require one distinct bag per packed query plus full candidate and scan equality. The native Stage 2 reader writes NaN placeholders for both ABSENT fields, which the comparison now accepts when the shared path has no routing fields. The attempt used 14.14 wall s, 12.46 CPU-s and .68 GiB peak RSS with zero MemoryHigh, VRAM and GPU busy. Repeat the tests and metadata preflight with the same resource forecast and reservation.

CPU 25740 passed 19 focused cases and mapped all 1,024 selected rows on each of W1 and NP500. The preflight stopped on H1 because its underlying Omni candidate table omitted formula strings. NP500 and H1 both need the signed `read-table` descriptors, which share actual graph and spectrum arrays with their counted sources. Project the H1 formula strings from signed physical keys `(qid, ik14, row)`, and carry the existing count receipt after checking that its source basis, graph arrays, spectrum directory, query file and edge archive agree. The attempt used 13.12 wall s, 11.74 CPU-s and .58 GiB peak RSS. Zero MemoryHigh, GPU and VRAM. Repeat with the same CPU resource forecast. The metadata-only table view adds at least .1 CPU-s for receipts and the formula join with no graph feature recreation.

CPU 25744 passed 19 tests and all four panels' structural preflight. It validated 32 bags, 3,584 ordered candidate rows and all 20,608 selected graph/acquisition count keys. The shared and native inputs point at matching signed graph descriptors, rosters and acquisitions. The job used 13.13 wall s, 11.60 CPU-s and .63 GiB peak RSS with zero MemoryHigh, VRAM and GPU busy. [Signed preflight](../../data/tmp/iso_kaggle_20261124/stage3-signed-bag-preflight.json)

The raw `z_absent` logit is the learned routing output. Its probability also depends on the selected scores' logsumexp. Native applied a float64 NumPy reduction and clipping. Shared applied a float32 GPU reduction, which can differ at the last bit even with identical weights and logits. Use native arithmetic for both and preserve physical order within each bag. Compare the historical native probability bits over an interleaved precision and saturation fixture, and re-run the focused serving files and signed preflight. Forecast 10–33 wall s, 8–37 CPU-s, .65–1.7 GiB RSS, zero VRAM and 0% GPU busy, with at least 6 CPU-s and .5 GiB for setup and fixtures. Use two CPUs, 3 GiB and 65 s.

CPU 25745 passed all 23 focused tests and the same four-panel structural checks. The finalizer reproduced historical float64 probability bits including saturated, interleaved and unscored bags, and matched float32- and float64-stored candidate scores. All four signed ledgers already use increasing rank order within each bag, so both readers use the same physical reduction order. It used 13.12 wall s, 11.58 CPU-s and .59 GiB peak RSS. Zero MemoryHigh, VRAM and GPU busy. The raw learned outputs still require trained Stage 3 FP16 qualification after checkpoint approval.

## 2026-11-25 · Assign the projected live graph its row identity

The compact live nominee pack needs the same native row-order descriptor that held `LibrarySidecar` validates. Derive it from the exact ordered source cache rows, source path and generation, and graph layout. Store the same identity in both the packed descriptor and the table build, so the existing geometry count binds it. The fixture compares every existing graph payload and count to the source projection and verifies a second nomination output order over the same graph rows yields the same identity. Forecast 7–22 wall s, 6–21 CPU-s, .55–1.3 GiB RSS, zero VRAM and 0% GPU busy, with minima of 5 CPU-s and .45 GiB for imports and packed fixtures. Use two CPUs, 3 GiB and 50 s. This prepares the graph binding for a separately authorized live donor producer.

CPU 25746 passed all 18 selected cases. The live graph identity stayed stable when nomination order changed. The physical graph columns, row reverse-map and counted edge payload remained exact. The job used 8.08 wall s, 6.92 CPU-s and .61 GiB peak RSS with zero MemoryHigh, GPU and VRAM. The guard on live Stage 3 scoring remains in force.
