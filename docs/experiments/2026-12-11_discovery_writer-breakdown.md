---
date: 2026-12-11
line: discovery
arm: writer-breakdown
status: completed
result: Writer V5 on 845 blind inputs. Full raw response repair fills 11,217 empty entries on 298 queries, raising repeated tokens from 30,412 to 38,711 with all other fields byte-identical. No accuracy read.
topics: writer, spectrum-density, generation
code: src/casmi/aligned/writer_breakdown.py
---

## 2026-12-11: writer-breakdown (discovery)

### 2026-12-11 · Before the parity run

[Writer input](2026-12-11_discovery_writer-input.md) counted missing
observations conservatively on a replay of the [lossless encoder](2026-11-23_writer_lossless-evidence-encoder.md).
Implement the strict existing-token arm as an opt-in native evidence
producer. Test parity with unmodified `hypothesis_rows` under measured
and annotated synthetic inputs. Every field must match exactly except
zeros of `p_sw` on valid same-adduct observations. Check tie refusal,
missing/stepped energies, slot order, representative identity, isotope
annotations, model input, padding and independent reusable route arrays.

Then use only the same 54727b31 blind projection and 5dc3249f raw
measurement tape on 845 development queries. Compare the exact response
cells against the audit implementation in addition to aggregate counts.
Predict 6,245 additions from already acquired scans and 11,217 from full
raw peaks with the same authoritative top 182 and unchanged 182-token
shape. No formula labels, donor rows, fit, GPU, new chemistry or
protected panel. This is an input test. Calibration under these response
statistics remains unknown.

Fixtures under cpujob, one CPU, 2G, 28 s. Expect 2–9 CPU-s and .8 GiB
RSS against ~1.5 CPU-s/.4 GiB import floor. Real replay under cpujob,
2 CPUs, 3G, 42 s. Expect 3–13 CPU-s (.0037 CPU-h) and 1 GiB RSS, floor
2.5 CPU-s/.76 GiB for native import, digest checks, alignment and 37627
control. Keep only the record. No edits to the existing issuer or packer.

### 2026-12-11 · Exact evidence parity

37653 and 37658 passed all 14 [synthetic tests](../../tests/test_writer_breakdown.py)
with Numba disabled and enabled respectively, 1.48 and 2.10 s, .43 and
.44 GB anonymous. A small real Writer accepted both blind and annotated
inputs on CPU. 37657 ran the [blind comparison](../../scripts/discovery/writer_breakdown.py)
on every signed measurement in 2.42 CPU-s, .85 GiB RSS, .45 GiB anonymous.
Run `python -m scripts.discovery.writer_breakdown` under cpujob. Every
chosen cell agreed with the independent matching code from 37627. Both
implementations use the native alignment kernel. Every other field was
byte-identical, including collision energies and representative m/z.

| Input to response matching | Queries changed | Extra positive entries | Existing tokens updated | Singletons becoming repeated |
|---|---:|---:|---:|---:|
| Native 182 peaks per scan | 294 | 6,245 | 6,047 | 4,919 |
| Full raw tail | 298 | 11,217 | 10,426 | 8,299 |

The full arm keeps 107,617 tokens at 182 positions per query. It changes
147,842 observations to 159,059 and 30,412 repeated tokens to 38,711.
The larger +8,613 repeat count from the original audit included filling
vacant token positions. This implementation leaves those positions empty.

### Opt-in interface and limits

Prepare once per batch with
`casmi.aligned.writer_breakdown.Breakdown.from_raw(store, config, spectra, vocab)`.
The store has the measured SpectrumStore arrays and the Writer's adduct
vocabulary. Each entry in spectra gives the ordered store row numbers for
one query. Use the returned object's `source` and corresponding local
`spectra` for donor retrieval. Where only the existing acquisition
projection is available, use `Breakdown.from_acquired(source, config, spectra)`
with rows in that projection. Call `batch.rows()` for the blind formula
head and `batch.rows(formula_counts)` per conditioned route. These return
independent writable arrays for ordinary context filling. The latter
requires one element-count vector per query. The existing signed paths
remain intact.

The module uses the original top-182 acquisition, native 128-per-scan
selection and 182-position budget to fix the rows. Re-aligning all
available peaks must preserve an unambiguous representative scan and
exact float32 coordinate and agree on every occupied slot. Accept only
positive responses strictly below the source scan's 128th weight. The
native same-adduct rule stays in effect. No assignment is inferred for
unobserved points. The same geometric match can represent background
or coincident peaks. Changing the response matrix alters persistence,
dispersion and weighted acquisition features seen by a trained model.
This verifies tensor compatibility only. A calibrated fit and matched
proposal and ordering read are still needed.
