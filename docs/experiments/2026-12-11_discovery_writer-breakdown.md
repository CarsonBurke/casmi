---
date: 2026-12-11
line: discovery
arm: writer-breakdown
status: planned
result: unknown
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
