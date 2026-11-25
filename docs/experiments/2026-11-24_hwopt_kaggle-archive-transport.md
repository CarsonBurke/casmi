---
date: 2026-11-24
line: hwopt
arm: kaggle-archive-transport
status: completed
result: "runtime and two compiler archives transfer 3.318 GB instead of 6.427 GB (−48.37%); all three decoded tar SHA-256 digests match exactly; 25 fixture tests pass, including legacy tars, cleanup and expanded-byte admission; physical T4 wall unmeasured"
topics: kaggle-serving, speed, compute-infra
---

## 2026-11-24: kaggle-archive-transport (hwopt)

Question. Can the exact compiler and site tar streams reach the Kaggle kernel in fewer bytes with a portable
codec? `records find 'SM75'` and `records find 'compile artefacts'` found the
[existing X4 harvest/restore](2026-11-23_kaggle_make-fast-the-kernel-profile-and-design.md) and its local warm F0
times, 31.8/30.2 s → 3.5/2.9 s. Neither an Inductor cache harvested on the 5090 nor `sm75_compile.py`'s
cross-codegen Triton probes are native serving FX caches for the T4. Keep the same runtime binding.
Native execution logs show the fsi-fix setup reached 283 s, and T4 Omni spent 214–238 s in graph setup
on 200k rows. Transport affects the former and the cost of attaching an existing native compiler harvest.

Prediction before the sample. Eight 16 MiB samples per actual runtime and two compiler archives,
uniformly spaced across each tar. Gzip level 1 should leave 30–70% of the runtime tar and 12–35% of the
compiler tars, with host inflation above 180 MB/s. Check exact decompressed bytes. Expect 5–35 wall s,
4–16 CPU-s, peak anon 0.2 GiB and 0 GPU-s, busy and VRAM. The work is one read of the 384 MiB sample,
level-1 compression and one decompression, with one slice resident. Avoid a full repack until the compressed
footprint and decode cost justify it. Mount transfer bounds use measured sequential 37–200 MB/s; measured
local inflation is a sensitivity input, since the Kaggle VM and observed mount throughput can differ.

Sample read, mlq 25071. All 24 slices returned exactly. Eight slices of the 5.63 GB torch site tar
compressed to 45.1% and inflated at 417 MB/s locally. Inductor and Triton tars compressed to 18.0%
and 18.5% and inflated at 539 and 506 MB/s. The job took 5 wall s and peaked at 0.10 GiB anon with
no GPU work. At these ratios a complete runtime and compiler transport loses about 3.74 GB of
mount bytes, worth 19–101 s of transfer at the measured 200–37 MB/s before decode and disk overlap.
Use gzip level 1 at staging, preserving the exact original streams and .bin names. Keep a native
commit's harvest raw and count the expanded sizes at restore admission.

Prediction before the focused tests. The launcher opens both legacy and compressed archives, keeps
the executable bit and contents, discards an archive with a digest mismatch, and reserves expanded
bytes before loading. The staging operation preserves the raw bytes and keeps the old runtime pins.
Expect 6–30 wall s, 4–20 CPU-s, 0.9 GiB peak anon and 0 GPU-s, VRAM and busy. The work is limited to
fixture imports, a tiny offline wheel and tiny archive round trips.

Prediction before full transport measurement. Stage the existing runtime and the two historical
5090 compiler tars without rebuilding any compiler artifact or installing wheels. Feed each gzip
archive to the same decoder family as the kernel and hash its uncompressed stream against the
original receipt. Expect 2.2–3.3 GB runtime and 0.11–0.22 GB total compiler transfers, zero hash
differences, 55–125 wall s, 55–100 CPU-s, 0.35 GiB peak anon, and 0 GPU-s, VRAM, and busy. Minimum cost
is one raw read/encode (6.43 GB), one compressed read/hash at publication, and one streaming gzip
decode/digest for the exact gate. No full-size GPU run.

The focused loader and staging tests passed in mlq 25090. Review found that a push arm adding the new
runtime through its extra attachments would inherit the old runtime too. Add a runtime replacement
argument to the normal metadata path and check preflight on both tar types. Confirm early decoder
failure cleans the staging directory. Expect 5–20 wall s, 3–12 CPU-s, 0.4 GiB peak anon and
0 GPU-s, busy and VRAM. The analytic minimum is the preceding fixture gate and two tiny preflight tars.

## 2026-11-24: results

MLQ 25092 staged actual archives and streamed each decompressed tar through SHA-256. The native binding, compiler
root names, runtime's package pins, original lengths and uncompressed digests all matched.

| Archive | Raw bytes | Transport bytes | Local inflate + digest, s |
|---|---:|---:|---:|
| Torch site | 5,632,757,760 | 3,172,457,849 | 15.30 |
| Inductor | 467,087,360 | 86,032,828 | 0.98 |
| Triton | 327,188,480 | 59,989,394 | 0.71 |
| Total | 6,427,033,600 | 3,318,480,071 | 16.99 |

The site compressed to 56.3% rather than the 45.1% point sample. Its substantial shared-library spans caused
unequal sample weight. The full measured payload saving is 3.11 GB, equivalent to 15.5–84.0 seconds of mount
transfer at 200–37 MB/s. That range prices only bytes. Extraction, disk writes and the reader/decoder overlap can
change the actual wall saving. Expanded disk footprint and the native harvest cap are unchanged. The staging
and hash gate took 91 wall s and 85.73 CPU-s, peaked at 0.23 GiB anon, and saw 6,376 MemoryHigh events with no GPU use.

MLQ 25097 passed 25 targeted tests across runtime staging, preflight, kernel restore, failure cleanup and dataset
selection. The job took 7 wall s and 0.14 GiB peak anon. The default push template still uses its existing runtime.
The explicit `--runtime` path selects a compressed release in its place and runs the existing exact bundle and stress
receipt checks. No push was made.

Local artifacts in `data/tmp/hwopt_20261124/archive-transport`:

- `kaggle/casmi-torch-site-compressed`, release SHA-256
  `3294432e310efa6d2f681b756487943ee48dbff9f678994b0e98b27d33018c57`.
- `kaggle/casmi-compile-cache-hwopt-local-gzip`, release SHA-256
  `f7b2e7b444b8455db2e7808f107096e13262fe8f3bfa124f848753eb59d694db`.
  This is the 5090 harvest and retains its 5090 binding.
- `kernel/kernel-metadata.json` selects the compact overlay and compressed runtime. A native T4 harvest would be a
  separate attachment under the same exact runtime binding.
- `sample.py`, `verify.py` and `verify.json` preserve the measurement and full digest evidence.

Physical T4 transfer and restore times, native SM75 compiler hit coverage, and the complete 1.4 T4-hour gate remain open.
