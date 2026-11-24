---
date: 2026-11-20
line: omni2
arm: what-weaker-query-spectra-cost-omni-and-kin2-gpu
status: legacy
result: degraded query spectra, W1 RR@25 base omni-kin2 .428: floor .5/1/2% costs -.008/-.023/-.037 (omni minus kin2 within +-.002), cap 64 free (-.0005), cap 32 -.005; Enveda omni loses .02-.03 less (CIs cross 0)
topics: omni, spectrum-density, instrument-shift
parent: One native frozen F execution path
moved_from: ABLATIONS.md line 21754 at b2b89c7b
---
### 2026-11-20 · omni2: what weaker query spectra cost omni and kin2 · GPU scores, CPU reads

Scope: **series-guard-v2**. Networks: omni-kin2 `runs/omni/ladder/omni-kin2/ema_2822.pt` and kin2
`runs/e2s/ktrain/kin2/ema_16400.pt`, unchanged. Only the query spectra change. Each one is re-recorded at serve time
as a less sensitive acquisition would have recorded it (`casmi.omni.evaluate degrade`, commit ab62d7a):
- a floor drops peaks under 0.5, 1 or 2% of the spectrum's base peak;
- a cap keeps the 64 or 32 strongest peaks.

The raw peak count becomes the surviving count, so a thinned spectrum is not marked cut. Candidates, rows and edges
are recounted on the degraded spectra. Each variant's RR is paired per query against the same network on the source
build's rows, with 90% query bootstraps (`scripts/omni/degrade_read.py`). The mean is taken over spectra read before
the 128-peak cut. Jobs: 22455-22461 and 22475-22477 (snapshot c74cf0101a70).

W1 same-formula RR@25, 2,215 queries (base: omni-kin2 .428, kin2 .386):

| Variant | Mean peaks | omni-kin2 | kin2 | omni minus kin2 |
|---|---|---|---|---|
| floor 0.5% | 73 -> 37 | -.008 [-.014, -.003] | -.009 [-.014, -.005] | +.001 [-.005, +.008] |
| floor 1% | 73 -> 30 | -.023 [-.029, -.017] | -.021 [-.027, -.014] | -.002 [-.010, +.006] |
| floor 2% | 73 -> 22 | -.037 [-.045, -.029] | -.038 [-.045, -.030] | +.000 [-.009, +.010] |
| cap 64 | 73 -> 45 | -.0005 [-.004, +.003] | +.001 [-.002, +.005] | -.002 [-.007, +.003] |
| cap 32 | 73 -> 26 | -.005 [-.011, -.000] | -.006 [-.012, -.001] | +.001 [-.006, +.008] |

Enveda series block, truth-formula rows, 128 queries (base: omni-kin2 .798, kin2 .782):

| Variant | omni-kin2 | kin2 | omni minus kin2 |
|---|---|---|---|
| floor 0.5% | -.005 [-.035, +.026] | -.036 [-.063, -.013] | +.031 [-.003, +.066] |
| floor 1% | -.014 [-.047, +.021] | -.042 [-.074, -.011] | +.028 [-.014, +.073] |
| floor 2% | -.038 [-.072, -.000] | -.071 [-.110, -.033] | +.034 [-.014, +.081] |
| cap 64 | +.010 [-.012, +.031] | -.010 [-.029, +.007] | +.020 [-.005, +.044] |
| cap 32 | -.004 [-.030, +.023] | -.025 [-.050, +.001] | +.021 [-.015, +.056] |

What it shows:
- **Weak peaks are evidence for both networks.** On W1 the floor's cost rises with its height: .008, .023, .037.
  The 1% floor costs more than .01, so it was reported to the lead and omni-scale.
- **The cost depends on which spectra lose peaks, not on how many peaks go.** The 32 cap leaves fewer peaks than the
  1% floor (26 against 30) and costs about a quarter as much (.005 against .023). A cap thins only dense spectra. A
  floor also strips the weak peaks of sparse spectra, where they are a large share of the evidence.
- **The 64 cap is free on W1.** A 64-peak pack would cost nothing measurable at serve. omni-scale notes it as a
  cheaper twin of m1's 128-peak pack, not as a change to m1.
- **omni is not more fragile than kin2.** On W1 every omni-minus-kin2 interval holds 0, and all five point estimates
  are within .002 of it. On Enveda, omni loses .02 to .03 less than kin2 at every setting, but every interval crosses
  0 at n=128. The W1 null is the reliable statement.

Reports: `data/tmp/omni2_20261120/degrade_w1.json` and `degrade_enveda.json`. Builds:
`data/e2s/omni/deg/{w1,enveda-s1}-{f005,f01,f02,c64,c32}`.

Host cost per W1 variant, both networks scored: about 800 s wall and 794 CPU-s, anon peak 3.3 GB. The page-cache peak
was 13 GB under a 24 GB cap, which was too high. The last three variants ran under 6 GB. GPU time is about 1 min of
read per network after a 2 min compile. The degrade build itself is CPU: it repacks the source spectra and symlinks
the rest.

