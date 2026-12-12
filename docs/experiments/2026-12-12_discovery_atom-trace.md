---
date: 2026-12-12
line: discovery
arm: atom-trace
status: completed
result: "41662/67/68 conditional 1% at .25 across three readers adds .00312 to .00497 prospective, −.00039 to +.00038 W1, −.00063 to +.00148 NP500."
topics: inverse, forward-model, neural-ranker, dev-panels
code: scripts/discovery/atom_trace.py
scratch: data/tmp/discovery_atom_trace*_20261212/
---

## 2026-12-12: atom-trace (discovery)


Search weak-ion found [V33](2026-12-11_v33_weak-ion-profile.md) limited recovery in eight showcase questions. [41652](2026-12-12_discovery_atom-weak.md) .25 conditional physical support below 1% of maximum sampled abundance helped all five slates with prospective +.00442 and W1 +.00038. Test stability in same Triad network, Triangle, and reversible Orbit. This is a test on overlapping exposures, not independent confirmation. Keep .25 and 1% as primary. Additional .1%, .3%, 3%, 10% and 30% to detect a monotone or interior maximum. Standard grader aliases graph/global/joint/independent/uniform/isolated in increasing threshold order. Blind removes the external price from context at 1%. Aggregate delta versus anchor includes questions with no measured signals or absent label. No authority for deployment. Predict prospective ≥+.002 at 1% on two of three models, W1 −.001 to .002, H1 +.002, NP500 ≥0 on two, history +.001. Expect larger thresholds to cost correct heads. Want a transfer mechanism that survives across axes and does not depend on selecting the best among many noise-level results.

Each issuer 5G 9 GiB device 2 CPUs 61s ~23 GPU-s .007 CPU-h 3 GiB RSS vs 6s loading 2.1 anon plus 9 calls at 41648 rate. Each grader 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon. Reproduce actual 41648 joint tape within 1e−4 at 1%.

### 2026-12-12 · Issued measurements

41657/63/64 issue Triad, Triangle and Orbit respectively. Triad reproduces 41648 exactly. Auxiliary changes in increasing cutoff order, including primary. The readers share data and many changed decisions.

**trace** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.000961 [-0.001675, +0.004688] 1/2 | -0.00004 +0.00134 +0.00096 +0.00014 +0.00134 +0.00134
- prospective +0.004418 [+0.001693, +0.007407] 2/13 | +0.00172 +0.00285 +0.00442 +0.00315 +0.00444 +0.00564
- w1 +0.000375 [-0.001730, +0.001795] 1/1 | +0.00059 +0.00058 +0.00038 +0.00135 +0.00109 +0.00062
- h1 +0.003218 [-0.002251, +0.011401] 0/1 | +0.00000 +0.00007 +0.00322 +0.00289 +0.00303 +0.00189
- np500 +0.001482 [-0.000018, +0.003909] 0/1 | +0.00130 +0.00130 +0.00148 +0.00027 -0.00239 -0.00249

issue 14.35 CPU-s 2.96 GiB RSS 2.07 anon 2.24 device reserved.
grade 11.22 CPU-s 2.45 GiB RSS 1.00 anon.

**tracepair** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.001206 [-0.001700, +0.005123] 1/3 | -0.00001 +0.00089 +0.00121 +0.00150 +0.00147 +0.00207
- prospective +0.003119 [+0.000849, +0.005731] 1/9 | +0.00180 +0.00209 +0.00312 +0.00347 +0.00459 +0.00474
- w1 -0.000018 [-0.002302, +0.001675] 1/1 | +0.00088 +0.00104 -0.00002 +0.00134 +0.00170 +0.00112
- h1 +0.003224 [-0.000211, +0.010138] 0/1 | +0.00000 +0.00012 +0.00322 +0.00217 +0.00176 +0.00019
- np500 -0.000315 [-0.003309, +0.002678] 1/1 | +0.00000 +0.00100 -0.00032 -0.00037 -0.00115 -0.00180

issue 26.93 CPU-s 2.99 GiB RSS 2.09 anon 2.72 device reserved.
grade 7.38 CPU-s 2.55 GiB RSS 0.93 anon.

**tracesite** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history -0.000176 [-0.003942, +0.004149] 3/3 | +0.00001 +0.00099 -0.00018 +0.00136 +0.00289 +0.00379
- prospective +0.004970 [+0.001845, +0.008344] 3/16 | +0.00201 +0.00338 +0.00497 +0.00293 +0.00376 +0.00481
- w1 -0.000393 [-0.002227, +0.001018] 1/1 | -0.00080 +0.00013 -0.00039 +0.00007 -0.00154 -0.00486
- h1 +0.003319 [-0.002148, +0.011452] 0/1 | +0.00000 +0.00007 +0.00332 +0.00206 +0.00398 +0.00219
- np500 -0.000634 [-0.004431, +0.002773] 2/1 | +0.00096 +0.00130 -0.00063 -0.00063 -0.00435 -0.00735

issue 22.03 CPU-s 2.93 GiB RSS 2.12 anon 2.24 device reserved.
grade 7.13 CPU-s 2.56 GiB RSS 1.04 anon.

