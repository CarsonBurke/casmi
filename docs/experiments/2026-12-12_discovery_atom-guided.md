---
date: 2026-12-12
line: discovery
arm: atom-guided
status: completed
result: "41882/41903–5 guided held intact .84836 recovered .49092 on 174. At .25 prospective +.00571 W1 −.00024 H1 −.00525 NP500 −.00464."
topics: training-recipe, neural-ranker, generation
code: scripts/discovery/atom_guided.py
scratch: data/tmp/discovery_atom_guided_20261212/
---

## 2026-12-12: atom-guided (discovery)

Search guided-fit found [41806–54](2026-12-12_discovery_guided-fit-contests.md). Of active W1 top 15 slots, 4,686 written and 2,427 further guided candidates. [41740/56](2026-12-12_discovery_atom-repriced.md) .84147/.44498 on historical-price-adjusted intact and withheld recovered competitions but the generated rivals were local attachment changes, not highly supported products anchored at other formulas. [41704](2026-12-12_discovery_reaction-shift.md) even a positive-only reaction likelihood loses against generated competition. Replace 8 local positions by the new bank, keep 15 listed, K1+K2 events and cross-fit conditional prices including actual parent provenance, original learning rate, view zero selection. The forced intervention only identifies a leader for removal, its replacement comes from a separate independent retrieval. No swapping out the controlling metadata after issuance. Hypothesize stronger residual evidence against the opportunistic partial matches specifically where competition is most intense. Forecast .813 held intact .36 withdrawn recovered, W1 .25 +.002 H1 +.002 NP500 −.001 prospective +.004 history +.004. Read all available withdrawn rows, note the changed population. Training 16 of 24 scheduled epochs, select by validation NLL as before.
Real prefix profile after signed data release. 6G host 17 GiB device 2 CPUs 79s .009 CPU-h ~23 GPU-s 3.4 GiB RSS vs 41740 with 2.1 GiB anon, <10s upload and ~1.2s training plus cold kernel specialization at high widths. Full fit from measured cost.

41874 uses 41869 release 290c7968, 41870 offset afa3ddd8. 54,403 intact 2,903 recovered and 6,359 random controls used to train. Profile 98 steps and validation widths 8.84s 9.46 CPU-s 2.77 GiB RSS 2.03 anon and 12.83 device. L24/32 629/341 at 9.96/12.01 ms. Predict 211 GPU-s .061 CPU-h 2.9 GiB RSS vs 16 × (10.9s train + 1.6s validation) plus 7s loading. 6G host 16 device 2 CPUs 302s. Held 5G host 12 device 2 CPUs 60s ~14 GPU-s .005 CPU-h ~3.0 GiB RSS vs 7s setup and 4,130 held, identity and held flags shared with 41700 bank. Exposed issue 5G host 7 device 2 CPUs 52s ~12 GPU-s .004 CPU-h 2.8 GiB RSS vs 41755 6 CPU-s 1.94 anon. Grade 5G host 2 CPUs 51s .005 CPU-h 2.6 RSS vs 41853 11.05 CPU-s .99 anon.

### 2026-12-12 · Issued measurements

After bar graph, global, joint, independent, uniform and isolated vs base. The 174 forced recoveries differ from the 456 in the local bank. Despite strong acquisition evidence versus rotated, W1/H1/NP500 do not establish improvements.

Fit 212.03s epoch 11 selected NLL 0.786299. Assay reruns view zero with batch 32 vs 8. Internal held families at the final learner. Pooled upstream receiving folds can share supervision. Oversampled withdrawals and held intact rows must be read separately.

Held RR in order prior, graph, global, joint, empty, rotated and before competition. Then paired joint minus prior and family SE, joint first and share selecting edits.

- all 4130 0.63532 0.64152 0.70321 0.83580 0.68751 0.78474 0.78003 | +0.20048 ±0.00618 | 0.73317 0.02809
- intact 3538 0.64961 0.65540 0.71644 0.84836 0.70000 0.79721 0.79331 | +0.19874 ±0.00618 | 0.75099 0.01498
- retained 3531 0.65059 0.65644 0.71753 0.84929 0.70094 0.79797 0.79427 | +0.19870 ±0.00619 | 0.75219 0.01444
- recovered 174 0.27714 0.28147 0.35885 0.49092 0.34978 0.44445 0.42932 | +0.21378 ±0.02078 | 0.22414 0.33908
- control 418 0.66344 0.67394 0.73463 0.87312 0.72234 0.82090 0.81365 | +0.20967 ±0.01695 | 0.79426 0.00957
- natural 3 0.26111 0.19762 0.22222 0.58333 0.36111 0.75000 0.50000 | +0.32222 ±0.18164 | 0.33333 0.66667

Held 9.00 CPU-s 2.68 GiB RSS 1.91 anon 7.06 device reserved.


**guided** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history +0.001013 [-0.004899, +0.007632] 10/9 | -0.00076 -0.00152 +0.00101 -0.00058 +0.00092 -0.00274
- prospective +0.005709 [+0.001225, +0.010163] 12/22 | +0.00033 +0.00099 +0.00571 +0.00136 +0.00608 +0.00467
- w1 -0.000236 [-0.004468, +0.003329] 4/5 | +0.00016 -0.00043 -0.00024 -0.00125 -0.00021 -0.00050
- h1 -0.005252 [-0.014865, +0.005196] 1/1 | -0.00109 +0.00207 -0.00525 +0.00083 -0.00417 -0.00329
- np500 -0.004638 [-0.010831, +0.000635] 5/1 | -0.00057 -0.00430 -0.00464 -0.00255 -0.00598 -0.00544

fit 212.25 CPU-s 2.81 GiB RSS 2.04 anon 12.83 device reserved.
issue 5.88 CPU-s 2.82 GiB RSS 1.94 anon 2.26 device reserved.
grade 10.97 CPU-s 2.55 GiB RSS 1.04 anon.

