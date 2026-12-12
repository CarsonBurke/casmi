---
date: 2026-12-12
line: discovery
arm: atom-reciprocal
status: completed
result: 41581 measured blocks .97256 RR on 1804 held owners vs .62055 chance. .25 native W1 −.00558 [−.00993,−.00166], NP500 −.01414 [−.02273,−.00684].
topics: inverse, training-recipe, neural-ranker
code: scripts/discovery/atom_reciprocal.py
scratch: data/tmp/discovery_atom_reciprocal_20261212/
---

## 2026-12-12: atom-reciprocal (discovery)

Records search measured isomer and matched spectra found [38122](2026-12-11_discovery_isomer-exchange.md), [39036](2026-12-12_discovery_context-spectra.md) and [38329](2026-12-12_discovery_exchange-read.md). [41535](2026-12-12_discovery_atom-contest.md) near .85 on internal FIT against unmeasured negatives but negative NP500. A joint assignment can win while neither independent query beats the other structure's prior. Make every measured structure equally likely by construction, independently normalized per observation. Challenge on native incumbent top 15 including unmeasured alternatives. Same history, W1, H1, NP500, prospective as 41535. No reserved panels.

Preflight 61,952 FIT training only using native physical slots. Count distinct measured molecules sharing formula id, verify slot labels, unique target keys and distribution of block sizes. Predict 40k with alternatives, ~4k single pairs. 4G two CPUs 32s .004 CPU-h 1.5 GiB RSS .7 anon vs 2.6 CPU-s archived verification. Compare relative contribution at .25 to frozen priors. Predict .72 internal balanced eight-or-fewer, weaker internal donor (unmeasured rival) slate but +.002 W1, +.004 H1, +.001 NP500 and +.002 history, +.002 prospective. Need reliable incremental discriminating signal on native close choices beyond a pure selection correction.

### 2026-12-12 · 41571

61,952 distinct catalogue keys on 17,590 formula groups, 9,891 singles, 52,061 with rivals. Validation 4,008 distinct, 2,204 singles, 1,804 with rivals. 2.11 CPU-s 1.39 RSS .46 anon. Split each formula group of size n>1 evenly into ceil(n/8) disjoint blocks after uniform permutation per pass. Every measured graph is positive exactly once in its block, every other spectrum in that block sees it as negative. Last batch uses 35 additional randomized training examples. Independent normalized cross-entropy, same auxiliary losses as 41535, no external prior. Train same Council architecture with Events chemistry. Keep 24 passes, validate on fixed held blocks. No likelihood exposure to unmeasured offers, addresses are original labels of other measured molecules. On deployment use external offset only for rival averaging and replay blinded control. Internal performance not comparable to 41535.

CPU fixture 3G 2 CPUs 32s .003 CPU-h .9 GiB RSS vs .5 imports. 96-step GPU profile including largest widths ~17s .005 CPU-h 2.8 GiB RSS vs 6s setup ~2 GiB anon. 4G 12 GiB device 2 CPUs 47s. Scripts/discovery/atom_reciprocal.py.

### 2026-12-12 · 41576, 41578/79

Fixture caught a missing broadcast on group origins, fixed. 41578 passes groups 1–151 incl equal choices and true index. 41579 19.18s 19.50 CPU-s, 2.86 GiB RSS 2.08 anon 5.65 device reserved. Warm widths 24 and 32 at 5.70 and 6.25ms, 549+262 out of 814 batches. 19,536 steps ~115s plus ~17s validation, 6s upload. Predict 140 GPU-s .04 CPU-h 2.9 GiB RSS vs 2.08 anon and ~95s measured 8-way training without validation. 4G, 8 GiB device, 2 CPUs 186s. Issue and grade same controls except no extra chemistry interventions. 41573/74 10s and 8.4 CPU-s, expect 12 GPU-s .004 CPU-h 2.8 GiB RSS vs 5s upload ~2 GiB anon, 4G 8 GiB device 2 CPUs 39s. Grade 5G 2 CPUs 51s .005 CPU-h 2.5 GiB RSS vs .95 anon 8.4s.

### 2026-12-12 · 41581/86/87

Measured validation blocks .620548 chance and graph alone, .952282 with global spectral score, .972561 joint at pass 13 NLL .096806. Independent review verified signed physical same-formula target addresses, no alias rescue, independent train/val and correct choice mapping. [38122](2026-12-11_discovery_isomer-exchange.md) .99443 broad pair assignment vs .715 close isomers, only 72 of 10,340 errors have close measured alternatives. The high internal RR is consistent with easy alternatives. Fit dc3efc0acaed8d313b5615381517cf2c5a7fe9898c611a74814210a14e4e2141. Issue 129a436bd3fdbf97b040a7f4ded785738b73edb11b3d2aeb52fe3118c37e30c3. Grade 850cbf43a9feee75bda23330750589298f55fa069e303714ef3a5fa282e950fc.

| Panel | .25 all delta [95%] | lost/restored heads |
|---|---:|---:|
| History |−.00477 [−.01092,+.00230]|12/4|
| Prospective |+.00287 [−.00133,+.00700]|14/17|
| W1 |−.00558 [−.00993,−.00166]|9/2|
| H1 |−.00293 [−.01478,+.01030]|1/2|
| NP500 |−.01414 [−.02273,−.00684]|11/0|

Training 141.53s 140.76 CPU-s 2.78 GiB RSS 2.03 anon 5.65 reserved. Issue 5.59 CPU-s 2.82 RSS 1.95 anon 2.32 reserved, grade 8.64 CPU-s 2.57 RSS .99 anon. No deployment.
