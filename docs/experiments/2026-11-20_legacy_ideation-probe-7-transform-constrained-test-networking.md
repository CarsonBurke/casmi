---
date: 2026-11-20
line: legacy
arm: ideation-probe-7-transform-constrained-test-networking
status: legacy
result: transform-constrained networking of the visible Enveda proxy misses the 20% gate: at cosine .60 19/400 queries (4.75%) linked, 11 edges; eval 370/2,750 linked with 279/289 composition edges correct
topics: data-sources, e180, retrieval-recall
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16129 at b2b89c7b
---
### Ideation probe 7 · Transform-constrained test networking (2026-11-20, CPU)

Gate: at least 20% of test queries linked with edge precision at least .80. Before the read, predicted under 10%
visible connectivity at .60. Reused the frozen netseed links (greedy modified cosine, sqrt-intensity weights,
.02 Da fragment tolerance, at least six matches). The 1,213 scans and 400 molecule IDs in
`data/raw/competition/test.parquet` match the registered test store and archived link roster. The available Kaggle
file is the visible Enveda timsTOF proxy. The 6,759 evaluation scans likewise bind to the 2,750 bags in
`data/eval_lists/v1/queries.parquet`. No visible truth file was read.

Require same polarity and singly charged monomer adducts. On the neutral precursor differences, test the fixed
22 elemental changes in `netseed.TAILORING`, including H2, CH2, O, hexose, acetyl and prenyl. Allow the sum of
10 ppm errors on the two precursor m/z values, with a combined floor of 2 mDa. A neutral-zero difference needs
different adduct formulas. For each unordered pair keep its highest-cosine admitted scan pair in either direction.
Eval composition precision tests exact directional truth formula differences, and adduct precision tests identity
by competition key. Test formulas are unobserved.

| Modified cosine floor | Visible linked queries / 400 | Visible edges | Eval linked queries / 2,750 | Eval composition confirmed | Eval adduct confirmed | One exchange among exact edges with cached check |
|---|---:|---:|---:|---:|---:|---:|
| .60 | 19 / 400 (4.75%) | 11 | 370 (13.45%) | 279 / 289 | 0 / 5 | 62 / 270 |
| .70 | 8 / 400 (2.00%) | 4 | 234 (8.51%) | 153 / 154 | 0 / 4 | 48 / 153 |
| .80 | 6 / 400 (1.50%) | 3 | 128 (4.65%) | 75 / 75 | 0 / 1 | 34 / 75 |

No visible adduct edge passed. The eval roster has one bag per competition identity, so its same-key adduct
column cannot calibrate a deployment with split bags. Exact elemental deltas strongly agree with eval truths.
The cached single-substituent exchange check is a narrower structural test with incomplete coverage. Within NP eval,
at .60 and .70 there are 74/250 and 60/250 linked queries with 52/54 and 34/36 exact edges, respectively. Within pub
the comparable counts are 147/1,500 and 109/1,500. This mix sensitivity matters. The available visible file misses the
coverage gate at every floor, even before checking graph relationships. A hidden collection containing densely
sampled NP congeners could have different connectivity. Spectral-only visible coverage is 45.25%, 23.00%, and
10.75%; the fixed delta screen accounts for most of the loss.

One process, no GPU. Predicted .003 CPU-h and .30 GiB peak RSS (analytic estimate .0004 CPU-h and about 12 MiB of
numeric/string input and reduction state, excluding loaded libraries). Measured .54 process CPU-s including startup,
.25 GiB RSS and .089 GiB scope anon peak. The archived links avoid repeating spectral matching.
[Prediction](data/tmp/probes_20261120/network-plan.md) · [Read and input hashes](data/tmp/probes_20261120/network.json) ·
[Builder](scripts/probes/network.py)

