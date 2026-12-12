---
date: 2026-12-11
line: discovery
arm: analog-carrier
status: completed
result: "37730 on 845 blind queries. Correcting neutral mass alone changed 71 four-donor orders and 9 leaders. Full carrier projection changed 132 orders, 120 sets and 77 leaders. No outcomes read."
topics: writer, analogs, instrument-shift
code: scripts/discovery/analog_carrier.py, tests/test_discovery_analog_carrier.py
---

## 2026-12-11: analog-carrier (discovery)

### 2026-12-11 · Before any read

[Writer input](2026-12-11_discovery_writer-input.md) 37627 measured a
deviation above 1 Da from declared neutral conversion on 282 scans and 150
query medians. [Writer core](2026-12-11_discovery_writer-core.md) preserved
retrieval through the numerical extraction, and [free writer](2026-12-11_discovery_free-writer.md)
37614 found 13,488 occupied nominations. Require bitwise agreement with
the separate [density evidence](2026-12-11_discovery_density-evidence.md)
37700 native ID and similarity signature c8a80f5a before comparisons.

1. Keep native retrieval unchanged. Correct the capped .0005 per Da
   penalty using the declared adduct conversion scan by scan, first with
   the native median within carrier then across carriers, then with the
   median over scans reported by 37627. No peak or shift change.
2. For singly charged monomers with a nonstandard adduct, project their
   declared neutral back to the donor bank's carrier convention. The
   assumption under test is that fragments retain the bank carrier after
   adduct exchange. Keep measured fragment m/z and carrier membership.
   Compare loss nomination and shifted matching on identical peak arrays,
   using the more restrictive of the native and projected upper m/z limits
   in both packed controls. Separately measure the filter changes from
   native to common and common to projected. Keep the scan median penalty.
3. Compare original and projected end to end on donor groups, at the
   leader, four context positions admitting lengths 1–128 and 16 nominations.
   Preserve both similarity channels, 256 first-pass nominations, 32
   reranked positions before group deduplication and original padding.
   No inference change. Expect changed context on at least ten queries
   from the mass penalty, further changes at fixed peak selection from
   shifted matching and fewer from peak filtering than matching.

Only the signed 54727b31 blind projection of 845 opaque owners, 2,053 scans
and approved donor index arrays are eligible. No model, raw source outside
the projection, answers, submissions, other libraries, fitting or grade.
Keep aggregate changes only. No claim about retrieval quality.

Targeted synthetic cpujob first, then one verified numerical pass. Both
use 2 CPUs, 4G cap, 0 GPU-s. Floor a single import and synthetic retrieval
for fixtures (~2 CPU-s/.4 GiB RSS), plus native verification and retrieval
on changed inputs for the real comparison (~10 CPU-s/1.4 GiB from 37614).
Predict 3–14 CPU-s/1.0 GiB fixtures, 14–54 CPU-s/1.9 GiB real, 38s and
86s wall limits. Budget .004 and .018 CPU-h respectively, .008 CPU-h for
corrections, .03 CPU-h total. No donor identities or data products retained.

### 2026-12-11 · Results

37729 passed five [synthetic checks](../../tests/test_discovery_analog_carrier.py),
3.196 CPU-s, .916 GiB RSS and .49 GB sampled anonymous. The penalty
reversed two equally matched spectra. At fixed peaks the corrected shift
recovered a synthetic loss-only donor. Sparse replay agreed with complete
independent numerical calls in every arm. Controls also cover group
duplicates, charged monomers, clusters, length filtering and padding.

37730 ran [the comparison](../../scripts/discovery/analog_carrier.py)
with `python -m scripts.discovery.analog_carrier` under cpujob. Source
SHA-256 `92872fb081c4377a70045270c868507c105e37837197d3b5408dbd6abd4ecb79`.
The native digest over IDs and both similarity channels matched
`c8a80f5ab820ec8c0d8404a49dd01776bb37c3041ecec0cb5c615fabb1329a71`
exactly. All arms had 13,488 occupied nominations and 3,372 occupied
context slots. 17.414 process CPU-s, 15.066 inside the measured scope,
1.364 GiB peak RSS and .528 GiB peak anonymous. Total process time across
both checks was .00573 CPU-h, 0 GPU-s.

Changes below count queries out of 845. A changed order includes a changed
set. Compare donor groups after the 32-to-16 deduplication and again
after taking up to four with eligible spelling length. Entrants count
new groups across all four-slot contexts. The first eligible context
position can differ from the first nomination.

| Change | 16 order | 16 set | 16 first | 4 order | 4 set | 4 first | Entrants |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native → declared neutral per class | 131 | 91 | 8 | 71 | 42 | 9 | 47 |
| Class median → scan median | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Scan median → common peak filter | 55 | 45 | 13 | 34 | 29 | 13 | 52 |
| Remap losses and shifts on common peaks | 133 | 131 | 76 | 116 | 107 | 75 | 253 |
| Common → projected peak filter | 7 | 6 | 2 | 5 | 2 | 2 | 2 |
| Native → full projection | 153 | 147 | 78 | 132 | 120 | 77 | 282 |

All 71 changed penalty contexts occurred in the 150 queries with over
1 Da deviation. The carrier median moved on 161 queries. The full
projection changed context on 125 of the 150 and seven others. The common
filter kept 32,234 nomination and 76,726 matching peaks versus native
32,290 and 77,139. Projection kept 32,237 and 76,735. The two middle
matching controls share peak coordinates, weights and offsets as well
as the scan median. They differ only in the carrier precursor used to
nominate by loss and to score shifted matches. The changes across steps
overlap and cannot be added.

For an independent paired reader use `controls(src, groups, adducts)` and
`nominate(arms[name], bank, threads)` on the verified projection. These
return int32 donor ordinals [N,16] and float32 similarities [N,16,2]
aligned to the original query groups. The empirical call used the native
simulator's exact adduct lines, the projected bank and no training-owner
exclusion. A singly charged monomer outside the four standard adducts
was mapped to its declared neutral plus the corresponding bank shift.
Multiple charges and clusters kept measured precursor m/z in the matching
path. Carrier reassignment of products is an assumption, particularly
for fragments retaining an adduct or a water loss. The shifts matter to
which donors V5 sees. No evidence here establishes better donors, decoding
or competition score. Neither live inference nor the separate density
reader changed.
