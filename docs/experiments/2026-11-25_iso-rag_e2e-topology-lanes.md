---
date: 2026-11-25
line: iso-rag
arm: e2e-topology-lanes
status: completed
result: "Native fit, held, NP500 and H1 R25 companions seal 3,251 / 2,026 / 2,020 / 1,343 measured MCS pairs, each spanning all 25 physical donor ranks."
topics: library-matching, analogs, shortcut-leakage, eval-protocol
code: scripts/iso_rag/topology_wide.py
scratch: data/tmp/iso_rag_20261125/e2e-topology-lanes
---

## 2026-11-25

Build native R25 sparse topology companions for the counted Stage 3
fit geometry and for held-native, NP500 K128 and H1 K128. Reuse the
same measured, non-own-key, positive-Flash, Morgan .45 nomination
with a 12-probe acquisition cap and two donor slots per candidate.
The W1 probe verified 597 measured pairs in 46 seconds.
[W1 coverage](2026-11-25_iso-rag_e2e-wide-topology.md)
[Counted fit](2026-11-25_iso-rag_v4-counted-donor-plan.md)

On fit, take 768 midpoint acquisition groups among the realized
Stage 3 batches reached by the registered E2E v3 first 2,400
updates. Use the sealed fit row geometry and the inherited donor
projection, with no val/blocked bag or unrouted candidate. Keep the
parent manifest byte-identical. Produce companions for every held and
transfer acquisition group. Select on the union of valid candidate
drawings sharing the same acquisition and donor roster. Project the
same certificate onto every native variant where that drawing exists.
Nomination reads no truth or presence labels. Compare groups before
considering any truth-associated performance metric.

Every lane retains the signed parent's base library features. The
full-scan exact comparator uses explicit missing masks in all four
companions. For fit the parent authorizes individual measured exact
observations. Expanding their owners to other spectra would require a
new copy replay. Held and transfer parents disable exact use. The
true-permutation gate continues to use the matched no-library read.

Predict nonzero sparse coverage across all four lanes, including
more than half of the tail's 21 physical ranks per lane. Validate
native projection, purpose, fit plan and output digests. Quantify
coverage and copy-qualified parent identity. Ranking and calibration
are outside this build.

The minimum cost is one MCS per unique native graph/donor drawing
plus one alignment per selected distinct physical scan pair. Dedup
both across variants. Use 4 CPU slots, 8G cap, zero GPU and an 875 s
limit per lane. Maximum 9,216 fit, 8,592 held, 6,000 NP500 and 1,848
H1 MCS probes before distinct graph reuse, each with a 1 s timeout.
Worst-case MCS can exceed the wall cap and the process must stop
without publishing. Forecast 250–1,100 CPU-s for fit, 160–850
held, 100–650 NP500 and 25–250 H1, including one streaming read of
roughly 3.2 GiB of signed raw reference spectra per lane. At most
65,536 distinct scan pairs per lane. Forecast 2–4.2 GiB peak anon
(minimum ~2 GiB for parent/imported worker processes and each
worker's compact pair task). Bind all data artifacts before use.


### Sealed native inputs

| Lane | Job | Acquisition groups / bags | Measured pairs | Candidates with a pair | Aligned ions | Shifts | CPU-s | Peak anon GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit | 26408 | 768 / 768 | 3,251 | 2,288 | 74,204 | 22,241 | 223.6 | 3.71 |
| Held | 26409 | 716 / 1,432 | 2,026 | 1,465 | 68,806 | 17,642 | 233.6 | 3.32 |
| NP500 K128 | 26404 | 500 / 975 | 2,020 | 1,601 | 118,216 | 22,499 | 529.7 | 3.51 |
| H1 K128 | 26407 | 154 / 308 | 1,343 | 1,198 | 91,208 | 16,390 | 414.2 | 3.39 |

Every build finished within 140 s in the producer scope and
reopened against the native parent inputs before publishing.
The fit directory matches the counted fit parent manifest
`e5b2bd38…`. Its first 2,400 updates address 397,635 realized
candidate rows. The selected fit projection contains zero
inherited-validation or blocked bags. Held covers both variants
of all 358 selection and 358 calibration groups. The first fit
attempt incorrectly expected an `ok` column. The realized fit plan
is the authoritative scorable filter. The first held and H1
attempts also compared presence masks of empty twins against
active twins. The base explicitly clears those empty masks, so
only active twins participate in the presence/Flash check. The
physical roster is checked across both. Job 26410 passed 32 tests.

For the existing E2E recipe, add `--library-topology` and point
`--library-sidecar` to the fit directory below. Retain the counted
donor plan and six-bag exclusion argument. For scoring, supply
the corresponding held or transfer directory to
`score-bags --library-sidecar` with its existing native bag and
table inputs. True permutation still uses the matched no-library
arm. These receipts cover geometry and feature admission. They do
not measure ranking lift or learned ABSENT calibration.

[Fit companion](../../data/tmp/iso_rag_20261125/e2e-topology-lanes/fit/topology/manifest.json) ·
[Held companion](../../data/tmp/iso_rag_20261125/e2e-topology-lanes/held/topology/manifest.json) ·
[NP500 companion](../../data/tmp/iso_rag_20261125/e2e-topology-lanes/np500-k128/topology/manifest.json) ·
[H1 companion](../../data/tmp/iso_rag_20261125/e2e-topology-lanes/h1-k128/topology/manifest.json)
