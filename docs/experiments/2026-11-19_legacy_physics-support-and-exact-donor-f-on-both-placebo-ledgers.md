---
date: 2026-11-19
line: legacy
arm: physics-support-and-exact-donor-f-on-both-placebo-ledgers
status: legacy
result: peak support differs on 59.5% of far readable debit (.11102 of .18643); on .510 c2-written far rivals the false write has more net support (45.8%) vs truth 9.3%; exact-donor F keeps positive far margins
topics: forward-model, decision-layer-2q
parent: 2026-11-17: unlabelled spectra (GeMS) as supervision for the writer: feasibility (CPU only; nothing trained)
moved_from: ABLATIONS.md line 14498 at b2b89c7b
---
### Physics · Support and exact-donor F on both placebo ledgers (2026-11-19, CPU)

Keep the frozen W1 listed-blocker and .510 insertion ledgers separate. Their all-edge
historical-judge debits are .32385 and .16821, respectively. Same-formula edges account
for .30959 and .16738. The audit read 11,399 listed blockers using exact issued spellings
bound to the ledger by query, native row, metric key and graph SID. It joined the already
measured 4,872 insertion crossings by query and both metric keys, with exact debit parity.
Catalogue combines reference, NP database and PubChem in rerank's catalogue-first
provenance. The remaining W1-generated origin includes guided edits. Emitted c2 rivals
retain the c2-written origin. Neither ledger was regenerated.

Native forward-window support, excluding the observed precursor. Percentages below
use each row's readable debit. The net-win threshold and the peak-identity difference
threshold are both .01 scan-normalized sqrt-intensity mass. This is a breakdown of
selected failures, with no ranker fit.

| Ledger and rival origin | Tanimoto | Total / readable debit | Different peaks | Truth-only mass > .01 | Truth net wins | Rival net wins |
|---|---|---:|---:|---:|---:|---:|
| W1 catalogue | <.5 | .10346 / .10342 | 53.2% | 29.5% | 20.0% | 23.9% |
| W1 generated | <.5 | .08321 / .08301 | 67.4% | 46.9% | 37.8% | 22.5% |
| W1 catalogue | .5 to <.7 | .05557 / .05557 | 24.5% | 14.1% | 7.2% | 10.3% |
| W1 generated | .5 to <.7 | .01953 / .01944 | 32.4% | 20.7% | 9.5% | 12.6% |
| W1 catalogue | ≥.7 | .03852 / .03364 | 13.7% | 7.0% | 6.3% | 6.5% |
| W1 generated | ≥.7 | .00922 / .00792 | 4.9% | 2.8% | 1.9% | 1.7% |
| .510 c2-written | <.5 | .13638 / .13401 | 67.8% | 26.7% | 9.3% | 45.8% |
| .510 c2-written | .5 to <.7 | .02168 / .02076 | 44.5% | 8.4% | 4.8% | 20.7% |
| .510 c2-written | ≥.7 | .00740 / .00599 | 30.1% | 22.2% | 21.5% | 7.6% |

Cross-origin .510 catalogue and generated cells plus unknown similarities are in the
support output. Their aggregate debit is .00193. Across the listed far cells, support
differs on .11102 of .18643 readable debit (59.5%). The signs differ much more by
origin than that total suggests. Prioritize far generated W1 challengers in catalogue
reranking. For write placement, the false c2 candidate often has more unique support,
so evaluate the kind of explanation and intensity, with an independent model. Near
isomers have both lower native support differences and lower complete-record coverage
on W1. E180 remains in raw pair counts with zero historical judge weight.

The exact-donor intersection additionally conditions on finite native and donor F and
readable fragment support. These are F0 rival-minus-truth nats per scan, so a positive
margin favors the blocker. The two source studies keep their own matching and aggregation
rules. Native support is on issued drawings and F retains the archived scored drawings.
The association is a same-edge diagnostic, with no direct fragment-support measurement
on the donor spectra.

| Far origin | Common debit | Native F | Exact donor F | Native minus donor | Positive native debit with positive donor |
|---|---:|---:|---:|---:|---:|
| W1 catalogue | .05834 | −.019 | +.008 | −.027 | 65.7% |
| W1 generated | .04022 | +.230 | +.058 | +.172 | 51.4% |
| .510 c2-written | .05335 | +.222 | +.105 | +.117 | 65.4% |

The exact intersection covers 52.8% of listed far same-formula debit and 39.1% of far
c2-written debit. The selected far W1-generated and c2-written cells retain positive
matched contrasts alongside positive donor means. That pattern gives a reason to test
peak-alignment evidence and robustness to background offsets together. It supplies no
causal separation for the unsupported cells and no estimate of standalone gain.

CPU only. The scoped read used 10.16 CPU-s, .51 GiB anonymous peak and 1.26 GiB
process RSS. All 12,161 requested exact listed spellings were present in molstore. The
24,591 unique listed drawing/native-acquisition reads were below the 30,000 forecast,
and warm JIT and the projected table reads brought CPU below the estimated minimum.
[Predictions](docs/history/physics-2026-11-19.md#joint-placebo-ledger-read) ·
[Builder](scripts/physics/placebo_support.py) ·
[Joined edges](data/tmp/physics_20261119/placebo_support/edges.parquet) ·
[Band and origin](data/tmp/physics_20261119/placebo_support/support.tsv) ·
[Source breakdown](data/tmp/physics_20261119/placebo_support/support_by_source.tsv) ·
[Exact donor intersection](data/tmp/physics_20261119/placebo_support/exact_donor.tsv) ·
[Input bindings and resources](data/tmp/physics_20261119/placebo_support/usage.json).

