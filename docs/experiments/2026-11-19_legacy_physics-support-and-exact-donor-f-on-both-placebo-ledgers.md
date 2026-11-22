---
date: 2026-11-19
line: legacy
arm: physics-support-and-exact-donor-f-on-both-placebo-ledgers
status: legacy
result: unknown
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

#### Static C3 versus indexed catalogue membership

Prediction before the CPU audit. Much of the oracle's gain on listed static C3 should come from truths
currently catalogued. The fraction on the complete C3 panel may be lower, including a large absent-cell
zero-gain component. Use the current registered full isomer store with no W1 masks or formula restriction.
Read certified metric-key-positive anchor mappings, then verify same-skeleton survivors across all
catalogue formulas by the existing exact competition-key cache route. Preserve unresolved results if a
certificate or key is missing. Do not equate either store membership or static evaluation class with
an actual existing W1 slot. Estimate .007 CPU-h (minimum .002 for the catalogue certificate scan and
projected score joins), 0 GPU-s, .95 GiB RSS (minimum .35 GiB plus file-backed pages). No inference or fits.

Audit replay prediction. Verify the full-store scan itself has no uncertified rows, check Astra's 382 edge
labels on their exact query and truth key, and add same/across-provenance placebo summaries with the same
membership distinction. Expect the same rank results. Budget .004 CPU-h (minimum .002), 0 GPU-s peak process
RSS 1.28 GiB (minimum .35 GiB plus the .68 GiB mapped certificate array).

**Audit result.** The current indexed catalogue is the unmasked 90,821,723-row `data/e2s/isomers`
build `a8aca4d06680`. Exact positive anchors account for 1,123 truths. The all-formula certificate
scan of the remaining 23 touches five candidate rows and verifies one additional exact competition key.
There are zero uncertified catalogue rows or unresolved queries. All 382 of Astra's selected verifier-
failure crossings on 51 static C3 queries match catalogue-present truth keys.

| Static C3 source | Catalogue present / absent | Listed by W1 among present / absent | Within-cell judge oracle gain among present / absent |
| --- | ---: | ---: | ---: |
| NP | 97 / 0 | 95 / 0 | +.4074 / — |
| Pub | 583 / 2 | 435 / 0 | +.1551 / .0000 |
| Enveda-180 | 444 / 20 | 109 / 2 | — |

This oracle uses the original formula-fold within-provenance reader and the true candidate provenance.
The independent source-and-formula-held-out oracle gives +.4078 NP and +.1525 pub, both in the
catalogue-present cells. The 22 indexed-absent truths contribute zero to either oracle gain. The two
indexed-absent Enveda-180 truths on W1 are already first. The fixed native judge assigns .38965 weight to
the static C3 indexed-present cells and .00035 to the indexed-absent cell. Every W1 static C3 loss at ranks
2–500, and every exact far f0 placebo edge in the reported NP/public static C3 cells, is for a current
catalogue truth. The NP f0 real-minus-donor margin remains −.2635 on .01716 judge debit, and the public
margin +.1143 on .03053 debit, both conditional on indexed presence. The membership split also accompanies
the witness reweights and same/across-provenance placebo tables.

**Protocol correction.** The split assigns C3 using the assumed .39 mix where the three-class
mixture applies. Candidate construction labels truth-equivalent drawings and removes those catalogue
rows for C3. These evaluation molecules come from the spectral library by construction. Finding 1,124
of 1,146 truth keys in the unmasked index describes the archive behind that simulation. The original
C3 labels remain valid, including for the listed loss and oracle-gain slices above. An evaluation
retriever must preserve the C3 truth exclusion. Using the audit to restore a masked truth would leak
the answer into the candidate list. The counts provide no estimate of hidden-set catalogue coverage
or of a gain from retrieval. Indexed absence is scoped to this registered build, which excludes some
raw-database structures. The two indexed-absent public queries, 677 and 1586, are permanently charged
quaternary ammoniums.
[Split construction](src/casmi/data/splits.py) · [C3 candidate mask](src/casmi/eval/candidates.py)

The replay used 6.40 process CPU-s, 1.406 GiB RSS and .542 GiB scope anon with zero GPU use. The certificate
scan's mapped pages contributed to the RSS above the process forecast.
[Per-query membership](data/tmp/rerank_20261119/catalogue_c3.parquet) ·
[Rank and oracle split](data/tmp/rerank_20261119/catalogue_c3_ranks.csv) ·
[Placebo split](data/tmp/rerank_20261119/catalogue_c3_placebo.csv) ·
[Binding and usage](data/tmp/rerank_20261119/catalogue_c3_usage.json)

