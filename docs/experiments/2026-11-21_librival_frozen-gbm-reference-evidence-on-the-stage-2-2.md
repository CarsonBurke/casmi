---
date: 2026-11-21
line: librival
arm: frozen-gbm-reference-evidence-on-the-stage-2-2
status: completed
result: frozen GBM veto on S2o-nbL stage 2 (+2q): C2 gains np +.0178 [+.0046,+.0328], pub +.0290 [+.0218,+.0373], e180 +.0062, but C1 collapses (np -.5042, pub -.2710); hard rejection fails C1 preservation
topics: library-matching, neural-ranker
parent: 2026-11-21: recall, a first stage trained for recall on served rosters (agent recall; brief `docs/briefs/2026-11-21/recall.md`; code `src/casmi/inverse/embed.py`, `scripts/recall/`; scratch `data/tmp/recall_20261121/`)
moved_from: ABLATIONS.md line 28100 at b2b89c7b
---
### 2026-11-21 · librival: frozen GBM reference evidence on the stage-2 shortlist · results

Bench v3 dev, fixed W1 stage-2 shortlist, out-of-fold S2o-nbL, expected tie RR@25 for one assigned
metric key per query. Baseline per-query RR matches omni-full's archive exactly across 2,750 queries,
both raw and with +2q. This reuses the archived **held-query-excluded** readout and exposed upstream
inputs. The readout's fit admits held negative rows. The frozen GBM's original training lists use the
libmatch series guard and bench truth-key veto, and its eval lists use the served reference mask.
Known rows include PubChem, COCONUT, LOTUS or library members. All and known scopes retain every query
in the denominator. Deltas use 2,000 paired query bootstrap draws (95% intervals).

| Cell | n | S2o-nbL +2q, all | Veto delta, all [95%] | Covered-rival oracle delta, all [95%] | Veto delta, known |
|---|---:|---:|---:|---:|---:|
| np C2 | 113 | .9113 | +.0178 [+.0046, +.0328] | +.0400 [+.0192, +.0637] | +.0182 |
| pub C2 | 779 | .7775 | +.0290 [+.0218, +.0373] | +.0365 [+.0285, +.0453] | +.0323 |
| e180 C2 | 536 | .8892 | +.0062 [+.0024, +.0110] | +.0062 [+.0024, +.0110] | +.0092 |
| np C1 | 40 | .9542 | −.5042 [−.6625, −.3542] | +.0125 [.0000, +.0375] | −.5050 |
| pub C1 | 136 | .7617 | −.2710 [−.3386, −.2040] | +.0675 [+.0412, +.0962] | −.2722 |

- The veto improved 7 NP, 100 pub and 15 Enveda C2 queries, with zero losses. Compared with the oracle
  mean delta it recovered 45% on NP, 80% on pub and 100% on e180. The veto suppresses no C2 truths because
  they have no GBM-covered references under these lists.
- On the 32 NP C2 queries with a GBM-covered best non-truth under the fused incumbent, the veto added
  +.0469 and the oracle +.1250. On the other 81 the veto added +.0063 and the oracle +.0064. Without +2q,
  NP C2 veto gained +.0077 with an oracle of +.0299. The fused order leaves additional leverage for this
  veto, opposite the predicted attenuation. Raw veto deltas on pub and e180 C2 were +.0239 and +.0060.
- In C1, the truth has GBM evidence in 40/40 NP and 116/136 pub queries. The GBM puts 22 and 57 of those
  truths below the list null. The veto worsened 22 NP and 55 pub queries and improved seven pub queries.
  Pub C1's covered-rival oracle shows +.0675 remains available if the treatment can preserve correct
  reference matches.
- NP truth-key multiplicity is one. Across literature-count thirds (38/37/38 queries), fused baseline reads
  .883/.910/.941, veto gain +.018/+.023/+.013 and oracle gain +.031/+.050/+.039. The predicted larger lower
  versus upper third oracle gap did not occur. Only one NP C2 truth has five or fewer counts, and none
  have zero or missing counts. The outcome mainly constrains well-annotated NP.
- Decision: the stock null boundary fails C1 preservation. It identifies an actionable subset of C2 rivals
  and leaves most NP C2 covered-rival leverage unused. This isolates the hard rejection rule, while the
  value of the continuous frozen score in a refit remains unmeasured. Compare matched OOF S2o-nbL,
  S2o-nbL with LIB masked, and the same ranker with the GBM margin replacing LIB under identical
  held-negative eligibility. Keep the reference-independent features and late fusion fixed across arms.
  The LR design targets same-identity versus same-formula isomer contrasts conditioned on matched
  acquisition and independent reference support. A 2×2 contrast compares both identities across the
  same query and reference collection pair. Audit the false-match tail by held family and held
  collection, and use a common candidate-level aggregation for training and serving. The existing
  xpanel can confirm near-isomer transfer, but excludes many NP hard-rival distances.

**Cost and artifacts.** Final read 6.09 CPU-s, .78 GiB peak anonymous, .99 GiB process RSS under a dedicated
agents.slice scope capped at 2 GiB. Zero GPU. Full provenance hashing streamed 206.7 MiB in addition to
projected score reads. The .12 GiB working-set floor sized the key and score arrays. Its gap to observed
peak includes interpreter imports, Polars join/group buffers, and NumPy key conversion and rank
workspaces. Attribution of that gap is unmeasured. Fixture tests covered candidate/null binding,
multiple drawings, an empty query and a vetoed truth. [Reader](scripts/librival/frozen.py).
[Report](data/tmp/librival_20261121/frozen/frozen.json) and
[paired query scores](data/tmp/librival_20261121/frozen/per_query.parquet).

