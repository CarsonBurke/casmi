---
date: 2026-11-21
line: legacy
arm: matched-bench-v3-np-scope-added-at-the-lead-s-request
status: completed
result: bench v3 NP C2 (113 bags, eval_v2g, strict): static NP-first RR@25 .848, PubChem popularity .836, strict inverse .259 known / .089 all rows; hindsight selector gain +.601 [.540,.661]; multi-truth prediction not evaluable
topics: popularity, catalogue-prior, np-chemistry, dev-panels
parent: 2026-11-21 · prior2 M1 · Selection and complementarity on the series panels
moved_from: ABLATIONS.md line 29765 at b2b89c7b
---
### Matched bench-v3 NP scope added at the lead's request

**Registration.** The series-panel table above stays a diagnostic.
The learned prior and every W1 replacement arm must also read bench v3
NP C2 on the eval_v2g roster under strict HELD_EXCLUDE. Start with
bench's exact signed 113-bag incumbent-supported truth-formula slice.
Report its known-only and all-row scopes and split single- and
multi-truth bags by distinct metric keys. Preserve the original truth
and catalogue admission rules. First pair the published strict inverse
per-query archive with the same static popularity and NP-first
controls as M1, using expected RR@25 for both. The observed .259/.089
inverse values anchor the extraction across the known/all scopes.
Predict .65–.85 NP-first on known keys, with at most .06 lost on
all rows because generated-only rivals seldom carry NP annotations
or high PubChem popularity. Predict multi-truth NP-first RR is
higher on both scopes. These predictions concern the static prior,
with no fit. Selection remains present on bench v3.

CPU only. The minimum work is one narrow pool-column projection on
the frozen ordinals, one exact cache projection for unresolved keys and
one pass over the 1.17M matched rows per comparison. Read the existing
signed input instead of deriving spectra or keys anew. Include one
sequential hash of the 1.24 GB pool to bind physical row IDs. Forecast
10–45 CPU-s, at most 2.5 GiB peak anon, no more than 2 GB of physical
reads, and zero GPU. A 3 GiB idle CPU scope has swap disabled.

**Matched result.** All 113 bags have exactly one labelled metric
identity on the signed matched roster. Sixty-seven have multiple
labelled drawings of that identity. The distinct-key multi-truth
cell is empty, so the multiplicity prediction cannot be evaluated
on this slice. This puts the historical drawing-level split in
question as a split by distinct correct structures.

| eval_v2g truth-formula scope | Bags | PubChem popularity RR@25 | NP-first RR@25 | Strict inverse RR@25 | Hindsight selector gain |
|---|---:|---:|---:|---:|---:|
| Known keys | 113 | .836 | .848 | .259 | +.601 [.540, .661] |
| All rows | 113 | .836 | .848 | .089 | +.767 [.708, .823] |

Expected ties and stereo-free tautomer-canonical metric keys in
every arm. The inverse uses bench's f844f216 EMA 4805 strict
HELD_EXCLUDE archive. The two static priors use public metadata
with no learned fit. The known scope preserves bench's original
PubChem/COCONUT/LOTUS/library (qid, standard key) admission and
truth exception. The all-row scope adds generated-only keys on
the same incumbent-supported truth formula. It does not include
other formulas or replace a full-chain read.

NP-first lands at the top of the registered band with zero known
to all loss. Plain popularity retains almost all of it. The
bench-v3 slice is much harder for the strict inverse and much
easier for these annotation priors than NP-series. This reversal
supports keeping both panels and testing within selection strata.
It does not establish whether a learned prior will improve the
stack or transfer to the board. Retain the matching scope above
for every learned comparison and document any narrower supported
row set before reading it.

The first projection used 12.83 CPU-s, .945 GiB peak anon, and
2.53 GB physical reads against a 2 GB forecast. The replay replaced
the lazy scan with the registered physical-ordinal projector and
reduced reads to 2.21 GB, with 12.42 CPU-s and 1.17 GiB peak anon.
It still performs the 1.24 GB release hash and the shared key-cache
lookup. The point estimates agreed to 1e-12. GPU use was zero.
[Reader](scripts/prior2/v3_np_start.py) ·
[Receipt](data/tmp/prior2_20261121/v3_np_start.json)

