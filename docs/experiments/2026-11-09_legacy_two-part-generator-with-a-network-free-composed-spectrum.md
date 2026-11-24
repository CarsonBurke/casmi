---
date: 2026-11-09
line: legacy
arm: two-part-generator-with-a-network-free-composed-spectrum
status: completed
result: two-part generator + parameter-free composed-spectrum ranker on e180 C3: any-acyclic-bond reached .915, MRR@25 .370 on reached, .338 all (n 435); pub .102, np .045 all; per-energy intensity signatures +.105 C3 (2.3 SE); a constant DB prior +.117 on e180 mix
topics: generation, c3-absent-truth
moved_from: ABLATIONS.md line 9352 at b2b89c7b
---
## 2026-11-09: two-part generator with a network-free composed-spectrum ranker (completed probe, CPU only)

**Question.** Can no-DB truths be generated as two parts of other measured molecules, and ranked with no model
by composing the parts' measured peaks?

**Method.** `data/tmp/parts_probe/compose.py` (ester/amide/acetal, role-typed) and `compose2.py` (any acyclic
single bond; a part is a fragment with its attachment atom marked, so a pair is one exact molecule).
- Vocabulary: parts of enveda-180 molecules outside every eval pool that have [M+H]+ spectra.
- Admission: part masses close on the query within 3 ppm, the bond-end pair is one seen in the vocabulary, and
  one part's ion (radical-cation mass, or plus 2H) is a query peak (>= 1 % of base, 0.005 Da bins, ±1 bin).
- Part signature: share of up to 30 other parents with a peak in each bin at or below the part's ion (bins under
  .3 dropped when 4 or more parents). Candidate spectrum: bin-wise max of the two signatures. Score: cosine with
  the query's pooled sqrt-intensity [M+H]+ peaks. Expected-tie rank; a truth with several cuts keeps its best.

| e180 C3 | n | truth has a cut | both parts in vocabulary | reached after peak key | keyed candidates, median / p90 | reached: top-1 / top-25 / MRR@25 | all: MRR@25 |
|---|---|---|---|---|---|---|---|
| hydrolysable bonds (`compose.py`) | 464 | .746 | – | .580 | 855 / 8,885 | .309 / .874 / .456 | .265 |
| any acyclic single bond (`compose2.py`) | 435 | 1.000 | .954 | .915 | 28,872 / 174,948 | .244 / .776 / .370 | .338 |

The served pool holds none of these truths, so the reference is 0. The 464 vs 435 difference is truths without
[M+H]+ spectra, which `compose.py` counted as misses.

**Scope.**
- Candidate sets are not deduplicated by molecule (one molecule can arise from several cuts); deduplication can
  only remove rivals.
- No DB candidates compete here. The interaction with C2 rows and with fwd-v2 scoring is not measured.
- e180 only: the vocabulary and the queries come from the same collection. Whether hidden truths do is open.

**Same probe on pub and np C3, all-library vocabulary** (`compose2.py pub,np all 3`; parts and signatures from
every corpus molecule outside the eval pools with [M+H]+ spectra, 242,622 molecules, 621,160 parts; instruments
mixed; no structure-DB parts, since those have no spectra).

| pool C3 | n | truth has a cut | both parts in vocabulary | reached | keyed candidates, median / p90 | reached: top-1 / top-25 / MRR@25 | all: MRR@25 |
|---|---|---|---|---|---|---|---|
| pub | 494 | .785 | .512 | .391 | 6,580 / 118,559 | .155 / .596 / .260 | .102 |
| np | 96 | .635 | .479 | .438 | 7,170 / 248,953 | .048 / .429 / .102 | .045 |

Split by whether the served pool already holds the truth: pub unserved (172) reached .297, top-25 .203, MRR@25
.086; pub served (322) reached .441, MRR@25 .110; np unserved n = 10. So the measured-part ranker is far weaker
off enveda-180 (cross-instrument signatures, sparser parents), and the vocabulary limits reach to about half.

**Generated pairs against database candidates under the one network-free scorer** (`mixed.py 100`; scores in
`data/tmp/parts_probe/mixed_scores.pkl`). e180 samples: 89 C2, 94 C3. Every molecule is scored by its best
single cut; database rivals are the served pool's non-generated rows, capped at 4,000 per query; generated
rivals are the keyed pairs (median 34k to 40k). Pairs that rebuild another database row are not merged, which
overstates the C2 damage. "e180 mix" weights C2 .536, C3 .464.

| policy | C2 MRR@25 | C3 MRR@25 | e180 mix |
|---|---|---|---|
| database rows only | .677 | .000 | .363 |
| pooled, no prior | .242 | .395 | .313 |
| pooled, +.05 cosine on database rows | .513 | .369 | .446 |
| pooled, +.10 | .618 | .321 | .480 |
| pooled, +.20 | .669 | .209 | .456 |
| interleave the two lists | .632 | .198 | .431 |
| gate on best-score gap > .10, leader first | .611 | .240 | .439 |
| oracle membership gate | .677 | .402 | .549 |

- The scorer has no parameters and reaches .677 on C2 among database isomers (served stack: .84 to .89 on all
  536, full pool, with every channel).
- The damage is one-sided: generated rivals bury database truths; database rivals cost generated truths .005.
- One constant prior recovers +.117 over database-only on this mix; it was chosen on these 183 queries.
- Not measured: the same competition under fwd-v2 / the served ranker, and any other class mix.

**What the probe's pooling costs** (`data/tmp/parts_probe/unpooled.py 80 2000 1000`; scores in `unpooled.pkl`).
Same network-free scorer, e180 samples (75 C2 with a served truth, 72 C3 with [M+H]+ spectra). C2: truth against
up to 2,000 served database rows. C3: true pair within the pooled scorer's top-1,000 generated pairs (truth
shortlisted for .931), so these C3 figures are reranks of that shortlist.

| variant | C2 MRR@25 | C2 top-1 | C3 MRR@25 | C3 top-1 |
|---|---|---|---|---|
| A pooled query, presence signature (the earlier probes) | .772 | .707 | .411 | .292 |
| B per collision energy, presence | .763 | .667 | .445 | .375 |
| C per energy, mean sqrt-intensity signature | .811 | .747 | .516 | .458 |
| D = C + each part's shared neutral losses | .831 | .773 | .499 | .375 |
| E = D over all cuts of the candidate (database rows only) | .833 | .787 | – | – |

Paired against A (± 1 SE): C2 B -.010 ± .013, C +.039 ± .022, D +.059 ± .029, E +.061 ± .031; C3 B +.034 ±
.032, C +.105 ± .045, D +.088 ± .054. D against C on C3: -.017 ± .047.
- Intensity-weighted, per-energy signatures are the supported gain (C3 +.105, about 2.3 SE; C2 +.039, 1.8 SE).
  Splitting by energy with presence only is not distinguishable from pooling at this n. The loss side adds
  +.020 on C2 and -.017 on C3, neither resolved; the all-cuts union adds nothing over the best cut.
- A's C2 here (.772, 2,000 rivals, another sample) is not comparable to the .677 of `mixed.py` (4,000 rivals).

