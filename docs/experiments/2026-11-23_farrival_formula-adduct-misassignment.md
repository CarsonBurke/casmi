---
date: 2026-11-23
line: farrival
arm: formula-adduct-misassignment
status: completed
result: "(a) explains under .02 of z (.23): on dev np the truth formula is listed and issued for 250/250 queries (95% bound .012), 0/250 query masses leave the 10 ppm window, the placeholder from the test builder has 0 unknown adducts, and 0 dimers (raw np-ex also 0 dimers); a no-protonated share of .02-.5 shifts z by -.02 to +.06, as demotion and not zeros; worst case with dimer-only molecules about .03; no probe"
topics: formula-adduct, kaggle-serving, board-probes, dev-panels, np-chemistry
scratch: data/tmp/farrival_20261123/adduct/
---

## 2026-11-23: formula-adduct-misassignment (farrival)

**Question (coordinator).** genrank's joint fit puts the board at (1 - z) x dev with z about .23, at most 15-20% of
the deficit being demotion, so a hidden stratum scores about 0. Hypothesis (a): the served kernel gives some hidden
queries a wrong formula or adduct, hence a list with no chance. Does (a) explain .1 of the board or more?

**Prior records.**
- `2026-11-11_legacy_zero-stratum-...`: 0 of 1,250 timsTOF truths fall outside the served 10 ppm window. 13% of np
  queries have no [M+H]+/[M-H]- spectrum, and W1 RR on them is np C2 .806 against .825.
- genrank (message): the visible `test.parquet` is the e180 placeholder, so hidden adducts are readable only by probe
  (`population_probes.py` `queries_protonated`, unsubmitted). Three drop paths: `harden` drops rows whose adduct
  `parse_adduct` rejects; `test_set` makes a spectrum unreadable when its adduct is outside the 22-entry vocabulary
  (a molecule with no readable spectrum gets CCO); the query mass is a median of per-spectrum neutral masses. (b),
  the scorer key, is closed: 0 of 248 np queries.
- genrank's never-listed read on dev: .038.

**Predictions (before any read).**
1. Kernel: the formula window is 10 ppm (database spans 20 ppm) around the median neutral mass of a molecule's
   readable spectra. Adducts are taken from the label, with no inference and no alternative-adduct hypotheses. An
   unknown or unparseable adduct removes that spectrum. A molecule with none answers CCO. The only silent
   wrong-formula path is a wrong label, or a molecule whose spectra disagree (the median of two is their mean).
2. np-ex per-spectrum neutral mass against the truth: more than 10 ppm off on at most 1% of spectra. Query-mass
   window misses at most .01 of queries.
3. np-ex queries whose truth formula is not among the pool's formulas: at most .01. Not among the issued (top-25)
   formulas: .02-.05, mostly a formula-ranking loss rather than assignment.
4. Reweighted to any plausible hidden adduct mix (protonated share .5-.9), the wrong-formula share stays under .03,
   so (a) explains under .03 of the board's z of .23. No probe design is warranted unless 2-4 fail.
5. The visible placeholder: 0 rows dropped and 0 unknown adducts.

**Cost.** CPU only, all reads at most 1 GB. The heaviest is the W1 pool formula scan: about .8 GB anon predicted
(41.5M rows, 3 columns, streamed), declared 2 GB.

**Actual cost.** The pool scan was not needed: the frozen lists (`data/eval_lists/v1/rows.parquet`, every W1
shortlist row plus the issued 25) bound the pool from below, because shortlist formulas are a subset of pool
formulas. Three inline reads ran at peaks of 600 MB (`masses.py`), 368 MB (`formulas.py`) and under 1 GB
(train.parquet Enveda columns), each under 1 minute. They ran without cpujob, being single-threaded reads under 1 GB.

**Method.** Scripts in the scratch dir.
- `masses.py`: every enveda-np-examples (1,184) and enveda-180 (822,361) corpus spectrum is converted to a neutral
  mass through `parse_adduct` on its label and compared with the truth `structures.parquet` mass. The query mass is
  the kernel's rule, the median over the molecule's in-vocabulary spectra. The same is done for the visible
  `test.parquet`.
- `formulas.py`: for the 2,750 dev queries in `data/eval_lists/v1`, check whether the truth formula is among the
  W1 shortlist formulas (`listed`), the issued top-25 formulas (`issued25`), and W1's served top formula
  (`w1_formula`). The split uses the adducts of the query's spectra (`spectra`, which are store row indices into
  `meta.parquet`), and the RR is 1/`issued_key_rank` of the first issued truth.
- Inputs: `train.parquet` Enveda rows (raw adduct spellings and `adduct_orig`) against the 22-entry vocabulary, and
  the Enveda input distributions against the placeholder.

**Results.**

| prediction | outcome | held |
|---|---|---|
| 1 kernel path | confirmed by reading `harden`, `test_set.convert`, `query_masses`; one addition below (dimers) | yes |
| 2 mass errors | np-ex spectra > 10 ppm .0017 (2/1,184: one [M-H]-, one [M+K]+); query-mass misses 0/250; e180 0/179,758, but the host truncated e180 at about 7 ppm (raw max 7.09), so only np-ex is evidence | yes |
| 3 formula absent | np: not listed 0/250, not issued 0/250 (95% bound .012 each); predicted issued miss .02-.05 was too high | yes, better |
| 4 under hidden mixes | 0 misses in every kind (95% bounds .020 protonated-only, .043 mixed, .094 no-protonated); z shift -.02 to +.06 for s .02-.5, from demotion | yes, at plausible s |
| 5 placeholder | 0 unparseable, 0 outside the vocabulary, max neutral-mass spread within a molecule 5.5 ppm | yes |

*Formula assignment on dev (truth formula missing from the list, from the issued 25, and from W1's top formula).*

| pool | n | not listed | not issued | top formula wrong |
|---|---|---|---|---|
| np | 250 | 0 | 0 | .012 (3) |
| e180 | 1,000 | .002 | .008 | .018 |
| pub | 1,500 | .007 | .010 | .025 |

*np by adduct composition of the query's spectra.*

| kind | n | top formula wrong | RR | RR = 0 |
|---|---|---|---|---|
| protonated only | 149 | 0 | .757 | .040 |
| mixed | 69 | 0 | .811 | .029 |
| no [M+H]+/[M-H]- | 32 | .094 (3) | .644 | .031 |

The three wrong-top-formula np queries ([M+CH2O2-H]-; [M+Na]+ with [M-2H2O+H]+; [M+NH4]+ with [M+Na]+) still issue
the truth at ranks 3, 5 and 4. They are demotions (RR .26), not zeros. By adduct present, the top formula is wrong
.03-.045 of the time on formate, NH4+ and Na+ queries, and 0 when [M+H]+ or [M-H]- is present. No adduct kind
raises the zero rate (.029-.040). Mass error is not a usable split: np query errors have p50 1.5 ppm and p99 6.4 ppm,
and no wrong-formula query is near the window edge.

*Input distributions (Enveda training rows in vocabulary, against the visible placeholder).*

| source | spectra/mol | positive | protonated spectra | no-protonated mols | m/z p10/p50/p90 | CE (top) | instrument |
|---|---|---|---|---|---|---|---|
| enveda-np-examples | 4.74 | .67 | .71 | .064 | 223/388/677 | 40, 20+50, 60, 35, 20 | timsTOF |
| enveda-180 | 4.57 | .74 | .94 | .015 | 282/332/382 | 40, 60, 20+40+60, 20 | timsTOF |
| placeholder (test.parquet) | 3.03 | .81 | .95 | .022 | 280/329/379 | 60, 40, 20+40+60, 20 | timsTOF |

The placeholder is the e180 distribution. A hidden np stratum built like the np examples would be heavier (to 677),
run on another CE schedule, and use more adduct-diverse spectra. Dev np already carries all three properties, and
its formula assignment is exact. Dev np queries hold a subset of each molecule's spectra (623 of 1,184), which is
why they are no-protonated .128 against .064 per molecule.

**Kernel silent paths, sized.**
- *Out-of-vocabulary adducts, leading to CCO when a molecule has no readable spectrum.* This is the only path that
  zeros a query with no wrong label. Enveda-180 *training* rows are .287 dimers ([2M+Na]+, [2M+H]+, [2M-H]-, ...),
  all outside the vocabulary, and 3,183 of 182,941 e180 molecules (.017) have only dimer spectra. Served as is,
  those would answer CCO. The test builder excludes them: the placeholder has 0 dimers in 1,213 spectra, where
  .287 would predict about 350, and np-ex has 0 of 1,184. Raw np-ex, which was not truncated, also has 0
  dimers. That the hidden rerun uses the same builder is an assumption. If it did not, dimer-only molecules at the
  e180 rate would add about .017 to z. The kernel also stamps "writer stage: spectra of unknown adduct" in report.json, which would expose
  the path on any visible run.
- *A wrong label, so a wrong neutral mass, a median off the window and a pool with no truth formula.* The e180
  rows and the placeholder are not evidence: the host truncated e180 by precursor error (raw train max |ppm| 7.09
  over 822,361 non-dimer rows), so their 0 off-window holds by construction (red-team). np-ex was not truncated (raw
  max 21 ppm). It gives 0/250 np-ex
  query misses and 2/1,184 np-ex spectra. A query with one mislabelled spectrum among three or more keeps the right
  median, so the zero rate is below the spectrum rate.
- *Spectra emptied by peak cleaning.* `convert` treats a spectrum with no positive peak at or below precursor + 2 Da
  as unreadable, so a molecule with only such spectra answers CCO. There are 0 in the placeholder and 0 empty rows
  in np-ex.
- *Alternative spellings.* The vocabulary is exact-string. Every Enveda spelling, after the competition's own
  `adduct` canonicalisation (`adduct_orig` [M+CHO2]- to [M+CH2O2-H]-, [M+H4N]+ to [M+NH4]+, [M-HO]+ to
  [M-H2O+H]+), is in the vocabulary except dimers and [M+Br]- (25 rows). The hidden file has the same schema, so
  the kernel reads the canonical column.

**Verdict.** In z units (board = (1 - z) x dev), (a) is about .012-.02 at plausible adduct mixes. That is the
95% bound on the wrong-formula share, from 0/250 overall and about .015-.019 when the per-kind bounds are weighted
at a no-protonated share of .02-.06 (placeholder .022, np-ex per molecule .064). Pessimistically it is about .03:
s = .5 (mixed-kind bound about .05 is then the binding term) or the builder serving dimers (+.017). Either way it
is far below .1 of .23. Adduct-mix reweighting of the measured RR shifts z by -.02 (s = .02) to +.06 (s = .5), but
it is demotion, not zeros: RR = 0 is .031 without a protonated spectrum against .029-.040 with one. The dev window
mass differs slightly from today's `query_masses` (`roster/build.py` `eval_bags`, median .5 ppm on 54% of np);
`masses.py` recomputes the kernel rule and finds 0/250 off the window. The zero stratum genrank's fit asks
for is not formula or adduct assignment. No PROBES design is warranted. The existing unsubmitted
`queries_protonated` probe would measure the hidden no-protonated share, but at any value it moves the board estimate
by at most about .03.
