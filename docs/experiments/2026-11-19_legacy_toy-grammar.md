---
date: 2026-11-19
line: legacy
arm: toy-grammar
status: completed
result: one-exchange grammar reaches .447 of post-2017 NPs but median closure 2.3M pairs: MRR .013-.017 over closure, best clean .065 within P4's top 1,000; enumerate-then-rank fails; holder known gives .49
topics: toy, generation, np-chemistry
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11766 at b2b89c7b
---
### toy-grammar (2026-11-19, completed; CPU plus GPU jobs 21532, 21541 after review fixes)

Question: does complete enumeration of a structural grammar turn "never listed" (.32) into "listed", and how does
ranking fare when the candidate set is the whole grammar? Grammar = transforms within series, mined from COCONUT/LOTUS
across classes (lead redirect), not a hand-written flavonoid grammar. Predictions were written before each run
(`data/tmp/toys_20261119/grammar/NOTES.md`); misses are listed below.

Setup:
- World: the strict pre-2017 NP world (324,191 COCONUT/LOTUS NPs, mmp_20261109). Grammar G1 = one exchange: a pair
  (marked world core c, substituent b on at least 5 world cores) at the truth's formula, with heavy(c) >= heavy(b) and
  (c, b) not a world molecule. That gives 8.18M cores and 24,463 substituents.
- Targets: 2,976 post-2017 NPs (temporal), m4 (188 post-2017 NPs with library spectra), and novel_z v3 clean z (688).
- Spectrum-free priors, none fitted on targets:
  - P1 = core and substituent popularity;
  - P2 = series transform rates sum_a m(c, a) rate(a -> b), leave-one-core-out;
  - P3 = site prior p(b | radius-1 environment of the attachment atom);
  - P4 = P2 and P3 mixed.
- Learned scorers on P4's top 1,000 pairs per target (about 725 distinct products plus the truth): c2's
  q(structure | formula) (`writer_prior`), c2 with spectra (`writer_canon`) and fwd-v2 F.

Observation:
- **Reach (listed) is not class-bound.**
  - One exchange reaches .447 of temporal targets, against .275 for the 14-group hand grammar.
  - By pathway: terpenoids .45, polyketides .42, alkaloids .44, shikimates .65, peptides .32, fatty acids .67,
    unlabelled .25. Flavonoids are .78 (n 41).
  - Reach rises with the nearest-world Tanimoto: .045 below .5, .81 at .8 and above.
  - m4 .457. Clean z 0 / 688, by construction: no truth has a half-core in the world.
- **Set size at the formula.**
  - Median 2.33M pairs (q10 72k, q90 11M), against a DB same-formula median of 498 (NP rows 34). The median ratio is
    about 6,300x.
  - About .91 of pairs are distinct products (sampled rebuild; mean 1.22 cuts per product). Among the top 1,000
    pairs it is .71 (1.42 cuts per product).
- **MRR after a prior over the whole closure** (temporal, unconditional): P1 .013, P2 .016, P3 .015, P4 .017.
  - reach@25 .041-.047. reach@1k .18-.21.
  - Median rank given reached: P1 2,028, P2 2,347, P3 1,192, P4 1,184.
  - By pathway (P4 MRR): terpenoids .002, alkaloids .023, peptides .062, fatty acids .073.
  - m4 MRR .055-.073.
  - "Listed" rises to .45 while MRR stays below .02.
- **Re-ranking P4's top 1,000** (about 725 distinct products plus the truth; expected RR@25).
  - Oracle = truth inserted. Pipeline = 0 when the truth is not a product.
  - Each cell is read on the targets whose truth every score covers.
  - Table rendered by `table.py` from ranks.json, after the review fixes: truth keys, argmax-P4 cut for truth and
    rivals, writer_prior always scored, F high-res only.
  - Temporal, truth outside c2's prior rows (n 350 of 361, in list .566):
    - P4 .065 (median rank 429);
    - P1 re-rank .046, P3 re-rank .050;
    - c2 q prior .045 (median rank 208), rank-average fusion .062.
  - Temporal, c2 prior members (memorised, n 200): P4 .045, q .053.
  - For P1/P3/P4, pipeline equals oracle. A truth outside P4's list gets RR@25 = 0 under the re-ranks too.
  - c2's learned string prior orders the bulk better and the top worse. It does not beat the mined transform rates
    on clean truths.
- **Spectrum scorers among closure near isomers** (m4, n 65 of 86; spectra are training spectra of c2's pack and
  fwd-v2, so all upper bounds):
  - oracle c2 with spectra .75, F high-res .69, F explained .15; pipeline .50 / .42.
  - Structure outside c2's prior (n 15): c2 with spectra .49, F .69. The spectra are still trained on.
  - No clean-spectrum read exists here.
- **Holder view** (`holder.py`, 1,331 reached temporal targets; holder = a world molecule cut to the truth's largest
  core):
  - The holder's one-exchange edits at the formula: median 94 pairs (q10 4, q90 497).
  - MRR: P0 (uniform) .16, P1 .40, P2 .48, P3 .49, P4 .49. P4 top1 .37; flat across pathways (.41-.52).
  - Site also known: median 1 option, P4 .87.
  - This is conditional on the nearest holder, which is drawn from the truth's own core. It is an upper bound on any
    holder-anchored writer, not an estimate. toy-holders measured retrieving that holder, and the lead parks
    holder-anchored writing at <= .02.

Prediction misses:
- Closure size: predicted 3e4 pairs, measured 2.3M (70x).
- P2 MRR: predicted .06, measured .016.
- q-prior oracle MRR: predicted .10, measured .045.
- Holder set: predicted 400 pairs at MRR .08, measured 94 at .49.
- Builds: predicted 15 ms per product, measured 120 ms with tautomer canonicalisation. Hence fast keys, with metric
  keys for the truth and for rivals above it in a top 25.
- The first fast-key read missed truth keys: 29 false not-listed truths and 32 tautomer rivals, plus mismatched
  truth/rival cut bases. It was fixed after review; the numbers above are post-fix.

Interpretation (inferred; scope is post-2017 NPs that have a pre-2017 series, one exchange):
- **Enumerate-then-rank fails.**
  - The whole grammar at a formula is about 10^6 near isomers.
  - No spectrum-free prior tried puts the truth in the top 25 more than about 5% of the time. The priors tried are
    popularity, mined transform rates, site environments and c2's learned q.
  - Within P4's top 1,000 the best clean MRR is .065.
- **Edit ranking is easy only given the holder.**
  - .49 is the ceiling with the holder handed over.
  - Per toy-holders, retrieving it is what fails, so holder-anchored writing is not a near-term line (lead: <= .02).
- **The share without a series is untouched.** Clean z and the .045-reach cell below Tanimoto .5 are outside any
  within-series grammar. Assembly (ABLATIONS `assembly`) puts cross-structure joins at .01-.02.
- **Spectral resolution among closure isomers is not established.**
  - The contaminated scorers separate them.
  - toy-observe's near-isomer confusion (.2 per pair at Tanimoto .7-.85) says replicate spectra often cannot.

Decision changed:
- Whole-grammar enumeration is not a candidate generator for the one model. Reach .45 comes with MRR < .02 over the
  closure and <= .065 inside the prior's top 1,000.
- If the one model writes near-isomer edits, the mined series-transform plus site prior (P4) is the spectrum-free
  prior term. c2's string prior is not: .045 against .065 on clean truths, and fusion does not beat P4.
- The edit writer's value is capped by holder retrieval from the spectrum. On toy-holders' measurement that is
  parked.
- Open:
  - a clean-spectrum read of c2/F among closure near isomers (m4 here is trained on);
  - multi-exchange edits.

Costs:
- index 26 CPU-s (anon 4.3 GB against a minimum of about .5 GB: duckdb string tables); env 22 CPU-min.
- closure K=4 2,637 CPU-s, anon 1.58 GB.
- lists after the fixes, fast keys: m4 209 CPU-s, temporal 1,207 CPU-s, anon 1.87 GB.
  The first metric-key m4 run took 2.65 CPU-h.
- spell 88 CPU-s; rank 239 CPU-s.
- GPU (job 21541): m4 writer plus F 66 s wall, temporal writer 45 s.
- holder 19 CPU-s.

Code: `scripts/toys/grammar/` (branch `toy-grammar`). Reads: `data/tmp/toys_20261119/grammar/{NOTES.md,
k4_full/summary.parquet, lists_full2/ranks.json, lists_m4f/ranks.json, holder_full/holder.json}`; table:
`table.py lists_full2 lists_m4f`.

