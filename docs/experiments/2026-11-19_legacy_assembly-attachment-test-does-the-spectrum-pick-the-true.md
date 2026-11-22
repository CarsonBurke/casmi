---
date: 2026-11-19
line: legacy
arm: assembly-attachment-test-does-the-spectrum-pick-the-true
status: completed
result: line closed: given true pieces writer A reads the true join RR .74 clean z but fragment head lift +.042 (line .10); residual hidden ceiling .016 (line .03); piece pairs per formula >= 1e7
topics: generation, writer
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11426 at b2b89c7b
---
### Assembly attachment test: does the spectrum pick the true join of two true pieces? (2026-11-19, completed; line closed, agent assembly; job 21634 GPU, CPU otherwise; `data/tmp/aligned_20261116/predictions.md` "Assembly attachment test"; `data/tmp/assembly_20261119/attach/`; code `studies/assembly_attach.py`, `scripts/studies/assembly_wa.py`)

Question: given the two true pieces of a cut, does the query spectrum rank the true connection above the
spectrum-free site prior? This is the step the ceilings entry above handed over as P.

Setup:
- Arms rank each cut's distinct InChIKey14 products by RR at 25:
  - P, the site prior;
  - H0, the head refit without spectrum;
  - H1, the head over per-site depth-1 fragment matches (6 features, 2-layer MLP, trained on 179k wpack2 cuts
    outside every panel truth's tau-.6 series);
  - H1-swap, H1 on a same-formula other molecule's bag;
  - writer A (`novel-z`), teacher-forced under the true bag, the swap bag, and as PMI.
- Panels:
  - clean z: 687 canonical and 2,700 held cuts; z_np is 170 of them.
  - m4s: 157 dated M4 targets with high-resolution spectra. Writer reads of the 129 exposed are dropped, so 15
    unexposed targets remain for the writer, a feasibility screen.
- M4 sets:
  - `residual` (primary): none of the 8 holder-route flags, and not grammar; 1,372 truths.
  - `beyond_union`: none of the 8 flags; 1,460.
  - `beyond_literal`: not `exchanged`; 1,819.

| group | P | H0 | H1 | lift H1 [90% CI] | H1-swap - H0 (swap cuts) | writer, true bag | writer, swap bag (P on the same cuts) |
|---|---|---|---|---|---|---|---|
| z canonical (687) | .385 | .389 | .431 | +.042 [.029, .055] | -.029 [-.047, -.012] | .739 | .477 (.478) |
| z_np canonical (170) | .253 | .263 | .277 | +.014 [-.010, .037] | .000 [-.043, .043] | .730 | .574 (.234) |
| m4s canonical (157; writer 15) | .181 | .184 | .230 | +.046 [.027, .064] | -.022 [-.062, .011] | .789 | 4 cuts |
| m4s all cuts (2,520; writer 223) | .286 | .287 | .359 | +.071 [.055, .086] | -.001 [-.032, .032] | .854 | 31 cuts |

Lift is H1 minus the better of the P and H0 means.

- **Head verdict:**
  - fail at z (.042 against the .10 pass line);
  - kill on z_np (.014 < .03);
  - between kill and pass on m4s (.046).
- **Head mechanism.** The head's gain is specific to the spectrum. With a wrong spectrum it does worse than none
  on z, and true minus swap is +.08. The gain is about .05 across C-C, C-N and ether cuts. It is negative on amides,
  where the prior is already .83.
- **Writer verdict:** pass at z and NP on lift (+.35, +.48).
  - On z the gain is spectral: the swap bag returns to P.
  - On NP about .34 of the +.55 over P survives the swap bag. That part is the writer's structural prior. About
    .21 is spectral.
  - The log-likelihood of the true key, true bag minus swap bag: +5.0 nats on z, +2.9 on z_np.
  - Pre-registered prediction: .35-.50 standalone. This was a large miss.
- **Emitted-graph yield**, H1 top 25 per canonical cut:
  - valid 1.000;
  - distinct at the metric key .993 (z), .989 (m4s);
  - truth present .852 / .688;
  - RR by metric key .432 / .229, against .431 / .230 by InChIKey14.
- **Implied hidden at S = 1** (true pieces given; W .32):

| reading | P | H1 (M4 via the m4s ratio) | writer (M4 via the z_np ratio) |
|---|---|---|---|
| z A-misses, canonical | .079 | .088 | .146 |
| z A-misses, best cut | .163 | .173 | .199 |
| M4 residual, canonical | .0055 | .007 | .016 (.014 with the swap bag) |
| M4 residual, oracle best cut | .0174 | .018 | .028 |
| M4 beyond_literal, canonical / best | .010 / .036 | .012 / .038 | .028 / .059 |

Reading:
- On the residual, no attachment reader clears the .03 line, even with the true pieces given.
  - With the writer the ceiling is .016 canonical and .028 at an oracle cut.
  - Most of the canonical figure is the writer's NP structural prior, not the spectrum.
- Piece selection (S) was the remaining factor. It can only lower these figures, so it cannot fund assembly on
  the exclusive residue. On clean z (not exclusive of holder routes) S must be at least .21. Step 1 measured it,
  below.
- Open, not separated here: whether A's z misses are generation failures, or truths outranked outside these
  near-isomer sets.

**Finding for the verifier work (c2-rank) and the rethink.** Writer A reads true joins at RR .74 on clean z and .73
on z_np, given the two true pieces. That is against .385 / .253 for the site prior and .431 / .277 for the
fragment head. The candidates are the distinct rejoins of the pieces, a median of 56 keys.
- On z the whole gain is spectral: with a same-formula wrong spectrum, the writer falls to the prior.
- On NP cuts about .21 of it is spectral; the rest (about .34 over the prior) is the writer's structural prior,
  which a wrong spectrum keeps.
- Scope: this is near-isomer discrimination within one molecule's rejoins. It is not retrieval over a formula's
  isomers. Most of these truths are A's own misses at 25.

**Piece selection, step 1 (counted; `studies/assembly_select.py`, `structure.pieces.formula_scan`).** Per true
side of each canonical cut, count the distinct vocabulary pieces that share the side's formula and are held under
the same rule.

| set | held canonical cuts | median M_A / M_B | median pair M_A x M_B | pair at most 100 |
|---|---|---|---|---|
| clean z (database sample, lower bound) | 430 | at least 1,673 / 7,969 | at least 1.1x10^7 | 0 |
| z_np (lower bound) | 83 | at least 1,229 / 6,013 | at least 7.4x10^6 | 0 |
| M4 residual (2017 world, exact) | 152 | 321 / 1,059 | 2.5x10^5 | .013 |

- The pair count is a lower bound on the choices left once the formula split is known: it ignores other splits
  and isobaric formulas.
- The z vocabulary is a random 4.6% of the database plus A's training rows. Every count grows with rows, so the
  medians are lower bounds.
- Check:
  - M4: 1,257 of 1,257 held cuts count both true sides, and no unheld cut does.
  - z: 286 of 430 do (sample), and no unheld cut does.
- Step 2 (spectral ranking within formula) was not run: its condition, median pair under about 100, failed by five
  orders of magnitude.
- Clean z needed S of at least .21. That means the spectrum putting the true pair first among at least 10^7
  same-formula pairs a fifth of the time, on truths writer A already misses at 25.

**Line closed.**
- The residual is under the .03 line even with the true pieces given.
- On clean z the selection factor cannot plausibly reach .21.
- Astra's two-constraint test is not started.
- What would reopen it: a piece vocabulary drawn from the query's spectrum-retrieved neighbourhood instead of
  keyed on formula. That is the holder-anchored edit route, which the residual excludes by definition.
- Cost: M4 world 171 CPU-s, 44 s, 4.37 GB; z training rows 50 CPU-s; z database sample 552 CPU-s at 1.84 GB.
  - Defect: the sample's random-row gather from the 23 GB mmaps was page-fault bound, 1 core effective. Use
    contiguous random blocks.
  - The first M4 attempt was OOM-killed by per-owner fan-out of records. Fixed: formula-wide records, plus batches
    bounded by exact counts.

Corrections made during the run (red-team review, before any reading):
- The lift and the swap control were first taken against a per-cut max(P, H0), which understated both. Fixed.
- The H1-swap mean mixed in cuts that have no swap bag. Fixed.
- The M4 translation applied one ratio to every statistic. Fixed.
- Writer hidden on z dropped unheld misses instead of counting them as 0. Fixed.

Cost against prediction:
- Fit: 41.6 CPU-min against about 5; full-batch torch CPU, 600 steps. A miss.
- Training features: 1.6 GB after a fix, 3.4 GB before (tuples).
- Writer read: 149 GPU-s against 60-120 plus compile; 1.7 GB against about 3 GB.

Side finding:
- The NVIDIA userspace (620.70) was upgraded at 10:59 without reloading the kernel module (615.71). NVML init
  fails, so `casmi.cuda_graph.use_expandable_segments` (called by `aligned.score._cuda`) asserts at the first
  allocation. Plain CUDA works.
- A `cmd | tee` job reports success on such a failure unless `set -o pipefail` is set (job 21601).

