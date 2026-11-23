---
date: 2026-11-22
line: gen
arm: c2-dev-truth-exposure-and-the-rc-2q-read
status: completed
result: dev truths in c2's training lift the RC+2q dev read by .047 boardw over a clean writer, but the board-matched gap is -.0004 and RC minus e-inc@600 does not move
topics: writer, decision-layer-2q, shortcut-leakage, dev-panels
---

## 2026-11-22: c2's training on the dev truths and the RC's +2q read (gen; lead 115b047c, astra REPORT.md item 2)

**Question.**
- (a) Was the served writer c2 (runs/aligned/c2/best.pt, sha b8aab786, step 3000) trained with the dev truths in its
  prior?
- (b) If it was, what does the RC's +2q read (e-m1:mk@300; late fusion z(score) + 2 z(q) within (query, formula))
  give without that exposure? How far does RC minus e-inc@600 move?

**(a) Yes.**
- c2's prior is wpack2. Its prior_added.parquet appends 1,599 eval truths: e180 C2 536, np C1 40, np C2 113,
  pub C1 136, pub C2 774. That is every dev C1/C2 truth.
- c2 has no hold-out, and c0 (its init) also trained on wpack2.
- The base corpus (v13 data/denovo/corpus) holds every COCONUT/LOTUS structure in the mined windows and a uniform
  PubChem-only sample, with the eval truths left out.
- No clean writer exists to compare against. trunk-novel-z's hold-out covers none of these keys, and c0's
  checkpoints are deleted.

**Prediction (registered in data/tmp/gen_20261121/c2leak/PREDICTION.md before the read).**

| quantity | predicted |
|---|---|
| bump, NP | +.05 to +.25 SD |
| bump, PubChem-only | below .05 either way |
| masked minus served, np C2 | -.005 to -.03 |
| masked minus served, pub C2 | -.003 to -.015 |
| masked minus served, e180 C2 | above -.005 |
| masked minus served, boardw | -.002 to -.012 |
| board-matched | about half of masked, or less |
| RC minus ref | moves by under .005 |

**Method (CPU, no refit).**
- The bump is the q advantage of being a prior training row: z(q) of in-corpus rivals minus out-of-corpus rivals,
  within (query, formula) groups that hold both. NP members (COCONUT/LOTUS) and PubChem-only are estimated
  separately; PubChem-only is close to a placebo. There is a query bootstrap and a group-demeaned OLS with catalogue
  covariates (in_pubchem, np_likeness, log literature, generated).
- The masked arm subtracts the bump from every exposed truth's q and re-fuses. This approximates a c2 refit without
  the dev keys, read on dev.
- The board-matched arm de-bumps each exposed truth with probability 1 - rho of its class. rho is the share of its
  class's rivals that are in the corpus, so this mimics test truths, which sit in the corpus at that rate. It is the
  expected value over 64 draws.
- The fusion is asserted equal to the release's `fuse_q`. The deltas are cluster-bootstrapped (2,000 draws) per cell
  and per mix.
- Code: data/tmp/gen_20261121/c2leak/read.py. Output: read.json and read.log. The e180 look is logged.

**Observation.**
- Bumps:
  - NP member: +.206 [.135, .280] over 905 queries; OLS with covariates +.324.
  - PubChem-only: +.032 [.011, .053] over 2,651 queries; OLS -.005, so it is about zero once the covariates are held.
- rho: NP .985, PubChem-only .045.

| | masked minus served | board-matched minus served | (RC - ref) change, masked | (RC - ref) change, board-matched |
|---|---|---|---|---|
| boardw | -.047 [-.070, -.023] | -.0004 [-.0008, -.0002] | -.006 [-.031, +.022] | +.0003 [.0000, +.0006] |
| board14w | -.041 [-.062, -.020] | -.0011 [-.0016, -.0006] | -.006 [-.029, +.019] | -.0002 [-.0006, +.0003] |
| e180 C2 (536) | -.0066 [-.0116, -.0026] | -.0064 [-.0112, -.0025] | -.0039 [-.0079, -.0006] | |
| np C1 (40) | -.067 [-.129, -.013] | -.0007 | +.014 [-.059, +.085] | |
| np C2 (113) | -.019 [-.038, -.005] | -.0003 | +.045 [+.011, +.077] | |
| pub C1 (136) | -.056 [-.080, -.034] | -.0007 | +.017 [-.020, +.055] | |
| pub C2 (779) | -.048 [-.061, -.035] | -.0008 | +.019 [+.007, +.031] | |
| C3 cells | 0 (no exposed truths) | 0 | 0 | |

- RC minus e-inc@600, boardw:
  - served: +.037 [+.022, +.055];
  - masked: +.031 [+.001, +.066].

**Against the prediction.**
- Both bumps fall inside their predicted ranges.
- The masked deltas are too large. boardw is -.047 against -.002 to -.012, and pub C2 is -.048 against -.003 to
  -.015. np C2 (-.019) is inside its range. e180 C2 (-.0066) is just below its floor of -.005.
- Board-matched is far below half of masked, which is in the predicted direction.
- RC minus ref moves by under .005 at the point estimates, which holds. The masked CI is wide, ±.03.
- Where I went wrong is an inference, not measured directly. Most pub-cell C1/C2 truths are COCONUT/LOTUS members,
  so they took the NP bump, and the 2 z(q) weight turns .2 SD into many close-call rank flips. In the pub cells,
  board-matched is about 1/60 of masked although p_de for non-members is .955. Only members can produce that ratio.

**Interpretation.**
- Against a clean writer, the absolute +2q dev read on C1/C2 is inflated by about .05 boardw.
- On the board, though, an NP test truth is in c2's corpus about 98.5% of the time anyway: the corpus holds every
  COCONUT/LOTUS structure in the mined windows. So the dev advantage mostly matches what the board gives. The
  board-matched gap is .0004.
- The part with no board analogue is small: PubChem-only truths, by .032 SD. It shows mainly on e180 C2, at -.006.
- RC minus ref does not move.
- Two caveats remain open:
  - The bump compares in-corpus with out-of-corpus rivals, which carries a selection confound. For NP the OLS with
    covariates is larger (.32), so the confound does not obviously shrink it.
  - The board-matched arm assumes that test NP truths sit in the corpus at the rivals' rate. That holds if the test
    queries' windows were mined, which this read does not check.
- Only a GPU refit without the dev keys measures the masked arm directly.

**Decision at 2026-11-22.**
- The RC's delta over e-inc@600 stands.
- Absolute +2q dev reads on C1/C2 should be quoted as board-matched, not clean-writer. Read them against a clean
  writer only if test NP truths could fall outside the corpus.
- A clean c2 refit is not needed for the RC decision. It is worth running if absolute C1/C2 levels ever carry a
  decision.
