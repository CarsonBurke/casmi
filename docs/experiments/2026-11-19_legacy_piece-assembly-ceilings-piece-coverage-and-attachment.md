---
date: 2026-11-19
line: legacy
arm: piece-assembly-ceilings-piece-coverage-and-attachment
status: legacy
result: assembly ceiling with true pieces: clean z canonical c .247 [.225, .271] (hidden gross .079), M4 world .085, M4 beyond-exchange .030; fails funding line (.03) on realistic NP class; piece retrieval unmeasured
topics: generation, np-chemistry
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11336 at b2b89c7b
---
### Piece-assembly ceilings: piece coverage and attachment ambiguity on clean z and M4 (2026-11-19, agent assembly; jobs 21480/21481/21496, CPU otherwise; `data/tmp/aligned_20261116/predictions.md`, the "assembly" entries; `data/tmp/assembly_20261119/{,m4/,m4db/}`)
Question: can a spectrum-conditioned piece assembler (rethink test C, Astra D1) reach truths no list or writer reaches?
Two ceilings, measured with the true pieces handed over; c = held x RR@25 per query.

Setup:
- Pieces are H-capped components left by cutting acyclic single bonds. Identity is the exact drawn-graph certificate
  (`casmi.structure.pieces`, tests in `tests/test_structure_pieces.py`).
- Vocabulary: every whole, one-cut side and two-cut middle of the 90.8M database rows plus A's training molecules.
- "Held" means some vocabulary row holds the piece at Tanimoto < tau to the truth and with another skeleton.
- Attachment: every symmetry-distinct single bond between H-bearing atoms of the two true pieces, products keyed by
  InChIKey14. RR is computed uniform and under a spectrum-free conditional-logit site prior fitted on training
  joins outside every truth's tau-.6 series (validation NLL 1.75 nats against 3.31 uniform).
- Panels:
  - clean z: A's 611 misses at 25 among 688 queries.
  - M4: 2,986 post-2017 NPs against the 2017 NP world (324k structures).
  - m4db: M4 against the whole database, a leaky upper bracket.

| panel (tau) | held, canonical cut | held, any cut | keys (median) | RR given held, uniform / prior | c canonical | c best cut |
|---|---|---|---|---|---|---|
| clean z (.6) | .588 | .720 | 56 | .082 / .421 | .247 [.225, .271] | .51 |
| z_np (.6) | .485 | .626 | | | .125 | .34 |
| M4 world (none) | .421 | .587 | 52 | .099 / .201 | .085 [.078, .091] | .305 |
| M4 world, beyond one exchange (literal: not `exchanged`; superseded by `residual`, see the attachment test) | .186 | .330 | | | .030 | .114 |
| M4 db (.6), beyond one exchange | .290 | .407 | | | .059 | .160 |

Caveat (2026-11-20, Astra 3d067bc1): the "beyond one exchange" rows test only the literal exchanged flag. The
structural oracle counts removed, added or exchanged as one exchange, and toy-holders also counts moved, so these
rows include truths that other routes already credit. They are neither a lower nor an upper bound until a joined
remeasurement reports.

- tau hardly moves clean z (canonical held .514 / .588 / .604 at .4 / .6 / none).
- Two-cut productions add about +.19 coverage on z (.91) and +.08 on M4. They also add a second attachment choice.
- Ring-fused truths with no cut leaving >= 3 atoms: .02 on z, .13 on M4.
- The prior is strong on amides (RR .77-.88) and weak on ethers (.08-.11).
- 182 z truths (379 M4) are themselves a capped piece of some outside molecule: a truncation route.
  Correction (2026-11-20, Astra `astra/challenge_pieces/`): the 182 counts all 1,647 held-out z structures,
  mates included, not clean z. Within the 688 clean-z truths, direct clipping of a listed molecule reaches 20 at one
  cut and 40 within two (17 / 34 among the 611 writer misses). On temporal M4, among the 1,372 truths that both the
  historical grammar and edit family H1 (add/remove/exchange/move) miss, it reaches 0 at one cut and 14 at two. A
  whole-piece truncation shortcut is low priority beyond H1, whatever the attachment test shows.

Hidden gross (W .32, or .20 if ~.12 of the never-listed term is database-present):
- clean z canonical: .079 / .049.
- z_np: .040 / .025.
- M4 beyond canonical: .010 / .006, or .019 against the whole database.
- best-cut oracle: up to .16 on z and .036 on M4 beyond.

Reading:
- The funding line (.03) passes on clean z as a ceiling.
- It fails on the realistic NP class an assembler would add beyond holder-anchored edits.
- The ceiling omits piece retrieval: choosing the two pieces among same-formula vocabulary pieces from the spectrum.
  That factor is unmeasured and multiplies every row down.
- Recommendation: do not build on this evidence. If the line is pursued, measure retrieval before or with the
  attachment test below.

Proposed GPU test (not run): an attachment head with a same-formula swapped-spectrum control.
- Question: does the spectrum rank the true connection above the spectrum-free prior, given the true pieces?
- Data:
  - training: wpack2 training molecules with bags, the balanced cut plus two random cuts each (~0.8M joins,
    ~45M class-pair alternatives).
  - evaluation: the 2,700 clean-z cuts of `joins.parquet`, plus the M4 NPs that have spectra (185 per the macro audit)
    if their bags can be joined.
- Features, per alternative:
  - the prior's logit;
  - for the bonds within two of the new bond, the masses of the single-cleavage fragments, computed in numba from
    the pieces' graph arrays (a product is the two pieces plus one edge, so no RDKit is needed), matched against
    the bag's peaks at 10 ppm (matched intensity and count per adduct);
  - optionally, A's frozen encoder tokens (`runs/aligned/ab/novel-z/best.pt`), pooled to 32 x 128 fp16 per bag
    and read by one cross-attention from the pair query.
- Head: a 2-layer MLP plus the optional attention. Listwise softmax over each cut's alternatives.
- Control: the same evaluation with each bag replaced by a same-formula bag of another structure (A's swap
  convention). The lift must vanish there.
- Pass:
  - RR given held on clean z canonical cuts at least prior + .10, and on NP cuts (z_np, M4) at least prior + .05;
  - with the swapped control within .02 of the prior.
- Kill: a lift under .03 on NP cuts.
- Cost:
  - CPU: fragment masses, ~450M fragments, ~10 CPU-min at 8 threads.
  - GPU: ~1 min of head FLOPs (45M alternatives x ~20 features x 3 epochs) plus ~2 min of encoder forward if
    the tokens are used.
  - Analytic minimum ~1.5 GPU-min; slot 15 min.
  - Peak RSS ~4 GB with the alternatives streamed in chunks (minimum ~1 GB: one chunk plus the mmapped bags).

Side findings:
- `digests.sids()` extends the DigestStore over every graph row it lacks: 5.9M rows (98.1M graph rows against
  92.2M digested), all RDKit-parsed in memory, 16.7 GB, and one run died. The study avoids it with
  `skeletons(extend=False)`; the store needs a bounded, streamed extend.
- `pieces.scan`'s prange splits rows statically, so the largest molecules (database tail) leave cores idle: half
  of job 21480's 19 minutes went to the last 3% of rows.

