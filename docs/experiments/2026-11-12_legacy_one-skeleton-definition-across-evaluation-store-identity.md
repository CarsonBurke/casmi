---
date: 2026-11-12
line: legacy
arm: one-skeleton-definition-across-evaluation-store-identity
status: legacy
result: certificate-v1 skeleton used across eval: one truth label changes (query 773, dropped from candidates as a C3 leak); full suite 3054 passed; PoE fit now thread-count deterministic; v7 build made .872 (training lists, not hidden reach)
topics: data-sources, eval-protocol
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 11003 at b2b89c7b
---
### One skeleton definition across evaluation; store identity residue (2026-11-12, agent data-core; jobs 19925/19926/19931/19932; `data/tmp/datacore_20261112/predictions.md`)

eval/candidates.label_truth, generate/repair and the repair/chimera studies now use certificate-v1 skeletons
(ElementGraph remains only as the certificate's fallback for refused graphs and in studies/mmp_reach). Truth labels
that change: 1 row (query 773, a deuterium-labelled diacylglycerol truth vs its unlabelled same-key candidate),
gained in eval_v2g/pool, eval_v2/pool and eval_v2/candidates, so W1-era tables score that hit as a miss. Isomer
store `ident`/`key_rows` under certificate-v1: 0 rows split, 4 identities (8 rows, explicit-[H] imine drawings in
C18H12N4O/C18H12N4O2) would merge; fixing requires a full store-row cascade, deferred to the next store rebuild.
Full suite 3054 passed, 1 failed (test_poe_hvp_cache: last-bit difference depending on NUMBA_NUM_THREADS); the
test_inverse_acquisitions teardown error was a session-scoped source-proof fixture (now module-scoped).
Follow-up (job 19939): label_truth reads stored skeletons where a sid exists and computes `skeleton_digest` only
for same-formula rows otherwise, adding nothing to the stores; regenerated on the H/isotope-drawn rows, exactly the
query-773 row changed in each table. Since 773 is C3 (truth absent from every database by construction), the
same-key candidate is a leak in the C3 simulation and the row is dropped. test_poe_hvp_cache: the fit is now
thread-count deterministic (losses summed outside numba's parallel kernels, gradient by fixed blocks), bit-identical
at 1/4/8/24 threads; earlier poe figures differ in the last bits. The unexplained flake did not recur in 32 runs.
Correction (job 19946 and after): the C3 rule removes retrieved truth-equivalents only, so the query-773 row is
dropped from eval_v2/candidates but kept in the two pools as a generated-only true row (it is also a `move:methyl`
generation hit). Derived tables (ranked_*, shortlist*) keep the old row as historical outputs. The poe fit is now
thread-count deterministic; earlier recorded PoE numbers differ from a refit in the last bits.
Correction (lead, 2026-11-12): NEAR sets the training owners' seeds (the truth's nearest seed-world structures under
the novelty rollback), not serving's (`reach.serve`: spectral analogs and best database rows, SERVE_SEEDS = 50). The
.851 -> .874 (v7 sealed: .872) is the made rate of training lists, not a hidden-set reach gain; serving reach is
measured on the evaluation cells with serving's own seeds (job 19722 for v6's generator), and its lever is
SERVE_SEEDS. v7 rows sealed (job 19935, `parts_v7/sealed/`): 78.90M rows, 34.04M decoy rows, made .872, short 0,
claimed twice 0; 2.20 worker CPU-h (pred 1.75), 1,342 s. Serving at v7 lists (72 seeds) .0108 CPU-s/query vs .0078
(24 seeds).

