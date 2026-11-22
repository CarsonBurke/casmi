---
date: 2026-11-12
line: legacy
arm: generator-wide-cond-lift-pubchem-out-arm-parts-0-10-full
status: legacy
result: wide_cond_lift eval C3 reach@300 .623 -> .745; e180-absent @300 .771 main, .436 nocore, .323 noe180, .062 nopub: the gain is the registered public series; v4 parts 0-10 truth made .851
topics: generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10867 at b2b89c7b
---
### Generator wide_cond_lift: PubChem-out arm, parts 0-10, full build (2026-11-12, agent e2s-reach; `data/tmp/reach_20261111/predictions.md`; jobs 19761, 19775, 19780, 19781)

Substituent-exchange generator wide_cond_lift (universe vocabulary, library-conditioned rates, seed excess
term): eval C3 reach@300 .623 -> .745; red-team found no leak and no tie effect. e180-absent truths (353):
@25/@300/made main .660/.771/.847, nocore .337/.436/.555, noe180 .249/.323/.360, nopub .040/.062/.099
(served generator nopub .045 @300; pred .10-.22, missed low). With the truth's public series members out of
seeds and tables the gain is ~+.02: the e180 reach is the registered series. Whether hidden truths outside
every database have public series members is unmeasured. Natural products +.01. A truth-free s0 seed search
adds +.03 overall, deferred to serving with the new model. Seed order (19774) within .015 everywhere.
Cost smoke (19761): 0.44 owner-CPU-s per owner, made .867, no 10x waste (profile: metric keys 47%).
Rows v4 parts 0-10 (19780): 11.87M rows, made .851 (pred .65-.80 for training parts, high), short .013,
peak 7.0 GiB; sealed first 45,056 owners into `parts_wcl/sealed/`. Full build queued as 19781.

