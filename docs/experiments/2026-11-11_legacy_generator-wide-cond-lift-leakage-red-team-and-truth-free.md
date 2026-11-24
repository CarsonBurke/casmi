---
date: 2026-11-11
line: legacy
arm: generator-wide-cond-lift-leakage-red-team-and-truth-free
status: legacy
result: wide_cond_lift generator: no leak found; reach@25/@300 overall .512/.623 -> .659/.745, e180 absent .289/.445 -> .659/.771; truth-free +25 s0-scored seeds reach@300 .777 vs .745
topics: generation, shortcut-leakage
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10802 at b2b89c7b
---
### Generator wide_cond_lift: leakage red-team and truth-free seed search (2026-11-11; agent e2s-reach; jobs 19722, 19760; `data/tmp/reach_20261111/`)

Red-team (independent subagent, code and data only): no leak. Checked: no truth's (core, substituent) pair
enters from non-held-out structures; rates_lib source; analog seeds (truth's own mol and spectra removed);
noe180 filters (43 stray structures, no truth affected). Random tie order leaves reach@25/@300 unchanged
(overall served .512/.623 -> wide_cond_lift .659/.745; e180 absent .289/.445 -> .659/.771; noe180
.102/.173 -> .251/.322). Scope caveat: 334 of the 353 "e180 absent" truths are PubChem compounds deleted by
the C3 split, i.e. database rows at deployment; on the 19 truths in no database @300 goes .526 -> .684. The
bound for a hidden truth with no database row is noe180 (.173 -> .323).
Truth-free seed search (19760; reach@300 all / pub absent / pub in pool / e180 absent): current 50 seeds
.745/.555/.725/.771; +25 s0-scored rows .777/.620/.788/.759; score minus formula median .784/.635/.799/.765;
+25 random rows .753/.613/.761/.728. Opening neighbour formulas does most of the pub-absent gain; the score
adds +.03-.04 over random on pub in pool, ~0 on pub absent; where seeds already hold the series extra seeds
cost .01-.03 and double exchanges. Predictions 7 held / 4 missed (predictions.md).
Generator unified: casmi.generate.products.Generator serves training rows (reach.py VERSION 4, parts_wcl/) and
serving (e2s/generated.py); budgets 300/100/100, 2.0 CPU-s per list.

