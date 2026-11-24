---
date: 2026-11-20
line: omni-full
arm: a-regime-aware-decision-layer-design-probes-pre
status: legacy
result: regime posterior design: oracle kind +.075 mix, oracle posterior stacker +.063; best learned evidence-only soft prior +.006 [+.003,+.009] (stage2_q) and +.002 on S2o+2q; gate log loss .503 vs .851 prior; ship rule pre-registered
topics: decision-layer-2q, omni, prior-shift
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 25376 at b2b89c7b
---
### 2026-11-20 · omni-full: a regime-aware decision layer · design, probes, pre-registration

**Question (lead).** The readout can't tell which regime a query is in. Can a query-level posterior over "truth has a
reference / catalogued without one / absent", learned from evidence, with the population's shares as an explicit
prior and the row scores conditioned on it, keep A4's C3 gain without its C1/C2 cost?

**The regime is observable per row.** Classes are defined by spectra withholding (`casmi.data.splits`). On bench v3 dev each query's class is exactly the kind of the truth's best row:
- C1: the truth has an `in_library` row (176/176 C1 whose truth is in the rows).
- C2: the truth has a PubChem/COCONUT/LOTUS-flagged row and no library row (1,397/1,399; 2 e180 C2 are neither).
- C3: the truth has neither (641/641).

Truths also have extra generated rows of the same metric key, nearly all unflagged (710 rows); taking the minimum over a query's truth rows removes them. Row kinds R (library) / F (flagged) / U (neither), mean rows per query 11 / 379 / 115.
- The truth is in the rows for C1 1.00, C2 .98 and C3 .56 (generator recall; C3 by pool: e180 .24, np .98, pub .74). So the regime prior over the queries a decision layer can act on is pi(k) proportional to class share x that recall: R .254 / F .623 / U .123 at the board's shares, not the shares themselves.
- Construction checks:
  - The kind counts include the truth (R in C1, F in C2). That is real at serve: a referenced truth is a library row too, and an absent truth arrives only generated.
  - The bench clears a C3 truth's catalogue flags (`pool.py`).
  - Confound: dev C1 is 40 np / 136 pub / 0 e180 (pub C1 needs 2 or more libraries; e180 is C2/C3 by design), so a gate can partly learn pool from query shape. To be read by pool (below).
  - stage2_q is out of fold on dev: today's held-out fold boosters reproduce the archived stage-2 scores within query on 2,748/2,749 queries (`ship/served141.py`).

**Ceilings and probes** (CPU, existing OOF scores; strict HELD_EXCLUDE; deltas vs the probe's base at the board's mix;
[95% stratified bootstrap] where given; scripts in the scratch dir: `oracle.py`, `offset.py`, `gate.py`, `gate2.py`, `stack_h.py`,
`stack_diag.py`, `stack_infold.py`; logs `gate*_fixed*.log`, `stackh3_*`, `stackdiag3_*`, `stack_infold.log`):

| read | C1 | C2 | C3 | mix |
|---|---|---|---|---|
| oracle kind: rank within the truth's kind (stage2_q) | +.065 | +.052 | +.153 | +.075 |
| oracle kind (S2o+2q, vs stage2_q) | +.065 | +.057 | +.153 | +.078 |
| oracle "absent" only: C3 queries rank U rows | 0 | 0 | +.153 | +.030 |
| oracle arm switch: A4 on C3 | 0 | 0 | +.072 | +.014 |
| static per-kind offset (grid step .3 z), cross-fitted (stage2_q, S2o+2q) | 0 | 0 | 0 | 0 at .198; -.003 to +.004 over C3 .10-.40 |
| gate x within-kind softmax (hierarchical, stage2_q) | -.060 | +.023 | +.020 | +.004 (+.008 / +.013 at C3 .10 / .40) |
| soft prior z + g log P_pi(kind\|q) (stage2_q) | -.014 | +.012 | +.002 | +.004 [-.000,+.008] |
| evidence-only z + g [log P_pi - log pi](kind) (stage2_q) | -.002 | +.006 | +.013 | +.006 [+.003,+.009] |
| same at C3 .10 / .30 / .40 | | | | +.005 / +.006 / +.010, each interval above 0 |
| evidence-only (S2o+2q) | -.024 | +.002 | +.031 | +.002 [-.004,+.008]; +.007 / +.011 at .30 / .40; -.000 at .10 |
| tree stacker conditioned on P (target-mix weights, stage2_q) | -.084 | +.014 | +.033 | -.005 |
| same stacker, no posterior (control) | -.064 | +.010 | +.007 | -.008 |
| same stacker, oracle posterior | +.039 | +.048 | +.135 | +.063 |

- Restricting rows is worth twice switching arms. A perfect posterior conditioned into the rows recovers most of the ceiling (+.063 of +.075).
- The incumbents sit at the right static kind prior, at the grid's .3 z resolution: a constant per-kind offset gains nothing from C3 .10 to .40. The headroom is per query.
- Gate (LightGBM multiclass on query summaries: per kind and channel (omni total, inverse joint, fwd ll, fwd readout, c2 q, library similarity, libmatch's LLR, analogues), the best value and its gap to the query's best; kind counts; the top row's kind; nested or single-level cross-fit over the formula folds):
  - Log loss .503 against .851 for its training prior (natural labelled shares, R .08).
  - Mean posterior on true C1 queries: P(R) .56. On C2: P(F) .87. On C3: P(U) .66, before any prior shift.
  - It is the binding constraint. The best learned form is +.006, while the oracle form is +.063.
- Free-form conditioning overfits C1. A tree stacker given (z, row kind), trained at the target mix's kind weights, reads C1 +.054 on its training folds and -.086 on the held-out fold, while the z-only stacker is flat on both (+.014 / .000). Dev has 147 trainable C1 queries.
  - The low-capacity, evidence-only soft prior is the form that pays. Its g is cross-fitted at .1-.3 on every fold and share.
- Corrections made before these numbers (from a red-team review):
  - The kind prior was first set to the class shares, ignoring generator recall. That over-weighted U by about 1.7x in odds and biased the earlier reads against C1.
  - The gate's shift denominator now uses its own training set.
  - Tree scores are step functions, and expected RR splits ties uniformly, so an untie-broken stacker really earns its tied RR. The probes now break ties by z.
  - LightGBM's quantile bins have no resolution in z's extreme tail (truths: median z 6; rows: 99th percentile 3.6). Gap-to-best and rank features carry it.
  - The superseded reads are not reported.
- Host cost: CPU only, idle-weight scopes capped at 6 GB, observed RSS under 3 GB. Gate, offset and oracle probes are each under 3 CPU-min. Stacker probes are about 0.8 CPU-h each, 9 runs in all, including runs void for the defects above. Not instrumented with `usage.Scope`, so no physical I/O figure. GPU 0.

**Design.**
1. Regime posterior head (query level).
   - P(k | q) over k in {R, F, U}, on the queries whose truth is in the rows: multiclass on query summaries, nested cross-fit inside the readout's formula folds, trained balanced over k.
   - Served shifted to the board: P_pi(k | q) proportional to P(k | q) pi(k) / pi_train(k), with pi(k) proportional to class share x generator recall.
   - New inputs over the probe gate (only these are new): per kind, the readout's own log-sum-exp mass and best gap; omni's per-kind best ll and r_list; the readout's per-kind best and second-best margin.
2. Conditioning (low capacity, as the probes require): score = s_readout + g [log P_pi(kind | q) - log pi(kind)].
   - The readout keeps its own calibrated static prior; the gate adds only its evidence.
   - g is cross-fitted. No refit of the readout.
3. Population integration (common.md 312): replace log P_pi with log E_pi[P_pi(k | q)] over the board's posterior on the absent share and on C3 generator recall. Recall is strongly pool-dependent on dev (C3: e180 .24, np .98, pub .74; C1/C2 at least .965 everywhere), so the serve prior needs the board's pool composition too.
   - Report each share on C3 .10-.40 and the worst-case regret: the RR lost against the best fixed share at each.

**Arms** (on S2o-lm, the strongest readout, and on stage2_q, the shipped incumbent; same rows and folds):
- Gv2: the gate with the new inputs.
- Ge: evidence-only soft prior with Gv2, integrated over pi.
- Ge-pt: the point estimate at .198.
- Ge-v1: the probe gate.
- Gn: the oracle posterior degraded (label smoothing, then a temperature) to Gv2's log loss and per-class mean posteriors: the noise-matched ceiling.
- Go: the oracle posterior, with g cross-fitted on it.

**Predictions (before any of these arms is fit; mix deltas with paired 95% intervals).**
- Gv2:
  - Scored after shifting back to the probe gate's training prior: log loss .47-.50 (from .503).
  - True-C1 mean P(R) .56-.65; true-C3 P(U) .66-.72.
  - The gain comes mostly from the readout's mass inputs.
  - Gate quality on np+pub alone within .03 of all pools.
- Ge vs its base at the board's shares:
  - on stage2_q, +.004 to +.010, interval above 0;
  - on S2o-lm, +.001 to +.008;
  - C1 -.02 to +.005, C2 .000 to +.012, C3 +.005 to +.035.
  - At every C3 share in .10-.40, the point delta is at least -.002.
- Ge - Ge-pt: within the interval at .198; Ge's worst-case regret no larger than Ge-pt's.
- Ge - Ge-v1: .000 to +.004. The new inputs add little: the probe gate already reads every channel.
- Gn: +.005 to +.015. If Gn - Ge sits within its interval, the readout side is done and the gate's identifiability is the whole limit.
- Go: +.06 to +.08.

**Decision rule.**
- Ship-worthy if Ge's mix interval on S2o-lm excludes 0 at .198 and no share in .10-.40 reads below -.002.
- If Ge on S2o-lm is within ±.003 of zero, the regime value is not identifiable from current evidence on dev. The next levers are then the gate's evidence (reference agreement for C1, catalogued-vs-generated spectral fit for C2/C3) and more C1 training queries (training-set scale, the lead's third item), not the readout.

