---
date: 2026-11-20
line: legacy
arm: macro-a1-known-first-simulated-like-for-like
status: legacy
result: known-first net -.010 identifies a*RR_a ~ .026 (.002-.05); absent share a = .077 (eval C3) to .097 (C3 <.7), or ~.35 if P eval-like; second equation a*k_a ~ .1-.2; registered simulated change -.035..0 missed (-.113)
topics: c3-absent-truth, eval-protocol, prior-shift
parent: Frozen f0 read latency
moved_from: ABLATIONS.md line 16030 at b2b89c7b
---
### Macro · A1: known-first simulated like for like (2026-11-20, CPU seconds; the board fixes a·RR_a ≈ .026)

The lead pointed out that the known-first board result (.474 against W1 .484, 2026-11-10) is net interchange, not
absent-truth credit. The doc's "a ≈ .33 or less" had used it as gross. A1 simulates the same reordering on the frozen
lists and solves for what the board identifies. Rows are "known" by `casmi.rank.KNOWN`, as in the registered
stand-in (2026-11-09). W1's `generated` flag is lineage, not absence: 57% of C1 truths are issued only from
generated-lineage rows, and using it gives a meaningless −.27 to −.36 net change.

- At the judge's np/pub class mix, the uplift to present truths is u = +.017 and the demoted C3 RR is .336 (.484
  stand-in). On the .510 lists (`data/eval_lists/v1`) they are +.019 and .320, with known-first C3 RR .002.
- Solving −.010 = (1 − a)·u − a·RR_a:
  - RR_a = eval C3 gives a = .077 (.006-.148 within ±.025 board noise).
  - RR_a = C3 below nearest-library .7 (.265) gives a = .097 (.008-.185).
  - The product a·RR_a ≈ .026 (.002-.05) is a transported estimate: it takes the uplift u from eval, and the
    hidden u is unmeasured.
- With W1's level, (1 − a)·P ≈ .484 for present-truth RR P. So either a ≈ .08-.10 and P ≈ .53 (against eval's
  .748), or P is eval-like, a ≈ .35 and RR_a ≈ .07.
- The registered prediction ("simulated net change −.035 to 0") missed. At the judge's C3 share (.39) the
  simulated change is −.113; −.010 corresponds to a C3 share near .09.
- A first version labelled v1's numbers ".510 lists". v1's `issued_key_rank` is the weight-2 order before .510
  inserts writes; .510's issued ranks are in Astra's `challenge_native_sim/binding/joint_incumbents_2750`.
- Second equation, from the lead's pointer: the board's W1 → .510 step (+.026) against the offline step on the same
  queries (judge: C1 +.0145, C2 −.0054, C3 +.094). Present truths contribute ≈ 0, so a·k_a ≈ .28 (.01-.54), with
  k_a the hidden/eval transfer of absent RR. Taking e180 C3 as the absent model instead (step +.31) gives .08
  (.00-.17). known-first's gross over W1's C3 RR gives .10 (.01-.20) judge-like and .16 e180-like. The equations
  agree on a·k_a ≈ .1-.2. Then (1 − a)·P ≈ .44-.48: either a ≈ .1-.2 with P ≈ .53-.56, or P eval-like with
  a ≈ .35-.4 and k_a ≈ .3-.5.
- Writer yardstick at .510's issued ranks: C3 RR below nearest-library .7 is .336 pub (225) / .477 np (27) / .440
  e180 (272), against W1's .250 / .361 / .115.
- Next read: H1, .510's absolute RR on the frozen CASMI 2022 panel's 154 present truths. The lead authorized it
  now, as one pre-registered incumbent number; Astra registered it without opening a label. ≤ .60 or ≥ .68
  diagnoses transfer to the 2022 cohort only; it does not settle P or a for hidden 2026.

[Script](scripts/macro/a1_probe.py) · [Readout](data/tmp/macro_20261120/a1/probe.json)

#### Guarded measured reissue

Astra retired the auxiliary R2 side before any read after finding an
incomplete candidate-key embargo in its blind pool. No physics fit
consumed it. The rebind uses the guarded joint spelling side and validates
the signed union of 10,435 key exclusions and the ledger's physical-scan
exclusions. No eligible row or spelling crossed either embargo. The two
rosters still have 122 bags, 1,700/1,712 pairs and 9,060/9,088 physical
views at 128/512 attempts. Their scoped CPU totaled .130 s with .093 GiB
maximum anonymous peak.

The corrected 128-attempt roster matches the original bank's ordered
exact drawings, fragment rows, depth status, and native scans. The new
bank receipt binds the corrected roster and hardlinks the existing
arrays. This took .010 scoped CPU-s and .318 GiB anonymous peak. The
forecast missed the eager runtime import, which already accounted for
.316 GiB at scope entry. Those imports now run only when computing a
bank. No evidence was re-enumerated and no GPU was used.
[Corrected roster](data/tmp/physics_20261119/measured_guarded128/usage.json) ·
[Rebound evidence](data/tmp/physics_20261119/measured_guarded128/bank/build.json).

