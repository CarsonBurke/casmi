---
date: 2026-12-12
line: discovery
arm: head-contest
status: running
result: unknown
topics: dev-panels, eval-protocol, decision-layer-2q, forward-model
code: scripts/discovery/head_contest.py
scratch: data/tmp/discovery_head_contest_20261212/
---

## 2026-12-12 · Detect an incumbent mistake without spoiling correct heads

Search isomer pairs v13, member-structures, diagnostic-pairs, challenger-stress and shared path. [Member structures](2026-12-11_discovery_member-structures.md) found 45/49 close pairs without exclusive strong peaks but 41 with shared path differences. [Motifs](2026-11-28_ideate-chem_diagnostic-pairs.md) vote on few. [Challenger stress](2026-12-12_discovery_challenger-stress.md) found the v13 prefix more informative than new nominations and strong source artefacts on H1 and NP500. Test [direct pair discrimination](../ideas/head-contest.md) on W1, H1 and NP500 exposed raw top 15 only. No protected owner roles or GPU.

Compare same-formula, same-route head versus runner-up, 3–5, 6–15. A contest is informative when truth is one of the two. Count recoverable mistakes, current head exposures, losses, expected RR. Compare structural similarity by multisets of native atom environments, acyclic bond inventory, distinct possible side masses and endpoints. Read peaks for singly charged product hypotheses at native side plus signed proton and zero or ±1 attached H. Match within max(0.003 Da, 10 ppm), contrast +.37 Da offset. Compare exclusive explained intensity, support missed by both and changed path signatures at shared matched peaks. Read as possible assignments only. Predict >40% of recoverable same-source, same-formula losses show differences at shared matched peaks and <25% show strong exclusive truth advantage. Expect physical agreement away from incumbent strongest when prior favors incumbent and substructures differ. Expect no single trigger with >5% repair and ≤2% head spoil all panels.

Freeze candidate-address hash and values before fitting. Price univariate challenges against the head, breaking ties by v13 rank, and explicit combinations. For pair likelihood use alternative-vs-head log odds from rank and v13 gap then add conventions, prior/engine votes and physical/structure interactions. Compare pooled fits trained on other panels, including a no-chemical control. Score only same-formula within-route decisions and exchange first and chosen positions with no intermediate movement. Report conditional pair loss and all-owner RR, correct head spoil, paired family intervals conditional on fixed predictions. These are exposed diagnostics with no claim of exclusive chemistry or upstream model independence. Predict <.02 RR and inconsistent incremental log loss gains. Decide what pair evidence needs richer ion assignment.

Per panel cpujob 2 CPUs 5G 76s, .004–.012 CPU-h vs .0024–.0036 prior sealed literal replay plus single projection of ~20k drawings and lookup of authenticated W1 engines. RSS ~2.9 GiB vs .8–1.4 GiB anon plus mapped graphs and stages. Store only per-contest audit contrasts. Grade 1 CPU 2G 34s .002–.004 CPU-h and .8 GiB RSS vs .55 imports and ~20k × 40 pair odds. Fixtures cpujob 2 CPUs 3G 32s .003 CPU-h, .7 GiB RSS.
