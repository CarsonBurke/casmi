---
date: 2026-12-12
line: discovery
arm: atom-ion
status: planned
result: unknown
topics: architecture, inverse, forward-model, neural-ranker
code: src/casmi/inverse/atom_ion.py
scratch: data/tmp/discovery_atom_ion_20261212/
---

## 2026-12-12 · Which atoms explain an acquisition?

Records search atom pretraining and masked atom found [the October joint model](2026-10-03_legacy_plan-one-shared-inverse-forward-model.md), which trailed separate forward and inverse. [40905](2026-12-12_discovery_peak-graph-competition.md) fed one pooled site vector per drawing plus log marks, gained .00046 history and .00373 prospectively. [41180](2026-12-12_discovery_ion-decoder.md) showed that independently decoding ion weights improves indexable molecular directions even without any serving-time change. [41105 and 41183](2026-12-12_discovery_v13-scalar-audit.md) locate robust relative improvement in peak readout against actual opponents. [40958](2026-12-12_discovery_biosynthesis-positions.md) found strong synthetic attachment accuracy and poor transfer to competing live isomers. These motivate a [joint atom and ion model](../ideas/atom-ion-foundation.md) with direct measurement supervision, individual atoms throughout the comparison, and real competing graphs.

Only 39785 FIT supplies training comparisons. Use 61,952 reached training owners, 4,008 internal reached checks by published family split with missing checks retained separately. OOF candidate selection can depend indirectly on other families, so internal scores are development. Seal all prediction axes before external grades. Use exposed 40569/70 raw 845 and 1,438 plus W1 v13 archived positions, keeping exposure and original weighted denominator explicit. No access to protected roles. Design, symmetric controls, predictions and costs below before jobs.

### 2026-12-12 · Context training design

Train the spectrum and graph from scratch. Approximate the full observation with 128 samples from a depth-stratified quadrature over the actual per-scan fragment distribution. Equal scan mass, sublinear peak weight, attenuate intact precursors. Eight interleaved views per owner. Retain actual peak pairs, losses, abundance, charge state and CE. Generate the quadrature addresses in a single pass over [the measurement release](../../scripts/discovery/atom_measurement_release.py) with no target or graph access. Estimate ≤.003 CPU-h projection and 1.4 GiB RSS vs one read of 880 MB and 73M indices in bounded chunks. Include the fitting addresses in the training budget.

Learn a graph score alone, a global graph–spectrum match and an ion-by-atom compatibility, reporting atom, ion and joint as cumulative logits. Apply context mixing over chemical bonds and spectral self-attention. Fit actual alternatives in 39785, holding out internal families. Require the molecule code to predict the distribution of native fragment and loss coordinates [as in 41180](2026-12-12_discovery_ion-decoder.md) on reached positives. Include reciprocal in-batch classification so that acquisition-specific chemistry must agree with a particular molecule. No candidate numbers, outcome indicators or archive ranks as model inputs. Unavailable graph drawings are explicit in the receipt.

Predictions before first real training. Within supplied FIT internal 4,008 reached expect atom .25, ion .56, joint .64 RR@25. Expect joint above ion by +.016 on exposed 845 DB and +.020 on 1,438 raw DB, and at fixed .25 addition within formula and source at preserved log mass +.006 over v13 W1. Standalone RR@25 primary, all candidates scored. Composite diagnostic .25 and 1 per arm, original formula and member/hypothesis evidence, unknown graphs preserved in combination and separately report matched coverage. Exposed archive includes supervised upstream overlap, W1 historical labels participated in v13. No blind interpretation. Require joint improvement on exposed history plus prospective for further deployment effort. Check cell heterogeneity, source membership and paired family intervals. Publication through atom_menu_issue before atom_menu_grade.

Initial fixtures CPUjob 2 CPUs 3G 30s .002 CPU-h .8 GiB RSS vs ~.45 imports. Profile real FIT after storage and model shapes established. Aim for 192 or 256 wide, 128–256 owners × 8 decisions, 48 atoms per graph typically. At 62k × 8 × 32 atoms and 62k × 128 peaks, 24M token instances/pass × 6 × ~1.5M parameter uses per token is 216 TFLOP/pass, ~1.1s dense-only at 200 TFLOP/s. Measure utilization, input representation and attention before setting training cost.
