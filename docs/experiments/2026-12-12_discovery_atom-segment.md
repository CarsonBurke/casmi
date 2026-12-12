---
date: 2026-12-12
line: discovery
arm: atom-segment
status: planned
result: unknown
topics: inverse, architecture, forward-model
code: src/casmi/inverse/atom_segment.py
scratch: data/tmp/discovery_atom_segment_20261212/
---

## 2026-12-12: atom-segment (discovery)

Records searches two-cut and path-alias found [39205–08](2026-12-12_discovery_path-alias.md) +.02576 supplied and +.02038 historical on a different physical model. [41401](2026-12-12_discovery_atom-endpoint.md) intact attention gets .02676 prospective over preserved counts. Do larger partial components explain more ions when learned in that same model?

Add all connected two-boundary fragments to the three physical heads. A pair of bridges retains only the central connected component. A pair in a cyclic edge class can retain either arc. Charge a two-nat complexity penalty per head relative to the one-cut witness, retain the strongest available assignment at an atom, and otherwise respect the same evidence thresholds. Allow six H shifts in either direction for two cuts as in ion_two_cut. Protect the ungrounded head. Compare the full result to 41394 and drop the additional marks without retraining. Measure K2-only multiplicity control if materially improved. Same 61,952 supervised owners, 4,008 selection, [41399/41401 support](2026-12-12_discovery_atom-endpoint.md). Predict internal RR@25 .753, historical .335, prospective .58, W1 member-only conditional .43. Expect frozen K2 removal to cost .020 prospective. Expect .25 addition historical +.002, prospective +.006 and W1 −.003. Require positive historical and prospective plus no W1 regression for deployment.

Fixtures synthetic covering branched and nested cuts, complementary ring paths and H-shift bounds. CPU 2G 2 CPUs 24s .002 CPU-h .6 GiB RSS vs .45 imports. GPU small fixture 4G host 6 GiB device 2 CPUs 42s including first compile. Predict 13 GPU-s .004 CPU-h 1 GiB RSS vs ~3s import and <.01s compute and .5 GiB anon. Real cost before training.
