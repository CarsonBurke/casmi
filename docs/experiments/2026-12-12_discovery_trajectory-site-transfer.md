---
date: 2026-12-12
line: discovery
arm: trajectory-site-transfer
status: completed
result: "40101 passed all 9,075,427 restored FIT assignments on the 39816 raw graph. One full 554-batch six-hop adjoint pass 3.56s, 6.420ms per step, 18.67 GiB reserved."
topics: inverse, architecture, training-recipe
code: scripts/discovery/trajectory_site_transfer*.py
scratch: data/tmp/discovery_trajectory_site_20261212/
---

## 2026-12-12 · Preserve directed chemical context on mixed formula menus

Search for 39785, 39816, 39845 and 39954 found [raw FIT](2026-12-12_discovery_fit-routes.md), [virtual carrier schedule](2026-12-12_discovery_fit-routes-two.md), [cross-formula training](2026-12-12_discovery_cross-formula.md) and [production-only mixtures](2026-12-12_discovery_deployment-repeat.md). [39981](2026-12-12_discovery_trajectory-site-context.md) finds +.00627 RR on 18,038 supplied owners from native directed messages and surviving central path geometry. Real prospective +.00575 and historical +.00027 with wide intervals. The same-formula fit has no opportunity to learn credible absolute assignment shifts against wrong compositions. Transfer the exact chemistry representation to 39785/39816 raw FIT, supporting the conditional acquisition tests. Support both existing supplied and raw adapters without editing signed releases. No new scores, classification, measurement labels, reserve or public data.

Project 5,719,427 live raw FIT physical drawings. Reuse cut and ring coordinates of previous chemistry layouts by physical id only after full orientation and composition equality. Store new native irreducible rows and a compact gather map for shared contexts. Verify every borrowed byte using the original released digest before GPU use. A new order of virtual carrier hypotheses must leave each physical offer's graph unchanged. Invert the order only after scoring. Check equivalence on aliased/empty carrier owners, complete measured assignments and gradients. Preserve the deployment-only classification and contact limitations on any separate B4 graph support.

Predict at least 4M physically identical rows from existing archives and zero differences of native input bytes after resolving carrier aliases. 4 CPUs 7 GiB cap 122s, .015–.029 CPU-h, peak ~1.95 GiB anonymous and 5–7 GiB mapped, floor .008 CPU-h for mandatory signed coordinate hashes and projection of ~1.5M native graphs, minimum ~1 GiB RAM for Python and two owner dictionaries. Fixture .002 CPU-h 2 CPUs 3 GiB 34s, .6 anonymous and ~1 GiB mapped vs .45 import floor. Measure direct profile under approved 25–40s GPU cap only after actual projected size. Reuse kernels and retained signed outputs.

### 2026-12-12 · 40046 raw FIT, 40068 fixtures

[Receipt](../../data/tmp/discovery_trajectory_site_20261212/routes/receipt.json) 03afd738. 5,719,427 live drawings shared across 70,902 owners, 4,077,585 prior physical graphs (3,920,129 supplied FIT, 132,550 supplied receiver, 8,118 history, 16,788 prospective), 1,641,842 previously unrepresented. Old identity, composition and both directed boundary sequences agree for every reuse. 149,139,576 native bonds, 268,505,188 central paths, maximum degree six. 1,024,950,961 additional bytes. 39.37 CPU-s, 6.97 GiB RSS and 1.11 GiB anonymous. 40068 three fixture checks pass, 0.50 GiB anonymous. No use of measurements or outcomes in constructing the physical representation.

GPU profile the real 39816 incidence with one complete 554-step directional derivative pass, no labels, no update. Fail on any of 9,075,427 live offers reconstructed under a different chemistry address, missing response gradients, packing overflow or nonfinite outputs. Expect 20–28 GPU-s and ~7.2ms per replay. Floor ~9s authentication and placement plus 3.5s propagated adjoints per 39937, 17.8 GiB device for stored sites, events, geometry and running graph. 4 CPUs, 4 GiB host, expected 2.3 anonymous / 3.6 GiB RSS versus ~1.8 anonymous existing loader. 23 GiB device, expected ~20–21, 39s cap. No external use.

### 2026-12-12 · 40101 verification

Full 554-batch pass on the 70,902 FIT owners including every carrier group. Exactly restored physical addresses, zero overflow, finite objectives and adjoints, sum of squared tied-message weight gradients 4.9182. Does not measure a learned model or isolate gradient magnitude at each hop. 3.19s to authenticate, project and install the directed layout. 6.420 ms/step, 3.556s all updates, 15.82s including verification and graph capture, 30.77 CPU-s, 1.74 GiB anonymous, 2.79 GiB process RSS, 18.47 GiB allocated, 18.67 GiB reserved. [Loader](../../scripts/discovery/trajectory_site_transfer.py) and [derivative replay](../../scripts/discovery/trajectory_site_transfer_profile.py) frozen.
