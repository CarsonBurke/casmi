---
date: 2026-12-12
line: discovery
arm: writer-frontier
status: completed
result: "40925 and 40927. Perfect DB vs generated choice +.04072 [.03107,.05037] historical and +.00317 [.00024,.00611] prospective. Raising all generated offers 2 nats +.01029 and −.00218 respectively."
topics: generation, writer, eval-protocol, dev-panels
code: scripts/discovery/writer_frontier.py
scratch: data/tmp/discovery_writer_frontier_20261212/
---

## 2026-12-12 · How much can getting the source right recover?

[40893/94](2026-12-12_discovery_writer-balanced-grade.md) paid 152/238 historical omissions, 25 first. Prior-odds search found [39503](2026-12-12_discovery_rel-raw-shift.md) where a different generator put 41 first alone and none in competition. [40827](2026-12-12_discovery_dual-channel.md) cannot transport an incumbent source decision without changing catalogue ranks. Probe [writer arbitration](../ideas/writer-arbitration.md) on the exact 40890 locked lists. No fitting or proposal changes.

Counterfactuals before opening identities. Move all generated log odds by ±2 and ±4 nats relative to the catalogue without changing the order within each. Equal odds is a separate control, setting total generated probability equal to catalogue when both present. Also compute two per-query upper bounds after grading. First know catalogue vs generated. Then know exact source (catalogue, C, W). Keep every within-source order fixed. Report the remaining loss to within-source ranks vs failure to reach. Missing grades remain zero. Predict +.035 historical and +.006 prospective for perfect catalogue vs generated allocation. Expect +2 to gain on masked cases but cost on members. All paired contrasts vs external over 8192 same-family resamples. Exposed .85/.15 history and unweighted prospective, same 40569/70 controls and all available history replay cells. No selection or inference about actual hidden distribution.

Two CPU jobs, 2 threads 4 GiB each, 38s limit. Expect .004 CPU-h and 2.1 GiB RSS per role vs .001 CPU-h/.9 GiB for imports, three compressed arrays and cached identity lookups, .3 GiB arrays. Zero GPU. Small fixture .001 CPU-h/.6 GiB imports. Reuse signed physical tapes.

### 2026-12-12 · Different sources of error on artificially missing and genuinely absent structures

[40925 history](../../data/tmp/discovery_writer_frontier_20261212/history.json) 1f934669 and [40927 prospective](../../data/tmp/discovery_writer_frontier_20261212/prospective.json) c224efe0. Controls reproduced within 1e−12. Scope 10.74/6.22 CPU-s, 2.50/1.66 GiB RSS, .83/.85 anonymous. Mapped pages included the authenticated catalogue keys. One fixture with unsupported owners and two independent generated sources passed.

| Intervention | History | Prospective |
|---|---:|---:|
| Frozen 40890 | .60845 | .77044 |
| Equal total source probability | .59442 | .73585 |
| −4 | .59357 | .76955 |
| −2 | .60095 | .77000 |
| +2 | .61874 | .76826 |
| +4 | .61487 | .74680 |
| Know catalogue vs generated | .64917 | .77361 |
| Know catalogue vs C vs W | .65289 | .77361 |
| Know answer if offered | .85569 | .87900 |

At +2, historical Δ+.01029 simultaneous [.00363,.01695] and prospective Δ−.00218 [−.00432,−.00003]. The 238 artificial omissions go from 25 firsts to 45, with 92 available from perfect binary assignment. The 89 naturally unindexed cases go from nine firsts to nine, with only 12 available from perfect assignment. Their reach is 25. Even detecting every missing entry without error cannot promote a structure that was never proposed.

Of prospective .22956 loss, .12100 unavailable, .10539 within its own source, .00317 binary, zero further for choosing C vs W. Keep the current source law. Focus on broader proposals for genuinely absent structures and distinguishing candidates within a source.
