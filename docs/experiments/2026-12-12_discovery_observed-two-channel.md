---
date: 2026-12-12
line: discovery
arm: observed-two-channel
status: completed
result: "39125/39136 authenticated raw full/products K2. 106,236/108,096 historical and 178,682/180,580 prospective products offers supported. 1,133,379 unshifted events matched direct recomputation exactly."
topics: inverse, architecture, dev-panels
code: scripts/discovery/observed_two_channel.py, scripts/discovery/observed_two_channel_issue.py
scratch: data/tmp/discovery_observed_two_channel_20261212
---

## 2026-12-12 · Contiguous K2 pair events under raw precursor branches

Records searches for bridge-channel, observed-early, 39003 and composition found [38874/75](2026-12-12_discovery_bridge-channel.md) restricting raw K1 to coherent precursor channels, [38931](2026-12-12_discovery_observed-early.md) changing menu order, and [38993](2026-12-12_discovery_ion-two-cut.md) for K2 ion witnesses. No 39003 record at search time. The 39003/04 orders use the products logits and the same carrier interpretation. Target both the full and products policies on history and prospective. Never access grades or answers here. Reuse the virtual K1 observations, owner slots, catalogue and endogenous competition from the signed physical resolution. Derive ring inventory once per physical catalogue id and deduplicate assignment by (owner, physical sid). An isotope pair can split across loss and product. Check elemental feasibility after each split. Preserve contiguous unordered K2 boundary pairs and mode adjacency across all retained-isotope counts. Native deployable path uses the portable catalogue, never a fitted correction.

Predict zero dropped or crossed active positions. Predict K2 hits on >95% of real placements, <3% one-sided rails on the corrected precursor channels and ≤2% of assignments requiring a retained heavy-isotope shift. Report K2 witness counts, no score claims. Prove the K2 grouping contract on synthetic inventories with split isotope and an independent reference on a subset of real events. Compare carrier-preserving no-heavy routing to the signed direct matcher.

CPU-only via cpujob. Unit tests 2 CPUs, 2 GiB, 59 s cap, .004 CPU-h and .8 GiB RSS vs .001 CPU-h / .4 GiB imports + compilation floor. Initial history/prospective estimate .018/.026 CPU-h, 2.5/3.1 GiB mapped RSS and 1.8/2.2 GiB anon vs .004/.006 CPU-h minimum sparse graph reads and indexed event assignment, .75/.9 GiB host minimum for loaded K1, new K2 and interpreter. 4 CPUs and 5 GiB cap, initial 94 s history, 121 s prospective with JIT and cold graph prefix reads. Refine using representative projected spans before actual issuance. Verification 2 CPUs, 3 GiB, 47 s, .005 CPU-h / 1.4 GiB mapped RSS vs .002 CPU-h .7 GiB hashes, input reopening and sparse parity.

### 2026-12-12 · One geometry, two policies, two panels

39077 passed three direction, isotope and reassignment tests in 4 s, .5 GB anonymous. 39109 added products-delta event restoration and changed-profile refusal, all four passed, 7 s and .55 GB anonymous. Search for 39069 found [both physical resolutions](2026-12-12_discovery_observed-cleavage-products.md), d82b0c4c, 125,771 and 212,268 dictionary entries, 6.55 CPU-s. Search for 39065 found [the direct portable K2 route](2026-12-12_discovery_ion-two-cut.md) reproducing 3,873,922 events. 39106 verified reading either signed native graph inventory, including 512 interleaved IDs. Use a union of the role dictionaries so one verification and sparse extension per drawing suffices. Only reuse structural coordinates, no other role's measured events or membership. On a policy change require the same owner, physical ID, heavy-isotope profile and observation tuples before reusing the old assignment.

Combining the two issuances reduces duplicate signature verification and physical graph reads. Forecast total .025 CPU-h, 4.2 GiB mapped peak RSS including ~3 GiB transient geometry mappings, .85–2.5 GiB anonymous vs .007 CPU-h for mandatory authenticated reads and matching, ~1.35 GiB anonymous for two K1 dictionaries, K2 ring coordinates, a role's peak events and native runtime. Use 4 CPUs, 6 GiB (mapped pages reclaimable), 113 s including JIT. Refine if the profile exposes a gap.

### 2026-12-12 · Full and products signed raw projections

39125 issued [the combined receipt](../../data/tmp/discovery_observed_two_channel_20261212/issue/receipt.json), f344b44e80e4a85af991ef678f7ec3aefa9305454e064ae658dd2ccd6040887f. Read 81,215 FIT and 10,571 receiver coordinates from the verified geometry stores and 238,788 from the native catalogue. The two role dictionaries use 330,574 physical drawings and 5,567,946 ring coordinates total. 88,947 history and 146,790 prospective shared owner-drawing keys had identical precursor profiles. Authenticate both the K1 axis and ordered slots, then retain each distinct pair's evidence once. Total 451,908,639 bytes. Measured 41.39 CPU-s, 46 s wall, 2.92 GiB peak mapped RSS, 1.73 GiB anonymous and 5.70 GiB with page cache. Consumers use `observed_two_channel.load(role,policy,bridge=virtual)` with `virtual = observed_physical_resolve.load(role)[policy]`. Portable `observed_two_channel.build(virtual, root=graph_root, pin=graph_pin)` reconstructs from query-independent graph tiles.

| Role | Policy | Supported positions | Events | Rails | Retained isotope | New slot-peaks over K1 |
|---|---|---:|---:|---:|---:|---:|
| history | full | 106,218 / 108,096 | 14,208,039 | 0.782% | 2.103% | 3,366,303 |
| history | products | 106,236 / 108,096 | 14,541,008 | 0.767% | 3.140% | 3,409,791 |
| prospective | full | 178,331 / 180,580 | 13,949,561 | 0.244% | 0.827% | 5,897,555 |
| prospective | products | 178,682 / 180,580 | 14,309,607 | 0.244% | 1.128% | 6,039,675 |

The historical retained-isotope rate exceeded the 2% prediction on both policies. K2 incident support alone nearly saturates. Raw event counts have a strong potential confound from the number and alternatives of physical opportunities. The role summaries count physical matches, with no labels or score discrimination.

39136 [verification](../../scripts/discovery/observed_two_channel_verify.py) opened all four signed projections. On 52 ordinary virtual owners, 12 uniformly spaced plus the largest unshifted case per policy and role, direct unshifted matching reproduced every one of 1,133,379 events on 4,475 sampled offers, including order. Synthetic isotope tests covered split carbon retention, valence support, channel mismatch, mixed owner regrouping, empty and unassigned rows. No independent dense isotope ground truth for real acquisitions. 11.24 CPU-s, 13 s wall, 1.93 GiB peak mapped RSS and 1.11 GiB anonymous.
