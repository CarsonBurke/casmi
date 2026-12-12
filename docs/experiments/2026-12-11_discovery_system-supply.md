---
date: 2026-12-11
line: discovery
arm: system-supply
status: completed
result: "739 to 845, 70.45 to 71.22 candidate graphs per recipient. Donors fell 8.1%, conditional fit owners 34.3%. Effective mask counts 3.58 to 2.63, mean shared donors bounded 2,476–3,089."
topics: generation, retrieval-recall, data-sources, eval-protocol
code: scripts/discovery/system_supply.py
scratch: data/tmp/discovery_system_supply_20261211/
---

## 2026-12-11 · Aggregate donor and ballot supply across the two published assembly runs

[37178](2026-12-11_discovery_assembly-rank.md) and [37485](2026-12-11_discovery_system-grade.md) differ in roster and outcome weighting. A drop from 84/739 to 27/845 hits motivates a descriptive supply check. The [earlier source control](2026-12-11_discovery_far-proposer-source.md) found 7/159 previously absent keys reachable after withdrawing GNPS donors, against at least 94.86 under equal-size thinning. Donor counts alone cannot establish chemistry availability. [The eight vetoes](2026-12-11_discovery_system-donors.md) include two newly fitted deployments. [The measured ballot](2026-12-11_discovery_system-measured.md) and [the final issue](2026-12-11_discovery_system-assembly.md) show extensive reuse between measured parent and site offers.

Use only already published aggregate receipts and records, without owner rows, spectra, masks, rankings, grade files, protected material or new labels. Give every recipient equal descriptive weight. Link old and new groups through authenticated historical indices and exact training projections. For each compare donors, retained measured and expanded parts, supervised likelihood owners, formulas and contrasts weighted by recipients. Report overlap in deployment proportions and inverse concentration of recipient counts. Compare common and unseen projections separately. Compare aggregate route counts and distinct graphs per recipient and empty final positions. Bound independence using the already published vote counts. Distinguish proposal availability, unique answers, per-role redundancy and route novelty. No new policy, uncertainty or causal effect estimate.

Expect <20% change in average donor and dictionary counts, ≤5% change in graphs per recipient and materially lower effective count of veto groups on the 845. Physical supervision may be much smaller than donor numbers imply. CPU only. Aggregate schema and digest check, fixtures and calculation each via cpujob 1 CPU 2G 18s, 0 GPU. Estimate .2–2 CPU-s per admission (<.002 CPU-h combined), .2 GiB RSS against .05–.8 CPU-s import floor and .05 GiB for small JSONs plus interpreter. No inference or scoring.

### 2026-12-11 · Deployment exposure and representation

37506 checked aggregate metadata from 12 signed summaries. 37514 [report](../../data/tmp/discovery_system_supply_20261211/report.json) SHA-256 `5592abe4e2a60f0abadab911c6443c8030e9e3f1388108ef76bbe18edde24365`, .114 CPU-s, .063 GiB process RSS. 37520 passed three [tests](../../tests/test_discovery_system_supply.py) including reversed fit and listing index orders and changed projected dictionaries. The [reader](../../scripts/discovery/system_supply.py) checks identical measured signals, measured and mixed dictionaries, and parent and site parameters for every recurring deployment. The [system fit](2026-12-11_discovery_system-assembly.md) replayed all previous coefficients exactly. Columns below are means over recipients of the inventory available under their own source veto. No outcome weighting. The same owner can be counted for many recipients.

| Recipient population | Recipients | Donors | Measured parts | Expanded parts | Supervised owners | Formulas | Directed contrasts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier, all 32 | 739 | 3,587 | 75,385 | 108,219 | 422 | 154 | 603 |
| Current, all 8 | 845 | 3,297 | 70,474 | 105,773 | 277 | 103 | 400 |
| Earlier, 6 recurring | 665 | 3,602 | 75,655 | 108,599 | 426 | 155 | 609 |
| Current, 6 recurring | 343 | 3,879 | 81,671 | 117,990 | 482 | 174 | 713 |
| Earlier, 26 exclusive | 74 | 3,444 | 72,959 | 104,802 | 382 | 138 | 555 |
| Current, 2 exclusive | 502 | 2,899 | 62,823 | 97,425 | 137 | 55 | 187 |

The number of donors fell 8.08%, measured parts 6.52% and expanded parts 2.26%. The count of measured owners actually contributing to a conditional fit fell 34.33%. This count is distinct from the number permitted before pairing. The new Enveda veto serving 496 recipients permits 1,723 ranker owners but has only 131 in 53 paired formulas with 178 directed contrasts. The other new veto serves six and has 599 in 214 formulas. Within the recurring six, the mean number trained rose. These are changes in the prevalence of different training designs.

The sum of minimum recipient proportions across common masks is .37470. The inverse sum of squared mask shares fell from 3.582 to 2.631. The largest mask had 48.17% then 58.70% of recipients. These effective counts describe concentration only. They cannot represent independent replicates because different vetoes can retain many of the same donors.

### 2026-12-11 · Overlap bound before calculation

Quantify that dependence with pairwise inventory bounds. Independently sample one recipient from each fixed population. For every pair of masks use the common universe size to lower-bound the intersection and the smaller inventory to upper-bound it. Exact matching masks give equality. Weight by the product of recipient proportions. Use the [4,492 donors and 95,174 measured parts](2026-12-11_discovery_far-proposer.md), [139,765 expanded parts](2026-12-11_discovery_cross-source-mixed.md), and 602 distinct compact structures in the common signed 1,534-row training design. Both fit implementations add one diagonal position per supervised owner, leaving 932 directed rival positions. Verify equal universe counts. Predict a lower bound over 2,300 common donors despite the small fraction of identical masks. This is a follow-up bound using the same signed metadata. No additional sources. CPUjobs for small fixtures and calculation, each 1 CPU 2G 18s, .1–2 CPU-s and .2 GiB RSS against .05–.8 CPU-s/.06 GiB import minimum. No GPU.

### 2026-12-11 · Shared supply and repeated ballots

37534 passed all four tests. 37536 [overlap](../../data/tmp/discovery_system_supply_20261211/overlap.json) SHA-256 `23febd7c466dd4fd949a9ba4abd85695ee10e0d220c178b0fd5199893d53c8c2`, .107 CPU-s and .064 GiB process RSS. [The bound](../../scripts/discovery/system_supply_overlap.py) weights all 32 × 8 deployment pairs, equivalent to 624,455 equally weighted cross-panel pairs of recipients. The exact mask matches in 8.95% of independent pairs. The .37470 above is the maximum possible common proportion under deliberate matching. When mask sizes are x and y in a universe of U, the intersection is between max(0, x + y − U) and min(x, y). Replace both limits with x for identical masks. The resulting bounds on the mean shared inventory are 2,475.76–3,089.09 donors, 52,608–66,252 measured parts, 77,389–99,336 expanded parts, 160.15–230.71 supervised owners and 220.65–320.81 directed contrasts. These arithmetic limits allow substantial reuse of evidence. They do not estimate the correlation of outcomes.

| Availability | Earlier 739 | Current 845 |
| --- | ---: | ---: |
| Primitive legal routes per recipient | 5,793 | 5,748 |
| Mixed legal routes per recipient | 8,636 | 7,887 |
| Bridge leaders among first 25 before site treatment per recipient | 24.885 | 24.915 |
| Owners with any primitive offer | 701 | 776 |
| Occupied primitive positions | 16,708/18,475 | 18,800/21,125 |
| Distinct owner-graph pairs | 52,059 | 60,183 |
| Graphs per recipient before truncation | 70.45 | 71.22 |
| Empty final positions | 40/18,475 | 50/21,125 |

Empty final positions come from [37178](2026-12-11_discovery_assembly-rank.md) and [37450](2026-12-11_discovery_system-assembly.md). All 50 current blanks concentrate in two owners. Granting both a correct proposal could raise hits to at most 29/845, compared with 84/739. This isolates only the role of empty final slots. Correct chemistry can be absent even when all slots are filled.

Across the current four raw lists, 81,675 occupied slots reduce to 60,183 owner-graph pairs. The remaining 21,492 are occurrences beyond the first. [37464](2026-12-11_discovery_system-assembly.md) found that 20,736 of 21,273 graphs with multiple roles (97.48%) received only the two measured votes. They account for at least 96.48% of repeated occurrences. Only 43/843 winners (5.10%) received votes spanning proposer categories. Common donors and shared chemistry also couple those categories. The additional 80 repeated canonical slots among the final 21,075 drawings arise at a different stage. Their lost opportunity cannot be identified from counts.

[36937](2026-12-11_discovery_assembly-union.md) and [37178](2026-12-11_discovery_assembly-rank.md) account for the earlier 739 with 566 outside the grammar, 73 available but absent in the four logs, 16 logged but below rank 25 and 84 hits. The current aggregate issue authenticates board-sized lists only. It does not partition the 818 misses into these three mechanisms. [The separate suffix audit](2026-12-11_discovery_system-reach.md) examines evidence outside the charged prefix. Similar inventory size and fewer supervised competitions do not establish why the correct answers were scarce.

Reproduce on a fresh destination via `scripts/host/cpujob --mem 2G --threads 1 --name discovery-system-supply --time-limit 18s -- env CUDA_VISIBLE_DEVICES='' .venv/bin/python -m scripts.discovery.system_supply`, then the same wrapper for `scripts.discovery.system_supply_overlap` after authenticating the new parent digest. Receipts include process usage. The two reports total 6,978 bytes. No candidate table, deployment matrix, individual output or grade file was opened.

### 2026-12-11 · Scope of the current key count

More precisely, [37443](2026-12-11_discovery_system-assembly.md) signed the full ordering for all 60,183 drawings. The 25-position limit above applies to the subset keyed in 37450 and graded in 37485. The earlier pre-truncation evidence includes all four logs.
