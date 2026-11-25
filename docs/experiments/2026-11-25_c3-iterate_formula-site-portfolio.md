---
date: 2026-11-25
line: c3-iterate
arm: formula-site-portfolio
status: completed
result: "Fitted formulas recover 70 previously wrong z_np and 222 z_other cases. The two-hop K25 portfolio generates zero exact keys outside direct catalogue support, with atom and shuffle tied."
topics: generation, formula-adduct, editsearch-guided, c3-absent-truth
code: scripts/editsearch/c3_formula_site_portfolio.py, src/casmi/absent/live_beam.py
scratch: data/tmp/c3_formula_portfolio_20261125
---

## 2026-11-25 · Test whether fitted formulas yield exact edit candidates under K25

The [old blind K5 replay](2026-11-25_c3-iterate_formula-c3-reach.md) offered 25 candidate slots but realized about 4.5 edits per bag. Its K1 counterpart realized about 15. The [fitted 20 ppm menu](2026-11-25_c3-iterate_formula-posterior.md) reaches 173/204 and 456/534 at five. The [guarded K16 one-port benchmark](2026-11-25_c3-iterate_site-posterior.md) found four z_np truths in its full menu and recovered the same three under atom scoring and mask shuffle. The [zero-delta supervision audit](2026-11-24_edit-proposer_site-supervision.md) found separate exact switches on a different oracle-formula founder roster.

Use the already signed fitted K5 formula rank and measure both panels at their full denominators. Start from the guarded native NP catalogue, obtaining up to four founders per issued formula, and the previously guarded K16 unrestricted analogue tape. Prefer analogues whose elemental delta has a supported one- or two-step factorization. Alternate catalogue and spectral slots and share 20 founder attempts across a bag's offered formulas by round-robin with refill. Apply the exact-key embargo and full physical acquisition-copy veto before enabling site scoring. Equal-formula seeds enable mass-neutral graph switches. Reuse the exact graph-edit and single-bridge generators, with a bounded second-hop lane. Read independent physical scans for bridge ranking. Control atoms use the same formula plans, founders, geometry, output cap and exact-key dedup.

Use fixed candidate menus to compare equal five-per-formula prefixes with a realized-volume portfolio. The portfolio repeatedly takes the best available calibrated formula probability divided by the local structure rank. This is a heuristic issue order because the within-formula ranks lack calibrated probabilities. For the prior, shifted atom and mask-shuffle menus, hold the policy fixed and compute only requests with distinct site inputs. Keep an eight-slot MassSpecGym/drawing-variant reserve within the issued K25. Seal the shortlists before opening exact labels. Read any generation-stage truth availability and strict outside-direct K25, route origins, family paired full-denominator reach, nominal work, and offered versus filled slots.

Predict 1–6 new outside-direct z_np and 0–4 z_other K25 hits from any broad menu. A practical promotion requires at least five new outside-direct exact structures over both panels and additional exact hits over the matched shuffle before attributing any gain to atom evidence. This is a retrospective clean-z panel, without final verifier MRR or leaderboard characterization.

The analytic minimum is one scan and graph projection, shared formula/donor checks, and one bounded expansion per distinct formula plan and site-conditioned request. Target 500–1,100 CPU-s (floor 280), at most 20 founder attempts per common plan, and less than 3.1 GiB anonymous peak. Use four CPUs, 5 GiB and zero VRAM through cpujob. Set a 12-minute per-attempt cap and avoid recomputing identical controls.

## 2026-11-25 · Correct founder admission and bind bridge scans

Job 26237 stopped in the founder-order unit fixture before opening a held shortlist. Filter unsupported packed drawings before interleaving catalogue and analogue lanes, so an unreadable spectral drawing cannot consume its lane's next position. Also bind all physical bridge-ranking scans to their owners in the already-verified library-store prefix and use those raw arrays for both shifted fragments and bridge ranking. The late read will count new structures specifically on queries whose guarded incumbent formula was wrong. Retry with the same caps and pre-registered arms.

## 2026-11-25 · Bound the sweep by independent query shards

Full job 26238 passed 22 fixtures and timed out at 720 seconds before sealing candidates. It consumed 1,049.41 CPU-s at 3.29 GiB peak anonymous, and the host showed sustained full-memory stalls and swap activity late in the attempt. There is no held endpoint from that job.

Replay the same frozen issue policy in four disjoint sorted-query shards, one process per shard, with progress counters and atomic outputs. Combine only receipts with identical code, input and policy digests plus a complete 738-query partition. A shard should cost 250–380 CPU-s (floor 70), with less than 1.65 GiB anonymous peak. Use one CPU and a 3 GiB cap per shard, 720 seconds each. Run the shards sequentially during shared host pressure. Keep the selected physical peak digest and the complete query denominator. The combined read does one linear pass over the four sealed outputs.

### 2026-11-25 · Retry the partition after host pressure subsides

Single-process shard 26245 verified 185 bags and 920 base formula requests, and logged 1,020 completed view requests before its cap. It consumed 178.00 CPU-s over 722.11 wall-s and peaked at .92 GiB anonymous. The host memory-full pressure sixty-second average exceeded 60% around this attempt. It emitted no sealed shard. The [separate archival replay](2026-11-25_c3-iterate_formula-site-archive.md) reached its final read after pressure fell.

The same four shards will be attempted sequentially with two CPUs and 3.5 GiB admission each. No input, candidate or budget policy changes. A shard's unchanged 250–380 CPU-s bound corresponds to 130–230 wall-s with two effective workers plus admission and I/O variability. Expected anonymous peak is under 2.4 GiB (floor 1.4 GiB for two active graph workers and the shared projection). The registered 720-second cap and zero VRAM stay fixed.

## 2026-11-25 · Complete held panel

All four shards completed as CPU jobs 26251, 26252, 26258 and 26259. Job 26260 verified compatible code and policy digests and the disjoint full 738-query partition before opening truth. There were 3,680 base formula requests and 6,682 requests across executed views, returning 19,593 formula-exact drawing rows across controls. The prior menu emitted 3,634 explicit second-hop rows. The four proposal scopes consumed 1,295.67 CPU-s in total with 2.14 GiB maximum anonymous peak. The wrapper wall times were 214, 210, 167 and 198 seconds. File cache raised the maximum charged memory to 3.33 GiB. The verified combine and held read ran in 14 wrapper seconds. All jobs used zero VRAM.

| K25 issue policy | z_np exact | z_other exact | z_np mean filled slots | z_other mean filled slots |
| --- | ---: | ---: | ---: | ---: |
| Equal formula quotas + prior geometry | 22/204 | 3/534 | 10.04 | 10.57 |
| Formula probability portfolio + prior geometry | 23/204 | 3/534 | 16.11 | 16.22 |
| Formula probability portfolio + atom evidence | 23/204 | 3/534 | 16.11 | 16.21 |
| Formula probability portfolio + mask shuffle | 23/204 | 3/534 | 16.11 | 16.21 |

The fitted menus contain the true formula for 173/204 z_np and 456/534 z_other compared with 105 and 234 under guarded K1. The fitted menus rescue 70 and 222 previously wrong formula cases and lose two and zero previously correct cases. **Zero of the 292 rescued formula cases produces a new exact structure.** No executed arm generates a new truth outside the untruncated drawing-variant and MassSpecGym lanes, even before the final K25 issue. Portfolio refill adds one z_np truth over equal quotas, qid 194034 at rank nine. An explicit second-hop methyl-attachment route also nominates that same already-catalogued truth. The atom and shuffle result sets are equal, with paired reach difference 0.00 points on both full panels. The promotion gate fails.

These results apply to the shared 20-offer budget, up to four same-formula NP catalogue founders, archived K16 spectral slots and the bounded local grammar. The broader experiment changes founder admission and the operator set relative to the one-port site test. The [archival K25 union](2026-11-25_c3-iterate_formula-site-archive.md) separately measures that one-port evidence under the incumbent slate. No verifier was fit or run.

Receipts are `data/tmp/c3_formula_portfolio_20261125/part{0,1,2,3}/proposals.json`, the [combined proposals](../../data/tmp/c3_formula_portfolio_20261125/slate/proposals.json), and the [held read](../../data/tmp/c3_formula_portfolio_20261125/read/read.json). The 24-test suite passed in 26250, including the shard partition and exact-key issue fixtures.
