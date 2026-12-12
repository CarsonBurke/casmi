---
date: 2026-12-11
line: v35
arm: source-gate
status: completed
result: "845 development owners, strict RR25 joint .786216 vs Direct .787209, Δ−.000993 [−.007625,+.005638]. Versus by_origin +.001027, peak_mass −.002111. Within alone +.000430, source alone −.001449. Peak helps prior-cleared Direct +.018122 [.003805,.032439]."
topics: neural-ranker, forward-model, shortlist, eval-protocol
code: scripts/v35/source_gate.py
scratch: data/tmp/v35_source_gate_20261211/
---

## 2026-12-11: source-gate (v35)

### 2026-12-11 · Before issuance

[37110](2026-12-11_v34_slate-judge.md) found corrected strict pool −.014456 against Direct, by_origin −.002020. [37098](2026-12-11_v34_mass-read.md) found peak mass +.001117 and by_origin with peak mass −.002261. On [separate held cohorts](2026-12-11_v33_context-evidence.md), conditional temperature and concentration changed catalogue competition even with source probabilities fixed. In particular the catalogue leader on masked hits had conditional probability .482 versus .260. [The proposal-channel decomposition](2026-12-11_v35_collision-grade.md) found the historical order's NP gain concentrated in the source sequence. Can physical evidence help with the source decision while preserving Direct confidence? Test [source confidence transfer](../ideas/source-confidence-transfer.md) with no fits or grade-dependent choices.

Use measured-domain bd417cfa raw, shared and conditional logits, e1b477c9 Direct, projection 7bf65f43 and original ancestry c9e8e164. D denotes the Direct score. Work within owner × formula × catalogue/generated. Sort D, retaining its ordered values. Process challengers in incumbent order by insertion, swapping adjacent keys only if the challenger has strictly higher D + physical score under every raw, shared and conditional reader. Equal D ties stay fixed and block crossing. Reassign the incumbent values in this new order. Thus every changed pair is preferred by every convex combination of the three equally pooled scores, and every source and formula keeps its peak, mass, entropy and sorted score gaps. Call this within. A single-reader control uses only conditional.

For source changes use only unique catalogue and generated leaders of matching formula. Let g be their Direct generated minus catalogue gap. For each reader, both before and after within, form the same gap from (D score at that rank + physical score of its occupant)/2. If every gap reverses g strictly, let g' have the opposite sign and magnitude the smaller of |g| and the weakest reversal. Otherwise retain g. Add g' − g to every generated key. This bounds the absolute shift by twice the original gap. All within-source probabilities are preserved up to permutation. The bound is on stated scores only, with no claim about the unknown answer. Test this alone (source) and with within (joint). Comparators are D, by_origin and peak_mass. No weights, thresholds or data-dependent model choices.

Issue all 34,615 scores for D and the signed library and cleared packets before admitting judge data. Authenticate the full census independently. Primary is joint vs D, peak and by_origin under strict ancestry. For within changes, let eligible keys inherit only eligible Direct positions in their own formula and source, in order of the issued proposal. Then apply any common source shift before the usual eligible-slot placement. Report ordinary all-slot placement and strict-complete slices too. Partial eligibility can suppress issued changes and exclude the issued leaders. It does not remove rivals from the physical scores. Verify exact reproduction of the Direct, by_origin and Direct peak strict contrasts. Measure expected RR@25 on the fixed 845 exposed roster (.85 members, .15 masked, misses zero), catalogue and generated switches, gross gain and loss, same-formula debit and library slices. Use the 8,192 paired family draws of the existing judge with simultaneous intervals over this menu. These are exploratory conditional intervals given frozen issuers. No leaderboard or deployment inference.

Predict concentration preservation limits damage relative to by_origin. Expect few source shifts and |strict joint delta| under .005. A robust score reversal can still hurt accuracy. CPU only, two CPUs and 3G. Tests floor one import and small arrays ~.25 CPU-s and .2 GiB, expected 1–4 CPU-s, .55 GiB RSS, 22s cap. Issuance and judging floor one authenticated archive and independent grade pass ~2 CPU-s, .6 GiB per 37098. Predict 4–17 CPU-s (.005 CPU-h) and .8–1.4 GiB RSS, 46s cap. Keep aggregate report and code digests only.

### 2026-12-11 · Measured-domain transfer

37310 passed five fixtures in .42s. 37314 ran the [issuer](../../scripts/v35/source_gate.py) and [independent grade](../../scripts/v35/source_gate_grade.py) in 2.56 CPU-s, .692 GiB peak RSS and .494 GiB sampled anonymous. Reproduce with `python -m scripts.v35.source_gate_grade` under the registered CPU grant. The [aggregate](../../data/tmp/v35_source_gate_20261211/report.json) is 320,509 bytes, SHA-256 `5be79bac76ad0bddca173c787a94de6b24fef5d92a95497d2d332a20b4bde926`. All 18 issued score vectors were hashed before the independent census and ancestry import. Expected RR@25 on the 845 reused owners includes every miss. Paired simultaneous bounds cover this 78-contrast menu with 581 family clusters, conditional on the policy and inputs. The many previous uses of this roster remain a limitation.

Using the incumbent Direct packet, every same-cell inversion required agreement at all three vertices. 24,607 inversions survived vs 64,570 using conditional alone. No leading source changed under either within-source policy. Among 720 pairs of unique source leaders sharing a formula, 14 met the source reversal condition, 13 toward generation. The largest log odds shift was 2.154. Strict exposure rules let 15,027 candidates move on 379 owners with at least two eligible positions. Only eight winning-source changes remained, all toward generation. The bounds apply to the issued scores. Strict placement freezes individual slots and can block effects, and upstream scores can depend on ineligible keys.

| Policy | Strict Δ | Simultaneous 95% | Member Δ | Masked Δ | Rank-one recovered / lost | All-slot Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| By origin | −.002020 | [−.013133,+.009092] | −.001576 | −.004538 | 8 / 6 | −.005683 |
| Peak mass | +.001117 | [−.001680,+.003914] | +.000203 | +.006299 | 4 / 0 | +.002602 |
| Conditional order | −.001207 | [−.011953,+.009539] | −.002245 | +.004674 | 5 / 6 | −.005309 |
| Within | +.000430 | [−.004440,+.005299] | +.000213 | +.001655 | 2 / 1 | −.001151 |
| Source | −.001449 | [−.005884,+.002987] | −.002471 | +.004345 | 2 / 3 | +.000354 |
| Joint | −.000993 | [−.007625,+.005638] | −.002258 | +.006171 | 4 / 4 | −.000770 |

Joint versus by_origin +.001027 [−.008823,+.010877], versus peak mass −.002111 [−.009180,+.004959]. 13 gains and 12 losses, gross +.002923 and −.003916. Same-formula within-source debit improved .087983 to .086471, cross-source debit rose .047640 to .050061. A fixed multiset of source scores still permits a changed debit when the correct key changes its rank within that source. For the 247 fully eligible owners the unweighted change was −.003262. Within NP, masked +.014018 and member −.005051. Enveda-180 masked +.000774 and member zero. These are descriptive subgroups.

With the last-layer leave-library-out packet the baseline was .778125 and strict joint changed −.000289 [−.004764,+.004187]. With signed explicit priors cleared it was .565778 and joint changed −.000334 [−.004479,+.003811]. Peak mass on the latter changed +.018122 [+.003805,+.032439], 17 rank-one recoveries and no losses, all-slot +.026470 [+.010517,+.042423]. That represents recovery under a damaged baseline. Prior clearing does not undo upstream candidate selection. No measured advantage over ordinary Direct or peak mass here.
