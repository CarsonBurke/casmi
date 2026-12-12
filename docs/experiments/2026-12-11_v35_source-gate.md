---
date: 2026-12-11
line: v35
arm: source-gate
status: planned
result: unknown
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
