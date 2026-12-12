---
date: 2026-12-11
line: discovery
arm: traversal-audit
status: completed
result: "37830. Exact V5 composition adds 550 pairs on 15 owners, member RR −.0000184, masked unchanged. Original spelling equality identifies the source on 99.33% of rivals, masked role .991 balanced accuracy only among known answers."
topics: writer, generation, likelihood-q, shortcut-leakage, eval-protocol
code: scripts/discovery/traversal_audit.py
---

## 2026-12-11 · Independent red team of 37818 and 37820

Records search for 37818, 37820, canonical spelling and issued keys located the [producer](2026-12-11_discovery_canonical.md), [judge](2026-12-11_discovery_canonical-grade.md), [graph release](2026-12-11_discovery_canonical-spelling.md), [density projection](2026-12-11_discovery_density-input.md) and [36962](2026-12-11_v34_slate-drawings.md). No previous traversal audit located. The judge reported 218/218 masked and 10/561 member answers had identical original and canonical token strings on 839 owners. Does that reflect an axis bug? Is the matched-composition diagnostic actually matched to the scoring formula?

Static review found two formula conventions. The [prior features](../../scripts/v34/slate_prior_inputs.py) isolate each empty string, while V5 repairs 19 formula omissions by cached neutral graph composition. 36962 measured 530 extra pairs on 14 owners before spelling cuts. Verify the canonical N same-formula diagnostic only. First reproduce the published same-formula means against the prior group IDs. Then group the same readable slots by [37736](../../scripts/discovery/density_collisions.py) exact 16-element composition, retaining owner and canonical key, proposals, score, support, answer and exposure cuts. Count newly admitted rivals and harmed answers. Unsupported and absent answers remain zero. Predict at most 14 affected owners, no gains and less than .005 absolute change in either member or masked mean. This is an implementation correction on an already seen panel. No fitting, model call, policy, leaderboard interpretation, reissue or reserve access.

Independently compare the signed spelling-change indicators to token equality and support. Audit the changed-versus-unchanged bit in answer and decoy cells, split by the source of the selected literal. Catalogue precedence over external aliases in the separate route diagnostic can give different counts. Expect the canonical equality bit to predict masked status among supported answers with balanced accuracy above .98, much weaker separation on nonanswers, and strong dependence on catalogue versus generated literal provenance. This is a provenance probe using known labels, never a reader feature.

Synthetic fixtures will challenge a hidden H mismatch, a missing formula singleton, equal-length traversal swaps, slate isolation and whole-family embargo. CPU only via cpujob. Fixtures 2 CPUs 3G 31s, .45 CPU-s and .16 GiB minimum for imports, expect 1–6 CPU-s (.0017 CPU-h upper) and .55 GiB RSS. One grade-only diagnostic with authenticated development arrays and published aggregate 37820, 2 CPUs 3G 33s. Minimum .35 CPU-s and .23 GiB for imports and projected hashes. Estimate .6–4 CPU-s (.0012 CPU-h upper) and .65 GiB RSS. Print aggregate counts and statistics only. No new persistent arrays.

### 2026-12-11 · 37828 and 37830

**The composition diagnostic used a different equivalence relation than the model.** [The judge](../../scripts/discovery/canonical_grade.py) passes `tags.formula` from [uniform_grade.routes](../../scripts/discovery/uniform_grade.py) to `density_grade.formula_mask`. [slate_prior_inputs.search_terms](../../scripts/v34/slate_prior_inputs.py) takes the selected search formula, otherwise the writer formula. [slate_inputs.formula_groups](../../scripts/v34/slate_inputs.py) uses literal strings and gives each blank a distinct category. [density_inputs._encode](../../scripts/discovery/density_inputs.py) instead fills blank formulas from the cached drawing, parses counts and ignores trailing charge for this vector. [density._groups](../../scripts/discovery/density.py) uses the opaque owner and 16-element vector. Isolating a blank answer can make it rank first by construction in this diagnostic. The all-rival path bypasses this grouping.

37830 verified owner order, slot keys, channels and the four original 37707 array digests after expanding the 37736 projection. All three signed token tables matched EOS-inclusive, BOS-exclusive teacher lengths on exactly the published 34,452 common positions. Both change flags matched byte-for-byte comparisons of the serialized slots. No exposure, support or label filters changed. Replacing literal IDs with exact decoder composition added 550 pairs on the 839 and the same 550 on 845. None were lost. Twelve member and three masked owners had at least one new pair. Nine member and three masked owners had an additional answer rival. The predicted upper bound of 14 owners was too low. [36962](2026-12-11_v34_slate-drawings.md) measured 530 pairs on 14 owners with blanks filled and other strings unchanged, an intervention narrower than regrouping supported slots by parsed composition. The two totals cannot be differenced to identify the exact number of alternative spellings.

| Canonical N on 839 | Owners | Added pairs | New answer rivals | Prior groups | Decoder groups | Worsened |
|---|---:|---:|---:|---:|---:|---:|
| Member | 604 | 462 | 13 | .4240643171 | .4240459212 | 1 |
| Masked | 235 | 88 | 3 | .6488447293 | .6488447293 | 0 |

On 845, members .4223697484 → .4223514434, masked .6429387415 unchanged. There were no rank improvements. Changes met the .005 forecast. This limited [correction](2026-12-11_discovery_canonical-grade.md) leaves the headline, signed judge, model fits, controls and all-candidate metrics intact.

**Why the original equality flag is a dangerous shortcut.** 37830 used `prior.generated` for the actual selected literal. [choice_inputs.inputs](../../scripts/discovery/choice_inputs.py) takes the highest-scored search representative, breaking score ties by raw key. [density_inputs._representatives](../../scripts/discovery/density_inputs.py) gives this literal precedence over writer output. On shared keys that can differ from an origin definition that marks any retrieved alias as catalogue. [36962](2026-12-11_v34_slate-drawings.md) found 68 drawing differences on the same element skeleton among 3,105 shared offers.

| Supported slots on 839, original = canonical | Catalogue | Generated | Total |
|---|---:|---:|---:|
| Member answer | 8/559 | 2/2 | 10/561 |
| Masked answer | 0/0 | 218/218 | 218/218 |
| Member rival | 179/10,456 | 13,537/13,554 | 13,716/24,010 |
| Masked rival | 27/3,701 | 5,714/5,716 | 5,741/9,417 |

Treating equality as a vote for generated recovers 99.33% of rival origins. Treating it as a vote for masked gives .99109 balanced accuracy on known answers and only .51919 on rivals. Applying the source-specific rival frequencies inside each role to the corresponding answer counts predicts 11.57 unchanged member answers and 217.92 unchanged masked answers. This accounts for almost the entire asymmetry descriptively, without any label entering the issuer. The source mix is selected. No masked catalogue answers and two generated member answers cannot identify a separate role effect among answers. Never provide raw-equals-canonical or a role inferred from the correct slot to a pricing model. The canonical intervention changes traversal, while historical proposals, selected drawings and earlier source-dependent scores remain.

**Adversarial checks.** 37828 passed six [fixtures](../../tests/test_discovery_traversal_audit.py) in .39 s. They include a hidden hydrogen mismatch and a false singleton winner, a changed slot among equal lengths that would pass signed-summary consistency checks if a producer generated stale metadata, direct validation of opaque owner and formula addresses after batching, and poisoning a held library, its relative in a second library and inactive labels. Training coefficients on the held library stayed identical when all three were poisoned. A four-row construction also shows the centered asinh columns for P and N−P cannot span those for N even at fixed length. The spelling flags and truth-based diagnostic masks are computed separately from the standalone and fitted scores. A successful partition test certifies this local fit only. It cannot rule out upstream exposure, candidate selection or donor effects in the archived menus.

[Audit](../../scripts/discovery/traversal_audit.py) SHA-256 `7d4606588d17ee763bfa1786536f699c28afa531a3f4feba107ccd8d2fb74058`. 37830 used .515 process CPU-s (.000143 CPU-h), .376 GiB peak process RSS and .171 GiB sampled scope anonymous. 37828's .01 GiB short-job sample missed interpreter peak. Ruff checks passed. No new data product or changes to any signed artifact.
