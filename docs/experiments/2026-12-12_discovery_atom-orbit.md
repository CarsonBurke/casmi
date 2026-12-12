---
date: 2026-12-12
line: discovery
arm: atom-orbit
status: completed
result: "41654/59/65 synthetic held .67076 → .82246 but W1 −.02482, NP500 −.03513 and history −.01286 at .25."
topics: inverse, neural-ranker, forward-model, training-recipe
code: scripts/discovery/atom_orbit.py
scratch: data/tmp/discovery_atom_orbit_20261212/
---

## 2026-12-12: atom-orbit (discovery)

Search atom twins, site swaps, reversible positional and spectrum swap found [41631](2026-12-12_discovery_atom-twins.md) provisional siblings for 61,128 training owners before ruling out an editing shortcut. [41589](2026-12-12_discovery_atom-triad.md) K3 .86780 internal, weak transfer, [41581](2026-12-12_discovery_atom-reciprocal.md) nearly saturated random measured isomer test. Test the K3 reader on interchangeable sites with the same atom features, composition and bond inventory, on slates selected independently of which endpoint was measured wherever feasible. No roster lookups, no historical supervision. Chemical popularity can still provide a useful prior. Measure three placebo conditions at identical graph inventory to separate it from assigned physical evidence.

Use released training members only. On eligible internal 4008 held subset, first measure 41589 intact, pure graph, global, same model against a foreign acquisition, erase physical support, and rotate embedded ion to assignment links, 47 positions within view. Foreign control permutes entire spectra cyclically after sorting by measured precursor and polarity, excluding self. Score identical slates, preserve original expected tie rule, eight views. Foreign controls do not represent matched replicate spectra. No historical labels, no held data in model construction. Report graph and foreign effects on top-one rate and RR, strata by alternative count. Recheck after training. Predict prior-only .75, old joint .80, adapted .88 and measurement beyond graph >.03 RR. Require foreign attenuation. Primary deployment .25 update against v13 on each of W1, H1, NP500 and respective validation prices on the two raw database slates. Predict +.003 W1, +.008 H1, +.002 NP500, +.002 history and +.003 prospective. No promotion by internal test alone.

Initialize strictly from the selected 41589 model, 16 additional epochs, AdamW peak .00012, 4% warmup, cosine taper, held NLL selection, 64 owners per update. Same head weights, fine decoding and pairing, no retrieval prior. Keep relative posterior in both learning and deployment, report alternate unpriced endpoint as well. Include conditions of zero signal, native chemistry only, and marginal assignment controls. Device and memory estimates after census and graph release. CPU fixtures 3G 2 CPUs 35s .003 CPU-h 1 GiB RSS vs .55 imports.

### 2026-12-12 · 41636 and signed adapter

Mutual closure 48,641 train and 3,134 held. 41640 two metrics and no-self controls pass, .42 GB anon. PIN 8ac2b297bfd48865147ed74d5601e8f0c43f46567b75554a25fbbc1e4eee3be6. Four actual physical grades, no claims that disabling physical lookup silences neural evidence. Assay before/after scripts.discovery.atom_orbit_assay on 3,134 × 8 views × 8 slots, 4 calls per view. 4G 9 GiB device 2 CPUs 48s per job ~16 GPU-s .005 CPU-h 2.6 GiB RSS vs 5s loading and 1.5 GiB anon. Profile 96 updates and high lengths, 5G 2 CPUs 14 GiB device 49s expect 14 GPU-s .005 CPU-h 2.7 GiB RSS vs 5s upload 1.5 GiB anon. 

### 2026-12-12 · 41649/51 diagnostics

41649 before fitting 3,134 held .67076 joint/.52948 graph/.53874 foreign/.60189 no explicit physics/.64420 rotation. 18.35 CPU-s 1.62 GiB anon. 41651 97 updates 11.40s 10.74 CPU-s 2.72 RSS 1.94 anon 4.89 reserved. Warm lengths 24/32 5.77/6.37 ms, 501/248 batches out of 761. 41650 found at least one member with different class selection after layout randomization despite passing original symmetry. Use first fit on this signed pin as diagnostic only and qualify the interpretation after symmetry audit. 12,176 steps 16 epochs predict 104 GPU-s .030 CPU-h ~2.8 GiB RSS vs 74s measured training, ~19s validation and 5s setup, 1.95 anon. 4G host 8 GiB device 2 CPUs 156s with potential overlapping pricing. Issue 41591 K3 inference reference, 5G 9 GiB device 2 CPUs 51s ~17 GPU-s .006 CPU-h 3 GiB RSS vs 6s setup and 2.1 anon. 5G 2 CPUs 51s .005 CPU-h 2.6 GiB RSS vs 10s ~1 anon grade.

### 2026-12-12 · 41654/60 and qualification plan

5 of 16 selected, 912f96512e04e33b0d79dc20bacbd25bf252b6f1d12a19102d835d3cf2dab9d2. Whole test .82246 joint .75852 graph .71033 foreign first .68730/.58551/.52138. 41655 conservative re-selection ambiguity covers 34 train and 3 held. Thus dropping all affected held owners shifts a [0,1] mean by at most 3/3134 = .0009573, and any paired difference by at most .001915. This bound does not address training contamination. Prior grade fixed. 

Records same-formula swap, isomer-exchange and [41581](2026-12-12_discovery_atom-reciprocal.md) motivate a stricter falsifier. On held owners excluding all 3 flagged slates, group same true formula, charge, adduct and exact CE vector, select one common scan per owner via maximal distinct-owner overlap then code ordering, omit singletons after selection. Synchronously rotate matched scans. Randomize all slot positions blind by a different cyclic shift by owner, including padding. Use the same one-scan addressing as the training crop, all eight views. Report both readers on true and swapped scans, measured margin over strongest rival and paired RR delta with family or formula connected intervals. Graph-only must be invariant. Acquisition and other context can still differ. Predict >300 owners eligible and +.03 RR adapted, +.05 original over matched new spectra. Unit 3G 2 CPUs 31s .003 CPU-h ~1 GiB RSS vs .55 imports. GPU 5G 10 GiB device 2 CPUs 51s ~16 GPU-s .005 CPU-h 2.9 GiB RSS vs 5s loading, ~2 GiB anon. 

### 2026-12-12 · Issued measurements

104.34s fit. Graph alone .52948 → .75852. True minus foreign .13202 → .11214 on original unmatched swap.

**orbit** at .25. Paired 95% intervals on exposed slates. Last pair counts lost/restored first.

- history -0.012856 [-0.022990, -0.002301] 26/13
- prospective -0.000687 [-0.006789, +0.005384] 28/29
- w1 -0.024820 [-0.036768, -0.015226] 34/8
- h1 -0.005409 [-0.020501, +0.008179] 2/1
- np500 -0.035125 [-0.050557, -0.021293] 26/3

fit 101.22 CPU-s 2.69 GiB RSS 1.93 anon 4.89 device reserved.
issue 11.80 CPU-s 2.78 GiB RSS 2.02 anon 2.25 device reserved.
grade 10.25 CPU-s 2.49 GiB RSS 0.98 anon.


### 2026-12-12 · 41679 / 41680 matched single-scan control

[Matched assay](../../scripts/discovery/atom_orbit_matched.py), [tests](../../tests/test_atom_orbit_matched.py), [signed result](../../data/tmp/discovery_atom_orbit_20261212/matched.json) and [score tape](../../data/tmp/discovery_atom_orbit_20261212/matched.npz). Exclude all three ambiguity flags. Of 3,131 held menus, 1,132 match across 420 true formulas and 431 formula × charge × adduct × exact CE groups, with 779 distinct families. Two missing CE scans matched each other. 157 directed swaps stay inside a family. Per owner choose maximal distinct-owner overlap, then setting code and earliest scan, then remove singleton settings. Rotate complete scans cyclically in owner order within each group. Verify every addressed ion has the required scan, all eight views. Rotate all candidate slots including padding independently by owner and invert before tie-aware grading. No change in graph-only scores, bitwise. Report true minus swapped with pointwise 95% percentile intervals across 4,096 paired bootstrap draws of 196 connected components linking either family or formula.

| Reader | Correct / swapped RR | Paired RR | Correct / swapped first | Correct / swapped strongest-rival margin |
| --- | ---: | ---: | ---: | ---: |
| 41589 graph | .53806 / .53806 | 0 | .26148 / .26148 | −.09966 / −.09966 |
| 41589 joint | .68647 / .56800 | +.11847 [.09700,.13891] | .46820 / .31184 | 1.10951 / −.77665 |
| 41654 graph | .75841 / .75841 | 0 | .57641 / .57641 | .61979 / .61979 |
| 41654 joint | .81987 / .72246 | +.09741 [.08465,.12328] | .67756 / .52827 | 3.20803 / .64194 |

Adaptation changes the correct-scan advantage by −.02106 RR [−.03827,+.01053] and −.00707 first [−.03499,+.04879]. The advantage in raw margin increases by .67993 [.49818,.84860], susceptible to logit rescaling. Removing the largest 521-owner component leaves +.11706 and +.10530 RR on 611 owners. Both readers respond to the correct acquisition. The large adaptation gain persists on swapped scans and graph-only inputs. This control does not demonstrate improved spectral ranking through adaptation. One-scan addressing retains finite-grid density from the original owner scan count. Acquisition factors beyond matching, including precursor error, can differ. Cyclic shifts preserve within-slate order, including the padding gap. Internal validation was used for checkpoint selection. 41679 three tests passed, .48 GiB anonymous. 41680 11.86 CPU-s, 2.44 GiB RSS, 1.66 anonymous, 3.43 reserved GPU.
