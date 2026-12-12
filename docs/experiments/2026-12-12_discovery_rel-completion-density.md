---
date: 2026-12-12
line: discovery
arm: rel-completion-density
status: running
result: unknown
topics: inverse, generation, writer, dev-panels
code: src/casmi/inverse/completion_density.py, scripts/discovery/rel_completion_density*.py
scratch: data/tmp/discovery_rel_completion_density_20261212/
---

## 2026-12-12 · Are the best synthesized rivals composed of plausible neighboring sites?

Search for independent re-pairing found no record. The [earlier attachment audit](2026-12-11_discovery_attachment-rank.md) found very strong site preference even from chemistry alone. [38553](2026-12-12_discovery_rel-completion.md) gave us a matched explicit challenge. A real root and learned spectrum signal can recover exact missing molecules, yet 13.84 summed RR is lost among 252 shared answers versus 1.08 gained on 27 new answers. [38465](2026-12-12_discovery_prefix-coverage.md) bounded a pure order-preserving merge. The [splice-density idea](../ideas/splice-density.md) changes the individual key score using properties of bonds inside the proposed molecule.

**Distribution.** Use the physically approved [38376](2026-12-12_discovery_counterjoin.md) inventory of 196,004 distinct balanced cuts in 69,094 of 70,902 FIT owners. The count for one cut is the reciprocal of the number of cuts in its owner. Use both orientations equally. For each contact define its two context levels. The coarse level contains element, hydrogens, charge, occupied heavy degree, and presence of an aromatic bond. The rich level appends the sorted multiset of its internal neighbor bond types and neighbor coarse labels. Ignore identities of owners, labels in the receiver, support of whole molecules in the catalogue, corpus/library identity and public performance.

Let C(a,b) be the joint weight in real cuts and I(a,b)=C(a)C(b)/N the corresponding independent weight. Smooth R=(C+0.5)/(I+0.5/R_parent) with parent one on coarse and parent the coarse ratio on rich pairs. Unseen endpoints inherit their parent. This is the posterior mean of a Poisson intensity multiplier with a Gamma prior of shape .5 and mean R_parent. For each generated graph use the harmonic mean of all balanced bond ratios as the estimated real-versus-random multiplier. The derivation assumes one exchange with a uniformly chosen latent site and independent endpoints. The actual proposal law is spectrum-selected, further constrained by formula, and permits multiple bridge changes. This surrogate is tested as is. The simple arithmetic mean, which lets unrelated strong contacts dominate, and no correction are controls. Evaluate both original and conditioned 38553 menus with identical graph reach and checkpoint. Issue every correction before reading answer keys. Deduplicate against the catalogue using 38424's exact-drawing rule. Preserve total log-sum-exp on the fresh generated list so raw source mass cannot explain a difference. Also evaluate separately normalized .15 and 446/18,038 prior allocations. No changes to the DB score, no fitting on receivers.

**Forecast.** At raw union on conditioned menus expect missing RR +.020 to .145 and indexed +.005, with +.008 missing RR vs arithmetic. A positive signal on novel answers would motivate a richer learned adjustment using on-policy chemistry. Primary contrasts harmonic versus unchanged and versus arithmetic on both fixed menus and four RR mixtures (indexed, missing, observed, .15), joint 4,096 paired family draws for all 16 raw contrasts. Report all fixed-presence rates and generated-only as diagnostics. Previous runs on these development owners informed this comparison. No reserve and no leaderboard interpretation.

**Resources.** CPU only. Unit tests 1 CPU 3G 34s, ~.002 CPU-h and .9 GiB RSS vs .46 GiB imports and 2s minimum. Score 1,943,291 distinct physical records once under cpujob 4 CPU 5G 86s, .025 CPU-h, ~2.1 GiB process RSS and 1.0 GiB anonymous vs .006 CPU-h and .64 GiB for graph cache checks and per-bridge decisions. Cost profile on 65,536 real nonempty rows 2 CPU 4G 45s, .004 CPU-h, 1.1 GiB RSS vs .001 CPU-h and .6 GiB for authenticated inputs. Grade from the signed scores 2 CPU 5G 60s ~.005 CPU-h and 2.3 GiB RSS vs 6s .0017 CPU-h and .65 GiB anonymous matching 38553.
