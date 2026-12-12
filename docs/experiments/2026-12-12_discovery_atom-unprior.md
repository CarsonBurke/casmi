---
date: 2026-12-12
line: discovery
arm: atom-unprior
status: completed
result: 41577 Council .25 J−G ΔRR −.00326 W1, −.00884 H1, −.01099 NP500 vs +.01161 prospective DB. Matched J−I wins .669/.723/.664 vs v13 .939/.776/.941.
topics: architecture, inverse, neural-ranker
code: scripts/discovery/atom_unprior.py
scratch: data/tmp/discovery_atom_unprior_20261212/
---

## 2026-12-12: atom-unprior (discovery)

41502 and 41535 internal gains contrast with 41550, 41557/58 and 41524 exposed v13 failures. Test whether direct additive graph prior explains these losses, using only previously issued Council and Contest scores. Expect subtracting graph to raise standalone W1/H1/NP500 prefix RR, but insufficient evidence for consistent additive gains over v13. Alternative is that the learned compatibility and competition heads also carry offer priors. See [idea](../ideas/atom-unprior.md).

Read cumulative graph G, global I and joint J. Compare G, I, J, I−G, J−G and J−I with and without incumbent (.25 extra). Contest has already removed the external price from each channel in 41548, so never remove it again. Posterior competition still depends on those inputs. No counterfactual retraining claim. Protect slots past 15, report exact full-menu standalone for Council too. Use 15-way refreshed Council prices on W1/H1/NP500 and full-context Council projected onto 15 on history/prospective (DB control). Match formula and binary member vs nonmember/written origin on literal panels, formula on DB. Compute matched truth-vs-rival win fractions with half ties, equal weight per eligible owner, paired family CIs against chance and incumbent. Also restrict permutations to matching slots. All-owner RR@25 and directional paired family bootstrap intervals (8192 draws, .85/.15 history weights as 41550). Exposed diagnostic only. No protected, LB or refits.

Estimate .009 CPU-h, 3 GiB process RSS, 1.6 GiB anonymous, 0 GPU-s. Floor one read of signed axes (~1M drawings), shared labels and grouped counts for family resampling, ~.004 CPU-h, 1 GiB anonymous plus mapped stores from 41550. Avoid rescoring or reloading controls.

## 2026-12-12: 41577 exposed comparison

Signed grade `data/tmp/discovery_atom_unprior_20261212/grade.json` SHA256
`20e402d63a3d7fce2eb44f363b71039e12ebebf5d6ecc047f590c1b285d3465a`.
12.83 process CPU-s, 2.56 GiB peak RSS, .99 GiB peak anonymous. 41582 two fixtures pass.
Red team found no subtraction or slot mismatch. All numbers below reuse exposed development panels.
W1 has historical reweighting, H1 and NP500 equal owner weights, and the DB anchor is D.scalar.
The first two rows share spectra with other diagnostics. No pooled inference.

All-owner RR@25 changes for .25 times each residual on 15 leaders. Brackets give paired
pointwise 95% family intervals. Final column keeps formula × origin rank slots fixed.

|panel|model|anchor|J|J−G [95%]|J−I [95%]|matched J−I|
|---|---|---:|---:|---:|---:|---:|
|history DB|Council|.5738|+.0013|+.0013 [−.0054,+.0078]|+.0021 [−.0036,+.0077]|+.0022|
|history DB|Contest|.5738|−.0035|−.0030 [−.0086,+.0032]|−.0013 [−.0064,+.0044]|−.0004|
|prospective DB|Council|.7629|+.0113|+.0116 [+.0054,+.0178]|+.0092 [+.0041,+.0146]|+.0084|
|prospective DB|Contest|.7629|+.0038|+.0058 [+.0014,+.0103]|+.0026 [−.0008,+.0061]|+.0020|
|W1|Council|.7805|−.0063|−.0033 [−.0082,+.0015]|+.0004 [−.0043,+.0042]|+.0009|
|W1|Contest|.7805|−.0011|−.0020 [−.0067,+.0019]|+.0007 [−.0028,+.0035]|+.0003|
|H1|Council|.5544|−.0083|−.0088 [−.0200,+.0006]|−.0059 [−.0172,+.0044]|+.0011|
|H1|Contest|.5544|−.0085|−.0086 [−.0192,+.0001]|−.0049 [−.0127,+.0014]|−.0000|
|NP500|Council|.8348|−.0096|−.0110 [−.0196,−.0029]|−.0042 [−.0113,+.0022]|−.0004|
|NP500|Contest|.8348|−.0119|−.0095 [−.0169,−.0034]|−.0045 [−.0103,+.0006]|−.0011|

Within this panel's RR contrasts, Council prospective DB J−G simultaneous interval
[+.0024,+.0208]. Both NP500 J−G simultaneous intervals cross zero. Council W1 J−I
improves on J by +.00670 [+.00080,+.01195] pointwise. The same contrast is +.00739
[+.00276,+.01300] for Contest NP500. Neither beats v13 clearly. Tightening scope alone
limits loss, but also limits the number and size of possible corrections.

Standalone rankings in J / J−G / J−I order. The 15-way ranking inherits incumbent selection,
retains all later slots, and therefore carries a large prior advantage over full standalone.

|panel|Council all|Council 15|Contest 15|
|---|---|---|---|
|history DB|.358 / .367 / .350|.413 / .424 / .400|.366 / .370 / .348|
|prospective DB|.632 / .634 / .616|.652 / .653 / .637|.570 / .575 / .548|
|W1|.118 / .113 / .089|.305 / .303 / .286|.240 / .246 / .229|
|H1|.046 / .034 / .063|.252 / .240 / .282|.213 / .207 / .211|
|NP500|.052 / .048 / .045|.261 / .261 / .266|.208 / .204 / .213|

Matched pair win rates by eligible owner, unweighted even on history. Exact equal logits get
half credit here, while full DB RR uses metric tolerance. Within each owner the truth is
compared against every other leader in its formula and origin group. In G / J−G / J−I order.

|panel|eligible owners / pairs|anchor|Council|Contest|
|---|---:|---:|---|---|
|history DB|504 / 6300|.922|.550 / .821 / .809|.529 / .796 / .766|
|prospective DB|1210 / 15611|.968|.632 / .917 / .911|.539 / .878 / .861|
|W1|635 / 4403|.939|.530 / .671 / .669|.497 / .597 / .591|
|H1|103 / 490|.776|.607 / .672 / .723|.529 / .630 / .659|
|NP500|372 / 1703|.941|.484 / .666 / .664|.498 / .571 / .576|

Council J−I wins [.647,.694] W1, [.647,.794] H1 and [.630,.699] NP500. Even the
matching restriction leaves a large gap to v13 on W1 and NP500. Direct graph bias cannot
explain this. The competition read still sees a posterior formed using the graph price and,
for Contest, the incoming price. Graph properties also enter every site and compatibility
term. This decomposition shows discrimination beyond G, without identifying its causal
dependence on spectra. Internal conditional retention, offer construction, and panel shift
all differ from v13. Comparing internal RR with unconditional external RR conflates them.

Next test a conditional spectral likelihood ratio trained on hard, independently generated
v13-like offers. Pair two measured isomers A/B across spectra a/b and train the contrast
s(a,A)+s(b,B)−s(a,B)−s(b,A), cancelling any additive molecule or query term. For sparse
pairs, use balanced randomized alternatives matched by formula, origin and held retriever
gap. Keep the offer prior frozen, train corrections on cross-fitted errors and preserve source
mass. Evaluate correct-versus-swapped spectra, rescued versus spoiled firsts and paired
within-origin gains before changing any launcher.
