---
date: 2026-11-11
line: legacy
arm: reach-m2-full-read
status: legacy
result: M2 full (1,146 C3 queries): rate-ordered reach@300 pub absent .55, e180 absent .45, np .78 via library analog seeds; on e180-like truths generation newly reaches .34, np/pub loss is rank; reach .86 at Tanimoto >.8 vs .28 at <=.5
topics: generation, c3-absent-truth
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10532 at b2b89c7b
---
### Reach M2: full read (2026-11-11; agent e2s-reach; table `data/tmp/reach_20261111/m2_read.txt`, script `scripts/m2_read.py`)

1,146 eval C3 queries, 50 retrieved seeds, products at the truth's formula (given, not inferred), budget counted in
products in no database. Supersedes the partial entry above.
1. Reach, pool+analog seeds, served / robin / rate-ordered. B=25: pub absent (n 137) .26/.31/.45; e180 absent
   (353) .22/.19/.29; np (96) .42/.54/.70; pub in-pool (448) .33/.39/.64; e180 in-pool (111) .48/.29/.62. B=300:
   pub absent .50/.50/.55; e180 absent .45/.45/.45; np .74/.75/.78; pub in-pool .59/.66/.71. Any budget: pub
   absent .56, e180 absent .51, np .80; 1,000 adds .01-.05 over 300, 3,000 .01-.02 over 1,000.
2. Rate-ordered reach by seed source at 25/50/100/300. e180 absent: analog .32/.35/.38/.44; pool .11/.13/.16/.19;
   NP-member pool seeds .05/.05/.06/.07. pub absent: analog .40/.43/.43/.43; pool .21/.23/.25/.29. np: analog .68
   flat; pool .37/.41/.44/.51. Place of a made truth under the rate order, median/q75/q90: np 1/4/33, pub absent
   2/14/81, e180 absent 19/105/414.
3. Products already in a database: .01-.03 in every cell (predicted .15-.30).
4. W1's lists (all C3): truth listed e180 .24, np .99, pub .77. Rate-ordered reach at 300 / already in W1's list /
   new: e180 .52/.19/.34; pub .67/.55/.13; np .78/.77/.01. Reached truths that W1 lists: .90-.99 within W1's 25,
   mean RR e180 .72, np .51, pub .47; listed truths the exchange does not reach: RR np .24, pub .27.
5. Reach by the truth's nearest library structure (Tanimoto; pool+analog at 300): <= .5 (n 91) .28; .5-.6 (180)
   .31; .6-.7 (264) .56; .7-.8 (306) .72; > .8 (305) .86. np+pub reweighted to temporal nearest-neighbour
   quantiles: .51-.61 at 300; with oracle NP seeds the reweighted truths are made for .68-.74 against .46 for real
   post-2017 targets (M1), so a deleted known compound is easier than a novel one at equal similarity.
Predictions at 300: pub absent .40 (got .55), e180 absent .40 (.45), np .60 (.78), novelty-matched .25-.30
(.51-.61), database share .15-.30 (.01-.03). Rate prior at 300 predicted +.08, got +.01 (+.03 at 25) in M1.
Reading (e2s-reach; lead agrees with the scope stated): reach comes through library analog seeds, not NP seeds;
at a fixed formula a seed yields few products, so 300 is within .05 of all that one exchange of these seeds makes
and further reach needs other seeds or a second kind of move. On e180-like truths the gap to W1 is generation
(.34 of queries newly reachable); on np/pub-like truths the truth is already listed and the loss is its rank.
Estimate for a novel natural product from retrieved seeds, scaled by the M1 ratio (reasoned, not measured):
.35-.40 within 300, .27-.30 within 25; M4 (188 post-2017 NPs with spectra, rolled-back world) measures it.
Not covered: formula uncertainty at serving (products are generated per formula hypothesis); reach is not rank.

