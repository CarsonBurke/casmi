---
date: 2026-11-21
line: omni-full
arm: empirical-identifiability-bound-on-measured
status: legacy
result: pre-registration only: model-free oracle identifiability bound on measured isomers (S2, memo) plus a combinatorial-fragment scorer on S1; predicts oracle gap <= +.10 (A), omni gap >= +.15; results in the red-team corrections record
topics: omni, np-chemistry, inverse
parent: 2026-11-20: omni-full, an omni-centred readout in place of stage 2 (agent omni-full; branch omni-full off omni2 775258a; code `scripts/omni/readout.py`, `scripts/omni/interactions.py`, `casmi.omni.evaluate` channels and `build --all-formulas`; scratch `data/tmp/omnifull_20261120/`)
moved_from: ABLATIONS.md line 26916 at b2b89c7b
---
### 2026-11-21 · omni-full: empirical identifiability bound on measured isomers, and a combinatorial-fragment family on S1 · pre-registration

The lead approved (i) an identifiability bound and (ii) a second model family, both CPU. The lead's framing used my preliminary memo gap of +.35. The red team moved that to +.24 on unit-trained members (ec1fea2), and the reading is mixed. The cross-model read (0d7ed1c) shows the three forward models share the NP gap and the failing molecules (Jaccard .62-.71). Only about 1% of S1's slice rivals have spectra of their own, so the empirical bound uses S2 and memo, whose kgroups lists include the group's co-members: same-formula corpus molecules with measured spectra.

**(i) Empirical bound, model-free** (`data/tmp/omnifull_20261120/ebound.py`). Population: S2 (4,920) and memo (1,000) members outside e180. Chemistry bins as before: synthetic NP-likeness < -0.5, NP-like > 1. A member's oracle list is its truth plus its group's co-members (kind "truth" rows of the read other than its own).
- Each of the member's read spectra x is a query. The truth's references are its other spectra with x's adduct; each co-member's references are its spectra with that adduct. Similarity is `casmi.spectral.entropy_similarity` at 0.01 Da, with peaks above precursor - 1.6 dropped.
- A candidate scores the max similarity over its references. A co-member without a same-adduct reference leaves that query's list (coverage reported). A query needs a truth reference and at least one rival.
- Oracle RR with expected ties, averaged over the member's queries. Variant A uses all references. Variant B, cross-library, keeps only references from libraries other than x's, which removes the truth's same-instrument-series advantage.
- Comparator: omni-kin2's own RR for the member against the same co-members (its S2/memo u read).
- Reads:
  - oracle RR, synthetic and NP-like, and the gap;
  - omni's gap on the same lists;
  - the confusable share: NP truths for which some rival's reference matches x at least as well as the truth's own;
  - P(oracle confused | omni fails) against P(oracle confused | omni succeeds) among NP-like members.
- **Rival types**, per truth/co-member pair, by RDKit:
  - stereo-collapsed: 0 by construction, since the metric key is stereo-free; the script asserts it;
  - sugar position: both contain a pyranose or furanose ring, with the same bare ring-system multiset and the same RDKit fr_ functional-group vector;
  - acyl position: not a sugar pair, both esters, same ring systems and fr_ vector;
  - other positional: same ring systems and fr_ vector;
  - same generic Murcko scaffold otherwise;
  - different scaffold.

  Per type × chemistry: pairs, omni's pair-beat rate, the oracle's pair-confusion rate, and the type's share of the gap.
- **Predictions:**
  - Oracle A: synthetic ≥ .85, NP-like ≥ .75, gap ≤ +.10.
  - Oracle B lower: synthetic about .75, NP-like about .60, gap ≤ +.15.
  - omni's gap on these co-member lists ≥ +.15.
  - NP-like pairs are positional more often than synthetic pairs, and sugar or acyl position is the most confusable type for both the oracle and omni.
- **Reading rule:**
  - Identifiability: oracle B's gap is at least two-thirds of omni's on the same lists, and omni's NP-like failures concentrate where the oracle is confused (at least 2× the rate among omni's successes).
  - Model-side: oracle B's gap is at most a third of omni's, and oracle B's NP-like RR is ≥ .70 while omni's is < .50. The spectra separate these isomers and omni does not.
  - Anything between reads mixed. S2 and memo carry lineage exposure, so the omni comparator is not a never-trained read. The oracle is model-free either way.

**(ii) Combinatorial-fragment family on S1** (`data/tmp/omnifull_20261120/cfrag.py`). A MAGMa-type scorer with no learning and no shared lineage.
- Candidate fragments: every connected substructure reachable with ≤ 3 bond cuts (`casmi.fragments.fragment`, max_k 3).
- A peak is explained if a fragment's neutral mass plus h hydrogens (h in -2..+2) plus the ion delta lies within 10 ppm (0.005 Da floor). The ion delta is the proton for [M+H]+ and minus the proton for [M-H]-; other adducts are skipped.
- Peaks: the top 50 by intensity, at least 1% of base, below precursor - 1.6.
- Score: the sum over explained peaks of sqrt(intensity) × (1, .5, .25) for (1, 2, 3) cuts, using each peak's best fragment, divided by the total sqrt intensity. Averaged over the query's own spectra. All weights are fixed before seeing data.
- Lists: S1 non-e180 synthetic and NP-like queries, truth plus "all" rivals, as in xmodel.
- Reads:
  - the xmodel reads: RR, gap with interval, gap against rivals < .5, unrelated and close beat rates;
  - Jaccard with omni's failing NP-like set;
  - the fragment-indistinguishable share: rivals whose explained-peak set equals the truth's.
- **Predictions:**
  - Overall RR well below omni's (about .25-.40).
  - Gap +.05, within [-.05, +.15]: smaller than omni's.
  - More ties for NP-like queries.
  - Jaccard with omni ≥ .30.
  - If cfrag's gap is ≥ +.15, NP-like isomers are hard for a mechanistically different family too, which supports identifiability.

**Price.**
- (i): about 6k members × 5 spectra × about 25 reference spectra ≈ 750k numba similarity calls. Minutes, under 2 GB.
- (ii): about 26k molecules fragmented at k ≤ 3, 4 workers, about 10-20 minutes, under 4 GB.
- agents.slice, niceness 0. GPU: none.

