# CFM-ID 4.0: More Accurate ESI MS/MS Spectral Prediction and Compound Identification

| | |
|---|---|
| Authors, venue, year | Wang et al., Analytical Chemistry, 2021 |
| Links | DOI [10.1021/acs.analchem.1c01465](https://doi.org/10.1021/acs.analchem.1c01465) / [PMC9064193](https://pmc.ncbi.nlm.nih.gov/articles/PMC9064193/) / web [cfmid4.wishartlab.com](http://cfmid4.wishartlab.com/) / code [bitbucket wishartlab/cfm-id-code](https://bitbucket.org/wishartlab/cfm-id-code/), docker `wishartlab/cfmid` |
| Full text | [full/cfm-id-4.md](full/cfm-id-4.md) |
| Task | forward prediction (QTOF ESI-MS/MS at 10/20/40 eV), evaluated also as candidate retrieval |
| Input → output | structure → predicted spectra at 3 fixed CEs (rule-based module for 11 modular classes, otherwise learned Markov fragmentation model) |

## Claim in one paragraph

CFM-ID models fragmentation as a stochastic homogeneous Markov process over a combinatorially enumerated
fragment graph; 4.0 adds (1) sequential ring cleavage (two single-bond steps through an intermediate with
zero persistence), (2) rooted-neighbourhood "connectivity matrix" features around the cleaved bond, and
(3) 313 SMIRKS rules for 11 modular classes (acylcarnitines, acylcholines, flavonoids, ...). It improves
Dice and dot product over CFM-ID 2.0/3.0 on METLIN (Table 1) and identifies 147/208 CASMI 2016
category-3 spectra at Top-1 without metadata (Table 3).

## Method

- **Fragment graph.** Nodes are ion fragments; edges are single-bond breaks, ring breaks (now two
  sequential single-bond transitions with the intermediate's persistence fixed to 0) or self-persistence
  (weight 1). Max fragmentation depth, max ring breaks and model depth all set to 2, matching earlier
  versions. 3+-bond ring cleavages deliberately not modelled for cost.
- **Transition features.** Break atom pair, broken bond type, Gasteiger charges of ion and neutral-loss
  root atoms, hydrogen-movement features, and the new connectivity features: for each root (ion side and
  neutral-loss side) a canonical BFS ordering of the nearest N = 10 atoms (covers all atoms within 2 bonds
  in their data), encoded as a flattened bond-type adjacency tensor plus atom-type and degree one-hots.
  Transition weights from a fully connected network with two 128-unit hidden layers (only the neural
  variant was trained; FIORA describes CFM-ID training as expectation-maximisation).
- **Rule module (MSRB).** ClassyFire class lookup; if a rule set applies it overrides the learned
  module. Rules carry average relative intensities. MSRB covers < 3% of spectra; contribution to the gain
  ~1% vs ~65% from topology features and ~35% from ring cleavage.
- **Post-processing.** Keep the most intense peaks until >= 80% of intensity or 30 peaks.
- Hydrogen rearrangement is handled through CFM-ID's hydrogen-movement features; no H-shift window is
  described in this paper.

## Data

METLIN QTOF only ([M+H]+ and [M-H]-, <= 1000 Da, 10/20/40 eV): 2015 sets 4473 [M+H]+ spectra / 1491
metabolites and 2928 [M-H]- / 976; 2019 sets 12,165 [M+H]+ / 4055 and 6120 [M-H]- / 2040. 10-fold
cross-validation. **HMDB flag:** Table 2 subsets are sampled from METLIN 2019 to match the superclass
distribution of HMDB, FooDB and ContaminantDB (HMDB used only as a class prior for that analysis). The
CASMI 2016 candidates come from "CFM-ID 3.0's spectral database" at 10 ppm; its contents are not
described in this text (it may contain HMDB-derived structures; unverified). No NIST, NPAtlas or NPASS.

## Results

**Spectrum prediction, METLIN 2015, 10-fold CV, "Overall" rows (Table 1).**

| Model | Mode | Dice | Dot Prod | Recall | Precision |
|---|---|---|---|---|---|
| CFM-ID 2.0/3.0 | [M+H]+ | 0.30 | 0.30 | 0.44 | 0.26 |
| CFM-ID 4.0 | [M+H]+ | 0.37 | 0.38 | 0.37 | 0.50 |
| CFM-ID 2.0/3.0 | [M-H]- | 0.23 | 0.29 | 0.27 | 0.29 |
| CFM-ID 4.0 | [M-H]- | 0.25 | 0.35 | 0.23 | 0.48 |

Dot product falls steeply with CE for both versions (CFM-ID 4.0 [M+H]+: 0.60 / 0.35 / 0.20 at
10 / 20 / 40 eV). Gains come mostly from precision (recall drops). Table 2: adding MSRB raises [M+H]+ Dice
on the Foodome subset 0.32 -> 0.38 and HMDB-like subset 0.29 -> 0.36; no change for Exposome (0.38).

**CASMI 2016 category 3, compound identification (Table 3).** 208 Orbitrap HCD stepped spectra (127
[M+H]+, 81 [M-H]-), counts of spectra with the truth at rank <= k. Candidates retrieved from CFM-ID 3.0's
spectral database by 10 ppm precursor mass (not the official CASMI candidate lists; candidate count per
spectrum not reported). Scored with CFM-ID 2.0's modified dot product; the HCD spectra are mapped to
10/20/40 eV QTOF levels with a vendor conversion. MSML only, trained on all METLIN 2019.

| Method | Top 1 | Top 3 | Top 10 |
|---|---|---|---|
| CFM-ID 2.0 | 120 | 160 | 182 |
| CFM-ID 2.0 (Experimental Spectra) | 123 | 171 | 201 |
| SIRIUS 4 + CSI:FingerID 1.1 | 138 | N/A | 186 |
| MS-Finder | 146 | 162 | 174 |
| CFM-ID 3.0 (Experimental Spectra & Meta Data) | 149 | 194 | 204 |
| CFM-ID 4.0 | 147 | 178 | 203 |
| CFM-ID 4.0 (Meta Data) | 162 | 186 | 204 |

147/208 = 70.7% Top-1 (our arithmetic); with citation-count metadata 162/208.

## Limitations and caveats

- Baselines in Table 3 are quoted from different papers with different candidate sources; CFM-ID 4.0
  uses its own database, so the comparison is not candidate-controlled. The introduction itself cites
  ~25% identification for pure in silico methods on CASMI 2016 without metadata, so the 70.7% depends
  heavily on the small in-house candidate set.
- Possible overlap between METLIN training compounds and CASMI 2016 answers is not discussed.
- The text swaps "MS2C" and "C2MS" in the Training and Testing section (author error, not conversion).
- Fixed CEs only; depth-2 graphs; QTOF training applied to Orbitrap data.

## Relevance to CASMI

- CASMI 2016 Table 3 numbers are not comparable to our MRR@25 setting: the candidate set is CFM-ID's own
  10 ppm database, not same-formula, and much easier than our generated near-isomer shortlist.
- Two transferable ideas, both already present in spirit in forward-v2: features of the local
  neighbourhood around the cut bond on both sides (we pool cut and complement states), and treating a ring
  opening as two bond breaks (our boundary-cut count already charges a ring cleavage two cuts).
- MSRB evidence (< 3% coverage, ~1% of the gain) argues against hand-written class rules for us, even for
  flavonoid glycosides common in NP data.
- CFM-ID is a frequently used baseline (e.g. FIORA, GLACIER tables), not a candidate component for our
  T4 pipeline: 3.43 s/spectrum on CPU (FIORA Table 2) is too slow for a 500-candidate rerank per query.
