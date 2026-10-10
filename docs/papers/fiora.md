# FIORA: Local neighborhood-based prediction of compound mass spectra from single fragmentation events

| | |
|---|---|
| Authors, venue, year | Nowatzky et al., Nature Communications, 2025 |
| Links | DOI [10.1038/s41467-025-57422-4](https://doi.org/10.1038/s41467-025-57422-4) / [PMC11889238](https://pmc.ncbi.nlm.nih.gov/articles/PMC11889238/) / code [github.com/BAMeScience/fiora](https://github.com/BAMeScience/fiora) (MIT) |
| Full text | [full/fiora.md](full/fiora.md) |
| Task | forward prediction (plus RT and CCS regression heads) |
| Input → output | molecular graph + covariates (precursor mode [M+H]+/[M-H]-, collision energy in eV, instrument type, molecular weight) → fragment-ion probabilities from single bond cleavages → high-resolution MS/MS spectrum |

## Claim in one paragraph

FIORA treats spectrum prediction as an edge-level task on the molecular graph: for every bond, a GNN
reads the local neighbourhood of the two endpoint atoms (6-layer RGCN, so about 6 atoms on either side)
and outputs logits for the two fragments produced by cutting that one bond, each in 5 hydrogen/charge
states; a separate "precursor stability" logit from the pooled graph covers the intact ion. One softmax
over all of these gives fragment-ion probabilities; peak intensities are sums of ions at the same m/z.
Despite covering only single-cleavage fragments (no ring cleavage), it reports the highest median
sqrt-intensity cosine against retrained ICEBERG and pretrained CFM-ID 4 on its NIST'17/MS-DIAL test split,
MSnLib and CASMI 2016 (Table 1), handles positive and negative mode in one model, conditions on continuous
CE, and runs at 0.03 s/spectrum on an A100 GPU (Table 2). It reports no main-text identification results.

## Method

**Fragment space (Methods, Eq. 1).** For each edge e, G_-e gives two fragments F; each fragment is
represented as [F+H]+, [F]+, [F-H]+, [F-2H]+, [F-3H]+ (negative mode analogous). Hydrogens are counted
from the fragment as it sits in the molecule. Multi-step losses from the same residue are only covered
"implicitly" by assigning probability directly to end-product ions; fragments needing cuts on two sides,
or ring cleavage, are not representable ("does not cleave ring structures", Sec. "The impact of
single-step fragmentation").

**Probabilities (Eq. 2).** p(f) = exp(theta_f) / (exp(sigma) + sum_f' exp(theta_f')), where theta_f is
the per-ion abundance logit and sigma the precursor-stability logit. Framed as an extension of CFM-ID's
break tendencies to individual ions.

**Network (Methods, "Model architecture").** Atom features (element, bound H count, ring type) and bond
features (bond type, ring type) via embedding layers of dimension 300. Graph layers selectable (GCN,
RGCN, GAT, Graph Transformer); a 6-layer RGCN with ELU was best on validation (Fig. 2: depth 4-6 is the
sweet spot; GCN/RGCN beat attention models, which degrade with depth; figure only, not transcribed). Edge
head: concatenation of the two endpoint node embeddings, the bond embedding and covariates (molecular
weight, ion mode, collision energy, instrument type) -> 2-layer MLP -> 10 logits (5 ion states x 2
sides). Precursor head: mean-pooled graph embedding + covariates -> 2 layers -> 1 logit.

**Training targets and loss.** Peaks are matched to the fragment-ion space (50 ppm for NIST/MS-DIAL,
10 ppm for MSnLib); ambiguous matches share intensity equally; targets use sqrt intensities. Loss is a
weighted MSE between predicted and observed fragment probabilities, weighted by 1/(spectra per compound).
Adam, 200 epochs, plateau LR schedule, best-validation checkpoint. Spectra are filtered to be learnable:
at least two matched peaks, matched intensity coverage >= 50%, precursor intensity <= 90%, plus soft
filters (50% of peaks or >= 5 peaks matched, or coverage >= 0.8). RT/CCS heads are trained afterwards on a
frozen graph module.

**CE handling.** Continuous CE in eV (NCE converted to eV with a vendor formula); spectra above 100 eV or
missing CE are excluded. For stepped CASMI 2016 spectra, FIORA predicts at the 3 CEs and merges, which the
authors say beats predicting at the average CE (Supplementary).

## Data

- Default FIORA: **NIST'17 (forbidden for us)** merged with the public MS-DIAL library (MassBank, GNPS
  and other sources); 74,401 spectra / 10,692 compounds after filtering; 80/10/10 split by molecular
  structure (no scaffold split).
- FIORA-OS: trained only on 80% of MSnLib v1.0 (177,390 MS/MS spectra, 15,967 compounds before
  filtering); weights published. This variant is NIST-free.
- Tests: NIST'17/MS-DIAL split, MSnLib split, CASMI 2016 (training + challenge spectra) and CASMI 2022
  (priority + bonus), all test compounds removed from FIORA and ICEBERG training. CFM-ID 4 was used
  pretrained (METLIN), so its overlap with the test sets is not controlled.
- RT test values from BMDMS-NP. HMDB appears only in the introduction (no use). No NPAtlas / NPASS use.

## Results

**Median sqrt-intensity cosine with precursor peak (Table 1).** Unique compounds per set in the first row.
ICEBERG retrained on the same data, positive mode only; CFM-ID 4 pretrained.

| | Test + | Test - | MSnLib + | MSnLib - | CASMI16 + | CASMI16 - | CASMI22 + | CASMI22 - |
|---|---|---|---|---|---|---|---|---|
| Unique compounds | 895 | 437 | 785 | 492 | 381 | 139 | 160 | 98 |
| FIORA | 0.81 | 0.79 | 0.65 | 0.61 | 0.77 | 0.77 | 0.29 | 0.32 |
| CFM-ID | 0.67 | 0.57 | 0.48 | 0.41 | 0.70 | 0.59 | 0.38 | 0.29 |
| ICEBERG | 0.72 | - | 0.58 | - | 0.71 | - | 0.36 | - |
| FIORA-OS | 0.69 | 0.73 | 0.70 | 0.68 | 0.72 | 0.78 | 0.27 | 0.31 |

**Without the precursor peak (Results text; per-set medians only in Supplementary Table 1, not in the
full text).** Mean per-spectrum drop: FIORA 0.06, CFM-ID 0.08; on positive data ICEBERG 0.03 vs FIORA 0.05.
CASMI 2016 negative: drop 0.26 for both FIORA and CFM-ID; medians FIORA 0.44 vs CFM-ID 0.14. The authors
concede part of FIORA's advantage is precursor-intensity prediction; without the precursor FIORA still
leads everywhere except CASMI 22, "although the margin by which it surpasses ICEBERG is significantly
smaller". Precursor share of total ion count: 25% negative, 21% positive test spectra.

**Coverage bound (Fig. 6 text).** Cosine is bounded by sqrt(intensity coverage). CASMI 2016: 50% of peaks
annotatable by single cleavage, median intensity coverage > 80%, 62% of spectra with cosine > 0.7. CASMI
2022: 25% of peaks, median coverage 32%.

**Generalisation (Fig. 3 text).** Median cosine >= 0.8 at max train Tanimoto 0.6-1; 0.63 at Tanimoto
0.2-0.3; ICEBERG's curve is similar but lower.

**Speed (Table 2, A100 + Xeon Gold 6342).** FIORA GPU 0.03 s/prediction (14,100 spectra in 7m 11s); FIORA
CPU 0.92 s; CFM-ID CPU 3.43 s; ICEBERG CPU 0.64 s. Training: 200 epochs in 3 h vs > 6 days for ICEBERG.

**RT/CCS.** RT R^2 0.70 vs 0.63 for a logP-only linear model; CCS R^2 0.93 vs 0.9 (test split) and 0.86 vs
0.80 (CASMI 16) for an m/z linear model.

**Identification.** A candidate-ranking experiment is mentioned (non-precursor cosine is "better suited",
a small precursor contribution "may further improve compound retrieval rates") but all numbers are in the
Supplementary Information; not reported in the main text. Third-party: SPARC reports FIORA cosine on
MassSpecGym transfers ([sparc.md](full/sparc.md)), not retrieval.

## Limitations and caveats

- Single cleavage only: no ring cleavage, no fragments cut on two sides; ICEBERG and CFM-ID cover more.
- Training spectra are filtered to those that single cleavage explains well (>= 50% intensity coverage),
  so test-time cosine on unfiltered spectra may be optimistic; the authors show coverage dominates error.
- Headline gains are partly precursor intensity, which carries no isomer information.
- Cosine only (sqrt intensities); no retrieval benchmark in the main text; comparison with CFM-ID is not
  leakage-controlled; ICEBERG comparison is positive mode only and ICEBERG has no CE input.
- The authors judge CASMI 2022 data quality questionable (Supplementary), the one set where FIORA loses.
- Default model is NIST'17-trained; only FIORA-OS is usable for us, and it is weaker on positive mode
  outside MSnLib.

## Relevance to CASMI

- **Locality of the intensity head.** FIORA's whole gain comes from scoring each cut from the two
  endpoint neighbourhoods plus CE, with a small fragment space. That is the opposite trade-off from our
  large support; it is complementary evidence that intensity on shared ions is driven by local bond
  context. Our forward-v2 already pools cut states; whether the cut-bond neighbourhood dominates our ion
  logits is untested. A cheap probe: ablate cut-state pooling vs fragment/complement pooling on the
  same-formula shortlist and compare forward top-1 (database vs generated).
- **Hydrogen states.** FIORA's ion H count is h_F + 1 down to h_F - 3 (5 states). Read literally, our
  item_mz convention (H shift -3..+3 plus a proton carrier) gives h - 2 .. h + 4, so FIORA allows one more
  H loss than we do and far fewer gains. Our ablation says widening H lowered reach ratio, so this is not a
  recommendation, but if rival-only H-shift peaks (10% of our losses) are mostly gains, a FIORA-like
  asymmetric window is a plausible pruning. Testable by tabulating which H-shift slots carry rival-only
  weight.
- **Precursor peak.** FIORA shows precursor intensity inflates cosine and is uninformative for
  same-formula candidates. Test a fwd_ll variant with the precursor-region peak removed (or a separate
  precursor term) as an additional ranker feature.
- **Separate precursor-stability logit** and continuous CE are cheap ideas we largely have via CE
  summaries; per-CE prediction and merging for stepped spectra (CASMI 2016 is stepped) is worth checking in
  our CE handling.
- **Speed.** FIORA-OS (NIST-free, MIT) is fast enough to run on a T4 over a top-500 shortlist and could be
  an independent low-cost forward feature; it is trained on [M+H]+/[M-H]- only and its single-cleavage
  support makes it weak where our losses are (shared-peak intensity among isomers), so expect a small
  gain at best. Not a priority.
