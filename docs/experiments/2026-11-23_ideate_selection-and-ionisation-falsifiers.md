---
date: 2026-11-23
line: ideate
arm: selection-and-ionisation-falsifiers
status: completed
result: "W: width and rival geometry explain ~0 of the dev-board deficit (width -.0019 [-.0036,-.0002], +near +.0064 [-.0001,+.0126]); eval windows are not narrow (np-ex median 2,378). D2 null: cell-weighted f0 bag sum vs uniform np -.0002 [-.009,+.009], e180 -.0003, pub -.0022, board mix -.0004; joint weight2+cells vs weight2+F np -.0093 [-.018,-.002]; killed. F1/F2 withdrawn on red team (vendor-plate leak; protocol-specific adducts). D1 probe rows_lowlit_np registered: famous world <= .03, obscure >= .07"
---

## 2026-11-23: selection-and-ionisation-falsifiers (ideate)

Question, prediction, treatment and control, data and code, evaluation (docs/history/README.md#record-format).

Searched first (`records find`): depositor, vendor, ionization efficiency, base_peak_intensity, adduct pattern,
polarity. Found the rethink depositor read (2026-11-20_legacy_rethink-frame-label-audit-dedupe-salts-depositors-rank-shape:
np-ex at literature 0-10 shows no enrichment, but those rows are alternate drawings of famous molecules, so "a
low-popularity NP selection prior is untested, not refuted"; NP-standard vendors 2-3x at literature 0-100, n 82;
parked). Nothing reads the bag's ionisation outcome (which polarities and adducts formed, multimers, absolute
response) as evidence about the structure: adduct is only a conditioning input, and `base_peak_intensity` is read
by no scorer (only `bench/build.py` carries it).

Both falsifiers are CPU only, on cached frozen lists (`data/eval_lists/v1/rows.parquet`, the W1 + 2q
`weight2_score` lists), the competition train file and the local PubChem dumps. No training of any network.

### F1: does physical availability (PubChem depositor) carry a selection prior beyond popularity?

Mechanism. Every labelled truth, hidden or not, was a physical sample someone held. Hidden NP truths are less
famous than np-ex's (board prior-only .121 against np-ex's near-perfect literature order), so popularity cannot be
the prior that orders them. Vendor stocking is the selection mechanism popularity only approximates.

Design. Pools pub and np (C1, C2 only: eval C3 is a simulated deletion that a raw PubChem join would undo).
Per query the top 200 listed key-rep rows by `weight2_score`, the truth kept only if inside them. Depositor sources
per ik14 from CID-InChI-Key and SID-Map (streamed duckdb join, as `data/tmp/rethink_20261120/depositors.py`).
Sources that deposit because spectra exist (MassBank, MoNA, GNPS, HMDB, NIST, Golm, mzCloud, MetaboLights,
NORMAN, spectral databases) are dropped as leaks. Arms, cross-fitted over 5 query folds, a conditional logit
(softmax over the query's rows) on:
- B: weight2_score, log1p literature, in_pubchem, in_coconut, in_lotus, n_sources (the popularity control);
- C: B plus indicators of the 150 most frequent non-leak sources.
Read: RR@25 of C minus B per pool and class, family-free query bootstrap 90% CI; and the truth-vs-rival rate of
"any NP-standard vendor" (ChemFaces, BioCrick, Biopurify, TargetMol, MCE, Selleck, Cayman, TimTec, AnalytiCon,
PhytoLab, Extrasynthese, ChromaDex, NPDepo) inside literature bins 0, 1-10, 11-100, > 100.

Predictions (before the run):
- Low-literature enrichment (pub C2, literature 0-10, NP-vendor deposit, truth over rival rate): 2.0 [1.2, 4.0];
  P(> 1.5) .55.
- C - B: pub C2 +.008 [-.005, +.03]; np C2 +.003 [-.01, +.015]; P(pub C2 gain > +.01 with CI above 0) .30.
- Decision rule: unpark (a board probe and a ranker feature) if pub C2 or np C2 gain >= +.01 with the CI above 0
  and the low-literature ratio >= 1.5; otherwise the selection prior is closed for depositor data.
- Cost: two gzip scans (7.4 + 3.6 GB), predicted 0.08 CPU-h, peak anon 2.5 GB (minimum ~0.6 GB: the kept rows and
  the CID hash), 4 threads.

### F2: does the ionisation outcome of the bag carry structure evidence that separates same-formula rivals?

Mechanism. Enveda acquires both polarities (e180: 37% of 182,941 molecules both, 59% positive only, 4% negative
only; np-ex 52 / 41 / 7%). Whether [M-H]- forms depends on acidic sites (COOH, phenols, sulfates, imides); [M+H]+
on basic sites; Na adducts and [2M+Na]+ dimers on polyols and chelating motifs; formate adducts on neutral
glycosides. Same-formula rivals that differ in those groups (acid against ester or lactone, phenol against
methyl ether plus alcohol) are separable from that outcome, which no component reads.

Design. Labels per molecule (bag) from the competition train file: has positive, has negative, has [M+Na]+/[M+K]+,
has a [2M...] multimer, has a formate adduct, has [M+NH4]+. Structure features: Morgan r2 count folded to 2048
plus acid/base SMARTS counts and RDKit logP, TPSA, HBD, HBA (RDKit once per distinct structure). One LightGBM
per label, trained on e180 molecules, every eval truth key excluded. Score per candidate: the sum of log Bernoulli
likelihoods of the query's observed labels. Read on the np pool (np-ex, Enveda acquisition, hidden-like chemistry;
the primary read) and on e180 eval (in distribution): per-label AUC on held-out truths; truth-vs-rival AUC of the
pattern score inside the top 100 listed rows; RR@25 of weight2_score + lambda * pattern, lambda cross-fitted over 5
query folds, against weight2_score alone.

Predictions (before the run):
- Held-out e180 truth AUC for has-negative: .82 [.75, .88]; on np-ex truths .72 [.62, .80] (chemistry shift).
- Truth-vs-rival AUC of the pattern score in the top 100: np .56 [.52, .62]; e180 .58 [.53, .64].
- RR@25 gain over weight2 (cross-fitted lambda): np +.006 [-.005, +.02], e180 +.004 [-.002, +.012];
  P(np gain >= +.01 with CI above 0) .25.
- Decision rule: if np gain >= +.01 (CI above 0), the ionisation outcome becomes an input of the bag models
  (inverse2's bag line) and a ranker feature; if the truth-vs-rival AUC is above .55 but the fused gain is null, the
  channel is redundant with the spectrum readers; if AUC <= .53, closed.
- Cost: RDKit on ~60k training molecules plus ~70k candidates, predicted 0.05 CPU-h, peak anon 3 GB, 4 threads.

## 2026-11-23: F1 and F2 withdrawn before running; D2 registered (protocol-aware spectrum weighting)

The red team (a subagent given the proposals, not the reasoning) refuted or badly weakened F1 and F2 before either
started, so both were cancelled (mlq 24480, 24481, before start):
- F1, the pub read, leaks. The pub libraries are vendor plates (Selleck, Prestwick, MCE, NIH-NP, MSnLib), so a vendor
  deposit marks "measured from this plate". np-ex can't decide it: at literature 0-10, MCE truth .03 against rival
  .03 (n 65, alternate drawings of famous molecules); at 11-100, .88 against .39, and at 101-1000, .91 against .76.
  That is leftover popularity. The COCONUT collections were already at 1.03x (2026-11-18 organism-and-collection).
  60% of np-ex is family-linked, and the MDE is about +-.047 at n 113.
- F2: multimers never occur in the test data. A missing adduct mostly reflects bag subsampling (test median 3 spectra
  against e180's 6). Adduct rates are protocol-specific (NH4+ 8% np-ex against .4% e180), so a structure model of
  the labels learns "is e180". Absolute response: the MS2 base peak pos/neg correlation is .17, with log-ratio
  variance 1.1, far above any same-formula rival difference.
- CE-lability (proposal 3) was already refuted: 2026-11-11 fragment-kinetics E1/E2 (truth .996 against rival .995),
  the P4 lability model was culled, and the omni-s kinetics gate was reverted.

D2 (the red team's). Each query's bag mixes protocol cells (adduct x CE schedule), and the served sum of per-view
log likelihoods weights every view equally, whatever its cell's reliability. Hidden bags (median 3 spectra; [M-H]-
and formate views common on NP) may be dominated by cells where F is weak. Design: the cached per-view f0 step-4737
log likelihoods (`data/eval_lists/v1/f0_step4737/view_ll.parquet`) on the top 100 W1+2q listed key-rep rows per
eval query. Cell = adduct x CE schedule from `data/corpus/spectra.parquet`; cells with < 30 queries are pooled.
Arms: F_sum (uniform, served shape); F_w (a conditional logit over per-cell ll sums, 5 folds grouped by the truth's
generic Murcko scaffold); fused weight2 + lambda F_sum against a joint logit on weight2 + per-cell sums. Diagnostic:
single-view truth RR by cell.
Predictions: F_w - F_sum np +.005 [-.01, +.02], e180 +.002, pub +.004; fused gain np +.003 [-.01, +.015];
P(np or board-weighted gain >= +.01 with CI above 0) .15. Single-view truth RR gap between [M+H]+ and [M-H]- cells
>= .05 on pub (P .6). Kill if the gain is < +.01 or there is no RR gap by adduct. Cost: seconds of CPU, < 1.5 GB.

## 2026-11-23: D2 result (`scripts/ideate/d2_cell_weights.py`, report `data/tmp/ideate_20261123/d2_report.json`)

Run in-process: 9.8 s wall, 1.29 GB peak RSS (predicted < 1.5 GB). 20 cells; 52.5% of eval queries mix cells. RR@25
over the top 100 listed rows. Folds are grouped by the truth's generic Murcko scaffold; the 90% CI is a scaffold
bootstrap.

| pool | W2 | F_sum | F_w | F_w - F_sum | W2F | W2Fw | W2Fw - W2F |
|---|---|---|---|---|---|---|---|
| np (250) | .7232 | .1585 | .1583 | -.0002 [-.009, +.009] | .7186 | .7093 | -.0093 [-.018, -.002] |
| e180 (1000) | .4646 | .3534 | .3531 | -.0003 [-.0035, +.0028] | .4646 | .4655 | +.0009 [-.0008, +.0027] |
| pub (1500) | .5517 | .1996 | .1975 | -.0022 [-.0049, +.001] | .5511 | .5480 | -.0031 [-.0061, -.0003] |

Board mix (.75 / .14 / .11): F_w - F_sum -.0004, W2Fw - W2F -.0072.

- Single-view truth RR differs by cell (pub: [M+Na]+ .12 and unknown-CE [M-H]- .17, against [M-H]- 20,40,60 .34;
  np: [M+H]+ 40 eV .05 against 10 eV .23, n 25-28). The fitted weights also differ (1.9x top to bottom), but
  reweighting the sum moves nothing: views of a bag rank candidates near-identically, so a reweighting changes the
  rank only where it doesn't matter. Kill rule met (gain < +.01). Fitting the cells jointly with weight2 overfits and
  loses on np.
- Prediction check: F_w - F_sum np +.005 predicted, -.0002 measured; the adduct RR gap held on pub (P .6).
- Closed for f0. It stays open for a bag model trained end to end (inverse2's line), where the views are not frozen.

## 2026-11-23: D1 plan, board probe of the hidden truths' popularity (registered, not run)

Question: are the hidden set's present truths obscure, unlike np-ex's famous ones? If they are, popularity is
mispriced on the board, and the selection prior is the dev-to-board deficit's lever.

Correction to the red team's mask. A plain `pc_literature <= 10` mask is dominated by e180-like truths: every dev e180
truth is low-literature, and dev e180 credit is .46 per query, so at a board e180 share of .14 [.08, .23] it carries
.05-.10 in either world and decides nothing. The probe must also require NP membership:
- `rows_lowlit_np`: ("row", in_pubchem & (pc_literature.fill_null(0) <= 10) & (in_coconut | in_lotus), False).
- `pc_literature` must be joined into the frozen `cands` by ik14 (`casmi.data.structure_db`). Writes and generated
  rows have null provenance, so they fall outside the mask, as for rows_pubchem.

Dev credit carried under this mask (frozen weight-2 lists, issued 25): np .008 (2% of np present truths are low-lit),
pub .228, e180 0.

Predictions on the .510 board (probe plus complement = .510):
- Famous world (hidden NP like np-ex): np .75 x .008 + pub-like .11 x .23, times the ~.7 dev-to-board ratio, gives
  .02 [.005, .035].
- Obscure world (about half the NP present truths low-lit, at RR ~.4): .75 x .8 x .5 x .4, about .12; .07 or more.
- Line .045; board SD .02-.03. P(>= .07) .35, P(<= .03) .45, middle .20.

Decision for each outcome:
- >= .07: popularity is mispriced for the board. Build an obscure-NP transfer panel (pub NP members at
  literature <= 10, C2, vendor-plate libraries excluded) and refit the ranker with popularity monotone-capped. Then
  spend the second probe, `rows_lowlit_np & np_vendor`, and compare its credit to the vendor share of the issued
  low-lit NP rows, which the extended `scripts/rethink/depositors.py` scan measures offline. A ratio of 1.5 or more
  unparks the depositor prior on board evidence.
- <= .03: the hidden set is famous like np-ex, so the deficit is not obscurity. Close the vendor prior. The
  popularity x membership prior refit on np-ex becomes the lever, and the second probe isn't spent.
- In between: no second probe; hold.

Cost: a CPU build (join pc_literature into cands, mask parity against rr510 x flag on the eval lists) plus one
submission (~40 min commit + ~3.5 T4-h rerun).

## 2026-11-23: W, how much of the dev-to-board deficit does window width explain? (registered before the run)

Data: the full eval pools with W1's stage-2 score on every row (`data/eval_v2g/pool.parquet` and
`ranked_v3frag_g_s2.parquet`, 41.5M rows, 2,750 queries). Per query: catalogue window width W, the distinct
non-generated ik14 of the truth's formula. Rival geometry: the number of same-formula catalogue rivals at Morgan
r2/2048 Tanimoto >= .65 to the truth, and the nearest-rival Tanimoto (RDKit once per distinct structure; windows
above 3,000 are subsampled and the count rescaled). RR@25 by rank_score over the whole pool (W1 without 2q, so its
level sits below the served .731).

Padding with real same-formula rivals isn't possible: a catalogue window is already every catalogue structure of
that formula, so a narrow window is a fact about the formula, not a truncation. The board-faithful counterfactual is
therefore a reweighting. Each pool's queries are reweighted to the np-ex width distribution (np-ex is the hidden-like
acquisition and chemistry, median ~770), and then also to its near-rival-count distribution, by coarse-cell
importance weights within pool. Read: the board-mix (.75 / .14 / .11) RR before and after, with a query bootstrap 90%
CI, as a share of the .27 deficit.

Prediction: width explains little of the deficit, because the np pool already sits at board-like widths yet scores
about .75 for the served pipeline. Board-mix change from width reweighting -.02 [-.05, 0] (under 20% of .27,
P .75); adding the near-rival count -.04 [-.08, -.01]. P(the reweighted dev lands within .05 of .51) .05.
Cost: < .1 CPU-h, peak < 4 GB.

## 2026-11-23: W result (`scripts/ideate/w_window.py`, `data/tmp/ideate_20261123/w_report.json`, `w_queries.parquet`)

mlq 24544: 632 CPU-s, 3.19 GB anon peak. The first attempt, 24484, was cancelled at its 8 GB cap by a polars group-by
over 41.5M string-keyed rows; it now runs in duckdb at 3 GB. 2,235 of 2,750 queries have the truth in the pool.

| pool | n | RR@25 (W1 stage 2, whole pool) | median W | median nearest rival | median rivals at >= .65 |
|---|---|---|---|---|---|
| np (np-ex) | 250 | .693 | 2,378 | .726 | 4 |
| pub | 1,500 | .581 | 2,203 | .708 | 1 |
| e180 | 1,000 | .527 | 3,898 | .721 | 2 |

- Board mix raw .6575 [.628, .687]. Paired deltas from reweighting e180 and pub to np-ex's distribution: width
  -.0019 [-.0036, -.0002]; width plus near-rival count +.0064 [-.0001, +.0126]. Width and rival geometry explain
  about 0 of the .27 (registered: -.02 [-.05, 0]; within .05 of .51 at P .05, so correctly not).
- **The premise was wrong for this panel.** Over the full catalogue pools, eval windows are not narrow: 86% of np-ex
  and 81% of pub queries have W >= 767. The 205-against-767 contrast belongs to bench's NP-series dev bags (one
  representative per IsomerStore identity, COCONUT-member scope; 2026-11-22_bench_np-gap-decomposition-results), not
  to the eval pools. Within pool, RR rises with W (+.010 to +.018 per doubling, formula-confounded). It also rises
  with the near-rival count, because truths with no near rival are the odd, unseen ones: e180 .25 at 0 against .72 at
  6-15.
- np-ex already sits at board-like widths and board-like chemistry and acquisition, yet W1 scores .69 there (the
  served W1 + 2q scores .72-.76). Since np is .75 of the board mix, padding cannot turn dev into a board-faithful
  panel. Whatever makes hidden truths harder isn't in window shape. What remains is in the truths themselves: their
  popularity or membership (D1's rows_lowlit_np measures it) or acquisition differences np-ex doesn't share.
