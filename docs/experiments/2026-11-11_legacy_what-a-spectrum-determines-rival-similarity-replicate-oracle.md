---
date: 2026-11-11
line: legacy
arm: what-a-spectrum-determines-rival-similarity-replicate-oracle
status: legacy
result: fwd_readout far rivals: removing rivals under .5 Tanimoto lifts np/pub RR only to .47-.53 (59% of np above-truth rivals are under .5); no RR rise with maxsim_train; replicate-oracle confusion .001-.002 under .3, .16-.625 above .85
topics: shortlist, popularity
parent: 2026-11-09: E2S, one evidence-to-structure model (pre-registration; nothing built)
moved_from: ABLATIONS.md line 10230 at b2b89c7b
---
### What a spectrum determines: rival similarity, replicate oracle, prior (2026-11-11, diagnostic, CPU)

Scripts and outputs `data/tmp/lead_20261111/` (`rivals.py`, `rivals_read.py`, `dist.py`, `single.py`,
`replicate_oracle.py`, `replicate_read.py`). A3 shortlist, 839,465 rows, 2,212 queries with the truth present,
same-formula rows only. Similarity = Morgan radius 2, 2048 bits, Tanimoto to the query's truth. RR policy of
`rivals_read.py`/`dist.py`: nulls last, best true row, ties half; it gives `fwd_readout` np C2 .286, np C3
.289, pub C2 .333, pub C3 .379, e180 C2 .770 (reference policy macro .329 / .759). `single.py` uses
`fgate_standalone.per_query` unchanged.

Predictions written before reading. (a) At least half of the rivals that outrank the truth on np/pub have
Tanimoto under .4, and removing rivals under .4 lifts `fwd_readout` from .33 to .5 or more. (b) np/pub weakness
follows novelty: RR rises with `maxsim_train`. (c) Before the pluskal oracle: measured rivals under .5 beat the
replicate at most .03 of the time. Outcomes: (a) half wrong, (b) wrong, (c) held.

`fwd_readout`, rivals per query / rivals above the truth per query / share above, by band:

| band | e180 | np | pub |
| --- | --- | --- | --- |
| under .3 | 201 / 1.17 / .006 | 216 / 9.24 / .043 | 199 / 14.9 / .075 |
| .3-.5 | 77 / .68 / .009 | 125 / 8.77 / .070 | 96 / 7.23 / .075 |
| .5-.7 | 24 / .72 / .030 | 77 / 8.91 / .116 | 54 / 5.73 / .105 |
| .7-.85 | 1.2 / .17 / .143 | 16.7 / 2.88 / .173 | 22.5 / 2.88 / .128 |
| .85 and over | .05 / .005 / .10 | 2.2 / .49 / .226 | 30.6 / 2.20 / .072 |

RR if only rivals at or above a cut could outrank (`fwd_readout`; actual / .3 / .5 / .7 / .85): np C2 .286 /
.342 / .509 / .732 / .920; np C3 .289 / .326 / .475 / .754 / .942; pub C2 .333 / .373 / .463 / .665 / .863;
pub C3 .379 / .420 / .528 / .706 / .869; e180 C2 .770 / .783 / .810 / .926 / .997. So (a): 59 % of np rivals
above the truth are under .5 (under .4 not tabulated), but removing everything under .5 reaches only .47-.53.
Rivals outrank at every band; a band-rate Poisson model of RR predicts e180 .40 against the actual .77, so
errors are concentrated in queries, not independent across rivals. Per query (`dist.py`, `fwd_readout`):
top-1 e180 .66, np .20, pub .24; 25 or more rivals above the truth e180 .02, np .29, pub .27; share of rivals
under .5 above the truth, median / p75 / p90: np .006 / .041 / .156, pub .002 / .062 / .546. The worst np
queries by hand: methoxyflavones, anthraquinones, steroids and triterpenoids, bile acids, glycerolipids.
`rank_score` (W1) outrank shares are flat across bands on np (.015-.030).

(b) `fwd_readout` RR by `maxsim_train` band (C2/C3; .4-.55 / .55-.7 / .7-.85 / .85-1): np .19 / .30 / .33 /
.20; pub .36 / .37 / .39 / .28; e180 .75 / .75 / .80 / .81. No rise. Near-rival counts rise with
`maxsim_train` (np 21 / 49 / 77 / 202), which may hide one.

Explained intensity (`fwd_explained`), truth / rivals: e180 .751 / .618, np .734 / .703, pub .704 / .655. On np
the rivals' fragments account for the spectrum almost as well as the truth's. Untested reading: on
natural-product isomers the evidence is in intensities, not in which subformulas are reachable.

Replicate oracle. Groups of two or more spectra of one molecule under one adduct and collision-energy set;
query = one spectrum, the truth's score = cosine (sqrt intensity, 0.005 Da) to its replicate, a rival's = cosine
of its measured spectrum under the same adduct and energy; rivals = other molecules of the formula in the
same library. Share of rivals at or above the replicate:

| band | enveda-180 timsTOF (7,048 queries, 282k rival rows) | pluskal_ms2 Orbitrap (211k queries, 1.44M rows) |
| --- | --- | --- |
| under .3 | .001 | .002 |
| .3-.5 | .011 | .011 |
| .5-.7 | .094 | .050 |
| .7-.85 | .203 | .101 |
| .85 and over | .625 (n=16) | .161 |

Replicate cosine median .964 / .992 (pluskal replicates are probably same-run, so its rates are a lower
bound on confusion). This is one spectrum against one spectrum with cosine; it is a reference level, not a
ceiling (the served readout on e180 is below it at .5-.85 with several spectra per query). Scope: rivals are
molecules that happen to be measured in the same library, not the database slice.

Single columns, reference policy (`single.py`): log literature count np C1 .836, np C2 .848, np C3 .001, pub
C1 .482, pub C2 .396, pub C3 .005, e180 .02; `ana_wmean` .44 / .40 np C2 / C3, .29 / .28 pub; z-sum of
`fwd_readout` + .5 `joint_mean` .390 np C2, .333 np C3, .440 pub C2, .502 pub C3; z-sum of spectrum + prior
(literature, organisms, NP-likeness) + analog np C2 .921 (W1 `rank_score` .820, n=113), np C1 .944 (.935), pub
C2 .519 (.760), C3 cells .08-.12 (.47-.49). An unfitted sum, so the np C2 excess over W1 is a lead, not a
result.

Use: design `docs/history/e2s-design-2026-11-11.md` (whole-slice softmax as the training loss, intensity in
the likelihood, gated prior head, reference spectra as evidence).

