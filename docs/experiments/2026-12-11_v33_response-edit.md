---
date: 2026-12-11
line: v33
arm: response-edit
status: completed
topics: forward-model, neural-ranker, training-recipe
result: "32 edit and loss features distinguish candidate sides on 79.85% of 1,475,125 paired training peaks and 58.23% of 355,434 Direct transfer peaks, with exact reversal on 96 isolated votes. No score."
---

## 2026-12-11: response-edit (v33)

### 2026-12-11 · Localized differences and observed losses

[Ion direction](2026-12-11_v33_ion-direction.md) gained 26.5 net correct near directions, just 1.5 from one-end moves. For the [94 one-end pairs with equal one-cut support](2026-12-11_discovery_frontier-ions.md), its local query accuracy was .508. The [rich loss study](2026-12-01_forward-v6_richlosses-phase0.md) found additional mass lanes alone can help rivals. Extend [oriented ion boundaries](../ideas/oriented-ion-boundaries.md) by localizing each supported cleavage to neighborhoods overrepresented on this candidate relative to its paired structure. Add directed short donor–acceptor paths across cuts, and six neutral-loss series gated by the precursor or fragment retaining the corresponding chemical group. A loss coincidence between measured peaks has little value on its own when both candidates can supply the same group.

Treat both sides as hypotheses on the same observation. Compare atoms and bonds by exact local multiset refinement from the stored graph labels, preserving ties fractionally. No proposed global alignment or claim that surplus uniquely identifies the moved bond. Preserve the 64 signed-ion lanes, carrier feasibility and three cut-depth groups of ion_direction_paths. Keep 20 site and geometry measurements plus six incoming and six outgoing series values per candidate. Supply raw channels before the caller takes signed differences. No predictions, agreement labels, held outcomes, endpoint strata, scoring, fitted preprocessing or alternate acquisition enter descriptor computation.

Use only ion_direction.checked_inputs() on its existing 16,850 paired training rows, 33,700 registered scans and 1,475,125 selected ions. Preserve pair x,y order on both s and t observations. Require exact candidate reversal on isolated scans from both slots, no cross-acquisition influence, finite float32 output and name/axis proof. Expect over 40% of peaks with some candidate contrast and at least 1% with contrasting group-supported series. Predict a larger gain on the one-end subset than distant pairs after fitting, to be judged separately under the parent protocol. These feature checks cannot measure that gain.

New scripts/v33/response_edit*.py. Temporary data/tmp/v34_edit_20261211/obs.npy (~378 MB) and receipt.json for the paired-response ablation, no new persistent store. Fixture CPU unit checks via cpujob two CPUs, 2.5G cap, ~10–31 CPU-s (.009 CPU-h), ~.75 GiB RSS, ~8 CPU-s and .45 GiB floor for runtime and JIT, 66s limit. Extraction via cpujob four CPUs, 6G cap, 100s limit, ~25–90 CPU-s (.025 CPU-h) and 3–5 GiB RSS (1–2 GiB anonymous) based on the ion direction joins. Minimum one read of selected structures and packed spectra, the exact local joins, writing and hashing .378 GB, approximately 12 CPU-s warm and .65 GiB anonymous for the runtime, measured arrays and working sets. Use stage timings and a tiny orientation replay within that pass. No GPU, reserved read or additional model evaluation.

### 2026-12-11 · Fixture correction

36694 passed three unit checks, then the aromatic isomer fixture assigned the first two storage rows to the first two drawing strings. CSRCache deduplicates inputs and need not preserve insertion order. Index the private fixture through its returned row mapping. No extractor change. Peak anonymous .63 GB and resident .64 GB in a 12 s job. Retry at 1536M, two CPUs, 37s limit, same minimum. Anticipate warm 4–11 CPU-s and .65 GiB RSS. No real inputs.

### 2026-12-11 · Fixture pass and independent projection

36697 passed four tests, resident .48 GB and anonymous .47 GB. The two equal-formula dihydroxybenzene drawings differed on short versus medium donor–acceptor geometry and precursor water-loss opportunities. Swaps, atom renumbering and independent queries agreed. Both scans will be checked in isolation on 32 uniformly spaced training pairs by reversing x,y and requiring bit equality, with all selection bytes authenticated against the pinned parent projection.

For the separate transfer adapter, use response_transfer_inputs.load on the immutable Direct development projection 0165946e…a6ff. No judge arrays. Check context, offsets, swapped candidates and comparison values as on training. Output data/tmp/v34_edit_transfer_20261211/obs.npy (355,434 × 2 × 32, ~91 MB) and receipt.json. Expect 8–34 CPU-s (.0094 CPU-h), 1–2 GiB RSS, .8 GiB anonymous. Minimum .45 GiB import plus the 91 MB output and one pass through the 9,212 votes, ~5 CPU-s. Via cpujob with 4 CPUs and 4G cap, 66s limit. No rank or validation outcome in descriptor production.

### 2026-12-11 · Projection and coverage

[Production entry](../../scripts/v33/response_edit_inputs.py) used the two signed parents [training](2026-12-11_v33_response-inputs.md) and [development transfer](2026-12-11_v33_response-transfer.md). All selected offsets and all eight measured context channels matched exactly. For training the authenticated observation digest, explicit x,y molecular rows and s,t scan IDs matched the issued order. The feature API reads one observation and a pair of stored graph rows. The candidate axis stays x,y for both acquisitions. Per-pair reuse is restricted to graph geometry and fragment geometry. Transfer follows its recorded left,right rows. Rebuilding 64 training votes (both positions on 32 pairs) and 32 transfer votes with a single spectrum and reversed candidate order reproduced the swapped features bitwise.

| Projection | CPU job | CPU-s | RSS / anon GiB | Peaks | Any differing | Site or geometry | Group-supported loss |
|---|---|---:|---:|---:|---:|---:|---:|
| [Paired receipt](../../data/tmp/v34_edit_20261211/receipt.json) | 36704 | 13.34 | 4.61 / .86 | 1,475,125 | 1,177,926 | 1,167,894 | 381,460 |
| [Transfer receipt](../../data/tmp/v34_edit_transfer_20261211/receipt.json) | 36710 | 5.69 | 1.64 / .53 | 355,434 | 206,983 | 204,453 | 47,311 |

CPU-s are process totals including imports and worker threads. Dedicated scope totals after imports were 11.86 and 4.19 CPU-s. Both used less CPU than forecast. The cached geometry pass resolves only fragments that match one of the 64 lanes. Memory above anonymous use is primarily mapped input. No GPU. Temporary outputs are named obs.npy, float32 [peaks,2,32], bound to receipt SHA-256 80af1000d9a1f141efaa365179851c1944690b4fe99bb9007f48721942e141e9 and c30f35514366346d308eea200fe666b5e0d14b6bf0eb5fb428c3c7193b1e0988 respectively. File digests and column names are in each receipt.

[Graph comparison](../../scripts/v33/response_edit_graph.py) partitions stored atom labels by two rounds of exact neighboring bond and atom multiset comparison. For a class of size n on one side and m on the other, allocate max(0, 1−m/n) to every atom of the first class. Compare bonds by type and both radius-one endpoints. [Evidence](../../scripts/v33/response_edit.py) accumulates six stats per depth including surplus on the retained and lost boundary, and contacts compatible with an inferred H gain or loss. No-cut contributions share the first depth. Two more channels retain donor-to-acceptor paths of length 2–3 or 4–5 on the parent. The last twelve encode incoming and outgoing measured differences gated by hydroxyl, NHx, carbonyl, carboxyl-like, heteroatom methyl and methoxy motifs. A parent ion needs a matched direct fragment retaining the group or a measured precursor. These are heuristic opportunities. Neither feasibility of a particular rearrangement nor exact bond localization follows from this representation.

Counts use at least one absolute x,y difference greater than 1e−6 per peak. Loss series coverage was 25.86% on training and 13.31% on transfer. The margins exceed predictions, but the two populations have different selection and reuse. Differences can favor the wrong molecule or duplicate the existing 78 channels. Retain the ablation excluding these 32 channels for judging incremental ranking information and the contrast on one-end pairs. No outcome was used to select features or read training, transfer or reserved performance here.
