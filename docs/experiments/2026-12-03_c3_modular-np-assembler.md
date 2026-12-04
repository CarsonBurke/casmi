---
date: 2026-12-03
line: c3
arm: modular-np-assembler
status: completed
topics:
  - generation
  - c3-absent-truth
  - np-chemistry
  - instrument-shift
  - e180
  - analogs
  - formula-adduct
  - retrieval-recall
result: "PART 1 (Acquisition-Cell Transport / Claude B4): CONDITIONAL GO ON COUNT (2,528 paired timsTOF+non-timsTOF distinct key/ik14 molecules in library_open_v2 [2,278 excl enveda-np-examples eval panel, 2,261 same-polarity, 2,243 same-adduct: 2,043 pos / 1,006 neg, 2,274 Orbitrap / 7 QTOF]; raw train.parquet 2,538/2,288; zenodo 2,299) WITH CRITICAL CHEMISTRY CAVEAT: 99.56% (2,268/2,278) of training-safe pairs are non-NP enveda-180 (only 10 DB-NP, 0 >=500 Da, 7 QTOF), so any style-transfer model must be strictly chemistry-blind peak-level transport. PART 2 (Parts-Not-Wholes Modular NP Assembler, src/casmi/generate/modular_np.py, <=32 cands/q, ZERO H2/NIST/pc_sids, strict V4-clean 1.94M index, 3/3 pytest, ruff clean; mlq 31959/31965/31981/32001/32011): STOP BEFORE GPU SCORING ON z_np (2 < 5 new blind z_np hits: 3/204 [1.5%], 2 NEW beyond SpecGen v4 including 1st blind >=500 Da hit qid=221811 Rank-1 vs 0/96 SpecGen v4; oracle=3/204; forensic autopsy proves 80.9% [165/204] lack 1-2-step cores/pieces in 1.94M V4-clean DB and only 3/36 L2 pieces appear in sub-spectrum top-64 [SpecEmbed-ANN v2 top-64 recalls 0/12 L1 / 1/36 L2]); HOWEVER STRONG STANDALONE REACH ON REAL timsTOF NPs: masked-truth enveda-np-examples 48/250 (19.2% blind vs 49/250 oracle, 17/46 = 37.0% at >=500 Da, up to 1,108.6 Da saponin Rank-3), W1 C3/np 17/97 (17.5% blind==oracle, 4/15 = 26.7% heavy >=500 Da, rescuing 1/15 [6.7%] hard miss qid=1861 Ochratoxin A missed by 9,116-cand generated.parquet) at 393-416 ms/q cold 1-CPU (~0.65 min/400q on 4 CPUs; 47.5-68.1 ms/q warm 1-CPU)."
---

## 2026-12-03: modular-np-assembler (c3) — Acquisition-Cell Transport Data Falsifier (Part 1) + Parts-Not-Wholes Modular NP Assembler (Part 2)

### Prior Evidence Checked (`casmi.records find`)
- `docs/experiments/2026-12-03_specgen_v4-blind-c3gate.md`: Strictly blind `SpecGen v4` (`v4_2f_iso`) reaches `13/204` (`6.4%`) at `@16` and `16/204` (`7.8%`) at `@64` on genuinely DB-absent `z_np`, and **`0/96` (`0.0%`)** at `>= 500 Da` (`FormulaHead ±20ppm` T1 `65.2%`, T2 `74.0%`, T3 `78.9%`).
- `docs/ideas/parts-not-wholes.md` & `docs/ideas/unseen-acquisition-chemistry.md`: `0` prior recorded attempts on either idea.
- `docs/experiments/2026-11-22_inverse2_inverse5-is-the-inverse-s-np-qtof-minus-own-gain-a-structure.md`: Every `timsTOF` training spectrum is `enveda-180`, so the `timsTOF` domain token acted as an `enveda-180` chemistry selector (`np` QTOF-minus-timsTOF `+.161`).
- `docs/experiments/2026-11-28_ideate-reach_admitted-np-support.md` & `docs/experiments/2026-11-28_ideate-reach_same-carrier-complement.md`: Family-embargoed forward additions gave `1` `z_np` witness; same-carrier complementary cuts qualified `11` routed `z_np` residuals.

### Question & Scope
1. **Part 1 (Acquisition-Cell Transport Data Falsifier — `docs/ideas/unseen-acquisition-chemistry.md`):**
   - Count exact distinct molecules (by `metric_key` / `ik14`) across all allowed Zero-NIST corpora (`data/library_open_v2/`, `data/corpus/`, `data/raw/competition/train.parquet`, `data/raw/enveda180_zenodo/`) having **BOTH `timsTOF` AND non-`timsTOF` (Orbitrap/QTOF/ITFT)** spectra, broken down by chemistry (DB-NP vs `enveda-180`), mass (`>= 500 Da`), polarity (`+` vs `-`), and same-adduct pairing.
   - Decision gate: `>= 2,000` paired molecules -> GO for style-transfer; `< 2,000` -> close cleanly.
2. **Part 2 (`Parts-Not-Wholes` Modular NP & Conjugate Assembler — `src/casmi/generate/modular_np.py`):**
   - Implement a strictly leak-free, zero-NIST, zero-`pc_sids` CPU module bounded at **`<= 32` unique `metric_key` proposals per query** combining:
     - **Lane 1 (Neutral-Loss Ladder + Sub-Spectrum Core Lookup + Site-Constrained Tailoring):** 18 canonical biosynthetic blocks (1-step & 2-step ladders including disaccharides & `6''`-O-acylated glycosides, adduct-independent core ions, reporter ions, and sub-spectrum direct/modified cosine core ranking).
     - **Lane 2 (Two-Donor Complementary Piece Completion):** Sub-spectrum anchor retrieval (`Path 2A`) + multi-polarity cleavage ion / neutral-loss pair scan (`Path 2B`) over strictly V4-clean `library_open_v2` (`379,638` keys with precomputed peak CSR) + open curated DB (`COCONUT | LOTUS | pc_literature >= 2`, `1.94M` total donors, ZERO `pc_sids`) + V4-clean hydrolyzed parts, forming exact-formula amide (including imide fallback), ester, and acetal conjugates.
   - Evaluate strictly blind (`FormulaHead ±20ppm` on CPU) AND oracle-formula on `z_np` (`204q`, `96q >= 500 Da`), `W1 C3/np` (`97q`, `15q >= 500 Da`, `15` hard `generated.parquet` misses), and masked-truth `enveda-np-examples` (`250q`, `46q >= 500 Da`).
   - Hard kill gate: GO to GPU scoring if blind L1+L2 adds `>= 10` NEW `z_np` truths (`>= 2` at `>= 500 Da`) OR reaches `>= 20%` of `W1 C3/np` / masked `np-ex` misses at `<= 2.5 min / 400q` CPU; **STOP before GPU scoring if `< 5` new blind `z_np` hits** and document exact failure loci honestly.

### Pre-Run Predictions & Analytic Compute Budget
- **Part 1:** Expected `~1,500–3,000` paired `enveda-180` + Orbitrap molecules (`< 50` DB-NP) in `< 15s` CPU / `< 1 GB` RAM.
- **Part 2:**
  - Compute budget: `ModularNPIndex` load `~20–30s`, `~4–5 GB` peak anon; `FormulaHead` CPU (`454q`) `~180–240s`; assembly (`454q`) `~70–130s` (`<= 2.5 min / 400q` on 4 CPUs). Declared `--mem 10G --threads 4` via `cpujob`.
  - Reachability prediction (informed by pre-build V4-clean ceiling check `z_np = 39/204`, `W1 C3/np = 45/97`, `envnp_250 = 109/250`): expected `9–16` blind `z_np` hits (`2–4` heavy), `18–28` blind `W1 C3/np` hits, `45–65` blind `envnp_250` hits.

### Compliance
ZERO sealed `H2` access, ZERO NIST, ZERO `pc_sids`, strict V4-clean library (`data/cache/specgen_v4_donor_store_v4clean`, `379,638` keys, `0` V4 overlap), and strict per-query `exclude_ik14s` blocking every query's own truth key from core, donor, hydrolyzed-part, and spectral lookups.

### Measured Results (2026-12-03)

Cited receipts (temporary parquets and scripts removed after recording):
- `data/tmp/modular_np_20261203/part1_timstof_falsifier.json`
- `data/tmp/modular_np_20261203/anatomy.json` (`mlq 31959`)
- `data/tmp/modular_np_20261203/eval_modular_np_v2.json` (`mlq 32011`)

#### 1. Part 1 — Acquisition-Cell Transport Data Falsifier (`library_open_v2`, 2,579,713 HR Zero-NIST Spectra, 413,901 Molecules)

| Slice (distinct `key` == distinct `ik14`, HR) | Total `timsTOF` | Total non-`timsTOF` | **Paired Any** | Same-Pol | Same-Adduct | Pos / Neg | Orbitrap / QTOF | DB-NP (`COCONUT\|LOTUS`) | `e180` Non-NP | Heavy `>= 500 Da` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `library_open_v2` (all incl. `envnp-250`) | `183,706` | `226,569` | **`2,528`** | `2,510` | `2,490` | `2,274 / 1,149` | `2,521 / 250` | `246` | `2,268` | `46` (`42` NP) |
| **`library_open_v2` (excl. `envnp-250`, train-safe)** | `183,456` | `226,569` | **`2,278`** | **`2,261`** | **`2,243`** | `2,043 / 1,006` | `2,274 / 7` | **`10` (`0.44%`)** | **`2,268` (`99.56%`)** | **`0`** |
| Cross-check raw `competition/train.parquet` | `183,191` | — | `2,538` (`2,288` excl. `envnp`) | — | — | — | — | — | — | — |
| Cross-check `enveda180_zenodo` ∩ `lib_v2` non-timsTOF | `184,088` | — | `2,299` (excl. `envnp`) | — | — | — | — | — | — | — |

- **Verdict (Part 1):** **CONDITIONAL GO** on raw pair count (`2,278` training-safe / `2,528` total `>= 2,000`), primarily `enveda-180` timsTOF paired with `pluskal_ms2` (`2,472` keys) and `gnps` (`1,013` keys) Orbitrap spectra. **CRITICAL CAVEAT:** **`99.56%`** (`2,268/2,278`) of training-safe pairs are non-NP `enveda-180` molecules (`10` DB-NP, `0` `>= 500 Da`, only `7` QTOF). Any Orbitrap->timsTOF transport model MUST be strictly **chemistry-blind peak/intensity/CE-level transport** (not a whole-spectrum neural generator that would re-learn the `e180` chemistry shortcut).

#### 2. Part 2 — Parts-Not-Wholes Modular NP Assembler (`src/casmi/generate/modular_np.py`, `<= 32` unique `metric_key`s/query)

**A. Strict V4-Clean Theoretical Reachability Ceiling (1–2-step tailoring OR 1-cut amide/ester/acetal, excluding truth key):**

| Panel | `DB_NP` (`466k`) | `DB_NP U lib_v4clean` (`380k`) | **`DB_lit2 (1.58M) U lib_v4clean`** | `DB_ALL (91M) U lib_v4clean` |
|---|---:|---:|---:|---:|
| `z_np` (`204q`, `96 >= 500 Da`) | `4` (`2.0%`, `1` heavy) | `37` (`18.1%`, `10` heavy) | **`39` (`19.1%`, `11` heavy)** | `50` (`24.5%`, `16` heavy) |
| `W1 C3/np` (`97q`, `15 >= 500 Da`) | `40` (`41.2%`, `11` heavy) | `43` (`44.3%`, `11` heavy) | **`45` (`46.4%`, `11` heavy)** | `51` (`52.6%`, `12` heavy) |
| `envnp_250` (`250q`, `46 >= 500 Da`, masked) | `95` (`38.0%`, `31` heavy) | `101` (`40.4%`, `31` heavy) | **`109` (`43.6%`, `32` heavy)** | `123` (`49.2%`, `36` heavy) |

**B. Measured Blind (`FormulaHead ±20ppm`) & Oracle Recovery at `<= 32` Unique Proposals (`mlq 32011`, `1,943,347` V4-clean donors):**

| Panel | Mode | `k=8` | `k=16` | **`k=32`** | **Heavy `>= 500 Da` (`@32`)** | **NEW vs Existing Union** | Lane Breakdown (`@32`) | Cold / Warm 1-CPU (`ms/q`) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `z_np` (`204q`) | **Blind** | `2` | `3` | **`3 (1.5%)`** | **`1/96` (`qid=221811` Rank-1)** | **`2` (`1` heavy)** vs `v4` (`17` oracle / `13-16` blind) | `L2_analog=2, L2_cleavage=1` | `1083.7` (`1.81 min/400q` 4-CPU) |
| `z_np` (`204q`) | Oracle | `2` | `3` | `3 (1.5%)` | `1/96` | `2` (`1` heavy) | `L2_analog=2, L2_cleavage=1` | `401.5` (`2.68 min/400q` 1-CPU) |
| `W1 C3/np` (`97q`) | **Blind** | `7` | `10` | **`17 (17.5%)`** | **`4/15` (`26.7%`)** | **`1/15` (`6.7%`)** vs 9,116-cand `generated.parquet` (`qid=1861` Ochratoxin A) | `L2_clv=6, L2_an=4, L1_an=4, L1_nl=3` | `416.3` (`0.69 min/400q` 4-CPU) |
| `W1 C3/np` (`97q`) | Oracle | `7` | `10` | `17 (17.5%)` | `4/15` (`26.7%`) | `1/15` | `L2_clv=6, L2_an=4, L1_an=4, L1_nl=3` | `68.1` (`0.45 min/400q` 1-CPU) |
| `envnp_250` (`250q`, masked) | **Blind** | `20` | `27` | **`48 (19.2%)`** | **`17/46` (`37.0%`)** (`C2: 11/25 = 44.0%`) | `48` standalone masked-truth | `L2_clv=19, L1_nl=14, L2_an=8, L1_an=7` | `393.0` (`0.65 min/400q` 4-CPU) |
| `envnp_250` (`250q`, masked) | Oracle | `20` | `27` | `49 (19.6%)` | `17/46` (`37.0%`) | `49` standalone masked-truth | `L2_clv=19, L1_nl=15, L2_an=8, L1_an=7` | `47.5` (`0.32 min/400q` 1-CPU) |

- **Notable blind exact recoveries (`<= 32` proposals):**
  - `z_np` `qid=221811` (`C27H41N3O8`, `535.3 Da`, **Rank 1**, `lane2_analog`, NEW beyond `SpecGen v4` blind `0/96` heavy!), `qid=55540` (`C22H33N3O7S`, acyl-glutathione, **Rank 1**, `lane2_cleavage`), `qid=215574` (`C23H32N2O6`, **Rank 16**, `lane2_analog`, NEW).
  - `W1 C3/np` `qid=661` (`C54H92O23`, **`1,108.6 Da` saponin**, **Rank 3**, `lane2_cleavage`), `qid=1861` (`C20H18ClNO6`, **Ochratoxin A**, **Rank 10**, `lane2_cleavage`, **rescuing 1/15 hard misses from 9,116-cand `generated.parquet`**), `qid=2061` (`C28H32O16`, `624.2 Da` rutinoside, **Rank 9**).

#### 3. Exact Failure-Locus Autopsy (`mlq 32001`) & Kill-Gate Verdict
- **Why `z_np` hit only `3/204` (`2` NEW) — STOP BEFORE GPU SCORING (`2 < 5` gate):**
  1. **Donor/core presence locus (80.9% of `z_np`):** `165/204` `z_np` molecules lack any 1–2-step tailoring core or amide/ester/acetal piece-pair inside the entire `1.94M` V4-clean store (`DB_NP` alone holds only `4/204` = `2.0%`!), because `z_np` (`152` GNPS, `45` SpectraVerse) was selected with `db_skel=False` and consists largely of combinatorial imides, polyamines, sulfonolipids, and N-acyl glucuronamides (`C6H10O7 + amine`, not O-glycosides).
  2. **Spectral-anchoring locus (dominant among the `39` present `z_np` cases):** Even among the `36` `z_np` queries whose two amide/ester halves exist in `1.94M` donors, our sparse peak inverted index retrieves an anchor piece in top-64 on only **`3/36` (`8.3%`)** — and even trained `SpecEmbed-ANN v2` top-64 recalls only **`1/36` (`2.8%`)** L2 pieces and **`0/12` (`0.0%`)** L1 cores! Without a learned **conjugate-spectrum -> free-donor** retriever, blind pairing over `48–96` formula isomers cannot land in `<= 32` proposals.
  3. **Formula-routing locus (NOT the bottleneck here):** Blind `FormulaHead` (`3/204` `z_np`, `17/97` `W1 C3/np`, `48/250` `envnp_250`) recovered `98–100%` of oracle-formula hits (`3/3`, `17/17`, `48/49`).
- **Why real `timsTOF` NPs (`enveda-np-examples` / `W1 C3/np`) behave completely differently from `z_np`:**
  - Real `timsTOF` NPs have **`43.6%` (`109/250`)** V4-clean modular reachability (**`69.6%` = `32/46` at `>= 500 Da`!**), and **`100%` (`36/36` L1, `20/20` L2)** of bucket-present `W1 C3/np` targets chemically reconstruct the exact `metric_key`. Even heuristic CPU assembly already reaches **`19.2%` (`48/250`)** blind overall and **`37.0%` (`17/46`)** blind at **`>= 500 Da`** (`C2` heavy `44.0%`, `C3` heavy `26.7%`) in `< 1 min / 400q` on 4 CPUs.
  - The remaining gap on real `timsTOF` NPs (`17/97` -> `45/97` on `W1 C3/np`) is purely **core/donor retrieval & ranking** (`25/36` L1 cores detected by NL/subspec, `7/20` L2 pieces in subspec top-64) — motivating a **learned hydrolysis-pair donor retriever** (`MS2(conjugate) -> embedding(core/donor)`) as the clean next step rather than blind GPU scoring on `z_np`.

#### 4. Compute & Memory Telemetry
- `mlq 31959` (`modular-np-anatomy`): exit `0`, `7s`, peak anon `0.69 GB` (of `6G`).
- `mlq 31965` (`modular-np-ceiling`): exit `0`, `8s`, peak anon `1.27 GB` (of `6G`).
- `mlq 32001` (`modular-np-autopsy`): exit `0`, `77s`, peak anon `4.19 GB` (of `10G`).
- `mlq 32011` (`modular-np-eval-v2`): exit `0`, `497s` (loading `1.94M` index `18.5s` + 6 panel/mode passes = `1,102` query assemblies), peak anon `4.87 GB` (of `10G`); warm 1-CPU throughput `47.5–68.1 ms/q` (`0.32–0.45 min / 400q`), cold 1-CPU `393–416 ms/q` (`~0.65 min / 400q` on 4 CPUs).
- Tests & lint: `3/3` PASS (`tests/test_modular_np.py`, `1.48s`), `ruff check` clean.
