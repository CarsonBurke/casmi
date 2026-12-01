---
date: 2026-12-01
line: forward-v6
arm: richlosses-phase0
status: completed
result: "PHASE 0 KILL-GATE TRIGGERED (DECISIVE FALSIFICATION, ZERO TRAINING WASTED): Adding 20 stoichiometrically-gated neutral losses (CO, CO2, NH3, CH3OH, HCOOH, C2H4O2, CH2O, C2H2O, H2O+CO2, 2CO, H2O+NH3, 3H2O, CH4, C2H4, HCN, SO3, H3PO4, C6H10O5, C2H6O, CONH3; proton+carrier) on top of Forward-v5 BASE42 FAILS the >=+3-5pp clean explained_w + positive truth-rival separation gate on BOTH H1-k128 and NP500-k128. Compact 63-item tables lift truth explained_w by only +0.57..+0.76pp on H1 (0.6794->0.6869, sep +0.0001..+0.0005, <50% unchanged 16.67%) and +0.90..+1.64pp on NP500 with STRICTLY NEGATIVE truth-rival separation (-0.0035..-0.0064); even ALL 20 losses x H={-1,0,+1} (162 items, 3.86x) yield only +1.80pp on H1 (sep -0.0027) and +4.86pp vs +5.71pp rival lift on NP500 (sep -0.0117), and only +1.17pp on H1 [M+Na]+ (sep -0.0060, <50% unchanged 58.8%). Forensic anatomy of unexplained truth peaks revealed the TRUE causes: (1) MolStore 2-cut subformulas ALREADY cover single-bond/ring neutral losses so extra -L columns act as unstructured 3-cut rival-favoring matchers; (2) H1 [M+Na]+ (43.7% base) & [M+Cl]- (41.8% base) unexplained mass is Orbitrap FT electronic noise / inorganic background peaks with non-organic mass defects on barely-fragmenting precursors; (3) NP500 [M+Na]+ (44.9% base) has 11.39% intensity ABOVE pmz (primarily [M+Na+1] C13 precursor isotopes at pmz+1.003 Da = 3.6-9.8% scan weight + QTOF precursor ringing sidelobes)."
topics: forward-model, eval-protocol, spectrum-density, instrument-shift
code: scripts/forward_v6/phase0_audit.py, scripts/forward_v6/phase0_anatomy.py, tests/test_fwd6_phase0_audit.py
scratch: data/tmp/fwd6_richlosses_20261201
---

## 2026-12-01 · Forward-v6-RichLosses Phase 0: Zero-Training Coverage & Forensic Unexplained-Peak Audit

### Hypothesis & Preregistered Phase 0 Gate

- **Hypothesis:** `Forward-v5`'s 42-item table (`H_SHIFTS {-3..+3} x {0, 1, 2 H2O} x {proton, carrier}`) leaves ~30–34% of observed peak weight unexplained on `NP500-k128` / `H1-k128` (and ~55–57% on `[M+Na]+`), causing `[M+Na]+` / `[M+NH4]+` collapse. Adding stoichiometrically-gated chemical neutral losses (`CO`, `CO2`, `NH3`, `CH3OH`, `HCOOH`, `C2H4O2`, `CH2O`, `C2H2O`, `H2O+CO2`, `2CO`, `H2O+NH3`, `3H2O`, `CH4`, `C2H4`, `HCN`, `SO3`, `H3PO4`, `C6H10O5`, `C2H6O`, `CONH3`; gated strictly by `C >= dC, N >= dN, O >= dO, P >= dP, S >= dS, H_ion >= 0`) plus carrier-retaining channels should unlock `>= +3–5 pp` clean `explained_w` lift with strictly positive truth-minus-rival separation (`sep_lift > 0`).
- **Gate to proceed to Phase 1 GPU training:** `>= +3–5 pp` clean `explained_w` lift on `NP500-k128` / `H1-k128` with strictly positive truth-minus-rival separation (`sep_lift > 0`). If falsified, stop before spending GPU training compute and diagnose the actual unexplained peaks.

### Compute & Telemetry Receipts

| Stage | mlq Job | Wall | Peak VRAM (decl) | Peak Anon (decl) | Artifact |
| --- | --- | --- | --- | --- | --- |
| Phase 0 20-Loss Coverage Audit (`h1-k128` + `np500-k128`) | `31284` | `124 s` | `0.72 GiB` (`4.0`) | `1.2 GiB` (`6.0`) | `data/tmp/fwd6_richlosses_20261201/phase0_audit.json` |
| Unexplained Truth Peak Anatomy (`h1-k128` + `np500-k128`) | `31285` | `18 s` | `<1.0 GiB` (`2.0`) | `1.1 GiB` (`2.5`) | `data/tmp/fwd6_richlosses_20261201/unexp_anatomy.json` |

### Measured Coverage & Truth-vs-Rival Separation (`phase0_audit.json`)

| Panel / Combo | Items | Truth `explained_w` | `Truth Lift` | `Rival Lift` | `Sep (T - R)` | Bag Win% | Truth `<50%` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **H1-k128 (`126` truth bags) BASE42** | `42` | `0.6794` | `0.00000` | `0.00000` | `0.00000` | — | `16.67%` |
| `top7_H0_56items` (CO,CO2,NH3,CH3OH,HCOOH,C2H4O2,CH2O; H=0) | `56` | `0.6851` | `+0.00567` | `+0.00473` | `+0.00049` | `27.0%` | `16.67%` |
| `top10_H0_62items` (+C2H2O, H2O+CO2, 3H2O; H=0) | `62` | `0.6869` | `+0.00756` | `+0.00681` | `+0.00011` | `27.8%` | `16.67%` |
| `top3_H1_60items` (CO,CO2,NH3; H=-1,0,+1) | `60` | `0.6859` | `+0.00658` | `+0.00610` | `-0.00015` | `26.2%` | `16.67%` |
| `top7_H1_84items` (top7; H=-1,0,+1) | `84` | `0.6877` | `+0.00831` | `+0.00823` | `-0.00065` | `23.8%` | `16.67%` |
| `top10_H1_102items` (top10; H=-1,0,+1) | `102` | `0.6917` | `+0.01238` | `+0.01271` | `-0.00120` | `27.8%` | `16.67%` |
| `all20_H1_162items` (all 20 losses; H=-1,0,+1) | `162` | `0.6974` | `+0.01802` | `+0.01956` | **`-0.00270`** | `31.8%` | `16.67%` |
| **NP500-k128 (`475` truth bags) BASE42** | `42` | `0.7008` | `0.00000` | `0.00000` | `0.00000` | — | `17.29%` |
| `top7_H0_56items` | `56` | `0.7098` | `+0.00900` | `+0.01239` | **`-0.00351`** | `24.0%` | `16.46%` |
| `top10_H0_62items` | `62` | `0.7145` | `+0.01374` | `+0.01647` | **`-0.00393`** | `26.5%` | `15.42%` |
| `top3_H1_60items` | `60` | `0.7172` | `+0.01641` | `+0.02388` | **`-0.00643`** | `22.7%` | `14.79%` |
| `top7_H1_84items` | `84` | `0.7216` | `+0.02078` | `+0.02758` | **`-0.00668`** | `25.1%` | `14.17%` |
| `top10_H1_102items` | `102` | `0.7306` | `+0.02986` | `+0.03577` | **`-0.00807`** | `27.8%` | `13.13%` |
| `all20_H1_162items` | `162` | `0.7494` | `+0.04859` | `+0.05705` | **`-0.01167`** | `26.5%` | `11.67%` |

#### Adduct-Stratified Highlights (`BASE42` -> `all20_H1_162items`)

- **H1 `[M+H]+` (`n=33`):** `0.7710 -> 0.7932` (`+2.23 pp`, `Sep -0.0023`).
- **H1 `[M-H]-` (`n=35`):** `0.7580 -> 0.7818` (`+2.37 pp`, `Sep -0.0012`).
- **H1 `[M+NH4]+` (`n=18`):** `0.7779 -> 0.7966` (`+1.88 pp`, `Sep -0.0029`).
- **H1 `[M+Na]+` (`n=17`):** `0.4295 -> 0.4412` (**only `+1.17 pp`**, `Sep -0.0060`, `<50%` unchanged `58.8%`).
- **H1 `[M+Cl]-` (`n=9`):** `0.4752 -> 0.4818` (**only `+0.65 pp`**, `Sep -0.0056`, `<50%` unchanged `44.4%`).
- **NP500 `[M+Na]+` (`n=54`):** `0.4841 -> 0.5425` (`+5.85 pp`, `Sep +0.0084`, `<50% 50.9% -> 34.5%` — the ONLY adduct slice with positive separation, while `[M+H]+`, `[M-H]-`, `[M+NH4]+`, `[M+CH2O2-H]-` all go strongly negative `-0.0135..-0.0225`!).

### Forensic Anatomy of Unexplained Truth Peaks (`unexp_anatomy.json`)

| Panel / Adduct | Scans | `BASE42` | `> pmz` | `C13 / 2*C13` | `H +/-4,5` | `< 100 Da` | `Rem >=100 Da` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H1 `[M+H]+` | `458` | `79.46%` | `1.24%` | `0.55%` | `0.44%` | `6.93%` | `10.51%` |
| H1 `[M-H]-` | `565` | `77.66%` | `0.29%` | `0.49%` | `0.39%` | `6.82%` | `14.29%` |
| H1 `[M+NH4]+` | `188` | `78.08%` | `0.23%` | `0.12%` | `0.62%` | `6.01%` | `14.94%` |
| **H1 `[M+Na]+`** | `204` | **`43.73%`** | `0.47%` | `0.00%` | `1.08%` | **`22.17%`** | **`32.48%`** |
| **H1 `[M+Cl]-`** | `84` | **`41.79%`** | `0.26%` | `0.00%` | `0.62%` | **`14.59%`** | **`42.74%`** |
| **NP500 `[M+H]+`** | `2099` | `61.16%` | **`6.26%`** | `2.12%` | `1.67%` | `2.08%` | `25.95%` |
| **NP500 `[M+Na]+`** | `848` | **`44.89%`** | **`11.39%`** | `0.67%` | `2.41%` | `0.79%` | `38.74%` |

Direct inspection of individual low-coverage `[M+Na]+` truth scans revealed:
1. **H1 `[M+Na]+` & `[M+Cl]-`:** Sodiated/chlorinated precursors in Orbitrap HCD barely dissociate; the spectrum consists of the intact precursor plus 8–17 tiny **Orbitrap FT electronic noise / inorganic background peaks with chemically impossible mass defects** (e.g., `bag=78`: `80.3223, 58.7475, 95.1163, 180.7478, 68.643, 200.624`; `bag=101`: `68.2621, 352.9215, 137.5102, 321.5543`). Because `peak_w` is `sqrt(I)`-normalized, tiny baseline noise peaks absorb `55–70%` of the spectrum's weight.
2. **NP500 `[M+Na]+`:** `11.39%` of total weight sits **above `pmz`**, dominated by the **`[M+Na+1]` C13 precursor isotope** (`pmz + 1.003 Da`, `3.6–9.8%` of total scan weight!) and **QTOF precursor ringing/saturation sidelobes** (`pmz +/- 0.15..0.5 Da`).

### Decision & Next Physics Direction

- **STOP `Forward-v6-RichLosses` before Phase 1 training.** Expanding `ITEMS` with extra neutral losses fails the Phase 0 gate cleanly and would hurt rival separation.
- **What WILL actually attack the true physics bottlenecks discovered here:**
  1. **Adduct-aware & mass-defect-aware `PeakNoise` / precursor-sidelobe & FT-noise suppression** (explicitly recognizing non-organic mass defects and QTOF precursor ringing sidelobes `|mz - pmz| in (0.01, 1.2)` so sparse `[M+Na]+`/`[M+Cl]-` scans aren't swamped by FT noise).
  2. **Precursor/fragment C13 isotope matching (`+1.00335 Da`)** on QTOF/NP500 where `[M+Na+1]` alone is `3.6–9.8%` of scan weight (`11.39%` above `pmz`).
