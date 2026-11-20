# Omni inputs: types and pictures

What each input of the omni network ([diagrams.md](diagrams.md), graph 1) is, as a pseudo-type, with a worked
example. Source of truth: `casmi.omni.contracts` (`OmniShape.fields`, `Units`, `Edits`, `EdgeTable`) and
`casmi.e2s.kpack.PackShape.fields`, on branch `omni-one`. Snapshot 2026-11-16.

In the code every input is a field of one flat packed batch: fixed capacities, real entries first, ragged lists as
counts plus offsets. The types below show what one entry means; the code's field names are given in comments. Shapes
use `N_atoms`, `N_peaks` and so on for counts. `ELEMENTS` has 16 entries:
C, H, N, O, P, S, F, Cl, Br, I, Si, B, Se, Na, K, As.

```mermaid
flowchart TD
    subgraph RAW["Raw data"]
        RS["Spectrum row (competition / library)"]
        SM["Structure: database row or generated product"]
        SRC["Source membership, literature count"]
    end
    subgraph PACK["Packed batch: host buffer, one copy to the GPU"]
        SL["SpectrumSlot + peaks"]
        QU["Query: the slots of one structure"]
        MG["MolGraph"]
        FG["Fragments → FormulaRows"]
        LT["LatticeRows"]
        PI["PriorInputs"]
        IN["Instances: molecule × slot"]
        UN["MatchingUnit (training)"]
    end
    subgraph DEV["Built on the GPU inside the step"]
        IT["Items: row × 42 columns × 3 isotope orders"]
        ED["Edges: (item, peak) within tolerance"]
    end
    subgraph PARTS["Network parts"]
        Q["Q"]
        S["S"]
        E["E"]
        R["R"]
        P["Prior"]
    end
    RS --> SL --> QU
    SM --> MG --> FG
    MG --> LT
    SRC --> PI
    QU & MG --> IN --> UN
    FG & LT --> IT --> ED
    SL --> ED
    QU --> Q
    MG & FG & LT --> S
    IN --> E
    ED --> E & R
    PI --> P
```

## Worked example

Molecule `BEMXSDCCPIIFLY`, `O=C1CN(C(=O)c2ccc3cc[nH]c3c2)CCCN1`, C14H15N3O2: an indole-6-carbonyl amide of a
1,4-diazepan-2-one. In `train.parquet` it has three Enveda-180 timsTOF [M+H]+ spectra (precursor 258.1233) and 20
Orbitrap spectra from GNPS and Pluskal. A hidden-test query looks like the three timsTOF spectra. The peak
readings below come from this page's own check: the real fragment enumerator (`molstore.process_smiles`) and item
table (`gpumatch.item_table`, [M+H]+, 30 ppm), with isotope centroids approximated as +1.00336 per order. They are not
model output.

## 1. Spectrum

The raw row as the competition ships it (test.parquet adds no structure columns):

```python
class RawSpectrum:                      # one row of train/test.parquet
    molecule_id: str                    # test: the query id; train: inchikey14 + smiles columns instead
    spectrum_id: str
    ms2_mzs: list[float]                # sorted m/z
    ms2_normalized_intensities: list[float]   # base peak = 1
    base_peak_intensity: float
    adduct: str                         # "[M+H]+", "[M-H]-", "[M+Na]+", ...
    ionization_mode: str                # "positive" | "negative"
    instrument_type: str                # "timsTOF", "Orbitrap", ...
    precursor_mz: float
    collision_energy_ev: list[float] | None   # [20.0] or [20.0, 40.0, 60.0] for stepped; None = unknown
```

What the network reads, one slot per (query, spectrum) pair:

```python
class SpectrumSlot:                     # s_* fields, one per distinct (query, spectrum)
    adduct: int                         # s_adduct: index into the run's adduct vocabulary
                                        #   -> adduct class: protonated | metal | solvent | deprotonated | anion
    domain: int                         # s_domain: timstof qtof orbitrap itft iontrap qqq unknown other
    charge: int8                        # s_charge
    ce: f32[6]                          # s_ce: collision energies in eV, NaN for absent (stepped = several)
    precursor_mz: f64                   # s_pmz
    carrier_mass: f64                   # s_carrier_mass: Na, K, NH4, formate...; NaN when the adduct has no carrier
    carrier_h: int8                     # s_carrier_h
    n_peaks: int32                      # s_peaks: peaks shipped
    n_raw_peaks: int32                  # s_raw_peaks: peaks before any cap (> n_peaks means the slot was cut)
    query: int32                        # s_query: which query the slot belongs to (slots of a query contiguous)
    drop: uint8                         # s_drop: acquisition-dropout bits (domain 2, adduct 4); always 0 in omni (C5)
    # s_lib (which library the spectrum came from) still exists in the layout, but no arm reads it.

class Peak:                             # p_* fields, m/z order within a slot
    mz: f64                             # p_mz
    w: f32                              # p_w = intensity ** 0.5, normalised per spectrum
```

The example's three timsTOF spectra, binned to 10 Da (exact peaks in the table below):

```mermaid
xychart-beta
    title "BEMXSDCCPIIFLY, timsTOF [M+H]+, 20 eV"
    x-axis "m/z bin start" [20, 100, 110, 140, 170, 180]
    y-axis "relative intensity" 0 --> 1
    bar [0, 0, 0, 1.0, 0.008, 0.007]
```

```mermaid
xychart-beta
    title "40 eV"
    x-axis "m/z bin start" [20, 100, 110, 140, 170, 180]
    y-axis "relative intensity" 0 --> 1
    bar [0.054, 0.53, 1.0, 0.452, 0, 0]
```

```mermaid
xychart-beta
    title "Stepped 20/40/60 eV"
    x-axis "m/z bin start" [20, 100, 110, 140, 170, 180]
    y-axis "relative intensity" 0 --> 1
    bar [0.007, 0.069, 0.257, 1.0, 0.008, 0.007]
```

| m/z | 20 eV | 40 eV | stepped | reading |
|---|---|---|---|---|
| 21.79 | | .054 | .007 | no item; non-chemical mass defect: noise (Q's per-peak gate) |
| 109.040 | | .53 | .069 | C5H5N2O+ (−1.3 ppm): fragment row C5H7N2O2 (3 cuts, diazepanone side), H shift −1, one water loss |
| 116.050 | | 1.0 | .257 | C8H6N+ (+4.5 ppm at 40 eV, +9 stepped): fragment row C8H6N, the indole side of the C4–C6 bond. Three other items fall within 30 ppm. One is an exact tie: the C8H5NO row with shift +2 and one water loss is the same ion |
| 117.054 | | | .049 | the ¹³C (isotope order 1) item of the C8H6N row (+11 ppm), with four rival items within 30 ppm |
| 144.044 | 1.0 | .452 | 1.0 | C9H6NO+ (−0.6 to −3.4 ppm): fragment row C9H6NO, the indole-6-carbonyl acylium from the amide cut. Its only isotope-0 item |
| 144.054 | .097 | | .091 | no fragment item within 30 ppm. At 30 ppm, two subformulas fit through their plain proton item: C8H5N3 (−13 ppm) and C10H7O (−22 ppm). The rule selects both as **lattice rows**. Whether either is real chemistry is what psi(c)·e(u, a) has to learn |
| 149.995 | | .054 | .007 | no item: noise |
| 179.743, 181.624 | .008, .007 | | .008, .007 | no item; non-chemical mass defect: noise |

What the example shows:
- **The energies carry separate evidence.** 144 dominates at 20 eV. At 40 eV it falls behind its CO loss (116) and
  the diazepanone-side ion (109). This is the barrier/temperature behaviour the kinetics head models.
- **The stepped spectrum is roughly the energies combined**, which is why Q down-weights it (rho_x).

## 2. Query

```python
class Query:                            # one structure's evidence; candidate-independent
    slots: list[SpectrumSlot]           # 1-9 spectra at test (drawn from that distribution in training)
                                        # every peak of every spectrum; one Q token per spectrum
```

Q reads only this. No candidate and no library enters, so its outputs (z, u offsets, rho_x, g_p, q_p) cannot
depend on which structure is being scored. A spectrum read by two queries in one batch is shipped twice, since z
depends on the query's other spectra.

```mermaid
flowchart LR
    S20["slot: 20 eV, 4 peaks"] --> Q["Q trunk"]
    S40["slot: 40 eV, 5 peaks"] --> Q
    SST["slot: stepped, 10 peaks"] --> Q
    Q --> Z["z (d_z = 16)"]
    Q --> PS["per slot: du1, du2, dr[8], floor_shift, rho_x"]
    Q --> PP["per peak: gate g_p, state q_p (d_q = 64)"]
```

## 3. Candidate structure

```python
class MolGraph:                         # drawn: stereo removed, no tautomer search; one per distinct store row
    atom_feat: i8[N_atoms, 9]           # element idx, degree≤6, H≤4, charge+2, aromatic, n rings≤3,
                                        #   smallest ring≤9, hybridisation code, valence≤6
    bonds: i16[N_bonds, 2]              # atom index pairs
    bond_feat: i8[N_bonds, 3]           # type (1 single, 2 double, 3 triple, 4 aromatic), conjugated, in ring
    formula: i16[16]                    # counts over ELEMENTS
    # read from graph_drawn by sid (docs/data.md); generated products carry the same arrays
```

The example, heavy atoms by RDKit index. The dashed edges are the two single cuts behind the 144 and 116 peaks:

```mermaid
flowchart LR
    subgraph AC["acyl-indole side of the amide bond"]
        C4["4 C"] === O5["5 O"]
        C4 --- C6["6 c"]
        C6 --- C7["7 c"] --- C8["8 c"] --- C9["9 c"] --- C10["10 c"] --- C11["11 c"] --- N12["12 nH"] --- C13["13 c"] --- C14["14 c"] --- C6
        C13 --- C9
    end
    subgraph DZ["diazepanone side"]
        O0["0 O"] === C1["1 C"]
        C1 --- C2["2 C"] --- N3["3 N"] --- C15["15 C"] --- C16["16 C"] --- C17["17 C"] --- N18["18 N"] --- C1
    end
    N3 -. "bond 3, amide N3–C4: 1-cut fragment {4, 5, 6-14} = C9H6NO → 144" .- C4
    C4 -. "bond 5, C4–C6: 1-cut fragment {6-14} = C8H6N → 116" .- C6
```

| atom | element | atom_feat |
|---|---|---|
| 0 O | O | `[3, 1, 0, 2, 0, 0, 0, 2, 2]` |
| 3 N (amide) | N | `[2, 3, 0, 2, 0, 1, 7, 2, 3]` |
| 4 C (carbonyl) | C | `[0, 3, 0, 2, 0, 0, 0, 2, 4]` |
| 9 c (ring fusion) | C | `[0, 3, 0, 2, 1, 2, 5, 2, 4]` |
| 12 nH | N | `[2, 2, 1, 2, 1, 1, 5, 2, 3]` |

## 4. Fragments, formula rows and items

```python
class Fragment:                         # frag_* fields; ≤ 3 bond cuts, enumerated in numba from the graph
    atoms: u128                         # frag_lo, frag_hi: atom bitmask
    n_cuts: i8                          # frag_cuts: 1-3
    cut_bonds: i16[3]                   # frag_cut_bonds: bond indices, padded
    formula_row: i32                    # frag_formula: index of its FormulaRow

class FormulaRow:                       # formulas, formula_mass; mass order within a molecule
    formula: i16[16]                    # several fragments share one row (~638 fragments → ~262 rows a molecule)
    mass: f64

# Built on the device: each row's ion hypotheses.
Item = (row, column, isotope_order)
#   column = H shift (−3..+3) × water losses (0..2) × carrier (proton | adduct carrier) = 7 × 3 × 2 = 42 columns
#   isotope_order = 0 monoisotope, 1 and 2 the exact +1/+2 centroids (computed from the formula, not learned)
```

The item's ion is the row plus (shift + 1) H minus the water losses (proton column), or the row plus the carrier.
In the example:
- **144.044** is the item (C9H6NO row, shift −1, no loss, iso 0). The row's one fragment is {4, 5, 6-14}: one cut,
  the amide bond.
- **116.050** is the item (C8H6N row, shift −1, iso 0). The row's fragment is {6-14}: one cut, C4–C6.
- **117.054** is the same column at iso 1.
- **109.040** is the item (C5H7N2O2 row, shift −1, one water loss, iso 0). Four 3-cut fragments share this row. Each
  is the diazepanone ring plus C4=O5 with one ring CH2 cut out, for example {0, 1, 3, 4, 5, 15-18} from cuts
  C1–C2, C2–N3 and C4–C6. Pooling to formula rows makes them one row.

The molecule has 279 fragments, which pool to 134 formula rows.

Fragments pool to formula rows before anything spectrum-dependent. S then emits each row's kinetic numbers per
adduct class: alpha and kappa per column, a barrier E, eta, and w[8].

## 5. Lattice rows

```python
class LatticeRow:                       # lattice, lattice_mass; per instance, mass order
    formula: i16[16]                    # a subformula u ≤ M of the candidate's formula that no fragment item reaches
    # selected: it annotates an observed peak of this instance's spectrum (scored and matched)
    # sampled:  a uniform draw of 64 from the unselected lattice (normaliser only, weight log(unseen / 64))
    # i_lattice, i_lattice_rest, i_lattice_unseen: per instance its selected, sampled and total unseen counts
```

The lattice is the box of every u with u_e ≤ M_e for each element. For C14H15N3O2 that is 15·16·4·3 = 2,880
subformulas before the validity cut. A lattice row is valued as psi(c) × e(u, a): a molecule factor times a
subformula-and-adduct factor. The rest of the unseen box is summed exactly on the device (`lattice_norm`) and never
materialised. Rows a fragment reaches are never also lattice rows.

```mermaid
flowchart LR
    BOX["Box u ≤ M<br/>C14H15N3O2: 2,880 subformulas"] --> REACH["Reached by a fragment item<br/>(C9H6NO, C8H6N, ...)"]
    BOX --> SEL["Selected lattice rows:<br/>annotate a peak, no fragment reaches<br/>(here C8H5N3 and C10H7O at 144.054)"]
    BOX --> UNS["Unseen rest: 64 sampled per training instance;<br/>the exact normaliser sums them all"]
```

## 6. Prior inputs

```python
class PriorInputs:                      # m_class, m_lit; per molecule
    source_class: u8                    # natural (COCONUT ∪ LOTUS) | pubchem_lit | pubchem | generated_one | generated_deep
    literature: f32                     # literature count; enters as min(log1p(lit), cap)
```

Six scalars: beta per class and gamma. No NP-likeness or learned plausibility term, because those failed on the LB.
No candidate carries a has-spectrum flag.

## 7. Own reference spectra

```python
class OwnReference:                     # inference only; C1 candidates
    candidate: MolGraph
    spectra: list[SpectrumSlot]         # the candidate's own library spectra (allowed libraries only)
    # its per-row kinetic numbers are refitted to these at their acquisition,
    # then the query is scored at its own acquisition: a calibrated log-likelihood ratio (F2)
```

F2 (ABLATIONS "One-model toy tests") measured cross-fitted gains of +.000 to +.006 per C2/C3 cell and −.01 to −.07
on C1. Low-cosine library winners sat in deep losses. The reading recorded there: use own references only as a
calibrated likelihood-ratio term, mainly on C1.

## 8. Pairs and training units

```python
class Instance:                         # i_*: one (molecule, spectrum slot) pair = one log p(x | c, z)
    mol: i32                            # i_mol
    slot: i32                           # i_spec
    cell: i32                           # i_cell: which unit cell it sums into (sentinel for NLL-only)
    nll: u8                             # i_nll: counts in stream A's NLL

class MatchingUnit:                     # q_*: one formula group (stream B)
    k: int                              # q_k: members, 2 ≤ k ≤ K; each member is a Query (q_query)
    n: int                              # q_n: list rows, n ≤ C
    mol: i32[C]                         # q_mol: column c's candidate
    truth: i32[K]                       # q_truth: member i's own column
    logw: f32[C]                        # q_logw: mining rounds' sampled-softmax correction
    prior_den: u8[K, C]                 # q_prior
    # every member's spectra × every column: score s(i, c) on a K × C grid
    # one dataset class per unit (e180 or not, C5); truth deletion makes the C3 share

class EditPair:                         # g_*, o_*: stream C, interface only (G not built: H1 failed)
    seed: i32; query: i32; target: i32
    options: list[(cut_fragment: i32, delta: i16[16], dmass: f64)]
```

A unit with k = 3 members and n = 5 list rows. Each cell holds s(i, c) = Σ_x rho_x log p(x | c, z) + R(i, c), and T
marks a member's own truth:

| | col 0 | col 1 | col 2 | col 3 | col 4 |
|---|---|---|---|---|---|
| member 0 (its spectra) | **T** | s | s | s | s |
| member 1 | s | s | **T** | s | s |
| member 2 | s | s | s | **T** | s |

- **Candidate direction (rows).** Softmax over columns of the donor-centred score
  s(i, c) − mean over j ≠ i of s(j, c). Other members' spectra act as donors, so any structure-only term f(c)
  cancels.
- **Query direction (columns).** For column t_j, a softmax over members, double-centred. It asks which member's
  spectra this truth explains best.

## 9. Edges (device-built; E's matching and R's input)

```python
class Edge:                             # EdgeTable, one per (item, peak) within tolerance; grouped by peak
    peak: i64                           # instance peak
    table_row: i64                      # formula row, or formulas + selected lattice row
    iso: i64                            # 0, 1, 2
    col: i64                            # H shift × water loss × carrier column
    dmz: f32                            # calibrated mass error in units of the instance's sigma
    ppm: f32
    gate: f32                           # Q's noise logit for the peak
    log_share: f32                      # item's predicted share of the candidate's spectrum
```

The example's 40 eV slot under the true structure (fragment rows only, from the check above):

| peak | edges (row, shift, losses, iso, ppm) |
|---|---|
| 109.040 | (C5H7N2O2, −1, 1, 0, −1.3) |
| 116.050 | (C8H6N, −1, 0, 0, +4.5); (C8H5NO, +2, 1, 0, +4.5); (C4H5N2O2, 0, 0, 2, +7.9); (C9H5O, +2, 1, 2, −27) |
| 144.044 | (C9H6NO, −1, 0, 0, −3.4); (C9H6NO, −2, 0, 1, +28) |
| 21.79, 149.995 | none |

- **One peak can have several edges.** The peak at 116 has four, two of them the same ion. E's emission shares the peak among them through the
  predicted shares. R reads all of them along with their ppm and gate.
- **Noise peaks have no edges.** They are explained only by the noise component (Q's g_p).
- **Rivals.** Under a rival candidate of the same formula, the 144 edge disappears unless the rival also has an
  indole-carbonyl-like C9H6NO piece.
