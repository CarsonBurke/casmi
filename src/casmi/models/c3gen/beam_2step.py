"""Formula-Exact Guided 2-Step Biosynthetic + BRICS Beam Search (`C3-Beam-2Step`).

Pure-CPU, 0 GPU-h, zero-leakage C3 generator targeting 2-step biosynthetic tailoring
edits, same-formula 2-step substituent shifts (-X -> +X), and hybrid 1-step ADM ->
1-step BRICS recombinations locked strictly to the query's top-K candidate formulas.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi.c3.analog_delta_m import BIOSYNTHETIC_OPS, BiosyntheticOp, _apply_signed_op
from casmi.c3.brics_synthon import (
    AnalogSeed as BricsAnalogSeed,
)
from casmi.c3.brics_synthon import (
    BRICSSynthonIndex,
    assemble_brics_synthons,
)
from casmi.chem import formula_mass, metric_key_mol, parse_formula
from casmi.structure.drawing import product_smiles

RDLogger.DisableLog("rdApp.*")

_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

FormulaDelta = tuple[tuple[str, int], ...]

# Core substituent-shift operators for same-formula (-X -> +X) 2-step regioisomerization
_ISOMER_SHIFT_OP_NAMES: tuple[str, ...] = (
    "CH2",
    "O",
    "H2",
    "H2O",
    "CH2O",
    "C2H2O",
    "CO",
    "CO2",
    "C5H8",
    "C6H10O5",
)


@dataclass(frozen=True)
class BeamSeed:
    """One input DB or analog seed structure."""

    smiles: str
    score: float
    source: str = "db"


@dataclass(frozen=True)
class Beam2StepCandidate:
    """One formula-exact 2-step beam search C3 candidate."""

    smiles: str
    metric_key: str
    ik14: str
    formula: str
    exact_mass: float
    s_ret: float
    prior_bonus: float
    route: str  # "adm_2step" | "adm_shift" | "adm_1step" | "brics_step2"
    path: str
    seed_smiles: str
    seed_source: str


class Spec2FPv4FastScorer:
    """Fast sparse-bit CPU Spec2FP-v4 scorer (<3.5e-6 float32 parity with Spec2FPv4WindowScorer)."""

    def __init__(
        self,
        mol_m2_weight_t: np.ndarray,
        mol_bias: np.ndarray,
        tau_joint: float,
        nb_coeff: float,
    ) -> None:
        self.mol_m2_weight_t = np.ascontiguousarray(mol_m2_weight_t, dtype=np.float32)
        self.mol_bias = np.ascontiguousarray(mol_bias, dtype=np.float32)
        self.tau_joint = float(tau_joint)
        self.nb_coeff = float(nb_coeff)

    @classmethod
    def from_query_cache(cls, npz_path: Path | str) -> tuple[Spec2FPv4FastScorer, dict[int, tuple[np.ndarray, np.ndarray]]]:
        """Load scorer weights and per-mol_id (z_spec, z_rank) encodings from spec2fp_query_cache.npz."""
        z = np.load(Path(npz_path))
        scorer = cls(
            mol_m2_weight_t=z["mol_m2_weight_t"],
            mol_bias=z["mol_bias"],
            tau_joint=float(z["tau_joint"][0]),
            nb_coeff=float(z["nb_coeff"][0]),
        )
        mol_ids = z["mol_ids"]
        z_spec = np.ascontiguousarray(z["z_spec"], dtype=np.float32)
        z_rank = np.ascontiguousarray(z["z_rank"], dtype=np.float32)
        enc_by_mid = {int(mol_ids[i]): (z_spec[i], z_rank[i]) for i in range(len(mol_ids))}
        return scorer, enc_by_mid

    @classmethod
    def from_window_scorer(cls, window_scorer: Any) -> Spec2FPv4FastScorer:
        """Create a fast sparse scorer sharing weights with a live Spec2FPv4WindowScorer."""
        return cls(
            mol_m2_weight_t=window_scorer.mol_m2_weight_t,
            mol_bias=window_scorer.mol_bias,
            tau_joint=float(window_scorer.tau_joint),
            nb_coeff=float(window_scorer.nb_coeff),
        )

    def score_mols(
        self,
        mols: Sequence[Chem.Mol],
        z_spec: np.ndarray,
        z_rank: np.ndarray,
    ) -> np.ndarray:
        """Score a batch of RDKit Mols -> float32 s_ret array of shape (len(mols),)."""
        n = len(mols)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        w = self.mol_m2_weight_t
        b = self.mol_bias
        tau = self.tau_joint
        nb = self.nb_coeff
        out = np.empty(n, dtype=np.float32)
        for i, mol in enumerate(mols):
            on_bits = list(_M2_GEN.GetFingerprint(mol).GetOnBits())
            if on_bits:
                u = w[on_bits].sum(axis=0) + b
                ret_nb = float(z_rank[on_bits].sum())
            else:
                u = b.copy()
                ret_nb = 0.0
            norm = float(np.linalg.norm(u))
            if norm < 1e-6:
                norm = 1e-6
            ret_cos = float((u / norm) @ z_spec)
            out[i] = tau * ret_cos + nb * ret_nb
        return out


def _formula_diff(target: dict[str, int], seed: dict[str, int]) -> FormulaDelta:
    elems = set(target) | set(seed)
    out = []
    for e in sorted(elems):
        d = target.get(e, 0) - seed.get(e, 0)
        if d != 0:
            out.append((e, d))
    return tuple(out)


def _op_label(op_idx: int, sign: int) -> str:
    return f"{'+' if sign > 0 else '-'}{BIOSYNTHETIC_OPS[op_idx].name}"


def _build_op_tables() -> tuple[
    dict[FormulaDelta, list[tuple[int, int]]],
    dict[FormulaDelta, list[tuple[tuple[int, int], tuple[int, int]]]],
    tuple[int, ...],
]:
    one_step: dict[FormulaDelta, list[tuple[int, int]]] = defaultdict(list)
    signed_ops: list[tuple[int, int, dict[str, int]]] = []
    for idx, op in enumerate(BIOSYNTHETIC_OPS):
        d_pos = dict(op.delta_counts)
        d_neg = {e: -c for e, c in op.delta_counts}
        one_step[tuple(sorted(d_pos.items()))].append((idx, 1))
        one_step[tuple(sorted(d_neg.items()))].append((idx, -1))
        signed_ops.append((idx, 1, d_pos))
        signed_ops.append((idx, -1, d_neg))

    two_step: dict[FormulaDelta, list[tuple[tuple[int, int], tuple[int, int]]]] = defaultdict(list)
    n = len(signed_ops)
    for i in range(n):
        i1, s1, d1 = signed_ops[i]
        for j in range(i, n):
            i2, s2, d2 = signed_ops[j]
            if i1 == i2 and s1 == -s2:
                continue
            elems = set(d1) | set(d2)
            comb = tuple(
                sorted((e, d1.get(e, 0) + d2.get(e, 0)) for e in elems if d1.get(e, 0) + d2.get(e, 0) != 0)
            )
            if not comb:
                continue
            two_step[comb].append(((i1, s1), (i2, s2)))

    # Sort each bucket by sum of prior weights descending (deterministic tie-break)
    for k, lst in two_step.items():
        lst.sort(
            key=lambda pr: (
                -(BIOSYNTHETIC_OPS[pr[0][0]].prior_weight + BIOSYNTHETIC_OPS[pr[1][0]].prior_weight),
                pr[0][0],
                pr[0][1],
                pr[1][0],
                pr[1][1],
            )
        )

    shift_idxs = tuple(i for i, op in enumerate(BIOSYNTHETIC_OPS) if op.name in _ISOMER_SHIFT_OP_NAMES)
    return dict(one_step), dict(two_step), shift_idxs


_ONE_STEP_OPS, _TWO_STEP_OPS, _SHIFT_OP_IDXS = _build_op_tables()


def _order_pair_for_step1(p1: tuple[int, int], p2: tuple[int, int]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Order a 2-step op pair so detaches (-1) run before attaches (+1) to minimize branching."""
    if p1 == p2:
        return [(p1, p2)]
    # Always try detach-first if one is detach and the other is attach
    if p1[1] == -1 and p2[1] == 1:
        return [(p1, p2), (p2, p1)]
    if p2[1] == -1 and p1[1] == 1:
        return [(p2, p1), (p1, p2)]
    # Both same sign: prefer smaller-mass / simpler op first, plus reverse
    m1 = BIOSYNTHETIC_OPS[p1[0]].mass_delta
    m2 = BIOSYNTHETIC_OPS[p2[0]].mass_delta
    if m1 <= m2:
        return [(p1, p2), (p2, p1)]
    return [(p2, p1), (p1, p2)]


def _parse_clean_mol(smiles: str) -> tuple[Chem.Mol, str] | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    Chem.RemoveStereochemistry(mol)
    canon = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    return mol, canon


def generate_beam_2step_candidates(
    target_formulas: Sequence[str],
    seeds: Sequence[BeamSeed],
    scorer: Spec2FPv4FastScorer,
    z_spec: np.ndarray,
    z_rank: np.ndarray,
    *,
    brics_index: BRICSSynthonIndex | None = None,
    peaks: np.ndarray | None = None,
    neutral_losses: np.ndarray | None = None,
    max_formulas: int = 2,
    max_seeds: int = 16,
    beam_width: int = 32,
    max_pairs_per_seed_formula: int = 6,
    max_inter_per_seed_op: int = 16,
    max_prod_per_inter_op: int = 24,
    enable_isomer_shift: bool = True,
    enable_brics_step2: bool = True,
    brics_top_k: int = 128,
    top_k: int = 128,
    exclude_seed_keys: bool = True,
    inter_seeds_out: list[tuple[str, float]] | None = None,
) -> list[Beam2StepCandidate]:
    """Run formula-exact Spec2FP-v4-guided 2-step biosynthetic + BRICS beam search."""
    # Normalize target formulas
    norm_targets: list[tuple[str, dict[str, int], float]] = []
    seen_tf: set[str] = set()
    for tf in target_formulas:
        tf_s = str(tf or "").strip()
        if not tf_s or tf_s in seen_tf:
            continue
        cnts = parse_formula(tf_s)
        if not cnts:
            continue
        seen_tf.add(tf_s)
        norm_targets.append((tf_s, cnts, formula_mass(cnts)))
        if len(norm_targets) >= max_formulas:
            break
    if not norm_targets or not seeds:
        return []

    # Parse unique seeds (preserve input priority order, capped at max_seeds)
    parsed_seeds: list[tuple[BeamSeed, Chem.Mol, str, dict[str, int], tuple[int, ...]]] = []
    seen_seed_canon: set[str] = set()
    for s in seeds:
        if not s.smiles:
            continue
        parsed = _parse_clean_mol(s.smiles)
        if parsed is None:
            continue
        mol, canon = parsed
        if canon in seen_seed_canon:
            continue
        seen_seed_canon.add(canon)
        sform = rdMolDescriptors.CalcMolFormula(mol)
        scounts = parse_formula(sform)
        ranks = tuple(Chem.CanonicalRankAtoms(mol, breakTies=False))
        parsed_seeds.append((s, mol, canon, scounts, ranks))
        if len(parsed_seeds) >= max_seeds:
            break
    if not parsed_seeds:
        return []

    # Product accumulator keyed by canonical non-isomeric SMILES
    # value: (mol, formula_str, exact_mass, prior_bonus, route, path, seed_smiles, seed_source)
    products: dict[str, tuple[Chem.Mol, str, float, float, str, str, str, str]] = {}

    def _register_product(
        mol: Chem.Mol,
        canon_smi: str,
        tf_str: str,
        tf_counts: dict[str, int],
        tf_mass: float,
        prior_bonus: float,
        route: str,
        path: str,
        seed_smi: str,
        seed_src: str,
    ) -> None:
        if exclude_seed_keys and canon_smi in seen_seed_canon:
            return
        # Fast formula conservation check
        pcounts = parse_formula(rdMolDescriptors.CalcMolFormula(mol))
        if pcounts != tf_counts:
            return
        prev = products.get(canon_smi)
        if prev is None or prior_bonus > prev[3]:
            products[canon_smi] = (mol, tf_str, tf_mass, prior_bonus, route, path, seed_smi, seed_src)

    # Step 1: Collect unique intermediates paired with their exact remaining Step-2 op
    # inter_tasks: list of (inter_mol, inter_canon, tf_idx, next_op_idx, next_sign, route, step1_label, prior_bonus, seed_smi, seed_src)
    inter_tasks: list[tuple[Chem.Mol, str, int, int, int, str, str, float, str, str]] = []
    seen_inter_task: set[tuple[str, int, int, int]] = set()
    # Also cache 1-step expansions per (seed_canon, op_idx, sign) so we never expand the same op twice
    step1_cache: dict[tuple[str, int, int], list[tuple[Chem.Mol, str, float]]] = {}

    def _expand_step1(
        seed_canon: str,
        seed_mol: Chem.Mol,
        seed_ranks: tuple[int, ...],
        op_idx: int,
        sign: int,
    ) -> list[tuple[Chem.Mol, str, float]]:
        ck = (seed_canon, op_idx, sign)
        cached = step1_cache.get(ck)
        if cached is not None:
            return cached
        op = BIOSYNTHETIC_OPS[op_idx]
        out: list[tuple[Chem.Mol, str, float]] = []
        seen_local: set[str] = set()
        for imol, ismi, bonus in _apply_signed_op(seed_mol, seed_ranks, op, sign):
            if ismi in seen_local:
                continue
            seen_local.add(ismi)
            out.append((imol, ismi, bonus))
            if len(out) >= max_inter_per_seed_op:
                break
        step1_cache[ck] = out
        return out

    for tf_idx, (tf_str, tf_counts, tf_mass) in enumerate(norm_targets):
        for s_obj, smol, scanon, scounts, sranks in parsed_seeds:
            diff = _formula_diff(tf_counts, scounts)

            # Route 1C: Direct 1-step ADM (covers any 1-step missed by ADM cap/formula)
            if diff in _ONE_STEP_OPS:
                for op_idx, sign in _ONE_STEP_OPS[diff]:
                    op = BIOSYNTHETIC_OPS[op_idx]
                    for pmol, psmi, bonus in _expand_step1(scanon, smol, sranks, op_idx, sign):
                        _register_product(
                            pmol,
                            psmi,
                            tf_str,
                            tf_counts,
                            tf_mass,
                            op.prior_weight + bonus,
                            "adm_1step",
                            _op_label(op_idx, sign),
                            s_obj.smiles,
                            s_obj.source,
                        )

            # Route 1B: Same-formula 2-step (-X -> +X) substituent shift
            if not diff and enable_isomer_shift:
                for op_idx in _SHIFT_OP_IDXS:
                    op = BIOSYNTHETIC_OPS[op_idx]
                    inters = _expand_step1(scanon, smol, sranks, op_idx, -1)
                    for imol, ismi, bonus in inters:
                        tk = (ismi, tf_idx, op_idx, 1)
                        if tk in seen_inter_task:
                            continue
                        seen_inter_task.add(tk)
                        inter_tasks.append(
                            (
                                imol,
                                ismi,
                                tf_idx,
                                op_idx,
                                1,
                                "adm_shift",
                                _op_label(op_idx, -1),
                                op.prior_weight + bonus,
                                s_obj.smiles,
                                s_obj.source,
                            )
                        )

            # Route 1A: Formula-exact 2-step biosynthetic tailoring (op1 + op2 == diff)
            if diff in _TWO_STEP_OPS:
                pairs = _TWO_STEP_OPS[diff][:max_pairs_per_seed_formula]
                for p1, p2 in pairs:
                    for (a_idx, a_s), (b_idx, b_s) in _order_pair_for_step1(p1, p2):
                        op_a = BIOSYNTHETIC_OPS[a_idx]
                        op_b = BIOSYNTHETIC_OPS[b_idx]
                        inters = _expand_step1(scanon, smol, sranks, a_idx, a_s)
                        for imol, ismi, bonus in inters:
                            tk = (ismi, tf_idx, b_idx, b_s)
                            if tk in seen_inter_task:
                                continue
                            seen_inter_task.add(tk)
                            inter_tasks.append(
                                (
                                    imol,
                                    ismi,
                                    tf_idx,
                                    b_idx,
                                    b_s,
                                    "adm_2step",
                                    _op_label(a_idx, a_s),
                                    0.5 * (op_a.prior_weight + op_b.prior_weight) + bonus,
                                    s_obj.smiles,
                                    s_obj.source,
                                )
                            )

    # Score unique Step-1 intermediates once with Spec2FP-v4 and beam-prune to top `beam_width`
    selected_tasks: list[tuple[float, tuple[Chem.Mol, str, int, int, int, str, str, float, str, str]]] = []
    top_inter_seeds: list[tuple[str, float]] = []
    if inter_tasks:
        uniq_inter_mols: list[Chem.Mol] = []
        uniq_inter_idx: dict[str, int] = {}
        for task in inter_tasks:
            ismi = task[1]
            if ismi not in uniq_inter_idx:
                uniq_inter_idx[ismi] = len(uniq_inter_mols)
                uniq_inter_mols.append(task[0])
        inter_scores = scorer.score_mols(uniq_inter_mols, z_spec, z_rank)

        # Keep top unique intermediates for hybrid Step-2 BRICS
        inter_by_score = sorted(
            ((float(inter_scores[idx]), ismi) for ismi, idx in uniq_inter_idx.items()),
            key=lambda x: (-x[0], x[1]),
        )
        top_inter_seeds = [(ismi, sc) for sc, ismi in inter_by_score[:16]]
        if inter_seeds_out is not None:
            inter_seeds_out.extend(top_inter_seeds)

        # Stratify beam_width across adm_2step and adm_shift (per-operator!) so -CH2 never starves -O/-H2/-CH2O
        scored_2step = []
        shift_by_op: dict[int, list[tuple[float, tuple[Chem.Mol, str, int, int, int, str, str, float, str, str]]]] = defaultdict(list)
        for task in inter_tasks:
            sc = float(inter_scores[uniq_inter_idx[task[1]]])
            if task[5] == "adm_2step":
                scored_2step.append((sc, task))
            else:
                shift_by_op[task[3]].append((sc, task))
        scored_2step.sort(key=lambda x: (-x[0], -x[1][7], x[1][1]))
        for op_k in shift_by_op:
            shift_by_op[op_k].sort(key=lambda x: (-x[0], -x[1][7], x[1][1]))

        # Allocate up to half of beam_width to adm_2step and half (or more if adm_2step has fewer) to op-stratified adm_shift
        half = max(1, beam_width // 2)
        take_2 = scored_2step[:half]
        rem_2 = scored_2step[half:]

        shift_budget = max(beam_width - len(take_2), half)
        # Round-robin across shift operators so CH2, O, H2, H2O, CH2O all get guaranteed slots
        take_s = []
        rem_s = []
        if shift_by_op:
            op_keys = sorted(shift_by_op.keys())
            ptrs = {k: 0 for k in op_keys}
            while len(take_s) < shift_budget:
                progressed = False
                for k in op_keys:
                    if ptrs[k] < len(shift_by_op[k]):
                        take_s.append(shift_by_op[k][ptrs[k]])
                        ptrs[k] += 1
                        progressed = True
                        if len(take_s) >= shift_budget:
                            break
                if not progressed:
                    break
            for k in op_keys:
                rem_s.extend(shift_by_op[k][ptrs[k]:])

        selected_tasks = take_2 + take_s
        if len(selected_tasks) < beam_width:
            leftover = sorted(rem_2 + rem_s, key=lambda x: (-x[0], -x[1][7], x[1][1]))
            selected_tasks.extend(leftover[: beam_width - len(selected_tasks)])

    # Step 2A: Expand pruned beam intermediates with their exact complementary Step-2 op
    ranks_cache: dict[str, tuple[int, ...]] = {}
    for _, task in selected_tasks:
        imol, ismi, tf_idx, b_idx, b_s, route, step1_lbl, pbonus, seed_smi, seed_src = task
        tf_str, tf_counts, tf_mass = norm_targets[tf_idx]
        ranks1 = ranks_cache.get(ismi)
        if ranks1 is None:
            ranks1 = tuple(Chem.CanonicalRankAtoms(imol, breakTies=False))
            ranks_cache[ismi] = ranks1
        op_b = BIOSYNTHETIC_OPS[b_idx]
        path_str = f"{step1_lbl} -> {_op_label(b_idx, b_s)}"
        n_emitted = 0
        for pmol, psmi, bonus2 in _apply_signed_op(imol, ranks1, op_b, b_s):
            _register_product(
                pmol,
                psmi,
                tf_str,
                tf_counts,
                tf_mass,
                pbonus + bonus2,
                route,
                path_str,
                seed_smi,
                seed_src,
            )
            n_emitted += 1
            if n_emitted >= max_prod_per_inter_op:
                break

    # Step 2B: Hybrid Step-2 BRICS (DB/analog seeds + top-16 Spec2FP-v4 Step-1 intermediates)
    if brics_index is not None and enable_brics_step2:
        brics_seed_objs: list[BricsAnalogSeed] = []
        seen_b: set[str] = set()
        for s_obj, _, scanon, _, _ in parsed_seeds[:12]:
            if scanon not in seen_b:
                seen_b.add(scanon)
                w = max(0.25, min(1.0, 0.5 + 0.05 * float(s_obj.score)))
                brics_seed_objs.append(BricsAnalogSeed(smiles=s_obj.smiles, weight=w, source=s_obj.source))
        for ismi, isc in top_inter_seeds[:12]:
            if ismi not in seen_b:
                seen_b.add(ismi)
                w = max(0.25, min(1.0, 0.5 + 0.05 * float(isc)))
                brics_seed_objs.append(BricsAnalogSeed(smiles=ismi, weight=w, source="beam_inter"))

        if brics_seed_objs:
            for tf_str, tf_counts, tf_mass in norm_targets:
                props = assemble_brics_synthons(
                    brics_index,
                    tf_str,
                    brics_seed_objs,
                    peaks=peaks if (peaks is not None and peaks.shape[0] > 0) else None,
                    neutral_losses=neutral_losses if (neutral_losses is not None and neutral_losses.shape[0] > 0) else None,
                    top_k=brics_top_k,
                    enable_3synthon=False,
                    max_recipes_to_assemble=512,
                    max_per_core_emit=8,
                    use_tautomer_metric_key=False,
                    exclude_input_seeds=exclude_seed_keys,
                    pre_rerank_pool=brics_top_k,
                )
                for p in props:
                    parsed_p = _parse_clean_mol(str(p.smiles))
                    if parsed_p is None:
                        continue
                    pmol, psmi = parsed_p
                    _register_product(
                        pmol,
                        psmi,
                        tf_str,
                        tf_counts,
                        tf_mass,
                        0.85,
                        "brics_step2",
                        "brics_hybrid",
                        str(p.core_smiles or ""),
                        "brics",
                    )

    if not products:
        return []

    # Step 3: Final Spec2FP-v4 scoring on ALL unique exact-formula products
    prod_items = list(products.items())
    prod_mols = [v[0] for _, v in prod_items]
    prod_scores = scorer.score_mols(prod_mols, z_spec, z_rank)

    ranked_idxs = sorted(
        range(len(prod_items)),
        key=lambda i: (-float(prod_scores[i]), -prod_items[i][1][3], prod_items[i][0]),
    )

    # Compute metric_key ONLY on the top `top_k * 2` ranked products (fast: <=256 InChI calls)
    seed_mks: set[str] = set()
    if exclude_seed_keys:
        for _, smol, _, _, _ in parsed_seeds:
            mk = (metric_key_mol(smol) or "")[:14]
            if mk:
                seed_mks.add(mk)

    out_cands: list[Beam2StepCandidate] = []
    seen_mk: set[str] = set()
    limit_check = min(len(ranked_idxs), max(top_k * 2, 256))
    for i in ranked_idxs[:limit_check]:
        canon_smi, (pmol, tf_str, tf_mass, pbonus, route, path_str, seed_smi, seed_src) = prod_items[i]
        mk_full = metric_key_mol(pmol) or ""
        ik14 = mk_full[:14]
        if not ik14:
            continue
        if exclude_seed_keys and ik14 in seed_mks:
            continue
        if ik14 in seen_mk:
            continue
        drawing = product_smiles(pmol, canon_smi, ik14)
        if drawing is None:
            continue
        seen_mk.add(ik14)
        out_cands.append(
            Beam2StepCandidate(
                smiles=drawing,
                metric_key=mk_full,
                ik14=ik14,
                formula=tf_str,
                exact_mass=tf_mass,
                s_ret=float(prod_scores[i]),
                prior_bonus=float(pbonus),
                route=route,
                path=path_str,
                seed_smiles=seed_smi,
                seed_source=seed_src,
            )
        )
        if len(out_cands) >= top_k:
            break

    return out_cands
