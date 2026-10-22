"""Formula-only graph boundary for a clean-trained, pinned DiffMS runtime.

This module constructs inputs, never runs a model. The upstream labelled
GraphFeaturizer/test_step must be bypassed: its graph/InChI and Morgan fingerprint
come from the answer. Conditioning must be supplied by the clean spectral encoder.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch

from casmi.chem import parse_formula

DIFFMS_REVISION = '814220bf0acf8433d8052e7f3e07be9fe7b6b9ca'
ATOM_DECODER = ('C', 'O', 'P', 'N', 'S', 'Cl', 'F', 'H')
_NEUTRAL_FORMULA = re.compile(r'(?:[A-Z][a-z]?(?:[1-9][0-9]*)?)+')


@dataclass(frozen=True)
class DiffMSInputConfig:
    """The audited upstream downproject_4096 checkpoint interface.

    H is a vocabulary channel, but ordinary molecular hydrogens are implicit in
    GraphFeaturizer. Formula H count is metadata, not additional graph nodes.
    Explicit-H generation requires a separate trained representation and is
    intentionally rejected by this native adapter.
    """
    revision: str = DIFFMS_REVISION
    atom_decoder: tuple[str, ...] = ATOM_DECODER
    denoise_nodes: bool = False
    merge: str = 'downproject_4096'
    morgan_nbits: int = 2048
    morgan_r: int = 2
    encoder_output_dim: int = 4096
    decoder_condition_dim: int = 2048
    edge_output_dim: int = 5
    hydrogen_mode: str = 'implicit'

    def validate(self) -> None:
        expected = DiffMSInputConfig()
        for name in self.__dataclass_fields__:
            if getattr(self, name) != getattr(expected, name):
                raise ValueError(f'DiffMS native interface mismatch: {name}')


NATIVE_CONFIG = DiffMSInputConfig()


@dataclass(frozen=True)
class FormulaGraph:
    qid: str
    formula: str
    hydrogen_count: int
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor


@dataclass(frozen=True)
class UnsupportedFormula:
    qid: str
    formula: str
    reason: str


def formula_graph(qid: str, formula: str, config: DiffMSInputConfig = NATIVE_CONFIG
                  ) -> FormulaGraph | UnsupportedFormula:
    """Build fixed heavy-atom nodes and empty edges, accepting no structure label.

    Supported atoms follow upstream channel order, not a guessed alphabetical
    order. Neutral molecular formula is required; charge/adduct handling belongs
    upstream. Every rejected query remains an explicit unsupported outcome.
    """
    config.validate()
    if not qid:
        raise ValueError('qid must be nonempty')
    if not _NEUTRAL_FORMULA.fullmatch(formula):
        return UnsupportedFormula(qid, formula, 'invalid_or_non_neutral_formula')
    counts = parse_formula(formula)
    unsupported = sorted(set(counts) - set(config.atom_decoder))
    if unsupported:
        return UnsupportedFormula(qid, formula, 'unsupported_elements:' + ','.join(unsupported))
    indices = [i for i, atom in enumerate(config.atom_decoder) if atom != 'H'
               for _ in range(counts.get(atom, 0))]
    if not indices:
        return UnsupportedFormula(qid, formula, 'no_heavy_atoms')
    x = torch.nn.functional.one_hot(torch.tensor(indices), num_classes=len(config.atom_decoder)).float()
    return FormulaGraph(qid, formula, counts.get('H', 0), x,
                        torch.empty((2, 0), dtype=torch.long), torch.empty((0, 5), dtype=torch.float32))


def pyg_batch(graphs: list[FormulaGraph], spectral_conditions: torch.Tensor,
              config: DiffMSInputConfig = NATIVE_CONFIG) -> Any:
    """Construct the object consumed by upstream sample_batch, with stable qids.

    Caller supplies *projected spectral* conditioning. The adapter never creates
    target Morgan bits, InChI, SMILES, labelled bonds or a ground-truth molecule.
    Conversion performs no device move and no inference. Use clean runtime's
    torch-geometric; no dependency is added to CASMI's environment.
    """
    config.validate()
    if not graphs or len({graph.qid for graph in graphs}) != len(graphs):
        raise ValueError('graphs require unique nonempty qids')
    if spectral_conditions.shape != (len(graphs), config.decoder_condition_dim):
        raise ValueError('spectral conditioning does not match projected decoder interface')
    if not spectral_conditions.is_floating_point() or not torch.isfinite(spectral_conditions).all():
        raise ValueError('spectral conditioning must be finite floating-point values')
    for graph in graphs:
        expected = formula_graph(graph.qid, graph.formula, config)
        if not isinstance(expected, FormulaGraph) or graph.hydrogen_count != expected.hydrogen_count:
            raise ValueError('graph metadata differs from declared formula')
        if (not torch.equal(graph.x.cpu(), expected.x)
                or not torch.equal(graph.edge_index.cpu(), expected.edge_index)
                or not torch.equal(graph.edge_attr.cpu(), expected.edge_attr)):
            raise ValueError('graph must contain formula-only nodes and empty edges')
    try:
        from torch_geometric.data import Batch, Data
    except ImportError as exc:
        raise RuntimeError('torch-geometric is required in the isolated clean DiffMS runtime') from exc
    data = [Data(x=graph.x, edge_index=graph.edge_index, edge_attr=graph.edge_attr,
                 y=spectral_conditions[i:i + 1], qid=graph.qid)
            for i, graph in enumerate(graphs)]
    return Batch.from_data_list(data)
