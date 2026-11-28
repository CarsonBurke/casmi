"""Attach sealed connected-fragment priors to an existing exact lattice tape."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import receipt, usage
from casmi.e2s.kpack import PackedStore
from casmi.specworld.lattice_reachability import cut_distribution
from scripts.forward_v3.train import ce_drop_mask
from scripts.specworld.lattice_batches import (
    ELEMENT_ORDER,
    LatticeShape,
    ScanConditions,
    _same_row_copy,
    ordered_map,
    step_codec,
)

FORMAT = "casmi-lattice-reach-v1"
# The writer is identical in the initial revision. The reader now supplies
# the exact uncompressed size required by the already-recorded Zstd codec.
COMPATIBLE_WRITERS = {
    "273b989f488234935cba063cd7a347e20547c0140ee0e2daa6a69968c38e392a",
    "d650370cde3cb94cffb6a7a29af12411df903de80facd23e2cb1f80fce72ca6d",
}


@dataclass(frozen=True)
class ReachShape(LatticeShape):
    def fields(self):
        return super().fields() | {
            "cut_log_prob": (np.float32, (self.nodes,)),
            "truth_instance": (np.bool_, (self.instances,)),
        }


class CutCache:
    """Read exact cached packed formulas and minimum cut counts once per resident key."""

    def __init__(self, store, adducts):
        self.store = PackedStore(store)
        self.conditions = ScanConditions.from_adducts(adducts)
        self.lookup = lru_cache(maxsize=512)(self._lookup)

    def _lookup(self, row, adduct):
        forms, _ = self.store.formula_table(row)
        upper = forms[-1] * self.conditions.multiplicity[adduct]
        lower = self.conditions.lower[adduct, self.conditions.valid[adduct]]
        _, _, frag_cuts, _, frag_formula = self.store.fragments(row)
        return cut_distribution(forms, frag_formula, frag_cuts, upper, lower)

    def project(self, vals, rows, n_nodes):
        """Recover exact matched count paths which are already encoded by the trie."""
        instances = vals["lattice_inst"][:n_nodes]
        changes = np.r_[0, np.flatnonzero(np.diff(instances)) + 1, n_nodes]
        output = np.empty(n_nodes, np.float32)
        if not n_nodes:
            return output
        for lo, hi in zip(changes[:-1], changes[1:], strict=True):
            inst = instances[lo]
            mol, scan = vals["i_mol"][inst], vals["i_spec"][inst]
            adduct = vals["s_adduct"][scan]
            prior = self.lookup(int(rows[inst]), int(adduct))
            if not np.array_equal(prior.upper, vals["lattice_formula"][mol] * vals["s_multiplicity"][scan]):
                raise ValueError("cached connected support and admitted graph differ in precursor counts")
            leaves = slice(lo, hi)
            parent = vals["node_prefix"][leaves]
            carrier = vals["lattice_carrier"][leaves]
            counts = vals["carrier_lower"][scan, carrier].copy()
            live = parent >= 0
            p = parent[live]
            if len(p):
                elements = vals["prefix_element"][p]
                # The prefix stores zeros beyond its current element. Later
                # elements are fixed at the carrier lower bound on this path.
                depth = ELEMENT_DEPTH[elements]
                earlier = ELEMENT_DEPTH[None] < depth[:, None]
                counts[live] = np.where(earlier, vals["prefix_counts"][p], counts[live])
                counts[np.flatnonzero(live), elements] = vals["node_count"][leaves][live]
            output[lo:hi] = prior.lookup(counts, carrier)
        return output

ELEMENT_DEPTH = np.argsort(ELEMENT_ORDER)


def write_cut_tape(base, out, cache, drawings, binding, workers, truth=None):
    """Persist the additional per-node law, in exactly the base tape instance order."""
    if out.exists():
        raise FileExistsError(out)
    instance_off = np.r_[0, np.cumsum([shape.instances for shape in base.actual])]
    if len(drawings) != instance_off[-1] or (truth is not None and len(truth) != len(drawings)):
        raise ValueError("connected cut input must cover every lattice instance exactly once")
    out.parent.mkdir(exist_ok=True, parents=True)

    def project(i):
        live = base.actual[i]
        buf = base.steps.load(i, int(base.steps.nbytes[i]))
        vals = live.views(buf.numpy())
        lo, hi = instance_off[i:i + 2]
        return step_codec().compress(cache.project(vals, drawings[lo:hi], live.nodes), asbytes=True)

    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "cut"
        stage.mkdir()
        offsets = [0]
        with (stage / "prior.zst").open("wb") as stream:
            for block in ordered_map(project, range(len(base)), workers):
                stream.write(block)
                offsets.append(offsets[-1] + len(block))
        offsets = np.array(offsets, dtype=np.int64)
        np.save(stage / "offsets.npy", offsets, allow_pickle=False)
        if truth is not None:
            np.save(stage / "truth.npy", truth, allow_pickle=False)
        manifest = {
            "format": FORMAT, "binding": binding, "base": base.digest, "usage": scope.report(),
            "source": receipt.file_digest(Path(__file__)), "tiles": len(base),
            "prior": receipt.file_identity(stage / "prior.zst"),
            "offsets": receipt.file_digest(stage / "offsets.npy"),
            "truth": receipt.file_digest(stage / "truth.npy") if truth is not None else None,
        }
        receipt.write(stage / "manifest.json", manifest)
        stage.rename(out)
    return manifest


class ReachTape:
    def __init__(self, base, directory):
        self.base = base
        path = directory / "manifest.json"
        seal = json.loads(path.read_text())
        if (seal["format"] != FORMAT or seal["base"] != base.digest or seal["tiles"] != len(base)
                or seal["source"]["sha256"] not in COMPATIBLE_WRITERS | {receipt.file_digest(Path(__file__))["sha256"]}
                or seal["prior"] != receipt.file_identity(directory / "prior.zst")
                or seal["offsets"] != receipt.file_digest(directory / "offsets.npy")):
            raise ValueError("cut companion differs from the signed source tape")
        self.digest = receipt.file_digest(path)
        self.prior = np.memmap(directory / "prior.zst", dtype=np.uint8, mode="r")
        self.offsets = np.load(directory / "offsets.npy", allow_pickle=False)
        if (len(self.offsets) != len(base) + 1 or self.offsets[0] != 0
                or self.offsets[-1] != self.prior.size or (np.diff(self.offsets) <= 0).any()):
            raise ValueError("invalid cut companion offsets")
        self.actual, self.adducts = base.actual, base.adducts
        self.shapes = tuple(ReachShape(**asdict(cap)) for cap in base.shapes)
        self.truth = None
        if seal["truth"] is not None:
            truth_path = directory / "truth.npy"
            if seal["truth"] != receipt.file_digest(truth_path):
                raise ValueError("same-formula training targets changed")
            self.truth = np.load(truth_path, allow_pickle=False)
            self.instance_off = np.r_[0, np.cumsum([sh.instances for sh in self.actual])]
            if self.truth.shape != (self.instance_off[-1],) or self.truth.dtype != np.bool_:
                raise ValueError("invalid same-formula listwise targets")

    def __len__(self):
        return len(self.base)

    def load(self, index, *, epoch=None, pin=False):
        step = int(index)
        bucket = int(self.base.steps.bucket[step])
        shape, live = self.shapes[bucket], self.actual[step]
        base = self.base
        raw = base.steps.load(step, int(base.steps.nbytes[step]))
        result = torch.zeros(shape.layout()[1], dtype=torch.uint8, pin_memory=pin)
        values = shape.views(result.numpy())
        values["prefix_parent"].fill(-1)
        values["node_prefix"].fill(-1)
        _same_row_copy(live.views(raw.numpy()), values)
        values["s_ce"][live.scans:].fill(np.nan)
        values["p_spec"][live.peaks:].fill(shape.scans - 1)
        if epoch is not None:
            lo, hi = base.scan_off[step:step + 2]
            values["ce_visible"][:live.scans] = ~ce_drop_mask(base.scan_ids[lo:hi], epoch)
        lo, hi = self.offsets[step:step + 2]
        raw_cut = step_codec().decompress(self.prior[lo:hi], decompressed_size=4 * live.nodes)
        cut = values["cut_log_prob"]
        cut[:live.nodes] = np.frombuffer(raw_cut, dtype=np.float32)
        cut[live.nodes:] = -1.e30
        if self.truth is not None:
            lo, hi = self.instance_off[step:step + 2]
            values["truth_instance"][:live.instances] = self.truth[lo:hi]
        return step, bucket, result
