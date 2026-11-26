"""Export CPU-prepared native fixtures for the signed route-join profile."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from casmi import receipt, usage
from casmi.checkpoint import save_atomic
from casmi.isoformer.library_route_plan import stage_native_routes
from casmi.isoformer.library_topology import LibraryTopologyReadout
from casmi.omni.readout import responsibilities
from scripts.iso_rag.route_dose_inputs import INDEPENDENT, NativeDoseBatch, lane_batches, load_dose_backbone

FORMAT = "iso-rag-route-profile-inputs-v1"
DOSE_ROOT = Path("tmp/iso_rag_20261125/e2e-route-gradient-dose")
GROUPS = 16
P_MAX = 160
S_MAX = 12


@torch.no_grad()
def profile_case(lane: str, batch: NativeDoseBatch, readout: LibraryTopologyReadout) -> dict:
    """Copy the exact route-join arguments clear of the collator's backing buffers."""
    bb, bag, evidence, geometry = batch
    routes = bb.fragment_routes
    if routes is None or bb.frag_lo is None or bb.frag_hi is None or bb.formula_vec is None:
        raise ValueError("route profile requires native fragment routes and drawn masks")

    table = bb.table
    if int(table.n) != geometry["native_edges"]:
        raise ValueError("route profile edge count differs from the counted batch")
    edges = max(1, int(table.n))
    table = type(table)(
        *(field[:edges] if name != "n" else field for name, field in zip(table._fields, table, strict=True))
    )
    peak_count = bb.peak_w.numel()
    posterior = responsibilities(table, peak_count, bb.row_state.shape[0])
    weights = readout.aligned_site_weights(evidence, bag.valid, bag.cand_valid)
    projection = bag.inst_peak
    physical = (projection >= 0) & (projection < peak_count)
    physical = physical & bag.valid[:, None, :] & bag.cand_valid[..., None]
    safe_peak = torch.where(physical, projection, 0)
    signed = ((weights.invariant > 0) | (weights.displaced > 0)).any(-1)
    active = physical & (posterior.n_edges[safe_peak] > 0) & signed
    tensors = {
        "row_key": routes.row_key,
        "pair_row": routes.pair_row,
        "pair_frag": routes.pair_frag,
        "n_pairs": routes.n_pairs,
        "frag_lo": bb.frag_lo,
        "frag_hi": bb.frag_hi,
        "peak_spec": bb.peak_spec,
        "table_row": table.table_row,
        "dead": posterior.dead,
        "real": posterior.real,
        "pi": posterior.pi,
        "inst_peak": projection,
        "active": active,
        "invariant": weights.invariant,
        "displaced": weights.displaced,
        "core": weights.core,
        "modified": weights.modified,
        "pair_valid": weights.pair_valid,
    }
    return {
        "lane": lane,
        "geometry": geometry,
        "formula_stride": bb.formula_vec.shape[0],
        **{name: value.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
           for name, value in tensors.items()},
    }


def prepare(data: Path, out: Path, *, stage: bool = False) -> dict:
    """Bind the frozen emitter, signed panel, and every counted batch to the export."""
    stamp = out.with_suffix(".json")
    if out.suffix != ".pt":
        raise ValueError("route profile output must have a .pt suffix")
    if out.exists() or stamp.exists():
        raise FileExistsError(f"route profile destination already exists: {out} or {stamp}")

    with usage.Scope() as scope:
        net, backbone = load_dose_backbone(data)
        readout = LibraryTopologyReadout().eval()
        cases, panels, stage_ms = [], {}, []

        def stage_plan(*args, **kw):
            started = time.perf_counter()
            plan = stage_native_routes(*args, **kw)
            stage_ms.append((time.perf_counter() - started) * 1000)
            return plan
        for lane in INDEPENDENT:
            # Verify exactly the lane and counted sample previously used for VJP checks.
            dose_path = data / DOSE_ROOT / f"{lane}.json"
            dose = json.loads(dose_path.read_text())
            if dose["format"] != "iso-rag-route-dose-v1" or dose["lane"] != lane or dose["backbone"] != backbone:
                raise ValueError(f"{lane} route dose receipt has a different scope or backbone")
            panel, batches = lane_batches(
                data, lane, net, groups=GROUPS, p_max=P_MAX, s_max=S_MAX, stage=stage_plan if stage else None,
            )
            if panel != dose["panel"]:
                raise ValueError(f"{lane} signed profile panel differs from the route dose receipt")
            before = len(cases)
            for batch, previous in zip(batches, dose["batches"], strict=True):
                staged = batch[3].pop("staged", None)
                if batch[3] != previous["geometry"]:
                    raise ValueError(f"{lane} counted profile batch differs from the route dose receipt")
                case = profile_case(lane, batch, readout)
                if staged is not None:
                    position = staged.selected
                    if not (torch.equal(batch[1].inst_peak.flatten()[position], staged.peak)
                            and torch.equal(batch[1].cand_mol.flatten()[position // batch[1].inst_peak.shape[-1]], staged.candidate)):
                        raise ValueError(f"{lane} production route plan disagrees with finalized native collation")
                    case["staged"] = staged._asdict()
                cases.append(case)
            panels[lane] = {
                "panel": panel,
                "dose_receipt": receipt.file_digest(dose_path),
                "cases": len(cases) - before,
            }

        out.parent.mkdir(parents=True, exist_ok=True)
        save_atomic({"format": FORMAT, "cases": cases}, out)
        report = {
            "format": FORMAT,
            "artifact": receipt.file_digest(out),
            "backbone": backbone,
            "panels": panels,
            "cases": len(cases),
            "cpu_staging_ms": stage_ms,
            "source": {
                **receipt.source_digests(),
                "scripts.iso_rag.route_dose_inputs": (
                    receipt.file_digest(Path(__file__).with_name("route_dose_inputs.py"))["sha256"]
                ),
            },
            "versions": receipt.versions(),
            "usage": scope.report(),
        }
        receipt.write(stamp, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True, help="CPU tensor artifact (.pt)")
    parser.add_argument("--stage", action="store_true", help="include production CPU staging")
    args = parser.parse_args()
    result = prepare(args.data.resolve(), args.out.resolve(), stage=args.stage)
    print(json.dumps({key: result[key] for key in ("artifact", "cases", "usage")}), flush=True)


if __name__ == "__main__":
    main()
