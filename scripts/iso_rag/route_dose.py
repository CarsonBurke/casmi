"""Measure the signed R25 fragment-route gradient dose on a fixed native CPU pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from casmi import receipt, usage
from casmi.isoformer.library_route_dose import measure_route_dose
from casmi.isoformer.library_topology import LibraryTopologyReadout
from casmi.omni.readout import responsibilities
from scripts.iso_rag.route_dose_inputs import lane_batches, load_dose_backbone

LANES = ("fit", "held", "np500-k128", "h1-k128")
LINEAR = (
    "signed_peaks", "varied_peaks", "signed_tic", "varied_tic", "signed_alignment", "varied_alignment",
    "signed_events", "varied_events", "multi_edge_peaks", "multi_edge_tic", "gradient_peaks", "gradient_tic", "vjp_events",
)


def batch_dose(bb, bag, evidence, readout: LibraryTopologyReadout) -> dict:
    """Rebuild the live conditional responsibilities from frozen native item scores."""
    if bb.fragment_routes is None or bb.frag_lo is None or bb.frag_hi is None or bb.formula_vec is None:
        raise ValueError("route dose requires native expanded geometry and drawn atom masks")
    table = bb.table
    edges = max(1, int(table.n))
    table = type(table)(
        *(field[:edges] if name != "n" else field for name, field in zip(table._fields, table, strict=True))
    )
    posterior = responsibilities(table, bb.peak_w.numel(), bb.row_state.shape[0])
    weights = readout.aligned_site_weights(evidence, bag.valid, bag.cand_valid)
    projection = bag.inst_peak
    physical = (projection >= 0) & (projection < bb.peak_w.numel())
    physical = physical & bag.valid[:, None, :] & bag.cand_valid[..., None]
    return measure_route_dose(
        bb.fragment_routes, bb.frag_lo, bb.frag_hi, bb.peak_spec, table, posterior, projection, physical,
        *weights, bag.w, formula_stride=bb.formula_vec.shape[0],
    )


def aggregate(rows: list[dict]) -> dict:
    totals = {name: sum(row[name] for row in rows) for name in LINEAR}
    totals.update(
        forward_bitwise=bool(rows) and all(row["forward_bitwise"] for row in rows),
        vjp_close=bool(rows) and all(row["vjp_close"] for row in rows),
        vjp_max_abs=max((row["vjp_max_abs"] for row in rows), default=0.0),
        vjp_max_ref_abs=max((row["vjp_max_ref_abs"] for row in rows), default=0.0),
        varied_tic_share=totals["varied_tic"] / totals["signed_tic"] if totals["signed_tic"] else None,
        gradient_tic_share=totals["gradient_tic"] / totals["signed_tic"] if totals["signed_tic"] else None,
        multi_edge_tic_share=totals["multi_edge_tic"] / totals["signed_tic"] if totals["signed_tic"] else None,
        varied_alignment_share=(
            totals["varied_alignment"] / totals["signed_alignment"] if totals["signed_alignment"] else None
        ),
    )
    return totals


def run(data: Path, out: Path, lane: str) -> dict:
    if out.exists():
        raise FileExistsError(out)
    with usage.Scope() as scope:
        net, backbone = load_dose_backbone(data)
        panel, batches = lane_batches(data, lane, net, groups=16, p_max=160, s_max=12)
        readout = LibraryTopologyReadout().eval()
        rows = []
        for bb, bag, evidence, geometry in batches:
            rows.append(batch_dose(bb, bag, evidence, readout) | {"geometry": geometry})
        totals = aggregate(rows)
        if (not totals["forward_bitwise"] or not totals["vjp_close"] or totals["signed_peaks"] == 0
                or (totals["gradient_peaks"] > 0 and totals["vjp_events"] == 0)):
            raise ValueError(f"native joint route dose verification failed: {totals}")
        report = {
            "format": "iso-rag-route-dose-v1", "lane": lane, "backbone": backbone, "panel": panel,
            "totals": totals, "batches": rows, "source": receipt.source_digests(), "usage": scope.report(),
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        receipt.write(out, report)
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--lane", choices=LANES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.data.resolve(), args.out.resolve(), args.lane)), flush=True)


if __name__ == "__main__":
    main()
