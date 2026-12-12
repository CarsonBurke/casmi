"""Fit scan-conditioned continuous mass response on signed raw FIT offers."""

from __future__ import annotations

import sys
from pathlib import Path

from casmi.inverse import precision_density, precision_density_cuda, scan_marks
from casmi.inverse import precision_path as model
from scripts.discovery import event_fit, residual_background_fit, route_training, scan_marks_fit

ROOT = Path("data/tmp/discovery_precision_path_20261212")
MODULE = "scripts.discovery.precision_path_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
ARMS = model.ARMS
BATCH, EPOCHS = scan_marks_fit.BATCH, scan_marks_fit.EPOCHS
METRICS = scan_marks_fit.METRICS
TRIAL = sys.modules[__name__]
make = model.Reader
training_table = scan_marks_fit.training_table
measure = scan_marks_fit.measure
DEPENDENCIES = (
    model,
    precision_density,
    precision_density_cuda,
    scan_marks,
    scan_marks_fit,
    scan_marks_fit.path_scan_virtual,
    *scan_marks_fit.path_scan_virtual.DEPENDENCIES,
    residual_background_fit,
    *residual_background_fit.DEPENDENCIES,
)


def declaration(root):
    return event_fit.declaration(TRIAL, root)


def contract():
    return event_fit.contract(TRIAL, scan_marks_fit.contract()["upstream"], *DEPENDENCIES)


if __name__ == "__main__":
    route_training.main(TRIAL)
