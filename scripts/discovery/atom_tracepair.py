"""Threshold replication on site-pair feedback."""

from scripts.discovery import atom_trace as trace
from scripts.discovery import atom_triangle as parent

NAME = "tracepair"
PARENT = parent
PIN = "2b2e3080e54650433b097d5d5527ae612a7d083e2d599ae479afe224a4f9f023"
MODULES = (trace, parent, *parent.MODULES)
