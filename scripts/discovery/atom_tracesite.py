"""Threshold replication on placement adaptation."""

from scripts.discovery import atom_orbit as parent
from scripts.discovery import atom_trace as trace

NAME = "tracesite"
PARENT = parent
PIN = "912f96512e04e33b0d79dc20bacbd25bf252b6f1d12a19102d835d3cf2dab9d2"
MODULES = (trace, parent, *parent.MODULES)
