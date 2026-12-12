"""Event issuer for the frozen native-atom substitution on observed physical axes."""

from casmi.inverse import cleavage_overlay
from scripts.discovery import cleavage_overlay_issue, cleavage_overlay_table, observed_event

TRAIN = cleavage_overlay_table.TRAIN
ARMS = cleavage_overlay_table.ARMS
COMPARISONS = cleavage_overlay_table.COMPARISONS
PRIMARY = cleavage_overlay_table.PRIMARY
corrections = cleavage_overlay_table.corrections
DEPENDENCIES = (cleavage_overlay_table, cleavage_overlay, cleavage_overlay_issue)


class EventTable(cleavage_overlay_table.Activation, observed_event.EventTable):
    def __init__(self, virtual, *, native=None):
        super().__init__(virtual)
        if native is None:
            native = cleavage_overlay_table.released("catalogue")
        self.activate(virtual.source, virtual.sites, native)
