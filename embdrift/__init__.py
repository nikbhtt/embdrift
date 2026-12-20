"""embdrift: detect drift between embedding snapshots of a corpus or query log."""
from .io import Snapshot, SnapshotError, load, make_snapshot, save_npz
from .report import Report, Thresholds, compare, to_markdown

__all__ = ["Snapshot", "SnapshotError", "load", "make_snapshot", "save_npz",
           "Report", "Thresholds", "compare", "to_markdown"]
__version__ = "0.1.0"
