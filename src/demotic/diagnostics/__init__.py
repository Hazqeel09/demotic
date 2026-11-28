"""Glass-Box Biophysical Diagnostics, Causal Diff Attribution, Automated Repair, and Pareto Campaign Intelligence."""

from .campaign import (
    CampaignAnalyzer,
    CampaignEntry,
    CampaignReport,
    GateBottleneck,
    compute_pareto_ranks_and_crowding,
)
from .diagnosis import (
    DefectFinding,
    DesignDoctor,
    DiagnosticReport,
    GateCheck,
    RecommendedAction,
    StrengthFinding,
)
from .explain import DiffReport, explain_diff
from .repair import AppliedRepair, DesignRepairer, RepairReport

__all__ = [
    "AppliedRepair",
    "CampaignAnalyzer",
    "CampaignEntry",
    "CampaignReport",
    "DefectFinding",
    "DesignDoctor",
    "DesignRepairer",
    "DiagnosticReport",
    "DiffReport",
    "GateBottleneck",
    "GateCheck",
    "RecommendedAction",
    "RepairReport",
    "StrengthFinding",
    "compute_pareto_ranks_and_crowding",
    "explain_diff",
]
