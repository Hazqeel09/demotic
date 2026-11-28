"""Glass-Box Biophysical Diagnostics, Causal Diff Attribution, Automated Repair, and Pareto Campaign Intelligence."""

from .campaign import (
    DEFAULT_HARD_VETOES,
    CampaignAnalyzer,
    CampaignEntry,
    CampaignReport,
    FailureRegime,
    GateBottleneck,
    RegionalAttribution,
    ShortlistCandidate,
    ShortlistReport,
    VetoedDesign,
    compute_constrained_pareto_ranks,
    compute_pareto_ranks_and_crowding,
    select_diverse_shortlist,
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
from .failure_modes import (
    FailureBucket,
    FailureBucketReport,
    diagnose_failure_bucket,
    summarize_cohort_buckets,
)
from .portfolio import (
    PortfolioCandidate,
    PortfolioSelectionReport,
    evaluate_joint_hit_probability,
    select_hit_portfolio,
)
from .ranking import (
    CertifiedRankReport,
    LOAOAxisStability,
    RankAxis,
    RankedCandidate,
    aggregate_certified_ranks,
)
from .repair import AppliedRepair, DesignRepairer, RepairReport

__all__ = [
    "DEFAULT_HARD_VETOES",
    "AppliedRepair",
    "CampaignAnalyzer",
    "CampaignEntry",
    "CampaignReport",
    "CertifiedRankReport",
    "DefectFinding",
    "DesignDoctor",
    "DesignRepairer",
    "DiagnosticReport",
    "DiffReport",
    "FailureBucket",
    "FailureBucketReport",
    "FailureRegime",
    "GateBottleneck",
    "GateCheck",
    "LOAOAxisStability",
    "PortfolioCandidate",
    "PortfolioSelectionReport",
    "RankAxis",
    "RankedCandidate",
    "RecommendedAction",
    "RegionalAttribution",
    "RepairReport",
    "ShortlistCandidate",
    "ShortlistReport",
    "StrengthFinding",
    "VetoedDesign",
    "aggregate_certified_ranks",
    "compute_constrained_pareto_ranks",
    "compute_pareto_ranks_and_crowding",
    "diagnose_failure_bucket",
    "evaluate_joint_hit_probability",
    "explain_diff",
    "select_diverse_shortlist",
    "select_hit_portfolio",
    "summarize_cohort_buckets",
]
