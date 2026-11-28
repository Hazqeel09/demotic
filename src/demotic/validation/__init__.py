"""Scientific Judge Validation, Adversarial Decoys, Reproducibility Auditing, and Conformal Prefilter Ladders."""

from .bench import BenchEvaluationReport, BenchItem, CalibrationBench
from .calibration import CalibrationMethod, ScoreCalibrator, fit_score_calibrator
from .certification import (
    CertificationReport,
    CertificationVerdict,
    PerDecoyKindMetrics,
    certify,
    compare_descriptors,
)
from .consensus import PredictorConsensusReport, aggregate_predictor_consensus
from .decoy_generator import (
    DEFAULT_DECOY_KINDS,
    DecoyKind,
    GeneratedDecoy,
    make_decoys,
)
from .metrics_registry import (
    METRIC_REGISTRY,
    MetricRegistry,
    MetricRole,
    MetricSpec,
    MetricTier,
    VetoCertificationReport,
    certify_metric,
    metric,
)
from .prefilter import (
    CalibratedTier,
    LadderCalibrationReport,
    LadderFilterResult,
    PrefilterLadder,
    PrefilterTier,
)
from .reproducibility import (
    DeterminismReport,
    EnsembleMetricStats,
    EnsembleScoreReport,
    MetricDeterminismStats,
    ReproducibilityVerdict,
    VarianceDecomposition,
    check_reproducibility,
    score_ensemble,
    spearman_brown_draws_needed,
    summarize_ensemble_metric,
)
from .target_calibration import (
    LCBResult,
    ShrinkageEstimate,
    TargetCalibrationResult,
    hierarchical_shrinkage,
    lower_confidence_bound,
    target_z_score,
)

__all__ = [
    "DEFAULT_DECOY_KINDS",
    "METRIC_REGISTRY",
    "BenchEvaluationReport",
    "BenchItem",
    "CalibratedTier",
    "CalibrationBench",
    "CalibrationMethod",
    "CertificationReport",
    "CertificationVerdict",
    "DecoyKind",
    "DeterminismReport",
    "EnsembleMetricStats",
    "EnsembleScoreReport",
    "GeneratedDecoy",
    "LCBResult",
    "LadderCalibrationReport",
    "LadderFilterResult",
    "MetricDeterminismStats",
    "MetricRegistry",
    "MetricRole",
    "MetricSpec",
    "MetricTier",
    "PerDecoyKindMetrics",
    "PredictorConsensusReport",
    "PrefilterLadder",
    "PrefilterTier",
    "ReproducibilityVerdict",
    "ScoreCalibrator",
    "ShrinkageEstimate",
    "TargetCalibrationResult",
    "VarianceDecomposition",
    "VetoCertificationReport",
    "aggregate_predictor_consensus",
    "certify",
    "certify_metric",
    "check_reproducibility",
    "compare_descriptors",
    "fit_score_calibrator",
    "hierarchical_shrinkage",
    "lower_confidence_bound",
    "make_decoys",
    "metric",
    "score_ensemble",
    "spearman_brown_draws_needed",
    "summarize_ensemble_metric",
    "target_z_score",
]
