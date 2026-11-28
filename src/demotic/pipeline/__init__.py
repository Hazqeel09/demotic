"""Resumable, checkpointed, fault-isolated batch execution pipelines for Demotic."""

from .codesign import (
    CandidateGenerator,
    CoDesignCampaign,
    CoDesignRoundReport,
    DesignProposal,
    DirectoryProposalAdapter,
    PhysicsMutagenesisGenerator,
)
from .funnel import (
    AcceptanceMode,
    FunnelPlanReport,
    FunnelResult,
    FunnelRung,
    RungPlanStats,
    RungSummary,
    SuccessiveHalvingFunnel,
    plan_funnel,
)
from .runner import BatchItemRecord, BatchRunner, BatchRunResult, IsolationMode, ItemStatus
from .stages import ImmutableStageError, StageIntegrityError, StagePipeline, StageRecord

__all__ = [
    "AcceptanceMode",
    "BatchItemRecord",
    "BatchRunResult",
    "BatchRunner",
    "CandidateGenerator",
    "CoDesignCampaign",
    "CoDesignRoundReport",
    "DesignProposal",
    "DirectoryProposalAdapter",
    "FunnelPlanReport",
    "FunnelResult",
    "FunnelRung",
    "ImmutableStageError",
    "IsolationMode",
    "ItemStatus",
    "PhysicsMutagenesisGenerator",
    "RungPlanStats",
    "RungSummary",
    "StageIntegrityError",
    "StagePipeline",
    "StageRecord",
    "SuccessiveHalvingFunnel",
    "plan_funnel",
]
