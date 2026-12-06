"""Backward-compatible re-export of Demotic's noise-aware successive-halving funnel (`demotic.validation.funnel`).

The pure mathematical funnel planner and Winner's-Curse confirmation helpers live in Layer 6a
(`demotic.validation.funnel`) so `demotic.planning`, `demotic.predict`, and `demotic.pipeline`
can all consume them while preserving Demotic's strict acyclic sub-layered DAG.
"""

from __future__ import annotations

from demotic.validation.funnel import (
    AcceptanceMode,
    CandidateConfirmation,
    ConfirmationStatus,
    FunnelPlanReport,
    FunnelResult,
    FunnelRung,
    MaxInflationReport,
    RungPlanStats,
    RungSummary,
    ScreenAndConfirmReport,
    SuccessiveHalvingFunnel,
    expected_max_inflation,
    plan_funnel,
    screen_and_confirm,
)

__all__ = [
    "AcceptanceMode",
    "CandidateConfirmation",
    "ConfirmationStatus",
    "FunnelPlanReport",
    "FunnelResult",
    "FunnelRung",
    "MaxInflationReport",
    "RungPlanStats",
    "RungSummary",
    "ScreenAndConfirmReport",
    "SuccessiveHalvingFunnel",
    "expected_max_inflation",
    "plan_funnel",
    "screen_and_confirm",
]
