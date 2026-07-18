"""Structured modeling contracts for Agentic AutoML."""

from src.modeling.schemas import (
    BaselineResult,
    BaselineType,
    Decision,
    DecisionResult,
    EvaluationResult,
    MetricName,
    SearchConfig,
    SearchResult,
    SearchStatus,
    TaskType,
)
from src.modeling.baseline import evaluate_dummy_baseline
from src.modeling.decision import decide_model_action
from src.modeling.evaluation import evaluate_predictions
from src.modeling.search import run_model_search

__all__ = [
    "BaselineResult",
    "BaselineType",
    "Decision",
    "DecisionResult",
    "EvaluationResult",
    "MetricName",
    "SearchConfig",
    "SearchResult",
    "SearchStatus",
    "TaskType",
    "decide_model_action",
    "evaluate_dummy_baseline",
    "evaluate_predictions",
    "run_model_search",
]
