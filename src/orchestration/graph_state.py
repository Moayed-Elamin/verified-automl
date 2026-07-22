"""Graph-execution state wrapping the Day 14B orchestration control record.

``GraphState`` is the value LangGraph threads between nodes. It embeds the
existing :class:`~src.orchestration.state.OrchestrationState` whole, as the
single owner of run-level control facts, and adds only the transient scratch
fields required to carry inputs and typed boundary objects between stages.

No transient field duplicates anything already tracked on ``control``. Anything
a Day 13 signature needs that already lives there (``run_id``, ``current_stage``,
``retries_remaining``) is read from ``state.control`` at the call site.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from src.modeling.schemas import (
    BaselineResult,
    EvaluationResult,
    MetricName,
    SearchResult,
)
from src.orchestration.state import OrchestrationState


@dataclass
class GraphState:
    """Transient graph-execution state around a single ``OrchestrationState``."""

    # Control record: the sole owner of run-level orchestration facts.
    control: OrchestrationState

    # --- Run inputs, supplied before execution ---
    # profile_dataframe(df, target_col); build_preprocessing_pipeline(profile, target_col)
    raw_df: Any = None
    target_col: str | None = None
    # Recency features must use an explicit run input, never wall-clock time or
    # a timestamp inferred from the dataset.
    reference_date: date | datetime | str | None = None
    # run_model_search(X_train, y_train, X_val, y_val, ...) and
    # evaluate_dummy_baseline(y_train, y_val, ...) take the splits explicitly.
    X_train: Any = None
    y_train: Any = None
    X_val: Any = None
    y_val: Any = None
    # artifact_root is a positional argument of both run_model_search and
    # evaluate_dummy_baseline; it is a run input, not a control fact.
    artifact_root: str | None = None
    # decide_model_action(..., primary_metric, minimum_improvement, ...) policy inputs.
    primary_metric: MetricName | str = MetricName.ROC_AUC
    minimum_improvement: float = 0.0
    # evaluate_predictions(..., threshold) and evaluate_dummy_baseline(..., threshold,
    # random_seed) defaults, kept configurable so candidate and baseline agree.
    threshold: float = 0.5
    random_seed: int = 42
    # run_model_search requires a SearchConfig whose run_id equals control.run_id.
    search_config: Any = None
    # Which search attempt this is (1-based). Used to select the per-attempt
    # config and artifact subdirectory. Not a retry counter: retries_used and
    # retry_budget live on control and are not duplicated here.
    attempt: int = 1

    # --- Typed boundary objects produced during execution ---
    profile: dict[str, Any] | None = None
    preprocessing_decisions: dict[str, Any] | None = None
    preprocessor: Any = None
    search_result: SearchResult | None = None
    candidate_evaluation: EvaluationResult | None = None
    baseline_result: BaselineResult | None = None
    decision_result: Any = None

    # --- Observability ---
    # Optional Day 20A human-approval state. Existing graphs leave both empty.
    # Runtime types are enforced by the approval boundary. Keeping these as Any
    # avoids reversing the orchestration -> agent package dependency direction.
    pending_approval: Any = None
    approval_history: list[Any] = field(default_factory=list)

    # Records each node invocation so a test can prove search ran exactly once.
    node_calls: list[str] = field(default_factory=list)
