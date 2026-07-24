"""Typed budget policy, pricing, and usage contracts for Day 24.

Budgets are guard rails, never decision inputs. Exceeding one refuses or
terminates work with typed evidence; it must never change a model decision,
metric, retry outcome, or approval response.
``src.modeling.decision.decide_model_action`` remains the sole decision
authority.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from numbers import Integral, Real
from typing import Any

from src.modeling.schemas import SerializableContract

# Local pricing constants in USD per million tokens. These will drift from
# published rates; the as-of date is part of the persisted evidence so a
# reader can judge staleness.
PRICING_AS_OF = "2026-07-23"

# The installed Anthropic SDK honors a server Retry-After of at most 60
# seconds; anything larger falls back to capped exponential backoff. That 60
# is the conservative per-retry wait used in the effective-ceiling derivation.
SDK_MAX_RETRY_AFTER_SECONDS = 60.0

_MEBIBYTE = 1024 * 1024
_GIBIBYTE = 1024 * _MEBIBYTE

# Bytes held back from ordinary artifact writes so a terminal audit summary
# can always be persisted even when the run exhausted its quota.
TERMINAL_AUDIT_RESERVE_BYTES = _MEBIBYTE


class BudgetViolationCode(str, Enum):
    """Stable identifiers for budget guard-rail violations."""

    RUN_DEADLINE_EXCEEDED = "RUN_DEADLINE_EXCEEDED"
    ARTIFACT_QUOTA_EXCEEDED = "ARTIFACT_QUOTA_EXCEEDED"
    WORKER_ABANDONED_AT_SHUTDOWN = "WORKER_ABANDONED_AT_SHUTDOWN"
    INPUT_TOKEN_BUDGET_EXCEEDED = "INPUT_TOKEN_BUDGET_EXCEEDED"
    COST_BUDGET_EXCEEDED = "COST_BUDGET_EXCEEDED"
    UNKNOWN_MODEL_PRICING = "UNKNOWN_MODEL_PRICING"


@dataclass(frozen=True)
class BudgetViolation(SerializableContract):
    """One strict-JSON-safe guard-rail violation."""

    code: BudgetViolationCode | str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        code = (
            self.code
            if isinstance(self.code, BudgetViolationCode)
            else BudgetViolationCode(str(self.code))
        )
        message = str(self.message).strip()
        if not message:
            raise ValueError("message must not be empty.")
        details = dict(self.details)
        try:
            json.dumps(details, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise TypeError("details must be strict-JSON-serializable.") from exc
        object.__setattr__(self, "code", code)
        object.__setattr__(self, "message", message)
        object.__setattr__(self, "details", details)


class RunBudgetExceededError(RuntimeError):
    """Raised when a guard rail terminates or refuses work."""

    def __init__(self, violation: BudgetViolation) -> None:
        if not isinstance(violation, BudgetViolation):
            raise TypeError("violation must be a BudgetViolation.")
        self.violation = violation
        super().__init__(violation.message)


@dataclass(frozen=True)
class ModelPricing(SerializableContract):
    """USD per million tokens for one exact model identifier."""

    model: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float

    def __post_init__(self) -> None:
        model = str(self.model).strip()
        if not model:
            raise ValueError("model must not be empty.")
        for name in ("input_usd_per_mtok", "output_usd_per_mtok"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a non-negative finite number.")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(f"{name} must be a non-negative finite number.")
            object.__setattr__(self, name, numeric)
        object.__setattr__(self, "model", model)


MODEL_PRICING: dict[str, ModelPricing] = {
    pricing.model: pricing
    for pricing in (
        ModelPricing("claude-opus-4-8", 5.00, 25.00),
        ModelPricing("claude-sonnet-5", 3.00, 15.00),
        ModelPricing("claude-haiku-4-5", 1.00, 5.00),
    )
}


def pricing_for_model(model: str) -> ModelPricing | None:
    """Exact-ID lookup. Unknown models are an explicit condition, not zero."""
    return MODEL_PRICING.get(str(model).strip())


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    output_tokens: int,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
) -> float:
    """Estimate cost with cache tokens charged at the ordinary input rate.

    Raises :class:`RunBudgetExceededError` with ``UNKNOWN_MODEL_PRICING`` for a
    model absent from the local pricing table, so cost can never silently
    read as zero.
    """
    pricing = pricing_for_model(model)
    if pricing is None:
        raise RunBudgetExceededError(
            BudgetViolation(
                code=BudgetViolationCode.UNKNOWN_MODEL_PRICING,
                message=f"No local pricing entry for model {model!r}.",
                details={"model": str(model), "pricing_as_of": PRICING_AS_OF},
            )
        )
    charged_input = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
    return (
        charged_input * pricing.input_usd_per_mtok
        + output_tokens * pricing.output_usd_per_mtok
    ) / 1_000_000


@dataclass(frozen=True)
class UsageRecord(SerializableContract):
    """Measured Claude usage with all four SDK token fields and cost."""

    model: str
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int
    cache_read_input_tokens: int
    estimated_cost_usd: float

    def __post_init__(self) -> None:
        model = str(self.model).strip()
        if not model:
            raise ValueError("model must not be empty.")
        object.__setattr__(self, "model", model)
        for name in (
            "input_tokens",
            "output_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
            object.__setattr__(self, name, int(value))
        cost = self.estimated_cost_usd
        if isinstance(cost, bool) or not isinstance(cost, Real):
            raise ValueError("estimated_cost_usd must be a non-negative finite number.")
        numeric = float(cost)
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError("estimated_cost_usd must be a non-negative finite number.")
        object.__setattr__(self, "estimated_cost_usd", numeric)

    @classmethod
    def from_usage(cls, model: str, usage: Any) -> UsageRecord:
        """Build a record from an SDK usage object, pricing it locally."""
        input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        cache_creation = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        return cls(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation,
            cache_read_input_tokens=cache_read,
            estimated_cost_usd=estimate_cost_usd(
                model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_creation_input_tokens=cache_creation,
                cache_read_input_tokens=cache_read,
            ),
        )


def _validated_positive_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive finite number.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a positive finite number.")
    return numeric


def _validated_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


@dataclass(frozen=True)
class BudgetPolicy(SerializableContract):
    """Validated per-run guard-rail ceilings with Day 24 defaults."""

    run_deadline_seconds: float = 300.0
    max_dataset_rows: int = 100_000
    max_feature_columns: int = 500
    max_dataset_bytes: int = 512 * _MEBIBYTE
    max_artifact_bytes: int = _GIBIBYTE
    max_input_tokens: int = 100_000
    max_output_tokens: int = 4096
    max_cost_usd: float = 1.00
    anthropic_timeout_seconds: float = 30.0
    anthropic_max_retries: int = 2
    shutdown_drain_seconds: float = 10.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "run_deadline_seconds",
            _validated_positive_number("run_deadline_seconds", self.run_deadline_seconds),
        )
        for name in (
            "max_dataset_rows",
            "max_feature_columns",
            "max_dataset_bytes",
            "max_artifact_bytes",
            "max_input_tokens",
            "max_output_tokens",
        ):
            object.__setattr__(
                self, name, _validated_positive_int(name, getattr(self, name))
            )
        object.__setattr__(
            self, "max_cost_usd", _validated_positive_number("max_cost_usd", self.max_cost_usd)
        )
        object.__setattr__(
            self,
            "anthropic_timeout_seconds",
            _validated_positive_number(
                "anthropic_timeout_seconds", self.anthropic_timeout_seconds
            ),
        )
        retries = self.anthropic_max_retries
        if isinstance(retries, bool) or not isinstance(retries, Integral):
            raise ValueError("anthropic_max_retries must be an integer between 0 and 5.")
        retries = int(retries)
        if retries < 0 or retries > 5:
            raise ValueError("anthropic_max_retries must be an integer between 0 and 5.")
        object.__setattr__(self, "anthropic_max_retries", retries)
        object.__setattr__(
            self,
            "shutdown_drain_seconds",
            _validated_positive_number(
                "shutdown_drain_seconds", self.shutdown_drain_seconds
            ),
        )

    @property
    def anthropic_operation_ceiling_seconds(self) -> float:
        """Worst-case wall clock for one SDK operation.

        Timeouts are themselves retried, so the ceiling is
        ``timeout x (max_retries + 1)`` plus, conservatively, the SDK's maximum
        accepted Retry-After wait before each retry. The raw timeout alone
        understates the caller's real exposure by roughly a factor of three at
        the defaults.
        """
        return (
            self.anthropic_timeout_seconds * (self.anthropic_max_retries + 1)
            + SDK_MAX_RETRY_AFTER_SECONDS * self.anthropic_max_retries
        )

    @property
    def advisory_boundary_ceiling_seconds(self) -> float:
        """Worst case when both the count and generate operations run."""
        return 2 * self.anthropic_operation_ceiling_seconds
