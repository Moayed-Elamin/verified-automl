"""Contract tests: policy defaults, pricing arithmetic, deadline, ledger."""

from __future__ import annotations

import json

import pytest

from src.budget.contracts import (
    PRICING_AS_OF,
    BudgetPolicy,
    BudgetViolation,
    BudgetViolationCode,
    ModelPricing,
    RunBudgetExceededError,
    UsageRecord,
    estimate_cost_usd,
    pricing_for_model,
)
from src.budget.deadline import RunDeadline
from src.budget.ledger import ArtifactLedger


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_policy_defaults_match_the_day24_table() -> None:
    policy = BudgetPolicy()
    assert policy.run_deadline_seconds == 300.0
    assert policy.max_dataset_rows == 100_000
    assert policy.max_feature_columns == 500
    assert policy.max_dataset_bytes == 512 * 1024 * 1024
    assert policy.max_artifact_bytes == 1024 * 1024 * 1024
    assert policy.max_input_tokens == 100_000
    assert policy.max_output_tokens == 4096
    assert policy.max_cost_usd == 1.00
    assert policy.anthropic_timeout_seconds == 30.0
    assert policy.anthropic_max_retries == 2
    assert policy.shutdown_drain_seconds == 10.0


def test_policy_is_strict_json_and_frozen() -> None:
    policy = BudgetPolicy()
    json.dumps(policy.to_dict(), allow_nan=False)
    with pytest.raises(AttributeError):
        policy.max_cost_usd = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_deadline_seconds": 0},
        {"run_deadline_seconds": float("inf")},
        {"max_dataset_rows": 0},
        {"max_feature_columns": -1},
        {"max_dataset_bytes": True},
        {"max_artifact_bytes": 0},
        {"max_input_tokens": 0},
        {"max_output_tokens": 0},
        {"max_cost_usd": 0},
        {"max_cost_usd": float("nan")},
        {"anthropic_timeout_seconds": -1},
        {"anthropic_max_retries": -1},
        {"anthropic_max_retries": 6},
        {"anthropic_max_retries": 2.5},
        {"shutdown_drain_seconds": 0},
    ],
)
def test_policy_rejects_invalid_values(overrides: dict) -> None:
    with pytest.raises(ValueError):
        BudgetPolicy(**overrides)


def test_operation_ceiling_is_timeout_times_attempts_plus_retry_after() -> None:
    policy = BudgetPolicy()
    assert policy.anthropic_operation_ceiling_seconds == 30.0 * 3 + 60.0 * 2 == 210.0
    assert policy.advisory_boundary_ceiling_seconds == 420.0

    zero_retry = BudgetPolicy(anthropic_max_retries=0)
    assert zero_retry.anthropic_operation_ceiling_seconds == 30.0


def test_pricing_table_covers_the_three_supplied_models() -> None:
    assert PRICING_AS_OF == "2026-07-23"
    assert pricing_for_model("claude-opus-4-8") == ModelPricing(
        "claude-opus-4-8", 5.00, 25.00
    )
    assert pricing_for_model("claude-sonnet-5") == ModelPricing(
        "claude-sonnet-5", 3.00, 15.00
    )
    assert pricing_for_model("claude-haiku-4-5") == ModelPricing(
        "claude-haiku-4-5", 1.00, 5.00
    )
    assert pricing_for_model("claude-imaginary-9") is None


def test_cost_charges_cache_tokens_at_the_input_rate() -> None:
    cost = estimate_cost_usd(
        "claude-sonnet-5",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_creation_input_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
    )
    # Three million input-rate tokens at $3 plus one million output at $15.
    assert cost == pytest.approx(3 * 3.00 + 15.00)


def test_unknown_model_pricing_is_a_typed_violation_not_zero() -> None:
    with pytest.raises(RunBudgetExceededError) as excinfo:
        estimate_cost_usd("claude-imaginary-9", input_tokens=1, output_tokens=1)
    assert excinfo.value.violation.code is BudgetViolationCode.UNKNOWN_MODEL_PRICING


def test_usage_record_from_usage_keeps_all_four_fields() -> None:
    class FakeUsage:
        input_tokens = 1000
        output_tokens = 200
        cache_creation_input_tokens = 300
        cache_read_input_tokens = 400

    record = UsageRecord.from_usage("claude-sonnet-5", FakeUsage())
    assert record.input_tokens == 1000
    assert record.output_tokens == 200
    assert record.cache_creation_input_tokens == 300
    assert record.cache_read_input_tokens == 400
    assert record.estimated_cost_usd == pytest.approx(
        (1000 + 300 + 400) * 3.00 / 1e6 + 200 * 15.00 / 1e6
    )
    json.dumps(record.to_dict(), allow_nan=False)


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_tokens": -1},
        {"output_tokens": True},
        {"estimated_cost_usd": float("nan")},
        {"estimated_cost_usd": -0.5},
        {"model": "  "},
    ],
)
def test_usage_record_rejects_invalid_values(overrides: dict) -> None:
    values = {
        "model": "claude-sonnet-5",
        "input_tokens": 1,
        "output_tokens": 1,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "estimated_cost_usd": 0.0,
    }
    values.update(overrides)
    with pytest.raises(ValueError):
        UsageRecord(**values)


def test_violation_requires_strict_json_details() -> None:
    with pytest.raises(TypeError):
        BudgetViolation(
            code=BudgetViolationCode.RUN_DEADLINE_EXCEEDED,
            message="x",
            details={"bad": float("nan")},
        )


def test_deadline_counts_only_active_time() -> None:
    clock = FakeClock()
    deadline = RunDeadline(10.0, clock=clock)
    assert not deadline.expired()  # never started

    deadline.start()
    clock.now = 4.0
    deadline.pause()  # 4 active seconds consumed
    clock.now = 100.0  # long human pause, must not count
    deadline.resume()
    clock.now = 105.0  # 5 more active seconds
    assert deadline.elapsed_active_seconds() == pytest.approx(9.0)
    assert not deadline.expired()
    clock.now = 107.0
    assert deadline.expired()
    with pytest.raises(RunBudgetExceededError) as excinfo:
        deadline.raise_if_expired(boundary="profile")
    violation = excinfo.value.violation
    assert violation.code is BudgetViolationCode.RUN_DEADLINE_EXCEEDED
    assert violation.details["boundary"] == "profile"
    json.dumps(deadline.to_evidence(), allow_nan=False)


def test_ledger_reserve_commit_release_and_terminal_reserve() -> None:
    ledger = ArtifactLedger(1000, terminal_reserve_bytes=100)

    token = ledger.reserve(800)
    ledger.commit(token)
    assert ledger.snapshot()["committed_bytes"] == 800

    # Ordinary writes cannot consume the terminal allowance: 800 + 150 > 900.
    with pytest.raises(RunBudgetExceededError) as excinfo:
        ledger.reserve(150)
    assert excinfo.value.violation.code is BudgetViolationCode.ARTIFACT_QUOTA_EXCEEDED
    assert excinfo.value.violation.details["requested_bytes"] == 150

    # A terminal reservation is never refused: the violation record itself
    # must always be persistable, even past the quota.
    terminal = ledger.reserve(150, terminal=True)
    ledger.commit(terminal)
    assert ledger.snapshot()["committed_bytes"] == 950
    over_quota_terminal = ledger.reserve(500, terminal=True)
    ledger.commit(over_quota_terminal)
    assert ledger.snapshot()["committed_bytes"] == 1450

    # A failed write releases its reservation without committing bytes.
    small = ledger.reserve(10, terminal=True)
    ledger.release(small)
    snapshot = ledger.snapshot()
    assert snapshot["reserved_bytes"] == 0
    assert snapshot["committed_bytes"] == 1450


def test_ledger_clamps_the_terminal_reserve_under_tiny_quotas() -> None:
    ledger = ArtifactLedger(2048)  # default reserve of 1 MiB must clamp
    assert ledger.terminal_reserve_bytes == 2047
    with pytest.raises(ValueError):
        ArtifactLedger(1000, terminal_reserve_bytes=-1)


def test_ledger_charge_committed_records_but_never_deletes(tmp_path) -> None:
    ledger = ArtifactLedger(1000, terminal_reserve_bytes=100)
    assert ledger.charge_committed(500) is None
    violation = ledger.charge_committed(600)
    assert violation is not None
    assert violation.code is BudgetViolationCode.ARTIFACT_QUOTA_EXCEEDED
    assert ledger.violated
    with pytest.raises(RunBudgetExceededError):
        ledger.raise_if_violated()
    # Bytes stay accounted; nothing is rolled back.
    assert ledger.snapshot()["committed_bytes"] == 1100


def test_ledger_charge_tree_charges_growth_exactly_once(tmp_path) -> None:
    ledger = ArtifactLedger(10_000, terminal_reserve_bytes=100)
    root = tmp_path / "run"
    root.mkdir()
    (root / "a.bin").write_bytes(b"x" * 300)

    first_total = ledger.charge_tree(root, already_charged=0)
    assert first_total == 300
    assert ledger.snapshot()["committed_bytes"] == 300

    (root / "b.bin").write_bytes(b"y" * 200)
    second_total = ledger.charge_tree(root, already_charged=first_total)
    assert second_total == 500
    assert ledger.snapshot()["committed_bytes"] == 500

    # No growth, no double charge.
    third_total = ledger.charge_tree(root, already_charged=second_total)
    assert third_total == 500
    assert ledger.snapshot()["committed_bytes"] == 500
