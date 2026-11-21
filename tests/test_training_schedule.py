"""Torch-free unit tests for the trainer learning-rate schedules."""

from __future__ import annotations

import math

import pytest

from sim2real.training.schedule import (
    SCHEDULERS,
    ScheduleError,
    learning_rate_at_step,
    learning_rate_trajectory,
)


def _rate(step: int, **kwargs) -> float:
    base = {"peak_lr": 0.1, "max_steps": 100}
    base.update(kwargs)
    return learning_rate_at_step(step, **base)


def test_constant_is_the_default_and_never_changes():
    assert _rate(1) == pytest.approx(0.1)
    assert _rate(100) == pytest.approx(0.1)
    rates = learning_rate_trajectory(peak_lr=3e-4, max_steps=10)
    assert rates == pytest.approx([3e-4] * 10)


def test_cosine_reaches_peak_and_floor_at_the_endpoints():
    rates = learning_rate_trajectory(
        peak_lr=3e-4, max_steps=100, scheduler="cosine", warmup_steps=0, min_lr_ratio=0.05
    )
    assert rates[0] == pytest.approx(3e-4)
    assert rates[-1] == pytest.approx(3e-4 * 0.05)
    assert all(later <= earlier + 1e-15 for earlier, later in zip(rates, rates[1:], strict=False))


def test_cosine_warmup_is_linear_and_joins_the_decay_continuously():
    rates = learning_rate_trajectory(
        peak_lr=0.3, max_steps=100, scheduler="cosine", warmup_steps=10, min_lr_ratio=0.1
    )
    assert rates[0] == pytest.approx(0.3 / 10)
    assert rates[9] == pytest.approx(0.3)
    assert rates[10] == pytest.approx(0.3)
    # The first decayed point moves off the peak only after one more step.
    assert rates[11] < 0.3
    assert rates[11] > 0.29
    assert rates[-1] == pytest.approx(0.03)


def test_cosine_midpoint_matches_the_closed_form():
    peak, floor = 0.4, 0.04
    # 101 decay steps after a zero-length warm-up: step 51 is the midpoint.
    rate = _rate(51, peak_lr=peak, max_steps=101, scheduler="cosine", min_lr_ratio=0.1)
    expected = floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * 0.5))
    assert rate == pytest.approx(expected)


def test_step_and_parameter_validation_is_loud():
    for bad_step in (0, -1, True):
        with pytest.raises(ScheduleError, match="step"):
            _rate(bad_step)  # type: ignore[arg-type]
    with pytest.raises(ScheduleError, match="max_steps"):
        _rate(1, max_steps=0)
    with pytest.raises(ScheduleError, match="peak_lr"):
        _rate(1, peak_lr=0.0)
    with pytest.raises(ScheduleError, match="warmup_steps"):
        _rate(1, scheduler="cosine", warmup_steps=101)
    with pytest.raises(ScheduleError, match="min_lr_ratio"):
        _rate(1, scheduler="cosine", min_lr_ratio=1.0)
    with pytest.raises(ScheduleError, match="lr_scheduler"):
        _rate(1, scheduler="linear")


def test_registered_scheduler_names():
    assert SCHEDULERS == ("constant", "cosine")
