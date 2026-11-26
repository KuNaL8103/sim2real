"""Learning-rate schedules for the offline trainer.

Pure Python and torch-free so the ROS-free core suite and CI can exercise every
branch. The trainer asks for the rate of a given **1-based optimizer step**, so
a resumed run recomputes exactly the same value from the step counter and no
optimizer state needs to be stored.

``constant`` is the default and reproduces the historical single-rate loop
exactly. ``cosine`` performs an optional linear warm-up and then a cosine decay
from the peak rate to ``min_lr_ratio * peak`` over the remaining steps.
"""

from __future__ import annotations

import math

SCHEDULERS = ("constant", "cosine")


class ScheduleError(ValueError):
    """Raised for an unknown scheduler or an invalid schedule parameter."""


def learning_rate_at_step(
    step: int,
    *,
    peak_lr: float,
    max_steps: int,
    scheduler: str = "constant",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.05,
) -> float:
    """Return the learning rate for the 1-based optimizer ``step``.

    Args:
        step: 1-based optimizer step (the first step is ``1``).
        peak_lr: the configured rate, and the ceiling of every schedule.
        max_steps: the step count the schedule is laid out over.
        scheduler: ``constant`` or ``cosine``.
        warmup_steps: linear warm-up length in steps (``0`` disables it).
        min_lr_ratio: cosine floor as a fraction of ``peak_lr``.

    The decay is laid out over ``max_steps``; steps beyond it stay at the floor,
    and a linear warm-up yields exactly ``peak_lr`` at step ``warmup_steps``.
    """
    if scheduler not in SCHEDULERS:
        raise ScheduleError(f"lr_scheduler: expected one of {list(SCHEDULERS)}")
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ScheduleError("step: expected an integer >= 1")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ScheduleError("max_steps: expected an integer >= 1")
    if not math.isfinite(float(peak_lr)) or float(peak_lr) <= 0.0:
        raise ScheduleError("peak_lr: expected a finite number > 0")
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ScheduleError("warmup_steps: expected an integer >= 0")
    if warmup_steps > max_steps:
        raise ScheduleError("warmup_steps: expected <= max_steps")
    if not math.isfinite(float(min_lr_ratio)) or not 0.0 <= float(min_lr_ratio) < 1.0:
        raise ScheduleError("min_lr_ratio: expected a finite number in [0, 1)")

    peak = float(peak_lr)
    if scheduler == "constant":
        return peak
    if warmup_steps > 0 and step <= warmup_steps:
        # Step ``warmup_steps`` lands exactly on the peak, so the warm-up and the
        # decay join continuously.
        return peak * (step / warmup_steps)
    floor = peak * float(min_lr_ratio)
    decay_steps = max(1, max_steps - warmup_steps)
    # The first decayed step is exactly the peak and the last step is exactly the
    # floor, so ``peak_lr`` is really used and ``min_lr_ratio`` is reached.
    progress = 1.0 if decay_steps == 1 else min(1.0, (step - warmup_steps - 1) / (decay_steps - 1))
    return floor + 0.5 * (peak - floor) * (1.0 + math.cos(math.pi * progress))


def learning_rate_trajectory(
    *,
    peak_lr: float,
    max_steps: int,
    scheduler: str = "constant",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.05,
) -> list[float]:
    """The full schedule as a list, indexed by ``step - 1`` (used by tests)."""
    return [
        learning_rate_at_step(
            step,
            peak_lr=peak_lr,
            max_steps=max_steps,
            scheduler=scheduler,
            warmup_steps=warmup_steps,
            min_lr_ratio=min_lr_ratio,
        )
        for step in range(1, max_steps + 1)
    ]


def loop_override_warning(
    *,
    scheduler: str,
    config_max_steps: int,
    loop_max_steps: int | None,
) -> str | None:
    """Warn when a CLI loop bound disagrees with the schedule denominator.

    ``Trainer.lr_for_step`` reads ``max_steps`` from the config, so
    ``--max-steps`` on a decaying schedule extends or shortens the *loop* while
    the learning-rate curve stays laid out over the config value. Returns the
    message to print, or ``None`` when there is nothing to warn about.
    """
    if scheduler not in SCHEDULERS:
        raise ScheduleError(f"lr_scheduler: expected one of {list(SCHEDULERS)}")
    if loop_max_steps is None or scheduler == "constant":
        return None
    if isinstance(loop_max_steps, bool) or not isinstance(loop_max_steps, int):
        raise ScheduleError("loop_max_steps: expected an integer or None")
    if loop_max_steps < 1:
        raise ScheduleError("loop_max_steps: expected >= 1")
    if loop_max_steps == int(config_max_steps):
        return None
    return (
        f"--max-steps {loop_max_steps} differs from training.max_steps "
        f"{int(config_max_steps)} and training.lr_scheduler is {scheduler!r}: the override "
        "changes only the loop bound. The schedule denominator stays the config value, so "
        "the learning-rate curve is unchanged (it still reaches the floor at step "
        f"{int(config_max_steps)})."
    )


__all__ = [
    "SCHEDULERS",
    "ScheduleError",
    "learning_rate_at_step",
    "learning_rate_trajectory",
    "loop_override_warning",
]
