#!/usr/bin/env python3
"""Replay staged MuJoCo episodes in a live passive viewer.

This is a local visualization, not part of the ROS graph. It loads recorded
actions from one or more staging runs, resets each seeded scene, and steps the
backend at its control rate while a MuJoCo window shows the full arm, table and
cubes. By default it plays the first two successful clean episodes in sequence,
so a run shows two complete pick-and-place cycles.

    uv run python scripts/play_episode.py --staging data/staging/demo
    uv run python scripts/play_episode.py --staging data/staging/demo --seed 20024
    uv run python scripts/play_episode.py --staging data/staging/demo --episodes 2 --pause 1.0

Press Ctrl-C or close the window to quit. A display (X11 or Wayland) is
required. The viewer uses GLFW; the headless EGL setting used by the ROS node is
overridden here.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

# launch_passive uses GLFW; set this before importing mujoco or sim2real.sim.
os.environ["MUJOCO_GL"] = "glfw"

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from sim2real.expert.rollout import derive_episode_seed  # noqa: E402
from sim2real.expert.staging import StagingBuffer  # noqa: E402
from sim2real.sim import create_backend  # noqa: E402
from sim2real.sim.reset_handler import reset_environment  # noqa: E402


def _staging_runs(path: Path) -> list[StagingBuffer]:
    path = path.expanduser().resolve()
    if (path / "manifest.jsonl").is_file():
        return [StagingBuffer(path.parent, path.name)]
    runs = sorted(
        child for child in path.iterdir() if child.is_dir() and (child / "manifest.jsonl").is_file()
    )
    if not runs:
        raise SystemExit(f"no staging run with manifest.jsonl under {path}")
    return [StagingBuffer(run.parent, run.name) for run in runs]


def _holds_cube(backend, record, threshold_m: float = 0.16) -> bool:
    """Return True when the cube stays with the gripper through the place descent."""
    profile = str(record.randomization_report.get("profile", "default"))
    reset = reset_environment(
        backend,
        derive_episode_seed(record.seed, record.episode_index),
        randomization_enabled=profile != "none",
        randomization_profile=profile,
        task_instruction=record.task_instruction,
        randomization_dir=Path(backend.config_dir).parent / "randomization",
        episode_index=record.episode_index,
    )
    if not reset.success:
        return False
    phases = {str(entry["to"]): float(entry["time_s"]) for entry in record.transitions}
    start = phases.get("TRANSIT", phases.get("LIFT"))
    release = phases.get("RELEASE")
    if start is None or release is None:
        return False
    gaps: list[float] = []
    body_id = backend.model.body(record.task_object_id).id
    for index, step in enumerate(record.steps):
        if index:
            action = np.asarray(step.action, dtype=np.float64)
            backend.step(action[:7], float(action[7]))
        stamp = index / backend.control_rate_hz
        if start <= stamp < release:
            cube_z = float(backend.data.xpos[body_id][2])
            hand_z = float(np.asarray(backend.get_observation().robot_state.ee_pose)[2, 3])
            gaps.append(hand_z - cube_z)
    return bool(gaps) and max(gaps) <= threshold_m


def _select_records(
    records: list[object], episode_id: str, seed: int | None, count: int
) -> list[object]:
    ordered = sorted(records, key=lambda record: (record.seed, record.episode_index))
    if episode_id:
        matches = [record for record in ordered if record.episode_id == episode_id]
        if not matches:
            raise SystemExit(f"episode {episode_id!r} was not found")
        return matches[:1]
    if seed is not None:
        matches = [record for record in ordered if record.seed == seed]
        if not matches:
            raise SystemExit(f"seed {seed} was not found")
        return matches[:1]
    clean = [record for record in ordered if record.outcome == 1 and not record.is_perturbed]
    if not clean:
        clean = [record for record in ordered if record.outcome == 1]
    if not clean:
        raise SystemExit("no successful episode to replay")
    return clean


def _replay(viewer, backend, record, period: float, pause: float) -> None:
    profile = str(record.randomization_report.get("profile", "default"))
    reset = reset_environment(
        backend,
        derive_episode_seed(record.seed, record.episode_index),
        randomization_enabled=profile != "none",
        randomization_profile=profile,
        task_instruction=record.task_instruction,
        randomization_dir=Path(backend.config_dir).parent / "randomization",
        episode_index=record.episode_index,
    )
    if not reset.success:
        raise SystemExit(f"{record.episode_id}: reset failed: {reset.message}")

    print(
        f"episode={record.episode_id} seed={record.seed} steps={len(record.steps)} "
        f"outcome={record.outcome} task={record.task_object_id}"
    )
    viewer.sync()
    time.sleep(0.3)

    next_tick = time.monotonic()
    for step in record.steps[1:]:
        if not viewer.is_running():
            return
        action = np.asarray(step.action, dtype=np.float64)
        backend.step(action[:7], float(action[7]))
        viewer.sync()
        next_tick += period
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_tick = time.monotonic()

    end = time.monotonic() + pause
    while viewer.is_running() and time.monotonic() < end:
        viewer.sync()
        time.sleep(0.02)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", required=True, help="staging run directory or its parent")
    parser.add_argument("--episode-id", default="", help="replay one staged episode id")
    parser.add_argument("--seed", type=int, default=None, help="replay one episode by seed")
    parser.add_argument("--episodes", type=int, default=2, help="successful episodes to replay")
    parser.add_argument("--pause", type=float, default=1.0, help="seconds to hold each final pose")
    parser.add_argument("--speed", type=float, default=1.0, help="1.0 is real time")
    parser.add_argument("--config-dir", default="configs/sim")
    args = parser.parse_args(argv)

    if args.speed <= 0:
        parser.error("--speed must be positive")
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.pause < 0:
        parser.error("--pause must not be negative")

    records: list[object] = []
    for buffer in _staging_runs(Path(args.staging)):
        records.extend(buffer.iter_records())
    selected = _select_records(records, args.episode_id, args.seed, args.episodes)

    backend = create_backend("mujoco", args.config_dir)
    period = 1.0 / (backend.control_rate_hz * args.speed)
    try:
        if not args.episode_id and args.seed is None:
            checked: list[object] = []
            for record in selected:
                if _holds_cube(backend, record):
                    checked.append(record)
                else:
                    print(
                        f"skipping seed={record.seed}: cube does not stay held "
                        "through the place descent"
                    )
                if len(checked) >= args.episodes:
                    break
            selected = checked
            if not selected:
                raise SystemExit(
                    "no clean hold found; collect different seeds or pass --seed to replay one"
                )
            if len(selected) < args.episodes:
                print(f"only {len(selected)} clean episode(s) available; replaying all")

        try:
            viewer_context = mujoco.viewer.launch_passive(
                backend.model, backend.data, show_left_ui=False, show_right_ui=False
            )
        except Exception as exc:  # pragma: no cover - depends on the local display
            raise SystemExit(
                f"could not open the MuJoCo viewer ({exc}); a display is required"
            ) from exc

        with viewer_context as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.lookat[:] = [0.42, 0.0, 0.54]
            viewer.cam.distance = 1.85
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -24.0
            viewer.sync()
            try:
                for index, record in enumerate(selected, start=1):
                    if not viewer.is_running():
                        break
                    print(f"replay {index}/{len(selected)}")
                    _replay(viewer, backend, record, period, args.pause)
                print("replay finished; close the window to exit")
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(0.02)
            except KeyboardInterrupt:
                pass
    finally:
        time.sleep(0.3)
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
