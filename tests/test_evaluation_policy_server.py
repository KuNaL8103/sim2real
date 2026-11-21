"""Policy-server protocol tests in fake-model mode (no torch, no GPU)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from sim2real.evaluation import CheckpointPolicy, PolicyError, PolicyObservation
from sim2real.evaluation.policy_protocol import PROTOCOL_VERSION, read_packet, write_packet
from sim2real.training.checkpoint import METADATA_NAME, REQUIRED_FIELDS

ROOT = Path(__file__).resolve().parents[1]


def _checkpoint(tmp_path: Path) -> Path:
    checkpoint = tmp_path / "checkpoint-00000001"
    (checkpoint / "adapter").mkdir(parents=True)
    metadata = {field: None for field in REQUIRED_FIELDS}
    metadata.update(
        {
            "schema_version": 1,
            "chunk_size": 4,
            "n_action_steps": 4,
            "fps": 10.0,
            "state_dim": 8,
            "action_dim": 8,
            "camera_rename_map": {
                "observation.images.overhead": "observation.images.camera1",
                "observation.images.wrist": "observation.images.camera2",
            },
            "config": {
                "model": {
                    "expected_cameras": [
                        "observation.images.camera1",
                        "observation.images.camera2",
                    ]
                }
            },
            "dataset_root": str(tmp_path / "dataset"),
        }
    )
    (checkpoint / METADATA_NAME).write_text(json.dumps(metadata), encoding="utf-8")
    return checkpoint


def _observation() -> PolicyObservation:
    return PolicyObservation(
        state=np.arange(8, dtype=np.float64),
        task_instruction="pick up the red cube and place it in the left zone",
        images={
            "overhead": np.zeros((8, 8, 3), dtype=np.uint8),
            "wrist": np.zeros((8, 8, 3), dtype=np.uint8),
        },
    )


def _assert_handshake_failure(checkpoint: Path, **kwargs):
    policy = CheckpointPolicy(
        checkpoint, server_python=sys.executable, repo_root=ROOT, fake_model=True, **kwargs
    )
    with pytest.raises(PolicyError):
        policy.reset("pick", 20000)
    policy.close()


def test_cold_start_timeout_is_separate_from_call_timeout(tmp_path):
    """A slow model load must not be charged against the per-call timeout.

    Regression for the remote overfit analysis POLICY_ERROR: the real server sends ``hello``
    immediately, then loads the base model, then sends ``ready``. On a slow
    machine that load exceeded the 30 s per-call timeout and every episode
    failed before its first control step.
    """
    checkpoint = _checkpoint(tmp_path)
    slow = tmp_path / "slow_ready.py"
    delay = 1.5
    slow.write_text(
        "import sys, time\n"
        "from sim2real.evaluation.policy_protocol import (\n"
        "    PROTOCOL_VERSION, read_packet, write_packet)\n"
        "out = sys.stdout.buffer\n"
        "hello, _ = read_packet(sys.stdin.buffer)\n"
        "write_packet(out, {'type': 'hello', 'ok': True, 'protocol': PROTOCOL_VERSION,\n"
        "    'checkpoint_hash': hello.get('checkpoint_hash'), 'state_dim': 8,\n"
        "    'action_dim': 8, 'chunk_size': 4, 'fps': 10.0,\n"
        "    'image_keys': ['overhead', 'wrist']})\n"
        f"time.sleep({delay})\n"
        "write_packet(out, {'type': 'ready', 'ok': True, 'sample_seed': None})\n"
        "while True:\n"
        "    header, _ = read_packet(sys.stdin.buffer)\n"
        "    if header.get('type') == 'reset':\n"
        "        write_packet(out, {'type': 'reset', 'ok': True,\n"
        "            'sample_seed': header.get('sample_seed')})\n"
        "    elif header.get('type') == 'close':\n"
        "        break\n"
        "    else:\n"
        "        write_packet(out, {'type': 'error', 'message': 'unexpected'})\n"
        "        break\n",
        encoding="utf-8",
    )

    # Inherited per-call timeout (0.4 s) is too short for the 1.5 s load.
    strict = CheckpointPolicy(
        checkpoint,
        server_python=sys.executable,
        server_script=slow,
        repo_root=ROOT,
        timeout_s=0.4,
    )
    try:
        with pytest.raises(PolicyError, match="timed out"):
            strict.reset("pick", 20000)
    finally:
        strict.close()

    # A separate startup timeout lets the same load finish; calls stay strict.
    patient = CheckpointPolicy(
        checkpoint,
        server_python=sys.executable,
        server_script=slow,
        repo_root=ROOT,
        timeout_s=0.4,
        startup_timeout_s=10.0,
    )
    try:
        patient.reset("pick", 20000)
        assert patient.info["sample_seed"] == 20000
        assert patient.info["server_protocol"] == PROTOCOL_VERSION
    finally:
        patient.close()


def test_fake_model_handshake_and_chunk(tmp_path):
    policy = CheckpointPolicy(
        _checkpoint(tmp_path),
        server_python=sys.executable,
        repo_root=ROOT,
        fake_model=True,
        timeout_s=10.0,
    )
    try:
        policy.reset("pick", 20000)
        assert policy.info["server_protocol"] == PROTOCOL_VERSION
        pid = policy._process.pid
        policy.reset("pick", 20001)
        assert policy._process.pid == pid  # a live server is reused, not reloaded
        chunk = policy.act(_observation())
        assert chunk.actions.shape == (4, 8)
        assert np.all(np.isfinite(chunk.actions))
        assert chunk.step_period_s == pytest.approx(0.1)
    finally:
        policy.close()


def test_checkpoint_hash_mismatch_is_refused(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    policy = CheckpointPolicy(
        checkpoint,
        server_python=sys.executable,
        repo_root=ROOT,
        fake_model=True,
        timeout_s=10.0,
    )
    metadata_path = checkpoint / METADATA_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["chunk_size"] = 99
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    try:
        with pytest.raises(PolicyError):
            policy.reset("pick", 20000)
    finally:
        policy.close()


def test_missing_checkpoint_metadata_is_refused(tmp_path):
    with pytest.raises(PolicyError):
        CheckpointPolicy(tmp_path / "missing", server_python=sys.executable)


def test_num_steps_override_is_validated_and_recorded(tmp_path):
    for invalid in (0, -3, True):
        with pytest.raises(PolicyError, match="num_steps"):
            CheckpointPolicy(tmp_path / "missing", num_steps=invalid)
    checkpoint = _checkpoint(tmp_path)
    policy = CheckpointPolicy(
        checkpoint, server_python=sys.executable, repo_root=ROOT, fake_model=True, num_steps=25
    )
    try:
        policy.reset("pick up the red cube", 20000)
        assert policy.info["num_steps"] == 25
        # The fake model echoes the request in its ready frame, so the whole
        # command-flag -> server -> client path is exercised without torch.
        assert policy.info["server_num_steps"] == 25
        assert policy.act(_observation()).actions.shape == (4, 8)
    finally:
        policy.close()


def test_timeout_and_server_death_are_reported(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    sleeper = tmp_path / "sleeper.py"
    sleeper.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    _assert_handshake_failure(checkpoint, server_script=sleeper, timeout_s=0.3)

    dead = tmp_path / "dead.py"
    dead.write_text("raise SystemExit(1)\n", encoding="utf-8")
    _assert_handshake_failure(checkpoint, server_script=dead, timeout_s=0.5)


def test_malformed_frame_is_rejected(tmp_path):
    checkpoint = _checkpoint(tmp_path)
    malformed = tmp_path / "malformed.py"
    malformed.write_text(
        "import sys, time\n"
        "sys.stdout.buffer.write(b'garbage')\n"
        "sys.stdout.flush()\n"
        "time.sleep(5)\n",
        encoding="utf-8",
    )
    _assert_handshake_failure(checkpoint, server_script=malformed, timeout_s=0.5)


def test_protocol_round_trip_and_no_pickle():
    import io

    stream = io.BytesIO()
    write_packet(stream, {"type": "hello", "value": 1}, [b"abc"])
    stream.seek(0)
    header, blobs = read_packet(stream)
    assert header == {"type": "hello", "value": 1}
    assert blobs == [b"abc"]

    for name in ("policy_protocol.py", "policy_server.py"):
        path = (
            ROOT / "src" / "sim2real" / "evaluation" / name
            if name == "policy_protocol.py"
            else ROOT / "scripts" / name
        )
        source = path.read_text(encoding="utf-8").lower()
        assert "import pickle" not in source
        assert "pickle.loads" not in source
        assert "pickle.dumps" not in source
    time.sleep(0)


def test_deterministic_sample_seed_reproduces_and_varies(tmp_path):
    policy = CheckpointPolicy(
        _checkpoint(tmp_path),
        server_python=sys.executable,
        repo_root=ROOT,
        fake_model=True,
        timeout_s=10.0,
    )
    observation = _observation()
    try:
        policy.reset("pick", 20000)
        first = policy.act(observation).actions
        policy.reset("pick", 20000)
        second = policy.act(observation).actions
        policy.reset("pick", 20001)
        third = policy.act(observation).actions
        assert np.array_equal(first, second)
        assert not np.array_equal(first, third)
        assert policy.info["sample_seed"] in {20000, 20001}
    finally:
        policy.close()
