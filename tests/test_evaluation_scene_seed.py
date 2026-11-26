"""Training-scene reproduction: dataset index -> recorded generation scene.

The closed-loop convention used to pass the dataset *position* as the episode
index, which resets a different randomization scene. These tests pin the mapping
and the refusal that makes the mistake impossible through the new path.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sim2real.evaluation import (
    EvaluationConfig,
    SceneSeedError,
    TrainingScene,
    ZeroPolicy,
    load_training_scenes,
    run_eval_episode,
    scene_for_dataset_index,
    validate_training_scene,
)
from sim2real.expert import derive_episode_seed
from sim2real.sim import create_backend

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "lerobot" / "train_v1"
STAGING = ROOT / "data" / "staging"
HAS_RECORDED_SCENES = (DATASET / "meta" / "sim2real_split.json").is_file() and STAGING.is_dir()


def _fixture(tmp_path: Path, *, episodes: list[tuple[int, str, int, int, int | None]]):
    """Build ``dataset_root`` + ``staging`` with the repository's layout."""
    dataset_root = tmp_path / "lerobot" / "train_v1"
    (dataset_root / "meta").mkdir(parents=True)
    staging = tmp_path / "staging" / "run"
    staging.mkdir(parents=True)
    split = {"train": [], "val": [], "by_source": {}, "seed": 0, "val_fraction": 0.2}
    for index, episode_id, seed, generation_index, recorded_seed in episodes:
        section = "train" if index % 2 == 0 else "val"
        split[section].append({"episode_id": episode_id, "index": index, "source": "mujoco"})
        randomization_seed = (
            derive_episode_seed(seed, generation_index) if recorded_seed is None else recorded_seed
        )
        (staging / f"episode_{episode_id}.json").write_text(
            json.dumps(
                {
                    "episode_id": episode_id,
                    "seed": seed,
                    "episode_index": generation_index,
                    "randomization_seed": randomization_seed,
                }
            ),
            encoding="utf-8",
        )
    (dataset_root / "meta" / "sim2real_split.json").write_text(json.dumps(split), encoding="utf-8")
    return dataset_root


def test_maps_dataset_position_to_the_recorded_generation_scene(tmp_path):
    dataset_root = _fixture(
        tmp_path,
        episodes=[(0, "run_ep0000", 10000, 0, None), (1, "run_ep0004", 10004, 4, None)],
    )
    scenes = load_training_scenes(dataset_root)
    assert sorted(scenes) == [0, 1]
    scene = scene_for_dataset_index(dataset_root, 1)
    assert scene.seed == 10004
    assert scene.generation_episode_index == 4
    assert scene.randomization_seed == derive_episode_seed(10004, 4)
    assert scene.derived_randomization_seed == scene.randomization_seed
    assert scene.episode_id == "run_ep0004"
    assert scene.sidecar.endswith("episode_run_ep0004.json")
    assert scene.as_dict()["generation_episode_index"] == 4


def test_dataset_position_is_not_the_generation_index():
    # The defect this module closes: position 1 is episode ep0004, not ep0001.
    assert derive_episode_seed(10004, 0) != derive_episode_seed(10004, 4)
    scene = TrainingScene(
        dataset_index=1,
        episode_id="cli_mujoco_10000_1793611074_ep0004",
        seed=10004,
        generation_episode_index=4,
        randomization_seed=derive_episode_seed(10004, 4),
        sidecar="sidecar.json",
    )
    with pytest.raises(SceneSeedError, match="generation episode_index"):
        validate_training_scene(scene, seed=10004, episode_index=0)
    with pytest.raises(SceneSeedError, match="request seed"):
        validate_training_scene(scene, seed=10000, episode_index=4)
    validate_training_scene(scene, seed=10004, episode_index=4)


def test_missing_sidecar_is_a_hard_error(tmp_path):
    dataset_root = _fixture(
        tmp_path,
        episodes=[(0, "run_ep0000", 10000, 0, None), (2, "run_ep0008", 10008, 8, None)],
    )
    (tmp_path / "staging" / "run" / "episode_run_ep0000.json").unlink()
    with pytest.raises(SceneSeedError, match="no sidecar for episode run_ep0000"):
        load_training_scenes(dataset_root)


def test_inconsistent_recorded_seed_is_rejected(tmp_path):
    dataset_root = _fixture(tmp_path, episodes=[(0, "run_ep0000", 10000, 0, 12345)])
    with pytest.raises(SceneSeedError, match="randomization_seed 12345"):
        load_training_scenes(dataset_root)


def test_missing_split_manifest_is_rejected(tmp_path):
    dataset_root = tmp_path / "lerobot" / "train_v1"
    (dataset_root / "meta").mkdir(parents=True)
    with pytest.raises(SceneSeedError, match="split manifest not found"):
        load_training_scenes(dataset_root)


def test_missing_staging_root_is_rejected(tmp_path):
    dataset_root = _fixture(tmp_path, episodes=[(0, "run_ep0000", 10000, 0, None)])
    with pytest.raises(SceneSeedError, match="staging root not found"):
        load_training_scenes(dataset_root, staging_root=tmp_path / "absent")


def test_unknown_dataset_index_is_rejected(tmp_path):
    dataset_root = _fixture(tmp_path, episodes=[(0, "run_ep0000", 10000, 0, None)])
    with pytest.raises(SceneSeedError, match="not in the split manifest"):
        scene_for_dataset_index(dataset_root, 7)


def test_duplicate_dataset_index_is_rejected(tmp_path):
    dataset_root = _fixture(tmp_path, episodes=[(0, "run_ep0000", 10000, 0, None)])
    split_path = dataset_root / "meta" / "sim2real_split.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split["val"].append({"episode_id": "run_ep0001", "index": 0, "source": "mujoco"})
    split_path.write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(SceneSeedError, match="duplicate dataset index 0"):
        load_training_scenes(dataset_root)


def test_runner_refuses_a_scene_that_does_not_match_the_request():
    scene = TrainingScene(
        dataset_index=1,
        episode_id="run_ep0004",
        seed=10004,
        generation_episode_index=4,
        randomization_seed=derive_episode_seed(10004, 4),
        sidecar="sidecar.json",
    )
    backend = create_backend("fake", "configs/sim")
    try:
        with pytest.raises(SceneSeedError, match="generation episode_index"):
            run_eval_episode(
                backend,
                ZeroPolicy(),
                seed=10004,
                episode_index=0,
                config=EvaluationConfig(),
                eval_run_id="scene_guard",
                config_hash="test",
                filter_config=None,
                training_scene=scene,
            )
    finally:
        backend.close()


@pytest.mark.skipif(
    not HAS_RECORDED_SCENES,
    reason="train_v1 staging sidecars are absent (data/ is git-ignored)",
)
def test_every_train_v1_episode_reproduces_its_recorded_scene():
    scenes = load_training_scenes(DATASET)
    assert len(scenes) == 40
    for index, scene in scenes.items():
        sidecar = json.loads(Path(scene.sidecar).read_text(encoding="utf-8"))
        assert scene.randomization_seed == sidecar["randomization_seed"], index
        assert scene.derived_randomization_seed == sidecar["randomization_seed"], index
        assert scene.seed == sidecar["seed"], index
        assert scene.generation_episode_index == sidecar["episode_index"], index
        validate_training_scene(
            scene, seed=scene.seed, episode_index=scene.generation_episode_index
        )

    # The two scenes used by the pre-registered check.
    first = scene_for_dataset_index(DATASET, 0)
    second = scene_for_dataset_index(DATASET, 1)
    assert (first.seed, first.generation_episode_index) == (10000, 0)
    assert (second.seed, second.generation_episode_index) == (10004, 4)
    assert first.randomization_seed == 3013166615
    assert second.randomization_seed == 3273369978
    # The previous convention is now refused rather than silently resetting a
    # different scene.
    with pytest.raises(SceneSeedError):
        validate_training_scene(second, seed=10004, episode_index=0)
    for dataset_index in (2, 3):
        scene = scene_for_dataset_index(DATASET, dataset_index)
        assert scene.generation_episode_index != dataset_index
