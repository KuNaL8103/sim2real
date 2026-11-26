"""Reproduce the recorded training scene of a dataset episode.

A training episode was generated at its own **generation** episode index. The
randomization sampler is a function of ``(randomization_seed, episode_index)``
and the seed itself is ``derive_episode_seed(seed, generation_index)``, so a
closed-loop check that passes the dataset *position* (0, 1, 2, ...) as the
episode index resets a different, unseen scene.

Example of the hazard this module removes:

    derive_episode_seed(10004, 0) ==  704825159   # dataset position 1
    derive_episode_seed(10004, 4) == 3273369978   # recorded generation index

The mapping comes from the dataset's own ``meta/sim2real_split.json``
(``index -> episode_id``) and the staging sidecar
``episode_<episode_id>.json`` (``seed``, ``episode_index``,
``randomization_seed``). If either is missing or inconsistent, every function
here raises :class:`SceneSeedError`: a training-scene check must never silently
reset a different scene.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sim2real.expert import derive_episode_seed

SPLIT_NAME = "sim2real_split.json"


class SceneSeedError(ValueError):
    """Raised when a recorded training scene cannot be resolved unambiguously."""


@dataclass(frozen=True)
class TrainingScene:
    """The recorded provenance of one dataset episode."""

    dataset_index: int
    episode_id: str
    seed: int
    generation_episode_index: int
    randomization_seed: int
    sidecar: str

    @property
    def derived_randomization_seed(self) -> int:
        return derive_episode_seed(self.seed, self.generation_episode_index)

    def as_dict(self) -> dict[str, Any]:
        return {
            "dataset_index": self.dataset_index,
            "episode_id": self.episode_id,
            "seed": self.seed,
            "generation_episode_index": self.generation_episode_index,
            "randomization_seed": self.randomization_seed,
            "sidecar": self.sidecar,
        }


def _require_int(value: Any, path: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SceneSeedError(f"{path}: expected an integer")
    if value < minimum:
        raise SceneSeedError(f"{path}: expected >= {minimum}")
    return value


def _split_records(dataset_root: Path) -> list[tuple[int, str]]:
    path = dataset_root / "meta" / SPLIT_NAME
    if not path.is_file():
        raise SceneSeedError(
            f"{path}: split manifest not found; the training-scene mapping is unavailable"
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SceneSeedError(f"{path}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise SceneSeedError(f"{path}: expected a mapping")
    records: list[tuple[int, str]] = []
    seen: set[int] = set()
    for section in ("train", "val"):
        rows = data.get(section, [])
        if not isinstance(rows, list):
            raise SceneSeedError(f"{path}: {section} must be a list")
        for position, row in enumerate(rows):
            if not isinstance(row, dict):
                raise SceneSeedError(f"{path}: {section}[{position}] must be a mapping")
            index = _require_int(row.get("index"), f"{path}: {section}[{position}].index")
            episode_id = row.get("episode_id")
            if not isinstance(episode_id, str) or not episode_id.strip():
                raise SceneSeedError(
                    f"{path}: {section}[{position}].episode_id must be a non-empty string"
                )
            if index in seen:
                raise SceneSeedError(f"{path}: duplicate dataset index {index}")
            seen.add(index)
            records.append((index, episode_id))
    if not records:
        raise SceneSeedError(f"{path}: no episodes recorded")
    return records


def _default_staging_root(dataset_root: Path) -> Path:
    """``data/lerobot/train_v1`` -> ``data/staging`` (the repository convention)."""
    return dataset_root.parent.parent / "staging"


def _sidecar_index(staging_root: Path) -> dict[str, Path]:
    if not staging_root.is_dir():
        raise SceneSeedError(
            f"{staging_root}: staging root not found; cannot resolve recorded training scenes"
        )
    index: dict[str, Path] = {}
    for path in sorted(staging_root.rglob("episode_*.json")):
        episode_id = path.name[len("episode_") : -len(".json")]
        if episode_id in index:
            raise SceneSeedError(
                f"{staging_root}: duplicate sidecar for episode {episode_id}: "
                f"{index[episode_id]} and {path}"
            )
        index[episode_id] = path
    if not index:
        raise SceneSeedError(f"{staging_root}: no episode_*.json sidecars found")
    return index


def _scene_from_sidecar(sidecar: Path, *, dataset_index: int, episode_id: str) -> TrainingScene:
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SceneSeedError(f"{sidecar}: cannot read the sidecar: {exc}") from exc
    if not isinstance(data, dict):
        raise SceneSeedError(f"{sidecar}: expected a mapping")
    recorded_id = data.get("episode_id")
    if recorded_id != episode_id:
        raise SceneSeedError(
            f"{sidecar}: episode_id {recorded_id!r} does not match the split "
            f"manifest {episode_id!r}"
        )
    seed = _require_int(data.get("seed"), f"{sidecar}: seed")
    generation_index = _require_int(data.get("episode_index"), f"{sidecar}: episode_index")
    randomization_seed = _require_int(
        data.get("randomization_seed"), f"{sidecar}: randomization_seed"
    )
    derived = derive_episode_seed(seed, generation_index)
    if derived != randomization_seed:
        raise SceneSeedError(
            f"{sidecar}: recorded randomization_seed {randomization_seed} != "
            f"derive_episode_seed({seed}, {generation_index}) = {derived}"
        )
    return TrainingScene(
        dataset_index=dataset_index,
        episode_id=episode_id,
        seed=seed,
        generation_episode_index=generation_index,
        randomization_seed=randomization_seed,
        sidecar=str(sidecar),
    )


def load_training_scenes(
    dataset_root: str | Path, *, staging_root: str | Path | None = None
) -> dict[int, TrainingScene]:
    """Map every dataset episode index to its recorded training scene.

    Raises:
        SceneSeedError: the split manifest, a sidecar, or a recorded value is
            missing, duplicated or inconsistent.
    """
    root = Path(dataset_root)
    staging = Path(staging_root) if staging_root is not None else _default_staging_root(root)
    records = _split_records(root)
    sidecars = _sidecar_index(staging)
    scenes: dict[int, TrainingScene] = {}
    for index, episode_id in records:
        sidecar = sidecars.get(episode_id)
        if sidecar is None:
            raise SceneSeedError(
                f"{staging}: no sidecar for episode {episode_id} (dataset index {index}); "
                "the training-scene mapping is unavailable"
            )
        scenes[index] = _scene_from_sidecar(sidecar, dataset_index=index, episode_id=episode_id)
    return dict(sorted(scenes.items()))


def scene_for_dataset_index(
    dataset_root: str | Path,
    dataset_index: int,
    *,
    staging_root: str | Path | None = None,
) -> TrainingScene:
    """Resolve one dataset episode index; a missing mapping is a hard error."""
    index = _require_int(dataset_index, "dataset_index")
    scenes = load_training_scenes(dataset_root, staging_root=staging_root)
    scene = scenes.get(index)
    if scene is None:
        raise SceneSeedError(
            f"{dataset_root}: dataset index {index} is not in the split manifest "
            f"(known indices: {sorted(scenes)})"
        )
    return scene


def validate_training_scene(scene: TrainingScene, *, seed: int, episode_index: int) -> None:
    """Reject a request that would reset a scene other than ``scene``.

    ``episode_index`` must be the recorded **generation** index, not the dataset
    position. The derived seed is checked as well, so a sidecar that disagrees
    with the sampler cannot slip through.
    """
    if int(seed) != scene.seed:
        raise SceneSeedError(
            f"{scene.episode_id}: request seed {int(seed)} != recorded seed {scene.seed}"
        )
    if int(episode_index) != scene.generation_episode_index:
        raise SceneSeedError(
            f"{scene.episode_id}: request episode_index {int(episode_index)} != recorded "
            f"generation episode_index {scene.generation_episode_index}; the dataset "
            "position is not the generation index"
        )
    derived = derive_episode_seed(int(seed), int(episode_index))
    if derived != scene.randomization_seed:
        raise SceneSeedError(
            f"{scene.episode_id}: derived randomization seed {derived} != recorded "
            f"{scene.randomization_seed}"
        )


__all__ = [
    "SceneSeedError",
    "TrainingScene",
    "load_training_scenes",
    "scene_for_dataset_index",
    "validate_training_scene",
]
