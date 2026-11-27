"""Training config validation and horizon bookkeeping."""

from __future__ import annotations

import copy

import pytest

from sim2real.training.config import ConfigError, load_training_config, parse_training_config


@pytest.fixture()
def raw_config() -> dict:
    config = load_training_config("configs/training/smolvla_lora.yaml")
    return copy.deepcopy(config.raw)


def _parse(raw: dict):
    return parse_training_config(copy.deepcopy(raw))


def test_verified_smolvla_config_loads():
    config = load_training_config("configs/training/smolvla_lora.yaml")
    assert config.model.family == "smolvla"
    assert config.model.revision == "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    assert config.lora.r == 32
    assert config.lora.alpha == 64
    assert config.data.fps == 10.0
    assert config.horizon_seconds == pytest.approx(5.0)


def test_openvla_config_is_explicitly_unvalidated():
    config = load_training_config("configs/training/openvla7b_lora.yaml")
    assert config.model.family == "openvla7b"
    assert config.model.validated is False
    assert config.model.revision is None


@pytest.mark.parametrize(
    ("mutate", "key_path"),
    [
        (lambda raw: raw["lora"].__setitem__("r", 0), "lora.r"),
        (lambda raw: raw["lora"].__setitem__("alpha", 0), "lora.alpha"),
        (lambda raw: raw["lora"].__setitem__("dropout", 1.0), "lora.dropout"),
        (lambda raw: raw["lora"].__setitem__("target_modules", []), "lora.target_modules"),
        (lambda raw: raw["model"].__setitem__("family", "unknown"), "model.family"),
        (lambda raw: raw["training"].__setitem__("max_steps", 0), "training.max_steps"),
        (lambda raw: raw["training"].__setitem__("batch_size", 0), "training.batch_size"),
        (lambda raw: raw["training"].pop("seed"), "training.seed"),
        (lambda raw: raw["training"].__setitem__("n_action_steps", 99), "training.n_action_steps"),
        (lambda raw: raw["tracking"].__setitem__("backend", "tensorboard"), "tracking.backend"),
        (lambda raw: raw["data"].__setitem__("rename_map", {}), "data.rename_map"),
        (
            lambda raw: raw["data"]["rename_map"].pop("observation.images.wrist"),
            "does not map every camera",
        ),
        (lambda raw: raw.__setitem__("unexpected_section", {}), "unknown keys"),
        (lambda raw: raw["training"].__setitem__("lr_scheduler", "linear"), "lr_scheduler"),
        (lambda raw: raw["training"].__setitem__("warmup_steps", -1), "warmup_steps"),
        (lambda raw: raw["training"].__setitem__("warmup_steps", 5000), "warmup_steps"),
        (lambda raw: raw["training"].__setitem__("min_lr_ratio", 1.0), "min_lr_ratio"),
        (lambda raw: raw["training"].__setitem__("min_lr_ratio", -0.1), "min_lr_ratio"),
    ],
)
def test_invalid_config_has_key_path(raw_config, mutate, key_path):
    mutate(raw_config)
    with pytest.raises(ConfigError, match=key_path):
        _parse(raw_config)


def test_horizon_seconds_comes_from_chunk_and_fps(raw_config):
    raw_config["training"]["chunk_size"] = 25
    raw_config["training"]["n_action_steps"] = 10
    raw_config["data"]["fps"] = 5.0
    config = _parse(raw_config)
    assert config.horizon_seconds == pytest.approx(5.0)
    assert config.training.n_action_steps == 10


def test_duplicate_rename_targets_rejected(raw_config):
    raw_config["data"]["rename_map"]["observation.images.wrist"] = "observation.images.camera1"
    with pytest.raises(ConfigError, match="data.rename_map"):
        _parse(raw_config)


def test_config_hash_is_deterministic_and_value_sensitive():
    first = load_training_config("configs/training/smolvla_lora.yaml")
    second = load_training_config("configs/training/smolvla_lora.yaml")
    assert first.config_hash == second.config_hash
    changed = second.to_dict()
    changed["training"]["max_steps"] = 99
    from sim2real.training.checkpoint import config_hash

    assert config_hash(changed) != first.config_hash


def test_learning_rate_schedule_defaults_keep_config_hashes(raw_config):
    """A config without the schedule keys is unchanged by the new fields."""
    raw = copy.deepcopy(raw_config)
    for key in ("lr_scheduler", "warmup_steps", "min_lr_ratio"):
        raw["training"].pop(key, None)
    config = _parse(raw)
    assert config.training.lr_scheduler == "constant"
    assert config.training.warmup_steps == 0
    assert config.training.min_lr_ratio == 0.05

    # The hash is computed from the file content, so the new keys cannot change
    # the hash of an existing config; spelling out their defaults is a new file.
    spelled_out = copy.deepcopy(raw)
    spelled_out["training"].update(
        {"lr_scheduler": "constant", "warmup_steps": 0, "min_lr_ratio": 0.05}
    )
    assert _parse(raw).config_hash == config.config_hash
    assert _parse(spelled_out).config_hash != config.config_hash

    # Regression guard for the exact file the remote overfit checkpoint used:
    # its recorded config hash must still match (editing that file invalidates
    # the checkpoint provenance).
    overfit = load_training_config("configs/training/smolvla_lora_overfit_remote.yaml")
    assert overfit.config_hash == (
        "4bf236f2e1d8623f66e661199c06cea2a07dbc0b4e29b49ccdeeb75545684a4a"
    )
    assert overfit.to_dict()["training"]["lr_scheduler"] == "constant"


def test_cosine_schedule_round_trips_and_is_exported(raw_config):
    raw_config["training"].update(
        {"lr_scheduler": "cosine", "warmup_steps": 5, "min_lr_ratio": 0.1, "max_steps": 50}
    )
    config = _parse(raw_config)
    assert config.training.lr_scheduler == "cosine"
    exported = config.to_dict()["training"]
    assert exported["lr_scheduler"] == "cosine"
    assert exported["warmup_steps"] == 5
    assert exported["min_lr_ratio"] == pytest.approx(0.1)


def test_cosine_overfit_probe_config_matches_the_plan():
    config = load_training_config("configs/training/smolvla_lora_overfit_cosine.yaml")
    assert config.data.episode_indices == (0, 1)
    assert config.training.max_steps == 1000
    assert config.training.batch_size == 4
    assert config.training.lr == pytest.approx(3e-4)
    assert config.training.lr_scheduler == "cosine"
    assert config.training.warmup_steps == 50
    assert config.training.min_lr_ratio == pytest.approx(0.05)
    assert config.training.save_every == 200
    assert config.lora.r == 64
    assert config.lora.alpha == 128
    # Resolve the configured pattern against a realistic fake module tree: it
    # must cover every action-expert projection and nothing else.
    from sim2real.training.lora import module_name_tree, resolve_target_modules

    fake = module_name_tree(
        [
            "model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj",
            "model.vlm_with_expert.lm_expert.layers.0.self_attn.k_proj",
            "model.vlm_with_expert.lm_expert.layers.0.self_attn.v_proj",
            "model.vlm_with_expert.lm_expert.layers.0.self_attn.o_proj",
            "model.vlm_with_expert.lm_expert.layers.0.mlp.gate_proj",
            "model.vlm_with_expert.lm_expert.layers.0.mlp.up_proj",
            "model.vlm_with_expert.lm_expert.layers.0.mlp.down_proj",
            "model.vlm_with_expert.lm_expert.lm_head",
            "model.vlm_with_expert.lm_expert.norm",
            "model.state_proj",
            "model.action_in_proj",
            "model.action_out_proj",
            "model.action_time_mlp_in",
            "model.action_time_mlp_out",
            "model.vlm_with_expert.vlm.layers.0.self_attn.q_proj",
        ]
    )
    resolved = resolve_target_modules(list(config.lora.target_modules), fake)
    expert = [name for name in resolved if "lm_expert" in name]
    assert len(expert) == 7
    for suffix in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert any(name.endswith(f".{suffix}") for name in expert), suffix
    # The frozen VLM backbone, the expert's head/norm, and the state/action
    # projections are never in the action-expert group.
    assert not any("vlm.layers" in name for name in resolved)
    assert not any(name.endswith("lm_head") or name.endswith(".norm") for name in resolved)
    assert {
        "model.state_proj",
        "model.action_in_proj",
        "model.action_out_proj",
        "model.action_time_mlp_in",
        "model.action_time_mlp_out",
    } <= set(resolved)
    assert len(resolved) == 12
    assert config.training.n_action_steps == config.training.chunk_size == 50


def test_warmup_without_cosine_is_rejected(raw_config):
    raw_config["training"]["warmup_steps"] = 5
    with pytest.raises(ConfigError, match="training.warmup_steps"):
        _parse(raw_config)


def test_episode_indices_subset_is_validated_and_exported(raw_config):
    raw_config["data"]["episode_indices"] = [0, 1]
    config = _parse(raw_config)
    assert config.data.episode_indices == (0, 1)
    assert config.to_dict()["data"]["episode_indices"] == [0, 1]
    assert config.to_dict()["data"]["episode_indices"] == [0, 1]

    for invalid in ([], [0, 0], [-1], [True]):
        broken = copy.deepcopy(raw_config)
        broken["data"]["episode_indices"] = invalid
        with pytest.raises(ConfigError, match="episode_indices"):
            _parse(broken)


def _assert_only_budget_fields_change(reference_path, candidate_path, *, max_steps, save_every):
    base = load_training_config(reference_path)
    longer = load_training_config(candidate_path)
    assert longer.training.max_steps == max_steps
    assert longer.training.save_every == save_every
    assert longer.config_hash != base.config_hash

    # The raw YAML differs only in those two training keys.
    left = copy.deepcopy(base.raw)
    right = copy.deepcopy(longer.raw)
    left["training"]["max_steps"] = right["training"]["max_steps"] = 0
    left["training"]["save_every"] = right["training"]["save_every"] = 0
    assert left == right

    # The parsed projection agrees everywhere except the two fields.
    left_dict = base.to_dict()
    right_dict = longer.to_dict()
    for key in ("max_steps", "save_every"):
        left_dict["training"].pop(key)
        right_dict["training"].pop(key)
    assert left_dict == right_dict
    return base, longer


def test_3000_step_budget_config_changes_only_the_budget_and_save_cadence():
    _assert_only_budget_fields_change(
        "configs/training/smolvla_lora_overfit_cosine.yaml",
        "configs/training/smolvla_lora_overfit_cosine_3000.yaml",
        max_steps=3000,
        save_every=500,
    )


def test_8000_step_budget_config_changes_only_the_budget_and_save_cadence():
    first, longer = _assert_only_budget_fields_change(
        "configs/training/smolvla_lora_overfit_cosine_3000.yaml",
        "configs/training/smolvla_lora_overfit_cosine_8000.yaml",
        max_steps=8000,
        save_every=1000,
    )
    # And against the 1,000-step probe as well: three distinct hashes.
    thousand = load_training_config("configs/training/smolvla_lora_overfit_cosine.yaml")
    assert len({thousand.config_hash, first.config_hash, longer.config_hash}) == 3
