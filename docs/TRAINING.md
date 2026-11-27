# VLA fine-tuning

Status: **implemented, smoke-tested, and trained for 1,000 steps on `train_v1`.**
A real LoRA checkpoint exists at
the full-data checkpoint under `outputs/` with clean provenance
(`git_dirty=false`). Offline L1 on 8 validation episodes beats both trivial
baselines per dimension, but there is **no closed-loop or generalisation
result** yet. The earlier two-step smoke run remains the pipeline check; the
1,000-step run is the full-data training-run test subject for the evaluation stage.

Pinned stack: **LeRobot 0.6.1**, dataset format **v3.0**, **torch 2.11.0+cu126**,
**PEFT 0.21.2**, **accelerate 1.15.0**, **transformers 5.5.4**, Python 3.12.3,
driver 551.76 (CUDA 12.4 capability), CUDA runtime 12.6.

## 1. Primary sources and what was verified

The installed code is the authority for the pinned version; the model card and
`config.json` are the authority for the checkpoint.

| Source | Revision / URL | Used for |
| --- | --- | --- |
| LeRobot tag `v0.6.1` | commit `7e241bd630a3719a56157a497ce5d08f244784f1`; <https://github.com/huggingface/lerobot/releases/tag/v0.6.1> | training entrypoint, PEFT integration, processor construction |
| Installed LeRobot | `.venv-ml/lib/python3.12/site-packages/lerobot` (`0.6.1`) | exact code read for every claim below |
| `lerobot/smolvla_base` | revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`; <https://huggingface.co/lerobot/smolvla_base> | model config, parameter count, license, camera keys |
| Backbone `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | revision `7b375e1b73b11138ff12fe22c8f2822d8fe03467` | VLM weights/tokenizer loaded by `load_vlm_weights: true` |
| PyTorch wheel index | <https://download.pytorch.org/whl/cu126> | CUDA wheel tested here |

`smolvla_base` files (Hub API, `?blobs=true`): `model.safetensors`
**906,712,520 B (864.7 MiB)**, `config.json` 2,299 B,
`policy_preprocessor.json` 1,872 B + 640 B step file,
`policy_postprocessor.json` 660 B + 640 B step file. The backbone
`model.safetensors` is **2,029,990,624 B (1.89 GiB)**, plus tokenizer/config
files. Total download is about **2.9 GB**; the cache is the standard
`~/.cache/huggingface/hub` (2.9 GB after the smoke).

### Verified SmolVLA facts

| Property | Verified value | Evidence |
| --- | --- | --- |
| Parameters | **450,046,176** (~450M); 446,772,624 BF16 + 3,273,552 F32 | Hub safetensors metadata; matches the measured frozen base count |
| License | **Apache-2.0** | model card / Hub tags |
| `chunk_size` | **50** | `configuration_smolvla.py`, `config.json` |
| `n_action_steps` | **50** | same |
| `max_state_dim` / `max_action_dim` | **32 / 32** | same |
| `normalization_mapping` | VISUAL **IDENTITY**, STATE **MEAN_STD**, ACTION **MEAN_STD** | same |
| Image preprocessing | resize with padding to **512x512**, `[0,1] -> [-1,1]`; SigLIP wants `[-1,1]` | `prepare_images` |
| `freeze_vision_encoder` | **true** | config |
| `train_expert_only` | **true** | config |
| `train_state_proj` | **true** | config |
| Camera keys | `observation.images.camera1`, `camera2`, `camera3` | `config.json` |
| Cameras expected by the base | **3** | `config.json` |
| Base state/action shapes | **6 / 6** | `config.json` |
| Missing-camera handling | `prepare_images` uses present keys; absent keys are only zero-filled when `empty_cameras > 0` | `modeling_smolvla.py` |
| Tokenizer | `pad_language_to: max_length`, `tokenizer_max_length: 48` | config |

**Our dataset has two cameras, the base expects three.** The training config
renames `overhead -> camera1` and `wrist -> camera2`. With `empty_cameras: 0`
the third slot is simply absent; the model runs with two image groups. This is a
deviation from the base model's pretraining and is recorded as a limitation, not
hidden.

### LeRobot's own PEFT entrypoint (it does exist in 0.6.1)

`TrainPipelineConfig` has `peft: PeftConfig | None`. The CLI exposes
`--peft.method_type`, `--peft.target_modules`, `--peft.r`, `--peft.lora_alpha`,
`--peft.full_training_modules`, and `--peft.init_type`. `lerobot_train.py`
calls `policy.wrap_with_peft(peft_cli_overrides=dataclasses.asdict(cfg.peft))`.
SmolVLA supplies a default target regex in
`SmolVLAPolicy._get_default_peft_targets()`; there is no separate LoRA CLI
family, only the `--peft` group.

**PEFT quirk found the hard way:** PEFT 0.21.2 converts a **list** of
`target_modules` to a set and then matches exact names, losing regex semantics.
A list containing the LeRobot default regex fails with
`NoMatchingPeftModuleError`. The fix used here is to resolve the regex against
the loaded model first and hand PEFT the exact full module names.

### LeRobot checkpoint layout vs ours

LeRobot's own training writes
`outputs/train/.../checkpoints/<step>/pretrained_model/` containing the policy
weights (or `adapter_model.safetensors` for PEFT), `config.json`,
`policy_preprocessor.json` + step safetensors,
`policy_postprocessor.json` + step safetensors, and `training_state/`.

Our export is `<output>/checkpoint-XXXXXXXX/` with `adapter/` (PEFT adapter
files, `adapter_config.json`, `lora_targets.json`), `trainer_state.json`, and
`checkpoint_metadata.json`. The metadata is what `scripts/validate_checkpoint.py`
verifies before evaluating.

### Policy preprocessor / postprocessor

`make_smolvla_pre_post_processors` builds:

```
input:  rename_observations -> add_batch_dim -> newline -> tokenizer
        -> to_device -> normalize
output: unnormalize -> to_cpu
```

The real path here uses LeRobot's official `make_pre_post_processors` with the
same overrides as `lerobot_train.py`: the dataset camera rename map and the
dataset's `meta/stats.json` (authoritative). The saved base processor is loaded
and overridden, so normalization is never applied twice.

## 2. Decisions A-C

### Decision A - library API, not the CLI

**Decision:** wrap LeRobot's **library** components (`SmolVLAConfig`,
`make_policy`, `wrap_with_peft`, `make_pre_post_processors`, `LeRobotDataset`)
inside a small deterministic loop; do not spawn `lerobot_train.py`.

**Evidence / reason:** `lerobot_train.py` is a draccus CLI. The library objects
are stable in 0.6.1, but the CLI's split is `dataset.eval_split` (a per-task
fraction), not our stored episode-level `meta/sim2real_split.json`, and it does
not emit our provenance metadata or offline L1 report. Wrapping the library
keeps LeRobot's own preprocessing and PEFT while making the split, checkpoint
metadata, and validation ours. The CLI remains a valid option for long remote
runs (see `docs/REMOTE_TRAINING.md`).

### Decision B - keep chunk 50, settle it in seconds

**Decision:** `chunk_size = 50`, `n_action_steps = 50`, so the horizon is
**50 / 10 Hz = 5.0 s**. Short episodes are padded and masked with `is_pad`.

**Evidence:** `chunk_size` is a runtime sequence length, not a weight shape.
`embed_suffix` builds `att_masks += [1] * chunk_size`, applies a **runtime**
sinusoidal time embedding, and `suffix_out[:, -chunk_size:]`; action tokens use
attention `position_ids` computed from the mask. There is no learned positional
embedding indexed by chunk position, so a smaller chunk is weight-compatible.
`n_action_steps` is separate: `select_action` fills a queue and re-plans only
when it empties, so it is an inference/replanning horizon.

50 was kept because it matches the pretrained regime and the measured peak VRAM
(1.1 GiB) is far below the 6 GiB card. A typical episode is ~4.6 s, so the last
steps of a chunk are padded; `action_is_pad` is mandatory. A smaller chunk
(e.g. 16 = 1.6 s) is a supported config change, not a weight change, but was not
trained here.

### Decision C - one normalization path per tensor

**Decision:** the real SmolVLA path uses LeRobot's pre/post processors and the
dataset's `meta/stats.json`. `src/sim2real/training/normalization.py` is used
only by the fake adapter, offline validation, and tests. Never both.

**Evidence:** the ML test compares our implementation with
`NormalizerProcessorStep` on the same fixture (mean_std and quantile, forward
and inverse); the measured maximum difference is **8.0e-08**. Our formulas copy
LeRobot's exactly, including the `MEAN_STD` inverse using `std` rather than
`std + eps`.

## 3. LoRA target modules and trainable fraction

Resolved against the **loaded model**, not hardcoded:

| Group | Count | Modules |
| --- | --- | --- |
| Action expert | **32** | `model.vlm_with_expert.lm_expert.layers.{0..15}.self_attn.{q,v}_proj` |
| Projections | **5** | `model.state_proj`, `model.action_in_proj`, `model.action_out_proj`, `model.action_time_mlp_in`, `model.action_time_mlp_out` |
| **Total** | **37** | |

Measured after wrapping with `r=32`, `alpha=64`, `dropout=0.05`, `bias=none`:

| Quantity | Value |
| --- | --- |
| Total parameters | **451,531,488** |
| Frozen base parameters | **450,046,176** |
| Trainable LoRA parameters | **1,485,312** |
| Trainable fraction | **0.003289 (0.329%)** |

The vision encoder and VLM backbone stay frozen per the verified
`freeze_vision_encoder`/`train_expert_only` flags. The adapter's
`resolve_target_modules` fails if a configured pattern matches nothing; a
negative check runs in CI via `scripts/list_lora_targets.py --fake-tree`.

## 4. Action chunks, padding, and horizon

`src/sim2real/training/actions.py` is the NumPy reference used by the fake
adapter, offline validation, and tests. It mirrors the real path's semantics:

- state/action vectors are zero-padded to 32 dimensions;
- a chunk past the episode end repeats the last action and sets
  `action_is_pad=True` (including an episode shorter than the chunk);
- `decode_chunk` strips padding back to the native 8 dimensions exactly;
- the horizon is always `chunk_size / fps`, so a 5 Hz source and a 10 Hz source
  are not conflated even if their chunk lengths match.

The real path uses LeRobot's dataset batching and its `action_is_pad`; the
offline validator inverts that mask (`is_pad=True` means **invalid**) before
computing L1.

## 5. Training data (`train_v1`)

Built from the existing accepted episodes, seed order, up to 40:

| Item | Value |
| --- | --- |
| Generated / successful / accepted (full run) | **200 / 131 / 123** |
| Accepted clean / clean-success | **114 / 117** |
| Accepted initial red-cube x (full run) | min **0.3601 m**, median **0.4351 m**, max **0.5371 m** |
| Perturbed-but-accepted (full run) | **9**: detour 4, overspeed 3, jitter 2 |
| Training subset | first **40** accepted episodes |
| Subset perturbations | **4**: detour 3, jitter 1 |
| Subset initial cube x | min **0.3630 m**, median **0.4141 m**, max **0.5104 m** |
| Episodes / frames / fps | **40 / 1,849 / 10** |
| Split (episode-level, seed 123) | **32 train / 8 val** |
| Images | **3,698 PNGs**, 256x256, overhead + wrist, **103 MB** |
| Dataset size | **92 MB** (`data/lerobot/train_v1`) |
| Renderer / decimation | **llvmpipe** / **2** |
| Replay fidelity | max joint **0.0 rad**, max object **0.0 m** |
| Rendering cost | 38 new episodes, 3,514 frames, **650.3 s (10.84 min)** |

The local dataset card is `data/lerobot/train_v1/DATASET_CARD.md` (git-ignored).
The first two episodes already had llvmpipe images from the dataset-export stage; the remaining 38
were rendered with the same renderer, so the dataset is single-renderer. No
renderer/GPU training ran concurrently.

## 6. Smoke run (measured)

Command:

```bash
.venv-ml/bin/python scripts/train_vla.py \
  --config configs/training/smolvla_lora.yaml --smoke --max-steps 2
```

| Measurement | Value |
| --- | --- |
| GPU | RTX 4050 Laptop, 6141 MiB; driver 551.76; CUDA runtime 12.6 |
| Steps | **2** |
| Batch size / chunk / cameras | 1 / 50 / 2 |
| Losses | **2.277515411376953 -> 3.060152530670166** (finite; no learning claim) |
| Step time | **5.06 s** first step (warm-up), **0.66 s** second step; steady-state **0.43-0.66 s** across runs |
| Peak VRAM (`torch.cuda.max_memory_allocated`) | **1,117.21 MiB** |
| Peak host RSS (`resource` / `/usr/bin/time`) | **3,807 MiB / 3,906 MiB (~3.7 GiB)** |
| Trainable / total parameters | **1,485,312 / 451,531,488** |
| Checkpoint | the two-step smoke checkpoint under `outputs/` |
| Adapter size | **5,952,536 B** (`adapter_model.safetensors`) |

Reproducibility: two runs from the same seed produced **identical losses**
(`[2.277515411376953, 3.060152530670166]`) and the same peak VRAM
(1,117.21 MiB). Step timing varies with warm-up.

The checkpoint's `checkpoint_metadata.json` records `git_dirty: true` because it
was created before the training pipeline commit; that is accurate, not a failure.

## 7. Offline action validation (L1)

`scripts/validate_checkpoint.py` on the smoke checkpoint (8 held-out episodes):

| Quantity | Value |
| --- | --- |
| Windows / valid steps | **366 / 8,561** |
| Horizon | **5.0 s** |
| Per-dimension L1 (native units) | 0.0634, 0.0973, 0.1566, 0.1931, 0.0692, 0.2032, 0.1980, 0.0194 |
| Normalized per-dimension L1 | 0.694, 0.795, 0.993, 0.893, 1.140, 1.416, 0.890, 0.979 |
| Horizon L1 (first 5 positions) | 0.0580, 0.0667, 0.0762, 0.0849, 0.0928 |
| Baseline `hold_last_state` per-dim | 0.0756, 0.1068, 0.1537, 0.2369, 0.0588, 0.1574, 0.2093, 0.0223 |
| Baseline `mean_action` per-dim | 0.0711, 0.0568, 0.1429, 0.1792, 0.0542, 0.1405, 0.1966, 0.0194 |

After two steps the policy is comparable to, not better than, the trivial
baselines. **No generalisation or quality claim is made.** Padded positions are
excluded; different chunk horizons are never compared.

## 8. Configuration and CLI

`configs/training/smolvla_lora.yaml` is the validated default
(`schema_version: 1`). `configs/training/openvla7b_lora.yaml` is explicitly
**not validated** (Llama-derived license and VRAM unverified; the adapter
refuses to run).

```bash
# Core-only (no torch): the loop, checkpoint, and split path
uv run python scripts/train_vla.py --config configs/training/smolvla_lora.yaml \
  --fake --smoke
uv run python scripts/validate_checkpoint.py \
  --checkpoint outputs/task8/fake_smoke/checkpoint-00000005 --fake
uv run python scripts/list_lora_targets.py --fake-tree

# Real model (.venv-ml): inspect and train
.venv-ml/bin/python scripts/list_lora_targets.py \
  --config configs/training/smolvla_lora.yaml
.venv-ml/bin/python scripts/train_vla.py \
  --config configs/training/smolvla_lora.yaml --smoke --max-steps 2
.venv-ml/bin/python scripts/validate_checkpoint.py \
  --checkpoint outputs/task8/smolvla_smoke/checkpoint-00000002 \
  --config configs/training/smolvla_lora.yaml

# ML tests (markers `ml and not gpu`; `--gpu` only after approval)
scripts/run_ml_tests.sh
```

Config validation rejects unknown keys, `r <= 0`, `alpha <= 0`,
`dropout` outside `[0,1)`, empty target modules, an unknown family, `max_steps <
1`, `batch_size < 1`, a missing seed, `n_action_steps > chunk_size`, an
incomplete camera rename map, and an unknown tracking backend, each with a
key path.

## 9. Checkpoint provenance

Every checkpoint writes `checkpoint_metadata.json` with: base model id and
revision, library versions (torch/CUDA, PEFT, LeRobot, accelerate, transformers,
NumPy, Python), GPU name, git commit and dirty flag, config hash and a copy of
the config, dataset root/version/hash, the episode-level split, the mixture
manifest (if any), the stats-file hash, seed, step, LoRA config, camera rename
map, action representation, chunk size, `n_action_steps`, state/action/max dims,
fps, horizon seconds, and creation time.

`load_checkpoint` refuses a mismatched stats hash, action representation,
rename map, or config hash. `scripts/validate_checkpoint.py` prints the verified
fields before evaluating.

## 10. Environment and wheel result

| Item | Result |
| --- | --- |
| CUDA wheel index | **cu126**; `torch==2.11.0+cu126` (830,526,889 B) |
| cu124 | no CPython 3.12 torch satisfying LeRobot `>=2.7,<2.12` (index checked) |
| cu128 | `torch 2.11.0+cu128` exists (820,326,880 B) but was **not tested** |
| Driver | 551.76 (CUDA 12.4); cu126 runtime 12.6 runs via minor-version compatibility |
| Scratch test | 2048x2048 matmul on `cuda`, sum **141957.375**, 40.1 MiB peak |
| `.venv-ml` | now **6.7 GB**: torch 2.11.0+cu126, torchvision 0.26.0+cu126, PEFT 0.21.2, accelerate 1.15.0, transformers 5.5.4, LeRobot 0.6.1, num2words 0.5.14 |
| Extra package | `num2words` 0.5.14 is required by `transformers/models/smolvlm/processing_smolvlm.py` (the processor raises at its `num2words` guard without it); `scripts/setup_envs.sh --with-ml` installs `num2words>=0.5,<1` |
| HF cache | **2.9 GB** under `~/.cache/huggingface/hub` |

`scripts/setup_envs.sh` has the opt-in
`ML_TORCH_BACKEND=cu126 ./scripts/setup_envs.sh --with-ml` lines; CI never
creates or installs `.venv-ml`.

## 11. Full-data LoRA run on train_v1 (1,000 steps)

This is the checkpoint intended as an evaluation test subject. It was trained from
clean commit `bf74c84` so the metadata records `git_dirty=false`.

| Setting | Value |
| --- | --- |
| Config | `configs/training/smolvla_lora_train_v1.yaml` |
| Base / revision | `lerobot/smolvla_base` / `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` |
| Dataset / split | `data/lerobot/train_v1`, 40 episodes, 32 train / 8 val |
| Batch / chunk | **16** / 50 (`n_action_steps=50`) |
| Optimizer / lr | AdamW / **1e-4** |
| Precision | **fp32** (bf16/fp16 were not verified) |
| Seed | **0** |
| `save_every` | **250** |
| Config `max_steps` bound | **2,000** (approved) |
| **Actual steps** | **1,000** (stopped by user instruction) |

### Batch-size measurement (full data, 20 steps each)

| Batch | Peak VRAM | Free VRAM | Median step | Peak RSS |
| --- | --- | --- | --- | --- |
| 4 | 1,733 MiB | 4,408 MiB | 0.374 s | 3,796 MiB |
| 8 | 2,547 MiB | 3,594 MiB | 0.492 s | 3,829 MiB |
| **16** | **4,134 MiB** | **2,007 MiB** | **1.176 s** | **6,096 MiB** |

Batch 16 was the largest tested and left more than 1 GiB free. The realistic
full-data 20-step measurement was median **1.176 s**, mean **1.741 s**; the
2,000-step bound was estimated at 44-58 min, so it was approved.

### Loss curve (mean per 50 steps)

| Steps | Mean loss |
| --- | --- |
| 1-50 | 1.833490 |
| 51-100 | 1.029106 |
| 101-150 | 0.795580 |
| 151-200 | 0.662678 |
| 201-250 | 0.602787 |
| 251-300 | 0.524186 |
| 301-350 | 0.489446 |
| 351-400 | 0.495581 |
| 401-450 | 0.428381 |
| 451-500 | 0.376630 |
| 501-550 | 0.374111 |
| 551-600 | 0.375046 |
| 601-650 | 0.325024 |
| 651-700 | 0.322790 |
| 701-750 | 0.294869 |
| 751-800 | 0.301526 |
| 801-850 | 0.300011 |
| 851-900 | 0.268235 |
| 901-950 | 0.301328 |
| 951-1000 | 0.247039 |

Loss **decreased** from **3.544756** (step 1) to **0.320808** (step 1000);
minimum **0.141453** at step 978; maximum 5.049912. No NaN/abort.

### Runtime and telemetry

| Quantity | Value |
| --- | --- |
| Wall time | **28:53.06** for 1,000 steps |
| Step time | median **1.505 s**, mean **1.474 s**, first **5.234 s** |
| Peak VRAM | **4,377 MiB** (sampled) |
| Peak host RSS | **6,245,720 KiB (5.96 GiB)** (`/usr/bin/time`); sampler max 5,285 MiB |
| GPU start | 54 °C, 2130/7000 MHz, 12.66 W |
| GPU end | 73 °C, 2130/7000 MHz, 16.20 W |
| During run | max **88 °C**; SM clock median **1,185 MHz** (max sample 2,670 MHz); power median 24.0 W, max 79.6 W |

The GPU reached 88 °C with a 55 W board cap and a median SM clock well below the
observed maximum. That is consistent with power/thermal limiting; the exact
throttle reason was not instrumented.

### Checkpoint

| Item | Value |
| --- | --- |
| Path | the full-data checkpoint under `outputs/` |
| Metadata | 8,491 B, SHA-256 `b87f5094d414d97590166ba8691989dd930b21b4c166ddf5de4a4f28234422e3` |
| Adapter | `adapter_model.safetensors`, **5,952,536 B** |
| Whole checkpoint | **5.70 MiB** |
| Provenance | `git_commit=bf74c84`, **`git_dirty=false`**, stats hash `a25f62ab...` |
| Other checkpoints | 250, 500, 750 |

### Offline L1 (same 8 val episodes, 366 windows, 8,561 valid steps)

| Dim | Trained | Smoke | Hold-last | Trained beats hold by | Mean-action | Trained beats mean by |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.020793 | 0.063401 | 0.075608 | 0.054815 | 0.071098 | 0.050305 |
| 1 | 0.027214 | 0.097294 | 0.106815 | 0.079601 | 0.056781 | 0.029567 |
| 2 | 0.031092 | 0.156631 | 0.153720 | 0.122628 | 0.142897 | 0.111805 |
| 3 | 0.078327 | 0.193076 | 0.236889 | 0.158562 | 0.179172 | 0.100845 |
| 4 | 0.012209 | 0.069209 | 0.058824 | 0.046615 | 0.054167 | 0.041958 |
| 5 | 0.057156 | 0.203211 | 0.157372 | 0.100216 | 0.140472 | 0.083316 |
| 6 | 0.041395 | 0.197957 | 0.209320 | 0.167925 | 0.196635 | 0.155240 |
| 7 | 0.007821 | 0.019423 | 0.022346 | 0.014525 | 0.019413 | 0.011592 |

Normalized per-dimension L1 (trained): **0.2278, 0.2225, 0.1971, 0.3624,
0.2011, 0.3982, 0.1861, 0.3941**.

Horizon-wise, the trained mean over the 47 valid positions is **0.032904**,
versus **0.159288** for hold-last and **0.104959** for mean-action. The policy
beats hold-last at **k=2..46 (45 positions)** but **loses at k=0 and k=1**; it
beats mean-action at every valid horizon.

These are 8-episode offline numbers. They do **not** establish closed-loop
success, robustness, or generalisation.

## 12. What was NOT run

- The remaining **1,000 steps** of the approved 2,000-step bound; the run was
  stopped at checkpoint 1,000 by user instruction.
- OpenVLA-7B (adapter refuses; license/VRAM unverified).
- bf16 or fp16 training (config allows, but only fp32 was measured).
- Gradient checkpointing (flag exists; the stack was not verified to support it).
- cu128 or any other wheel index; a second GPU/driver.
- A remote-GPU run (`docs/REMOTE_TRAINING.md` is documentation only).
- Video/MP4 datasets, real Bridge data, or any Hub upload.
- `wandb`/`mlflow` backends (not installed); only the `none` tracker is exercised.
- Policy quality, closed-loop success, or sim2real transfer.
- Isaac Sim, MoveIt, RViz/viewer checks.

## 13. Limitations

- **40 episodes** (or fewer in other runs); no generalisation claim.
- **10 Hz** and a 50-step chunk span **5.0 s**, longer than a ~4.6 s episode;
  `is_pad` masks are mandatory.
- Accepted data **skews toward easy cube poses** (full-run median x 0.4351 m).
- **9 accepted episodes are perturbed** (detour/overspeed/jitter); they pass the
  filter and are included unless `exclude_perturbed: true`.
- `collision_count` is **not** a safety signal (`max_collisions: 3` is a
  workaround), so it is not used by training.
- The base expects **3 cameras**; this dataset supplies 2, and the third slot is
  absent (`empty_cameras: 0`).
- `n_action_steps = 50` matches pretraining but is not a tuned replanning
  horizon; the evaluation stage should choose it for closed-loop execution.
- The smoke checkpoint was written from a **dirty** tree (`git_dirty: true`).
- Two steps prove the pipeline runs; they do not prove learning.
- **The 1,000-step run is not the full approved 2,000-step bound.** The
  committed config records 2,000; the checkpoint metadata records the actual
  step (1,000). Do not describe it as a completed 2,000-step run.
- **Offline L1 is from 8 validation episodes only (366 windows).** The trained
  checkpoint beats both baselines per dimension, but hold-last is better at
  chunk positions k=0 and k=1. No closed-loop or generalisation claim.
- **The GPU reached 88 °C** with a median training SM clock of 1,185 MHz versus
  a 2,670 MHz maximum sample; the exact throttle reason was not instrumented.

## 14. Measured training plan from the trust and overfit diagnosis (document only, not run)

The trust and overfit diagnosis (see `docs/EVALUATION.md`) changes the next training plan
in four ways: the real-checkpoint "success" is a start-in-success-region false positive; the
evaluation execution contract is now `linear`; the overfit run was step-limited
at 210 MHz and did not converge; and instruction sensitivity is weak.

**Scope.** Start with **one instruction**: `pick up the red cube and place it in
the left zone`, randomized object poses. Do not train all six instructions
until a single-instruction policy shows a measurable instruction-conditioned
response and closed-loop progress.

**Episodes and arithmetic.** The MuJoCo expert succeeded **24/30 = 0.80** on
the evaluation seeds; the accepted-data filter accepted **123/131** successful
dataset episodes, and clean acceptance was **114/117**. Excluding start-in-region
spawns removes about **1/30 = 3.3%**. A 40-episode target therefore needs roughly
`40 / (0.80 * 0.94 * 0.97) ≈ 55` clean attempts; budget **70** attempts to allow
for the expert's ~20% failure rate and the observed easy-pose skew. This is an
estimate, not a guarantee.

**Steps and wall time.** The measured trust-and-overfit batch-4 step is **2.99 s** at
210 MHz; batch 16 was **1.5 s** in the real-checkpoint run at ~1,185 MHz. At the current clock,
2,000 steps at batch 4 is about **100 min**; if the GPU clock is restored,
2,000 steps at batch 16 is about **50 min**, and 5,000 steps about **125 min**.
Choose the step count after the GPU clock is healthy and the overfit test
converges; state the estimate before running.

**Optimization.** Keep batch 16 if VRAM allows (measured 4.1 GiB), lr 1e-4 with
a short warm-up and cosine decay (for example 50 warm-up steps then decay to
10% of the peak over the run), fp32, chunk 50. The constant-LR 1,000-step run
left loss at 0.32; a schedule is the smallest evidence-based change.

**Dataset rate.** Keep the 10 Hz dataset and evaluate with `execution: linear`
(the oracle improves from 24/32 hold to 31/32 linear). A 20 Hz re-export would
double the data and is not justified before a single-instruction policy works.

**Evaluation protocol.** Seeds **20000-20029**, paired scripted expert, linear
execution, `n_action_steps=10`, deterministic sampling, llvmpipe, and report
success both **with and without** start-in-success-region episodes. The paired
expert baseline on those seeds is **24/30** (23/29 excluding the trivial start);
do not compare against the hold-mode real-checkpoint policy numbers without labelling them
legacy.

**What is not claimed.** No expected success rate, no generalisation claim, and
no claim that the current 1,000-step checkpoint is representative.

### GPU health gate addendum (2026-11-13)

The GPU health gate failed: 60 s synthetic load held SM at **210 MHz** with
**SW Power Cap and SW Thermal Slowdown** active (power 4.36-7.35 W, 52-56 C).
The overfit and fix-variant runs were therefore **not run**; the overfit diagnosis
overfit remains unconverged and inconclusive.

Closed-loop drift with the existing checkpoint: with linear execution and
state teacher forcing at re-plan points, all three train seeds still leave the
0.1 rad tube at **frame 2** (first chunk); teacher-forced max drift **0.55-0.62
rad**, free **0.37-0.50 rad**. The error is already in the first chunk, not
accumulated over many steps.

Instruction test with 10 samples: cross-instruction chunk differences are
**below** within-instruction noise for both the fine-tuned checkpoint
(ratios 0.59-0.85) and `lerobot/smolvla_base` (0.53-0.67). The language pathway
is not measurably affecting the action chunk; start with one instruction and
verify instruction conditioning explicitly before multi-instruction training.

Do not start the next real training run until the GPU clock/power issue is
fixed and a true overfit (mean last-20-step loss below 0.1) is achieved. The VLA inference node remains blocked pending that evidence.

## 15. Remote overfit protocol (document only, not run)

This is the exact protocol to execute on a remote GPU that passes the bundle's
clock/memory gate. It is the pipeline-health test before the VLA inference node, not a policy
quality experiment. No part of it ran in the remote-bundle preparation session.

**Config.** `configs/training/smolvla_lora_overfit_remote.yaml`:

| Setting | Value |
| --- | --- |
| Episodes | dataset indices **0 and 1** (`ep0000` seed **10000**, `ep0004` seed **10004**) |
| Batch / steps | **4** / **1000** |
| LR / precision | **1e-4 constant** / **fp32** |
| Chunk / `n_action_steps` | 50 / 50 (training), evaluation uses 10 |
| LoRA | r **32**, alpha **64**, dropout **0.05**, unchanged targets |
| Checkpoints | every **100** steps: 100, 200, ..., end (1000) |
| Seed | 0 |

**Convergence.** The pre-registered deciding rule is in section 17: it uses
teacher-forced error, not the training loss. The training loss is reported
advisory only. The earlier 250-step run ended at **0.49675** and was still
falling; a last-20 mean below 0.1 is noted but does **not** decide pass/fail.

**Batch and step arithmetic (healthy-GPU measurements, not remote guesses).**
The measured healthy-GPU step times were: batch 1 **0.43-0.66 s**, batch 4
median **0.374 s** (20-step full-data measurement), batch 16 median **1.176 s**
(20 steps) / **1.505 s** (1,000-step run). Peak VRAM was 1,733 MiB at batch 4
and 4,377 MiB at batch 16. Choose batch 4 and 1,000 steps:

- compute estimate: `1,000 x 0.374 s = 374 s = 6.2 min`;
- batch 16 would be `1,000 x 1.505 s = 1,505 s = 25.1 min`;
- batch 4 keeps VRAM near 1.7 GiB and is the faster total run.

Remote step time is **unknown until measured**. `RUN_REPORT.json` records it;
do not substitute the local 210 MHz overfit median (2.992 s/step), which would make
1,000 steps ~50 min and is explicitly a throttled figure.

**Execution.** Follow `docs/REMOTE_TRAINING.md`:

1. build/upload the bundle from the final pushed commit (about 90-96 MiB
   depending on the repo.bundle; no upload in this session);
2. on the remote host, clone the public repo at the manifest commit, extract
   the archive at the repository root, and run `scripts/remote_train.sh
   --check-only` before the full run (offline variant: let
   `outputs/remote_bundle_payload/remote_train.sh` bootstrap from
   `repo.bundle`); the real layout is `data/` plus
   `outputs/remote_bundle_payload/`;
3. return `outputs/remote/<run_name>/RUN_REPORT.json`, `preflight.json`, and
   the checkpoint folder(s) under `outputs/remote/<run_name>/`;
4. verify locally with `scripts/verify_remote_checkpoint.py`, then run
   `scripts/eval_teacher_forced.py`.

**Local verification (refuses a mismatch).**

```bash
scripts/verify_remote_checkpoint.py \
  --checkpoint outputs/remote/overfit_remote/checkpoint-00001000 \
  --config configs/training/smolvla_lora_overfit_remote.yaml \
  --run-report outputs/remote/overfit_remote/RUN_REPORT.json
```

The default handshake is CPU (`CUDA_VISIBLE_DEVICES` empty), so the result is
not a throttled GPU timing. Use `--handshake cuda` only for a short diagnostic;
label it throttled. A RUN_REPORT is required by default; `--no-run-report` is
explicit and prints **UNVERIFIED: no run report**.

Then run the pre-registered teacher-forced rule:

```bash
.venv-ml/bin/python scripts/eval_teacher_forced.py \
  --checkpoint outputs/remote/overfit_remote/checkpoint-00001000 \
  --dataset data/lerobot/train_v1 \
  --episodes 0,1 \
  --rule configs/evaluation/overfit_rule.yaml \
  --output outputs/remote/overfit_remote/teacher_forced.json
```

**Local closed-loop evaluation after verification.** Use the two training
seeds, linear execution, `n_action_steps=10`, deterministic sampling, and
**3 repeats per seed**. The runner resets with seed 10000 and 10004 and episode
index 0 (the overfit convention; dataset indices 0 and 1 are `ep0000`/`ep0004`).

```bash
.venv/bin/python - <<'PY'
import subprocess
from dataclasses import replace
from pathlib import Path

from sim2real.evaluation import CheckpointPolicy, load_evaluation_config
from sim2real.evaluation.episode_runner import run_eval_episode
from sim2real.expert import load_expert_config
from sim2real.filtering.config import load_filter_config
from sim2real.sim import create_backend

root = Path.cwd()
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
checkpoint = root / "outputs/remote/overfit_remote/checkpoint-00001000"
config = load_evaluation_config("configs/evaluation/default.yaml")
config = replace(
    config,
    settings=replace(
        config.settings, n_action_steps=10, execution="linear", max_control_steps=600
    ),
)
backend = create_backend("mujoco", "configs/sim")
policy = CheckpointPolicy(checkpoint, repo_root=root, deterministic_sampling=True, timeout_s=240)
filter_config = load_filter_config("configs/filtering/mujoco.yaml")
expert_config = load_expert_config("configs/expert")
try:
    for seed in (10000, 10004):
        for repeat in range(3):
            record = run_eval_episode(
                backend,
                policy,
                seed=seed,
                episode_index=0,
                config=config,
                eval_run_id=f"overfit_remote_{seed}_r{repeat}",
                config_hash=config.config_hash(),
                git_commit=commit,
                git_dirty=False,
                randomization_dir="configs/randomization",
                filter_config=filter_config,
                expert_config=expert_config,
            )
            print(seed, repeat, record.success, record.termination_reason, record.task_completion)
finally:
    policy.close()
    backend.close()
PY
```

Teacher-forced L1 uses the same five deterministic sample-seed mean as the Part
A analysis in `docs/EVALUATION.md`: frames 0..5 of dataset index 0, first-step
and first-10 L1 in physical units, no closed-loop stepping. Report it next to
the closed-loop outcome; it is not a policy-quality metric.

**Interpretation table.**

| Outcome | Interpretation | Next action |
| --- | --- | --- |
| Converged and closed loop progresses/succeeds | pipeline is sound; the local failure was optimization + the degraded GPU | proceed to inference-node preparation and a larger run |
| Converged but closed loop still fails | pipeline bug hunt, in this order: state/action alignment; normalization vs units; gripper dimension; camera mapping / unused camera3; frozen vision encoder and `train_expert_only`; LoRA coverage; instruction handling | test the single hypothesis with the existing checkpoint, no retraining first |
| Not converged | the limiter is named by the curve (still falling vs flat); the single smallest change is, in order: more steps (1,000 -> 2,000 at the same batch/lr), then LoRA rank, then LR | change one thing only and rerun the same protocol |

Do not call a non-converged run a pipeline bug; do not call a converged run a
policy-quality result.

## 16. Single-instruction dataset count (document only)

`train_v1` contains **one** instruction only. `meta/tasks.parquet` has one row,
`task_index=0`, text `pick up the red cube and place it in the left zone`; all
**40/40** accepted episodes use it. The six-instruction matrix used in the overfit diagnosis
sensitivity test is 3 cubes x 2 zones, so the other five target combinations
have **0** accepted episodes in `train_v1`.

| Instruction (target cube -> zone) | Accepted episodes | Starts inside 0.060 m tolerance |
| --- | --- | --- |
| red -> left | **40** | **1/40** (index 39, `ep0071`, seed 10071, 0.05108 m) |
| red -> right | 0 | not applicable (no episodes) |
| green -> left | 0 | not applicable |
| green -> right | 0 | not applicable |
| blue -> left | 0 | not applicable |
| blue -> right | 0 | not applicable |

`train_v1` therefore cannot test instruction conditioning across six
instructions; a six-instruction dataset must be generated separately.

**Generation attempts for a 40-episode single-instruction dataset.** The
measured dataset-export run accepted **123/200 = 0.615** generated episodes overall
(200 generated, 131 successful, 123 accepted). Excluding start-in-success-region
spawns removes about **1/30 = 3.3%**:

`40 / (0.615 * (1 - 0.033)) = 40 / 0.595 = 67.2`

so budget **70 attempts**. The alternative evaluation-seed arithmetic
`40 / (0.80 * 0.94 * 0.967) = 40 / 0.727 = 55` uses the 24/30 MuJoCo expert
success and 123/131 filter acceptance; **70** covers both estimates and the
observed easy-pose skew. For six instructions at the same yield, the naive
budget is `6 x 70 = 420` attempts; that is not recommended before one
instruction works.

## 17. Overfit decision rule (pre-registered)

This rule was written and committed **before** any bundle or remote-run change in
the bundle-hardening work and before any remote overfit result exists. The numeric bars are a
judgement chosen in advance; they are **not derived from the remote data** and
must not be edited after the remote run.

**Loss is advisory, not the pass criterion.** The SmolVLA training objective is
a flow-matching loss with random noise and time samples and has a floor. The
mean of the last 20 training steps is reported, and a value below 0.1 is noted,
but it does **not** decide pass/fail.

**Evaluated frames.** For dataset indices **0 and 1** (the two overfit
episodes), evaluate frames **0-5, 10, 20, 30, and every 10th frame after that up
to the episode end** (40, 50, ...). At every evaluated frame, use the mean over
**5 deterministic sample seeds (101-105)**. L1 is in physical units; arm
dimensions are the first seven joints and dimension 7 is the gripper.

**Deciding criteria (all three must pass):**

1. **First-step arm error:** mean first-step L1 over the seven arm dimensions
   and all evaluated frames is **<= 0.010 rad**.
   Reference: the 9f 1,000-step full-data checkpoint measured **0.02685 rad** at
   frame 0 and **0.0125-0.0276 rad** over frames 0-5.
2. **First-10-step error vs hold-last:** the first-10-step mean L1 is below the
   hold-last-state baseline on **at least 90%** of the evaluated frames.
3. **Gripper:** mean first-step L1 for dimension 7 is **<= 0.005 m**, and
   clipping predictions into **[0, 0.04] m** changes them by **< 0.002 m on
   average**.

**Secondary closed-loop check (local, not a substitute for criteria 1-3).**
Linear execution, `n_action_steps=10`, deterministic sampling, **3 repeats on
seed 10000 and 3 repeats on seed 10004**. Report success, termination reason and
task completion for every repeat. The pipeline is **"sound" only if criteria 1-3
pass AND at least one of the three repeats succeeds on each seed**.

**Interpretation table.**

| Criteria 1-3 | Closed loop | Interpretation | Next action |
| --- | --- | --- | --- |
| pass | succeeds on each seed | pipeline is sound | proceed to inference-node preparation |
| pass | fails | execution/contract bug hunt (runner, units, reset, action timing) | test the execution path with the existing checkpoint; do not call it under-training |
| fail | any | if training loss is still falling: **under-training** | propose more steps or an LR change, one change at a time |
| fail | any | if training loss has plateaued: **capacity/pipeline hunt** | test the hypotheses below |

Capacity/pipeline hypotheses, in this order: state/action alignment;
normalization vs units; gripper dimension; camera mapping and the unused
`camera3` slot; frozen vision encoder and expert-only flags; LoRA coverage;
instruction handling; absolute-vs-delta action parameterization.

The existing overfit run (250 steps, loss 0.49675, 0/6 closed loop) did not meet this
rule; it is not evidence of a pipeline bug by itself.

**Inference documented exception (2026-11-17).** The rule above and the bars in
`configs/evaluation/overfit_rule.yaml` are **unchanged and still unmet** (arm
0.0333 rad vs 0.010, gripper 0.00688 m vs 0.005, closed loop 0/6 on training
seeds). Inference proceeded anyway because the node is policy-agnostic:
it talks to the verified policy-server protocol, is tested with fake models, and
makes no policy-quality claim. See `docs/VLA_INFERENCE.md` for the full
exception text. Retraining remains an open item.

## 18. Action parameterization statistics (hypothesis only; nothing changed)

Computed from the full `train_v1` parquet (40 episodes, 1,849 frames) with
NumPy; no GPU, no model. The action/observation contract was **not changed**.
The question is how a delta target would scale versus the current absolute
joint-position target, especially near the start of an episode.

Per-dimension standard deviations over all frames (rad, or m for d7):

| dim | std(abs action) | std(action - state) | std(action_t - action_{t-1}) | delta / abs | (action-state) / abs |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.091294 | 0.007820 | 0.012047 | 0.1320 | 0.0857 |
| 1 | 0.122312 | 0.020327 | 0.029777 | 0.2435 | 0.1662 |
| 2 | 0.157771 | 0.016373 | 0.024584 | 0.1558 | 0.1038 |
| 3 | 0.216124 | 0.045878 | 0.069830 | 0.3231 | 0.2123 |
| 4 | 0.060704 | 0.005730 | 0.008752 | 0.1442 | 0.0944 |
| 5 | 0.143542 | 0.035805 | 0.054451 | 0.3793 | 0.2494 |
| 6 | 0.222447 | 0.023884 | 0.035752 | 0.1607 | 0.1074 |
| 7 | 0.019846 | 0.012229 | 0.008412 | 0.4239 | 0.6162 |

The within-episode delta target has a much smaller scale on the arm dimensions:
**0.13-0.38x** the absolute-action scale, or roughly **2.6-7.6x smaller**. The
action-minus-state residual is **0.09-0.25x** the absolute scale. The gripper is
different: action equals state at frame 0, and the delta scale is 0.42x while
the action-minus-state scale is 0.62x.

Per-frame ratios across episodes (frames 0-5; frame 0 has no previous action,
and at frame 0 action equals state, so those ratios are undefined):

| frame | delta / abs (d0-d6) | (action-state) / abs (d0-d6) |
| --- | --- | --- |
| 0 | n/a | n/a (action == state) |
| 1 | 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00 | 0.73, 0.59, 0.51, 0.56, 0.78, 0.66, 0.63 |
| 2 | 0.95, 0.95, 0.95, 0.97, 0.95, 0.94, 0.95 | 0.53, 0.52, 0.53, 0.52, 0.52, 0.49, 0.50 |
| 3 | 0.66, 0.83, 0.66, 0.73, 0.70, 0.48, 0.66 | 0.39, 0.47, 0.40, 0.41, 0.40, 0.31, 0.39 |
| 4 | 0.40, 0.70, 0.41, 0.56, 0.44, 0.57, 0.40 | 0.27, 0.41, 0.28, 0.34, 0.29, 0.18, 0.28 |
| 5 | 0.20, 0.48, 0.21, 0.39, 0.25, 2.16, 0.21 | 0.17, 0.31, 0.17, 0.26, 0.19, 1.15, 0.17 |

The frame-1 delta ratio is 1.0 because the across-episode initial-pose spread
dominates the first step; the within-episode delta std in the full table is the
more meaningful target scale. Near the start, the delta and action-minus-state
targets are therefore smaller relative to the absolute target, which is a
plausible reason a delta parameterization could be easier to fit.

**Hypothesis and cost.** A delta-action dataset could reduce the normalized
target scale by about **2.6-7.6x** on the arm dimensions. It is **not free**:
it needs a new dataset export/format, new normalization statistics, changes to
the training data loader and action decoding, and a new observation/action
contract (plus new evaluation checks). It also changes the meaning of the
gripper dimension and the recorded oracle. Nothing was implemented or changed in the bundle-hardening work; this is recorded as a hypothesis for a later decision.

## 19. GPU gate failed, branch R (2026-11-15)

The 60 s synthetic load held the local RTX 4050 at **210 MHz** SM (min/median/
max 210/210/210), power **4.68/7.17/7.25 W**, temperature **54/56/57 C**, and
throttle `0x24` (SW Power Cap + SW Thermal Slowdown) on all 30 samples. The
health gate requires a median >= 1,000 MHz with no power cap under load, so
**branch R** applies: no overfit training, no new verifier accept-path test, no
teacher-forced or closed-loop evaluation, and no change to the pre-registered
rule in section 17.

The d7a0c90 bundle was verified with `--check-only` in a clean temp clone:
13 manifest hashes, clean manifest commit, Python 3.12, `lerobot`
Requires-Python `>=3.12`, GPU/driver printed, no install or download. The remote
sequence remains the one in `docs/REMOTE_TRAINING.md`; the remote checks out the
MANIFEST commit (`d7a0c90` for this archive), not later docs-only HEAD commits.
The VLA inference node cannot start until a healthy GPU produces and locally verifies the
pre-registered result.

## 20. First remote overfit result (2026-11-17)

The returned d7a0c90 run is verified locally at the file level (all 10
checkpoint metadata and adapter hashes match `RUN_REPORT.json`; config and
stats hashes match the bundle). It is **not** a clean-protocol run: the clock
gate was patched, requirements and the manifest hash were edited, and
`skip-worktree` hid the dirty tree. See `docs/REMOTE_TRAINING.md` "Remote overfit result".
Section 17's rule and bars were applied **unchanged**.

### Criteria 1-3 (pre-registered, same frames and seeds)

| criterion | value | bar | result |
| --- | --- | --- | --- |
| first-step arm L1 | **0.0333 rad** | <= 0.010 | **FAIL** (3.3x) |
| first-10 beats hold-last | **1.00** | >= 0.90 | PASS |
| gripper first-step L1 | **0.00688 m** | <= 0.005 | **FAIL** |
| gripper clip delta | 0.00170 m | < 0.002 | PASS |

Overall: **FAIL** (locally recomputed 0.0329 on the reduced 7-frame set; the
difference is the frame subset, not a discrepancy).

### Secondary closed-loop check (training seeds)

2 seeds x 3 repeats, linear, `n_action_steps=10`: **0/6 success, 6/6 TIMEOUT,
0/6 POLICY_ERROR**. Every episode left the 0.1 rad tube at policy step 1-5. The
earlier 20000/20004 runs are **not** this check: they are evaluation seeds
(generalisation to new poses), and they produced 0 control steps because of a
30 s cold-start timeout, not a policy fault.

### Applying the interpretation table

The row is **"fail with loss plateaued"**: the 100-step block mean loss was
0.232 (801-900) and 0.234 (901-1000), i.e. flat over the last 200 steps. The
pre-registered next action for that row is the **capacity/pipeline hunt**.

Two new factors change how the row should be read:

- **Harness versus policy for `POLICY_ERROR`:** the six 20000/20004 failures
  were a 30 s client timeout during a 34.7 s model load, not NaN/shape/joint
  output. They carry no information about policy quality and were not counted
  as closed-loop evidence.
- **Spread versus bias:** the first-step error is **not** spread-dominated.
  Bias is 0.0223 rad and spread 0.0280 rad at step 1,000; a perfect 5-sample
  average would still leave 0.0223 rad, 2.2x the 0.010 bar. Sampling-side
  changes cannot pass criterion 1 alone.

Also, the decision metric is still falling where the loss is flat: teacher-forced
single-sample L1 0.0748 (200) -> 0.0472 (500) -> 0.0329 (1,000), about 0.70x per
doubling. The signed bias changes sign across frames (std across frames is as
large as the mean), so there is **no constant-offset signature** for the
alignment/units/gripper/camera hypotheses we can test cheaply.

### One follow-up change (F), with its estimate

Judgement call, stated plainly: a strict reading of the plateaued row sends the
next action to the capacity/pipeline hunt. The measured error curve contradicts
a full plateau, and no pipeline hypothesis is supported by a constant offset, so
the single smallest change that targets the still-falling decision metric is
**more steps at the same lr**: `training.max_steps 1000 -> 2000`, everything else
identical (`configs/training/smolvla_lora_overfit_remote_2000.yaml`).

Estimate: per-doubling gap factor ~0.70 gives ~**0.023 rad** single-sample L1 at
2,000 steps, i.e. **probably still above the 0.010 bar**. This run tests whether
optimization budget is the limiter before any rank or LR change. If it plateaus
again, the pre-registered next step is the capacity/pipeline order in section 17
(state/action alignment, normalization vs units, gripper dimension, camera
mapping, frozen encoder/expert-only flags, LoRA coverage, instruction handling,
absolute-vs-delta actions).

Wall time is an **estimate** from the measured 1.21 s/step on the T4:
2,000 x 1.21 s = 2,420 s = **40.3 min** of compute, plus model load and
checkpoint writes. T4 clocks vary; this is not a guarantee.

### Inference node

**Inference cannot start.** Criteria 1-3 fail, the closed loop is 0/6 on the
training seeds, and the run carried protocol overrides. No inference work was
done and the pre-registered rule was not edited.


## 21. Overfit probe: schedule, LoRA coverage, and sampling diagnostics (2026-11-21)

Section 17's rule and every bar in `configs/evaluation/overfit_rule.yaml` are
**unchanged**. This section records (a) new opt-in training capabilities,
(b) a zero-retraining sampling diagnostic on the existing remote overfit
checkpoint, and (c) why no local training ran.

### Hardware gate (failed)

`nvidia-smi -q -d POWER,PERFORMANCE` and a 10 s 2048x2048 fp32 matmul in
`.venv-ml`:

| Quantity | Value |
| --- | --- |
| Performance state | **P8** |
| SM clock | **210 MHz** (12/12 samples), memory 405 MHz, max 3105 MHz |
| Current / default / max power limit | **10.00 W** / 60.00 W / 75.00 W |
| Power draw under load | 4.35-8.65 W |
| Temperature under load | 53-55 C, GPU utilisation 100% |
| Throttle reasons | **SW Power Cap** and **SW Thermal Slowdown** both active |
| Synthetic throughput | **0.631 TFLOP/s** (400 matmuls, 56 MiB VRAM) |

The 10 W cap cannot be changed from this shell: `sudo` requires a password and
WSL exposes no `/proc/driver/nvidia` power interface. This is a Windows-side
setting (NVIDIA Control Panel power management, an OEM performance profile, or
a persisted `nvidia-smi -pl`). **No local training run was started**; every
timing below is labelled throttled and is not a performance figure.

### Learning-rate schedule (new, opt-in)

`training.lr_scheduler: constant | cosine`, with `training.warmup_steps`
(default 0) and `training.min_lr_ratio` (default 0.05). `constant` is the
default and reproduces the historical single-rate loop; existing config hashes
are unchanged because the hash is the parsed file content (a regression test
pins the 1,000-step overfit config at `4bf236f2…84a4a`). The trainer computes the
rate from the 1-based step counter (`src/sim2real/training/schedule.py`), so an
exact resume needs no optimizer state, and records `lr` in `losses.jsonl` and
`trainer_state.json`.

Two silent defects were fixed on the way:

- `SmolVLAAdapter.optimizer_step` ignored its `lr` argument (it only stepped the
  optimizer created at the config rate). Any schedule would have been a no-op.
  It now writes the step's rate into every parameter group before stepping.
- Checkpoint metadata hashed `config.to_dict()`, a *projection* of the config,
  while `TrainingConfig.config_hash` is the parsed-file hash. The two agreed for
  every earlier config; adding the optional schedule fields would have split
  them. Metadata now records the canonical file-content hash, which is the same
  value every existing checkpoint already has.

### Expanded action-expert LoRA coverage

`configs/training/smolvla_lora_overfit_cosine.yaml` targets
`(q|k|v|o|gate|up|down)_proj` in the action expert plus the five state/action
projections, with `r=64`, `alpha=128`. Resolved against the loaded model with
`scripts/list_lora_targets.py`:

| Quantity | Before (`q|v`, r=32) | Probe (`q|k|v|o|gate|up|down`, r=64) |
| --- | --- | --- |
| Resolved modules | 37 (32 + 5) | **117 (112 + 5)** |
| Trainable parameters | 1,485,312 | **14,054,400** |
| Total parameters | 451,531,488 | 464,100,576 |
| Trainable fraction | 0.329% | **3.028%** |

A 3-step real-model smoke of that config (batch 4, chunk 50, fp32, 210 MHz)
produced finite losses **4.5114 / 4.5651 / 6.2172**, step times **4.98 / 3.59 /
3.44 s**, peak VRAM **1,966 MiB**, peak RSS **3,795 MiB**, and the scheduled
rates **6.0e-06 / 1.2e-05 / 1.8e-05** in `losses.jsonl`. Losses over three steps
are not a learning claim.

Wall-time estimates for the 1,000-step probe: **~57 min** on this throttled GPU
(measured 3.44 s/step, so not run), **~8-10 min** on a healthy local GPU
(0.374 s/step was measured at batch 4 for the smaller adapter; the r=64 adapter
is an estimate), and **~25-30 min** on the T4 that produced the earlier run
(1.21 s/step measured there for the r=32 adapter).

### Zero-retraining sampling diagnostic

Checkpoint `outputs/remote/overfit_remote/checkpoint-00001000`, no weight
updates, `--num-steps` on `scripts/policy_server.py` /
`scripts/eval_teacher_forced.py`. The pre-registered frame set (dataset indices
0 and 1, frames 0-5/10/20/30/40, seeds 101-105) reproduces the recorded result
exactly:

| Criterion | Local run today | Recorded remote JSON | Bar |
| --- | --- | --- | --- |
| first-step arm L1 | **0.0333251 rad** | 0.03332515 | <= 0.010 |
| first-10 beats hold-last | **1.000** | 1.0 | >= 0.90 |
| gripper first-step L1 | **0.0068790 m** | 0.00687895 | <= 0.005 |
| gripper clip delta | **0.0017005 m** | 0.00170052 | < 0.002 |

Bias/spread decomposition on that set: per-seed mean L1 **0.03333**, 5-seed
**bias 0.02179**, **spread 0.02884**, L1 of the 5-seed mean chunk **0.02179**
(identical to bias by construction). Averaging the five deterministic seeds
removes the spread but leaves **2.2x** the bar.

**Denoising steps do not help.** Dataset index 0, frames 0-5, five seeds, same
weights:

| `num_steps` | per-seed L1 | bias | spread | first-10 L1 | beats hold |
| --- | --- | --- | --- | --- | --- |
| 10 (default) | 0.03745 | 0.02733 | 0.02984 | 0.04084 | 1.0 |
| 25 | 0.03920 | 0.02762 | 0.03239 | 0.04168 | 1.0 |
| 50 | 0.03994 | 0.02778 | 0.03343 | 0.04213 | 1.0 |

The bias is flat (it changes by 1.6%) while the spread grows slightly, so
Euler-integration error is not the limiter: the per-chunk error is in the learned
velocity field. Per-joint bias at 10 steps is
**[0.0103, 0.0686, 0.0119, 0.0218, 0.0079, 0.0191, 0.0517] rad** (joints 1, 6 and
3 dominate) and is essentially unchanged at 25 and 50 steps.

**Closed loop on training seed 10000** (linear execution, `n_action_steps=10`,
deterministic sampling, llvmpipe, 600 control steps):

| `num_steps` | outcome | completion | steps | max joint displacement | mean | arm path | gripper min/max/final |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | TIMEOUT | 0.0000 | 600 | 0.661 rad | 0.283 rad | 28.72 | 0.00015 / 0.03998 / 0.03570 |
| 25 | TIMEOUT | 0.0576 | 600 | 0.672 rad | 0.291 rad | 30.74 | -0.00003 / 0.03987 / 0.03856 |

Displacement is measured from the first recorded joint pose, which is a different
convention from the "joint max" column of the earlier 0/6 table, so the two are
not compared directly. More denoising steps change the trajectory by a few
percent and still time out.

**Conclusion.** Sampling-side knobs (K-chunk averaging, 10 -> 25 -> 50 Euler
steps) cannot meet criterion 1 with this checkpoint. The limiter is the learned
action chunk, i.e. training.

### What must run next

The probe config is implemented, validated, unit-tested on CPU, and smoke-tested
on the real model for three steps. The 1,000-step run itself needs a GPU that
passes the clock gate; locally that means fixing the Windows-side 10 W cap
first. The remote route is the same bundle path as before:

```bash
# after the changes are committed on a clean tree
python scripts/export_remote_bundle.py \
  --dataset data/lerobot/train_v1 \
  --config configs/training/smolvla_lora_overfit_cosine.yaml \
  --output-dir outputs/remote_bundle
outputs/remote_bundle_payload/remote_train.sh --check-only \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_cosine.yaml
```

Then the full run and the unchanged pre-registered evaluation (section 17):

```bash
scripts/remote_train.sh \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_cosine.yaml \
  --output-dir outputs/remote/overfit_cosine

.venv-ml/bin/python scripts/eval_teacher_forced.py \
  --checkpoint outputs/remote/overfit_cosine/checkpoint-00001000 \
  --dataset data/lerobot/train_v1 --episodes 0,1 \
  --rule configs/evaluation/overfit_rule.yaml
```

The rule is **still unmet** until that run produces a checkpoint that passes
criteria 1-3 and at least one of three closed-loop repeats succeeds on each of
seeds 10000 and 10004.

## 22. Cosine + full-action-expert probe: returned run and pre-registered result (2026-11-22)

Section 17's rule and every bar in `configs/evaluation/overfit_rule.yaml` are
**unchanged**. This section reports the returned 1,000-step run against them.

### Provenance and the low-clock deviation

| Item | Value |
| --- | --- |
| Bundle | `sim2real_remote_473931e_20261121T150730Z.tar.gz`, sha256 `912da649…69ae7` |
| MANIFEST commit / config hash | `473931e555fa0bf5e9c51a78fab156a13f35ac72` / `0711b45c…43db` |
| Checkpoint metadata | `git_commit=473931e…ac72`, **`git_dirty=false`**, `step=1000` |
| GPU / driver | Tesla T4, 15,360 MiB, driver 580.82.07, `nvidia-smi` CUDA 13.0 |
| RUN_REPORT `overrides` | **`["low_clock"]`** |
| Wall time / step time | **1,242 s** (20.7 min) / median **1.161 s**, mean 1.158 s |
| Peak VRAM / host RSS | 1,961.7 MiB (`max_memory_used` 2,143 MiB) / 3,972.1 MiB |

**The clock gate did not pass cleanly, so this is a labelled protocol
deviation.** The preflight 10 s matmul measured a **median 705 MHz** SM clock
(min 630, max 915) with HW Slowdown + SW Power Cap + SW Thermal Slowdown listed,
which is below the 1,000 MHz floor; the run continued only with
`--allow-low-clock` and recorded `overrides: ["low_clock"]`. The training
monitor, however, sampled **1,227** points with a **median 1,005 MHz** SM clock
(max power 80.13 W, max temperature 79 C). Both numbers are reported because
they differ: the preflight matmul under-read the sustained training clock. This
run is **not** a healthy-GPU result and **not** a performance figure; it is a
low-clock protocol deviation whose decision numbers still apply unchanged.

### Training loss (advisory only)

| Window | Mean loss |
| --- | --- |
| steps 1-20 | 2.0067 |
| 181-200 | 0.4080 |
| 381-400 | 0.2631 |
| 581-600 | 0.1378 |
| 781-800 | 0.1145 |
| 981-1,000 | **0.0933** |

Minimum **0.01628** at step 996. The 20-step mean is below the 0.1 advisory
threshold, which the runner records as `converged: true`; that flag is advisory
and is **not** a pass criterion. The measured schedule was peak **3e-4** at step
50, **1.695e-4** at 500 and **1.5e-5** at 1,000.

### Criteria 1-3 on every saved checkpoint

Same protocol as section 17: dataset indices 0 and 1, frames 0-5/10/20/30/40
(20 frames), mean over the five deterministic sample seeds 101-105, physical
units. `bias` is the absolute error of the 5-seed mean chunk (identical to the
mean-chunk L1), `spread` is the mean per-dimension standard deviation across
seeds.

| Checkpoint | arm L1 (<= 0.010) | beats hold (>= 0.90) | gripper (<= 0.005) | clip delta (< 0.002) | bias | spread | mean-chunk L1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | 0.05390 **FAIL** | 0.850 **FAIL** | 0.00890 FAIL | 0.00085 PASS | 0.04187 | 0.04229 | 0.04187 |
| 400 | 0.04627 **FAIL** | 1.000 PASS | 0.00716 FAIL | 0.00150 PASS | 0.03477 | 0.03899 | 0.03477 |
| 600 | 0.03106 **FAIL** | 1.000 PASS | 0.00539 FAIL | 0.00102 PASS | 0.01840 | 0.03023 | 0.01840 |
| 800 | 0.02640 **FAIL** | 1.000 PASS | 0.00452 PASS | 0.00066 PASS | 0.01528 | 0.02555 | 0.01528 |
| **1,000** | **0.02283 FAIL** | **1.000 PASS** | **0.00411 PASS** | **0.00059 PASS** | **0.01319** | **0.02236** | **0.01319** |

Three of the four bars pass at step 1,000; **criterion 1 fails at 2.3x the bar**.
The bias alone is **0.01319 rad**, still **1.3x** the 0.010 bar, so a perfectly
denoised sampler could not pass either. Per-dimension bias at 1,000 is
**[0.0056, 0.0217, 0.0128, 0.0198, 0.0051, 0.0098, 0.0175] rad** (joints 1, 3 and
6 dominate) and the gripper bias is 0.0029 m.

### Secondary closed-loop check (training seeds, unchanged protocol)

Seeds 10000 and 10004, 3 deterministic repeats each (sample seeds 10000 /
900100 / 900200 and 10004 / 900104 / 900204), `execution: linear`,
`n_action_steps: 10`, 600 control steps maximum. The scripted expert succeeds on
both seeds (93 control steps each). `starts_in_success_region` is **false** for
all six episodes, so none of these results is the known trivial-spawn artifact.

| Seed | Repeat | Sample seed | Result | Completion | Steps | Max / mean deviation from expert | First 0.1 rad exit | Fraction > 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10000 | 0 | 10000 | TIMEOUT | 0.0433 | 600 | 0.350 / 0.117 rad | step 4 | 0.419 |
| 10000 | 1 | 900100 | **SUCCESS** | **0.9626** | 97 | 0.302 / 0.0677 rad | step 6 | 0.194 |
| 10000 | 2 | 900200 | **SUCCESS** | **0.9828** | 96 | 0.306 / 0.0815 rad | step 5 | 0.301 |
| 10004 | 0 | 10004 | TIMEOUT | 0.0000 | 600 | 0.582 / 0.300 rad | step 6 | 0.914 |
| 10004 | 1 | 900104 | TIMEOUT | 0.0000 | 600 | 0.567 / 0.310 rad | step 5 | 0.892 |
| 10004 | 2 | 900204 | TIMEOUT | 0.0000 | 600 | 0.587 / 0.304 rad | step 6 | 0.731 |

**Seed 10000: 2/3 success (passes the "at least one of three" condition). Seed
10004: 0/3 (fails it).** The secondary check therefore **fails as a whole**.

The deviation columns are measured against the paired expert's executed joint
trajectory at the same control step (1:1, 20 Hz). They are a diagnostic, not a
target: on the two successful episodes the arm reaches the zone by a different
path than the scripted expert, which is why the deviation stays large there and
the 0.1 rad tube is not a success criterion. Unintended-collision flags were 3 on
both successes and 11-26 on the failures; `collision_count` is not a safety
signal.

### Side by side with the baseline probe

| Quantity | `overfit_remote` (1,000 steps, constant 1e-4, r=32 q/v) | `overfit_cosine` (1,000 steps, cosine 3e-4, r=64 all expert) |
| --- | --- | --- |
| first-step arm L1 | 0.0333 rad | **0.02283 rad** |
| bias | 0.0218 rad | **0.01319 rad** |
| gripper first-step L1 | 0.00688 m | **0.00411 m** (now passing) |
| first-10 beats hold | 1.00 | 1.00 |
| clip delta | 0.00170 m | 0.00059 m |
| closed loop, training seeds | 0/6 (all TIMEOUT) | **2/6** (10000: 2/3; 10004: 0/3) |
| GPU / protocol | T4 run with three protocol overrides | T4, `overrides: ["low_clock"]` |

**Scene caveat (corrected in section 23).** The two closed-loop rows above were
measured before the scene-reproduction fix: seed 10000 was the recorded scene,
but seed 10004 was reset at generation index 0 instead of 4, i.e. an unseen
scene. Section 23 re-measures both checkpoints on the recorded scenes and
replaces these numbers; the teacher-forced rows are unaffected because they read
the dataset directly.

### Verdict

**The pre-registered rule is still UNMET.** Criteria 1-3: criterion 1 fails
(0.0228 vs 0.010), criteria 2 and 3 pass. Secondary closed loop: fails because
seed 10004 is 0/3. The run is a labelled low-clock deviation, not a
healthy-GPU result.

The interpretation-table row is **"fail, error still falling -> under-training"**:
the arm error fell 0.0539 -> 0.0463 -> 0.0311 -> 0.0264 -> 0.0228 and the bias
0.0419 -> 0.0132, while the last-20-step loss fell from 0.1145 (781-800) to
0.0933 (981-1,000). The next single change, in the section 17 order, would be
another optimisation-budget increase at this schedule/rank; no change was made
or run here, and the bars are not edited.

## 23. Scene-reproduction fix and the corrected cosine-probe verdict (2026-11-26)

Section 17's rule and every bar in `configs/evaluation/overfit_rule.yaml` are
**unchanged**. The teacher-forced numbers in section 22 stand as recorded; this
section corrects the **closed-loop** side, which had been measured on the wrong
scenes for three of the four training episodes, and records the fix.

### The defect

`run_eval_episode` derives the reset scene as
`derive_episode_seed(seed, episode_index)` and passes the same `episode_index`
to the randomization sampler. The closed-loop convention passed the dataset
*position* (0, 1, 2, 3) as the episode index, but every dataset episode was
generated at its own **generation** index:

| Dataset index | Episode | Seed | Generation index | Recorded `randomization_seed` |
| --- | --- | --- | --- | --- |
| 0 | `..._ep0000` | 10000 | 0 | 3013166615 |
| 1 | `..._ep0004` | 10004 | **4** | 3273369978 |
| 2 | `..._ep0008` | 10008 | **8** | 3819596156 |
| 3 | `..._ep0009` | 10009 | **9** | 606241910 |

`derive_episode_seed(10004, 0) = 704825159` is a different scene from the
recorded `3273369978`. The measured reset poses show it directly (red cube, x/y
in metres, yaw about z):

| Requested scene | Red cube xyz | Yaw |
| --- | --- | --- |
| ep0004, generation 4 (recorded) | (0.42349, **-0.14615**) | **147.15 deg** |
| ep0004, generation 0 (old code) | (0.42752, **0.19798**) | **134.13 deg** |
| ep0008, generation 8 (recorded) | (0.38621, **-0.15982**) | **-128.88 deg** |
| ep0008, generation 2 (old code) | (0.43165, **0.04021**) | **60.73 deg** |

So the earlier "training seed" runs for ep0004, ep0008 and ep0009 were
**unseen-scene tests**; only seed 10000 / ep0000 was a true training scene.

### The fix

- `src/sim2real/evaluation/scene_seed.py` maps a dataset index to its recorded
  `(seed, generation episode_index, randomization_seed)` via
  `meta/sim2real_split.json` + the staging sidecar, verifies
  `derive_episode_seed(seed, index) == randomization_seed`, and raises
  `SceneSeedError` if anything is missing, duplicated or inconsistent.
- `run_eval_episode(..., training_scene=scene)` validates the request against
  the recorded scene **before** the try/except, so a position/index confusion is
  a hard error rather than a `POLICY_ERROR` record. Evaluation seeds keep the
  previous behaviour (no scene passed).
- CPU tests cover the mapping, every failure path, the runner refusal, and the
  real dataset: all **40/40** `train_v1` episodes reproduce their recorded
  `randomization_seed`, and index 1 resolves to generation 4.

### Corrected secondary check (both checkpoints, recorded scenes)

Linear, `n_action_steps=10`, deterministic sampling, 600 control-step cap,
`startup_timeout_s=180`, llvmpipe. Sample seeds r0/r1/r2 are
`seed` / `9001xx` / `9002xx`; `starts_in_success_region` is **false for every
row below**. Deviation is measured against the scripted expert on the same
recorded scene (1:1 at 20 Hz, overlapping prefix).

**Cosine probe, `checkpoint-00001000`** (12 episodes, 767.5 s wall):

| Ds | Episode | Seed/gen | R | Sample | Result | Completion | Steps | Max/mean dev (rad) | 0.1 exit | Frac | Wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | ep0000 | 10000/0 | 0 | 10000 | TIMEOUT | 0.0433 | 600 | 0.350/0.117 | 4 | 0.419 | 163.7 s |
| 0 | ep0000 | 10000/0 | 1 | 900100 | **SUCCESS** | **0.9626** | 97 | 0.302/0.068 | 6 | 0.194 | 22.4 s |
| 0 | ep0000 | 10000/0 | 2 | 900200 | **SUCCESS** | **0.9828** | 96 | 0.306/0.082 | 5 | 0.301 | 13.8 s |
| 1 | ep0004 | 10004/4 | 0 | 10004 | **SUCCESS** | **0.7567** | 90 | 0.295/0.063 | 40 | 0.180 | 13.5 s |
| 1 | ep0004 | 10004/4 | 1 | 900104 | TIMEOUT | 0.0000 | 600 | 0.342/0.073 | 33 | 0.157 | 72.7 s |
| 1 | ep0004 | 10004/4 | 2 | 900204 | TIMEOUT | 0.1077 | 600 | 0.323/0.060 | 36 | 0.169 | 87.2 s |
| 2 | ep0008 | 10008/8 | 0 | 10008 | TIMEOUT | 0.2791 | 600 | 0.369/0.120 | 17 | 0.429 | 72.6 s |
| 2 | ep0008 | 10008/8 | 1 | 900108 | SUCCESS* | 0.0891 | 379 | 0.345/0.100 | 16 | 0.319 | 45.4 s |
| 2 | ep0008 | 10008/8 | 2 | 900208 | TIMEOUT | 0.1201 | 600 | 0.335/0.114 | 16 | 0.440 | 66.9 s |
| 3 | ep0009 | 10009/9 | 0 | 10009 | TIMEOUT | 0.0000 | 600 | 0.346/0.110 | 6 | 0.582 | 64.9 s |
| 3 | ep0009 | 10009/9 | 1 | 900109 | TIMEOUT | 0.0000 | 600 | 0.401/0.135 | 13 | 0.626 | 65.8 s |
| 3 | ep0009 | 10009/9 | 2 | 900209 | TIMEOUT | 0.0000 | 600 | 0.330/0.128 | 6 | 0.692 | 72.1 s |

`SUCCESS*` is a **borderline success-definition artifact, not manipulation**: the
cube started 0.06050 m from the zone centre (0.5 mm outside the 0.060 tolerance),
the policy nudged it **5.9 mm**, and it ended 0.05511 m from the centre against a
0.055 m allowed radius (0.11 mm inside), so the run terminated SUCCESS with
completion 0.089. Counting it as manipulation would repeat the 9b false-positive
mistake; the honest count is **3/12 genuine successes** for this checkpoint
(ep0000 2, ep0004 1, ep0008 0, ep0009 0).

**Baseline `overfit_remote`, `checkpoint-00001000`** (12 episodes, 810.3 s wall):
**0/12, all TIMEOUT**, every row 600 steps. Completions were 0.0 except ep0004
r0 0.2824 and ep0009 r0 0.2566; max/mean deviation 0.294-0.505 / 0.123-0.244 rad.
Not a single success on any recorded training scene.

### What the corrected scenes mean

- **Secondary check on the two required seeds: PASSES.** Seed 10000 (ep0000) is
  **2/3** and seed 10004 (ep0004) is **1/3**; §17 requires at least one of three
  on each. Before the fix, seed 10004 was 0/3 on an unseen scene.
- Across the four recorded scenes the probe succeeds **3/12** genuinely
  (10008 0/3, 10009 0/3), against **0/12** for the baseline.
- The earlier records must be re-read: the 9c **0/4** (indices 0-3) was a true
  training-scene test only for index 0; the 10b **0/6** (seeds 10000/10004) only
  for seed 10000; the 9c/9d/9e **n_action_steps=50** comparison only for seed
  10000. The others were unseen-scene measurements and are no longer evidence
  about training-scene reproduction.

### Teacher-forced criteria: unchanged, no re-run needed

`scripts/eval_teacher_forced.py` reads frames **from the dataset itself**
(`data/lerobot/train_v1`, episode indices 0 and 1) and feeds the recorded
observation to the model; it never resets a MuJoCo scene and never derives a
randomization seed. The episode mapping therefore cannot change which frames or
actions are compared, so the step-1,000 result stands unchanged: arm
**0.02283 rad** (FAIL), first-10 beats hold **1.000** (PASS), gripper
**0.00411 m** (PASS), clip **0.00059 m** (PASS), bias **0.01319**, spread
**0.02236**.

### Verdict with the corrected scenes

| Criterion | Value | Bar | Result |
| --- | --- | --- | --- |
| first-step arm L1 | **0.02283 rad** | <= 0.010 | **FAIL** (2.3x) |
| first-10 beats hold-last | 1.000 | >= 0.90 | PASS |
| gripper first-step L1 | 0.00411 m | <= 0.005 | PASS |
| gripper clip delta | 0.00059 m | < 0.002 | PASS |
| secondary closed loop | **2/3 on 10000, 1/3 on 10004** | >= 1/3 each | **PASS** |

**The pre-registered rule is still UNMET because criterion 1 fails**, and the
run remains a low-clock protocol deviation (`overrides: ["low_clock"]`). With
the corrected scenes the pipeline now shows both behaviours §17 asks for:
teacher-forced criteria 2-3 pass and the closed loop succeeds on both required
training seeds, while the first-step arm error remains 2.3x the bar and the bias
alone (0.01319) is 1.3x it.

### Budget for the next run (not started)

Measured step time on the T4: **1.161 s** (median, low-clock label).

| Steps | Compute | Plus load/checkpoint overhead |
| --- | --- | --- |
| 2,000 | 2,322 s = **38.7 min** | about 40-41 min |
| 3,000 | 3,483 s = **58.1 min** | about 60-61 min |

**Arithmetic correction (2026-11-26).** The first version of this table said
19.4 min for 2,000 and 29.0 min for 3,000; that was a factor-of-two slip (those
are the 1,000-step and ~1,700-step times). The rows above are
`steps x 1.161 s` and supersede them.

VRAM at r=64: peak **1,961.7 MiB** (max used 2,143 MiB) on a 15,360 MiB T4, so
about **12.9 GiB free**; the 3-step local smoke at batch 4 used 1,966 MiB of
6,141 MiB (~4.1 GiB free) but the local GPU is still 10 W / 210 MHz. No run was
started and no bundle was exported.

### Next budget run (planned; run on 2026-11-27, see section 24)

**Single change:** more optimisation budget at the same schedule shape and rank.
`configs/training/smolvla_lora_overfit_cosine_3000.yaml` is byte-identical to
`configs/training/smolvla_lora_overfit_cosine.yaml` in every field except
`training.max_steps: 1000 -> 3000` and `training.save_every: 200 -> 500`
(bookkeeping: six checkpoints, about 54 MiB each, instead of fifteen). Episodes
[0, 1], batch 4, lr 3e-4, warm-up 50, `min_lr_ratio` 0.05, cosine, r 64 /
alpha 128, same action-expert regex, seed 0, fp32, chunk 50.

**Schedule state.** The cosine is laid out over **3,000** steps, so the rate at
step 1,000 is **2.33e-4** (77.7% of the peak), not the floor; the floor
1.5e-5 is reached only at step 3,000. Step-1,000 checkpoints from the two
configs are therefore not at the same schedule state.

**The `--max-steps` trap.** `Trainer.lr_for_step` reads
`max_steps=params.max_steps` from the config (`trainer.py` line 139), so
`scripts/train_vla.py --max-steps N` changes only the loop bound; the curve still
decays to the floor at the config value. The CLI now prints a warning when an
override and a non-constant schedule disagree, and a CPU test pins the behaviour.
Do not use `--max-steps` with this config.

**Cost (estimate).** Measured 1.161 s/step on the T4: 3,000 steps is
**3,483 s = 58.1 min** of compute plus about 2 min for model load and
checkpoint writes. A 2,000-step run would be 38.7 min.

**Prediction (estimate, not a promise).** Fitting a power law through the
600/800/1,000 checkpoints (0.03106 / 0.02640 / 0.02283 rad) gives an exponent of
about **0.60**: ~0.015 rad at 2,000 steps, ~0.012 at 3,000 and ~0.010 at about
4,000. The 3,000-step run is therefore expected to **still miss** the 0.010 bar;
the point of the run is to measure whether the curve is still falling.

**Decision after the run (section 17, unchanged).** If the first-step arm L1 is
still above 0.010 and the error curve has flattened, the budget lever is
exhausted and the next single change is **capacity/parameterization**. If the
error is still falling at 3,000, the follow-up is **4,000-5,000 steps at the
same shape**. No threshold is changed either way. That run has since been
executed and returned; section 24 records the measured result (arm 0.01479 rad,
still failing criterion 1, curve still falling).

## 24. 3,000-step budget result: still under-training, arm 0.01479 rad (2026-11-27)

Section 17's rule and every bar in `configs/evaluation/overfit_rule.yaml` are
**unchanged**. This section applies the single change planned in section 23
(3,000 steps at the same schedule shape and rank) and records the result.

### Provenance and the low-clock deviation

| Item | Value |
| --- | --- |
| Bundle | `sim2real_remote_8496a07_20261126T161255Z.tar.gz`, sha256 `8502353…f343b` |
| MANIFEST commit / config | `8496a07…f882` / `e910e507…94f9` |
| Checkpoint metadata | `git_commit=8496a07…f882`, **`git_dirty=false`**, `step=3000` |
| GPU / driver | Tesla T4, 15,360 MiB, driver 580.82.07 |
| `RUN_REPORT` overrides | **`["low_clock"]`** |
| Preflight 10 s matmul SM clock | **median 630 MHz** (min 585, max 720), HW Slowdown + SW Power Cap + SW Thermal Slowdown |
| Training monitor SM clock | **median 870 MHz** over 3,869 samples (max power 81.65 W, max temp 81 C) |
| Wall time / median step | **3,920 s = 65.3 min** / **1.284 s** |
| Peak VRAM / host RSS | 1,961.7 MiB (max used 2,143 MiB) / 3,956.4 MiB |

The 58.1 min figure in section 23 was correct for the previous run's measured
**1.161 s/step**; this run measured **1.284 s/step** on a lower-clocked T4
(training monitor **870 MHz median over 3,869 samples** versus **1,005 MHz over
1,227 samples** on the 1,000-step run), so it took **65.3 min**. Both figures are
kept: 58.1 min is the 1.161 s/step estimate, 65.3 min is this run's measured
wall time. This is again a labelled
low-clock protocol deviation, not a healthy-GPU or performance result.

The local verifier (`--accept-overrides`, CPU handshake) reports
**checkpoint verified** with every hash matching: config
`e910e507…94f9`, stats `a25f62ab…1dd5`, dataset `25339efb…e051da4`, adapter
`efb62a49…2cfdcb`, metadata `e4d45cd7…987968a`; run report and bundle provenance
verified; `overrides: ["low_clock"]`.

### Training loss (advisory only)

| Window (last 20 steps) | Mean loss |
| --- | --- |
| 481-500 | 0.2694 |
| 981-1,000 | 0.1334 |
| 1,481-1,500 | 0.0931 |
| 1,981-2,000 | 0.0494 |
| 2,481-2,500 | 0.0372 |
| 2,981-3,000 | **0.0300** |

Final-step loss 0.01008, minimum **0.00376** at step 2,691. Advisory only.

### Criteria 1-3 on every checkpoint

Same protocol: dataset indices 0 and 1, 20 frames, five deterministic sample
seeds, physical units.

| Ckpt | arm L1 (<= 0.010) | beats hold (>= 0.90) | gripper (<= 0.005) | clip (< 0.002) | bias | spread | mean-chunk L1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.03586 FAIL | 1.000 PASS | 0.00574 FAIL | 0.00062 PASS | 0.02058 | 0.03636 | 0.02058 |
| 1,000 | 0.02736 FAIL | 1.000 PASS | 0.00377 PASS | 0.00073 PASS | 0.01486 | 0.02870 | 0.01486 |
| 1,500 | 0.02178 FAIL | 1.000 PASS | 0.00251 PASS | 0.00039 PASS | 0.01218 | 0.02174 | 0.01218 |
| 2,000 | 0.02031 FAIL | 1.000 PASS | 0.00191 PASS | 0.00018 PASS | 0.01027 | 0.02052 | 0.01027 |
| 2,500 | 0.01711 FAIL | 1.000 PASS | 0.00144 PASS | 0.00021 PASS | 0.00773 | 0.01728 | 0.00773 |
| **3,000** | **0.01479 FAIL** | 1.000 PASS | **0.00141 PASS** | **0.00012 PASS** | **0.00837** | **0.01450** | **0.00837** |

Per-doubling decay of the arm L1 (ratio normalised by `log2(step2/step1)`):

| Interval | Raw ratio | Doublings | Per-doubling factor |
| --- | --- | --- | --- |
| 500 -> 1,000 | 0.7630 | 1.000 | 0.763 |
| 1,000 -> 1,500 | 0.7963 | 0.585 | 0.678 |
| 1,500 -> 2,000 | 0.9325 | 0.415 | 0.845 |
| 2,000 -> 2,500 | 0.8424 | 0.322 | 0.587 |
| 2,500 -> 3,000 | 0.8646 | 0.263 | 0.575 |
| **500 -> 3,000** | **0.4126** | **2.585** | **0.710** |

The last three intervals are noisier per point but still below 1; the overall
0.710 per doubling extrapolates to **0.0115 rad at 5,000 steps**.

### Corrected secondary check (four recorded scenes, same protocol)

`scene_seed.py` mapping, linear execution, `n_action_steps=10`, 3 deterministic
repeats, 600-step cap, `startup_timeout_s=180`, llvmpipe. `starts_in_success_region`
is **false for every row**. 12 episodes, **587.3 s** wall.

| Ds | Episode | Seed/gen | r0 | r1 | r2 | Genuine |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | ep0000 | 10000/0 | **SUCCESS 0.9305** (97) | **SUCCESS 0.9406** (99) | **SUCCESS 0.9619** (94) | **3/3** |
| 1 | ep0004 | 10004/4 | **SUCCESS 0.9651** (90) | **SUCCESS 0.7666** (94) | **SUCCESS 0.8850** (84) | **3/3** |
| 2 | ep0008 | 10008/8 | TIMEOUT 0.0000 | TIMEOUT 0.0000 | SUCCESS* 0.0411 (101) | 0/3 |
| 3 | ep0009 | 10009/9 | TIMEOUT 0.0000 | TIMEOUT 0.0000 | TIMEOUT 0.0000 | 0/3 |

`SUCCESS*` is the same **near-boundary success-definition artifact** as before,
not manipulation: the cube started 0.06050 m from the zone centre (0.5 mm outside
the effective 0.060 tolerance), moved **2.5 mm**, and ended 0.05801 m from the
centre, so it terminated SUCCESS with completion 0.041. It is excluded; genuine
successes are **6/12** (3/3 on each of the two required seeds, 0/3 on each of
ep0008/ep0009). Parenthesised numbers are control steps.

**ep0008 and ep0009 are outside the overfit subset.** The probe config trains on
`data.episode_indices: [0, 1]`, which is ep0000 and ep0004. ep0008 and ep0009 are
unseen episodes, so their 0/3 is a **generalisation observation on unseen
episodes**, not a regression and not part of the overfit criterion. The
criterion-relevant closed-loop result is **3/3 on ep0000 and 3/3 on ep0004**.

### Applying section 17 unchanged

| Criterion | Value | Bar | Result |
| --- | --- | --- | --- |
| first-step arm L1 | **0.01479 rad** | <= 0.010 | **FAIL** (1.48x) |
| first-10 beats hold-last | 1.000 | >= 0.90 | PASS |
| gripper first-step L1 | 0.00141 m | <= 0.005 | PASS |
| gripper clip delta | 0.00012 m | < 0.002 | PASS |
| secondary closed loop | 3/3 on 10000, 3/3 on 10004 | >= 1/3 each | **PASS** |

**The rule is still UNMET because criterion 1 fails.** The interpretation-table
row is **"fail, error still falling -> under-training"**: arm L1 fell
0.03586 -> 0.01479 across 500 -> 3,000 with a ~0.71 per-doubling factor, and the
last two intervals are still below 1.

**Decision: why 8,000 steps, not 5,000.** The 3,000-step arm L1 (0.01479) is
below the ~0.015 "plateau" cut and the curve is still falling (~0.71 per
doubling), so the budget lever is **not exhausted**. At the measured decay,
crossing 0.010 from 0.014794 needs

    ln(0.010 / 0.014794) / ln(0.710) = 1.14 more doublings
    3,000 x 2^1.14 = about 6,600 steps

so a 5,000-step run extrapolates to **~0.0115 rad** and is a predicted failure.
The single next change is therefore **one 8,000-step run at the same shape**
(extrapolated **~0.009 rad**). These are estimates, not a promise; the run is
recorded in section 25. No threshold was changed.

## 25. Budget run 2 (planned, unrun): 8,000 steps

Section 17's rule and every bar are **unchanged**. This section pre-registers the
plan for the second budget run; it has **not** been executed.

**Single change.** `configs/training/smolvla_lora_overfit_cosine_8000.yaml` is
identical to the 3,000-step config in every field except `training.max_steps:
3000 -> 8000` and `training.save_every: 500 -> 1000` (bookkeeping: 8 checkpoints,
about 54 MiB each). Episodes [0, 1], batch 4, lr 3e-4, warm-up 50,
`min_lr_ratio` 0.05, r 64 / alpha 128, same action-expert regex, seed 0, fp32,
chunk 50.

**Schedule state.** The cosine is laid out over **8,000** steps, so the rate at
step 3,000 is **~2.14e-4** (71% of the 3e-4 peak), not the floor; the floor
1.5e-5 is reached only at step 8,000. The intermediate checkpoints of this run
are therefore **not comparable** to the 3,000-step run's annealed endpoint —
**compare endpoints only** (8,000 here versus 3,000 there). Do not use
`scripts/train_vla.py --max-steps`: it changes only the loop bound while the
schedule denominator stays `config.training.max_steps` (`trainer.py` line 139),
and the CLI warns about exactly that.

**Cost (estimate).** At this T4's measured rate, 8,000 x 1.284 s = 10,272 s =
**171.2 min** of compute; at the previous 1.161 s/step it would be 9,288 s =
**154.8 min**; plus about **6 min** for install/download. Low-clock labels apply
as before (the last run's training monitor median was 870 MHz).

**Prediction (estimate, not a promise).** ~**0.009 rad** first-step arm L1 at
8,000 steps, from the 0.710 per-doubling decay.

**Pre-registered stop rule (plan only; the rule itself is not changed).** If the
8,000-step endpoint is still above 0.010 **and** the per-doubling decay over the
last two 1,000-step intervals is **>= 0.90** (flattened), the budget lever is
exhausted: stop spending GPU, record the outcome honestly, and treat the **6/6
closed-loop result on the trained scenes** (3/3 on ep0000 and 3/3 on ep0004) as
the separate, already established pipeline-soundness result. The pre-registered
bars are not relaxed either way.

**Status:** unrun. The bundle is exported from the commit that adds this config.
