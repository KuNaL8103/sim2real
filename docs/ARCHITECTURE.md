# Architecture

Status: **Implemented through release validation.** Simulator backends, `sim_node`, seeded domain
randomization, a scripted pick-and-place expert, an atomic staging buffer,
trajectory filtering, a versioned `curated_v1` dataset writer, RGB-D workspace
mapping, the two-layer LeRobot/Open X dataset builder, an offline SmolVLA +
PEFT LoRA fine-tuning pipeline, closed-loop evaluation, failure-driven
generation, the ROS 2 VLA inference bridge, and the safety watchdog with a
**mock-hardware** ros2_control stack are implemented. The pipeline orchestrator adds the explicit
pipeline orchestrator, integrated simulation/mock-hardware launches, the
validation matrix, recovery procedures, and a documented-only physical
bring-up. A physical robot and physical safety remain unimplemented;
mock-hardware tests do not establish physical safety. The trained policy does
not complete the task (the pre-registered overfit rule is unmet).
The publishing/rendering split decouples `/joint_states`/TF publication from camera rendering; the randomization stage
adds validated randomization profiles and reset-service integration; the scripted expert adds
the pure-Panda FK single source, bounded IK/planner abstractions, an explicit
state machine, intentional perturbations, and `expert_collector_node` (`UNIFORM`
only). The filtering stage adds strict validation, dimensionless squared jerk, SPARC, path
length, limit margins, collision runs, a deterministic acceptance engine, and
`trajectory_filter_node` with `curated_v1` output. The mapping stage adds a workspace-bounded
Open3D TSDF map, a coarse robot self-filter, `/workspace/pointcloud`, a
`TRIANGLE_LIST` mesh Marker, `/workspace/reset_map`, and a vectorized
obstacle-distance query. The dataset-export stage adds the LeRobot v3 writer and Open X/Bridge
fixture adapter; real Bridge data, physical deployment, and the pipeline orchestrator remain unimplemented. Training, inference, and the safety watchdog are implemented. Isaac Sim is **UNAVAILABLE on this machine**
(requirements-based, not tested); MoveIt 2 is **not installed** and its planner
adapter is an unexercised guard.

## Scope of the evaluation stage

- `src/sim2real/evaluation/`: policy interface and reference/test policies,
  closed-loop episode runner, JSON records and manifests, failure analysis,
  targeted generation, flywheel guards, and the policy-server protocol.
- `src/sim2real/randomization/features.py`: normalised failure-space vectors and
  the inverse mapping to a full valid `RandomizationSample`.
- `configs/evaluation/default.yaml`: timing contract, failure thresholds,
  reserved seed ranges, and every flywheel guard.
- `closed_loop_eval_node` (`/sim2real/run_eval`, `/sim2real/eval_summary`),
  `launch/eval.launch.py`, and `SAMPLING_FAILURE_TARGETED` in the collector.
- `scripts/run_eval.py`, `scripts/fit_failure_distribution.py`,
  `scripts/flywheel_status.py`, `scripts/policy_server.py`.
- `docs/EVALUATION.md`: timing contract, failure definitions, guards, ledger.

## Scope of the training pipeline

- `src/sim2real/training/`: validated config, LoRA target resolver, action-chunk
  encode/decode with masks, LeRobot-consistent normalization for the fake path,
  policy adapters, deterministic trainer, provenance checkpoints, offline L1
  validation, optional offline tracking. NumPy-only imports at package level;
  torch/LeRobot/PEFT are lazy and guarded.
- `configs/training/smolvla_lora.yaml` (verified) and
  `configs/training/openvla7b_lora.yaml` (explicitly not validated).
- `scripts/train_vla.py`, `scripts/validate_checkpoint.py`,
  `scripts/list_lora_targets.py`, `scripts/run_ml_tests.sh`.
- A 40-episode `data/lerobot/train_v1` built from accepted MuJoCo episodes with
  llvmpipe replay images at decimation 2 / 10 Hz.
- A measured two-step SmolVLA GPU smoke run and an offline L1 report. No policy
  quality claim.
- `docs/TRAINING.md` (primary sources, decisions, measurements) and
  `docs/REMOTE_TRAINING.md` (documentation only).

## Scope of the contact-classification work

- `configs/sim/collision.yaml` and `src/sim2real/sim/collision.py`: pure
  `classify_contacts` over `(geom1, geom2, dist)` with explicit allowed rules
  and a penetration-only gate. Both backends use it; the runner sets the target
  context.
- Runner physics guard (`PHYSICS_INSTABILITY`) and the release guard
  (pre-release settle + wait-until-open timeout).
- Re-derived `configs/filtering/mujoco.yaml` from 100 fresh tuning episodes.
- `scripts/render_replay.py` + `docs/IMAGE_REPLAY.md`: replay staged actions,
  write PNGs with manifest references, estimate size/time, never overwrite.
- Read-only Franka limit verification against the official FER table.
- `scripts/ci_parity.sh` mirrors the core and ROS CI jobs, including the
  system-Python colcon run with scipy/open3d shadowed.


## Scope of the mapping stage

- `src/sim2real/mapping/`: validated config, TSDF fusion, robot self-filter,
  transform providers, mapper orchestration, and the obstacle query.
- `src/sim2real/ros_utils/pointcloud.py`: pure-NumPy PointCloud2 and Marker
  field builders.
- `configs/mapping/default.yaml`: workspace bounds mirroring
  `configs/sim/scene.yaml`, voxel/truncation sizes, query resolution, memory
  budget, self-filter radii, and reset policy.
- `ros2_ws/src/sim2real_perception/workspace_mapper_node.py`,
  `launch/mapper.launch.py`, and PointCloud2/Marker displays in the RViz config.
- Deterministic analytic RGB-D fixtures under `tests/fixtures/` (no simulator,
  camera, GUI, or GPU).
- `open3d-cpu==0.20.0` in the core dev group and in `.venv-ros` (`--no-deps`,
  plus plotly/dash for Open3D's eager visualization import).


## Scope of the filtering stage

- `src/sim2real/filtering/`: strict validation, metrics, deterministic decision
  engine, conversion, and a session pipeline.
- `src/sim2real/data/`: atomic, versioned `curated_v1` writer and rejection log.
- `scripts/filter_staging.py`, `scripts/summarize_dataset.py`, and
  `scripts/debug_keyframes.py` (diagnosis only).
- `trajectory_filter_node` and `launch/filter.launch.py`.
- `configs/filtering/{default,mujoco}.yaml` with per-backend thresholds.
- `docs/FILTER_METRICS.md`: formulas, threshold provenance, seeds, hold-out
  results, and limitations.
- scipy/pyarrow added to the core dev group and installed into `.venv-ros` with
  `--no-deps` after an import test under system NumPy 1.26.4.

## Scope of the scripted expert

- `src/sim2real/expert/`: instruction parser, IK, planner, state machine,
  perturbations, rollout runner, staging, and pure message conversion.
- One pure-NumPy Panda FK (`src/sim2real/sim/kinematics.py`) shared by the fake
  backend's TF and the expert; cross-validated against the MuJoCo model.
- `FakeBackend` kinematic grasp test double (not physics).
- `configs/expert/{default,instructions,perturbations}.yaml`.
- `expert_collector_node`, `scripts/collect_rollouts.py`,
  `scripts/summarize_staging.py`, and `launch/expert_collector.launch.py`.
- Hardware-free tests plus optional MuJoCo and ROS round-trip tests.
- Fix: MuJoCo `mj_setConst` resets `MjData` to `qpos0`; the physics
  randomization group now saves/restores `qpos`/`qvel` so it cannot silently
  home the arm and discard sampled object poses.

## Scope of the randomization stage

- `src/sim2real/randomization/`: validated YAML config, deterministic sampler,
  backend-aware applier, approximate colour-temperature helper.
- Profiles: `configs/randomization/{none,light,default,heavy}.yaml`.
- Per-group `BackendCapabilities` flags for object pose and texture.
- `SimBackend.apply_randomization` with `APPLIED` / `PARTIAL` / `SKIPPED`
  reporting; Isaac refuses.
- `/sim2real/reset_env` applies a profile inside `begin_reset()` /
  `end_reset()`, republishes jittered static camera TF, and rejects stale
  snapshots.
- Hardware-free tests plus one ros-marked service round-trip test.

## Scope of the publishing/rendering split

- Publish state/TF at the control rate independently of rendering.
- Render from a private snapshot; one render in flight; skip and count busy ticks.
- Reset waits for the in-flight render and blocks new renders.
- Optional `render_only_when_subscribed`.
- Opt-in renderer benchmarks; no default changes.
- Verification/hardening of `setup_envs.sh`, CI asset options, QoS, asset fetch,
  and the local tool configuration.

## Scope of the simulator backend work

- `SimBackend` contract plus deterministic `FakeBackend` (default CI backend).
- Headless MuJoCo 3.17.0 Franka Panda tabletop with two 256x256 RGB-D cameras.
- Guarded `IsaacBackend` stub; no Isaac install and no behaviour claims.
- ROS 2 `sim_node`: `/joint_states`, TF, RGB-D, camera info, and nominal
  `/sim2real/reset_env`.
- Hardware-free tests; MuJoCo physics tests run with the `sim` group, rendering
  tests are marked `render` and skip in CI.
- Joint-command subscription is **deferred to the safety watchdog**. The node holds the
  current target and steps the backend; it does not accept external commands.

## Scope of the initial scaffold

- Pure-Python core library (`src/sim2real`) with contract constants, metadata
  validation, and status parsing.
- ROS 2 Jazzy workspace (`ros2_ws`) with one interface package and four empty
  node-adapter skeletons.
- Documentation, configuration stubs, scripts, CPU-only Dockerfile, and CI.
- Hardware-free tests. No GPU, simulator, dataset, or model is required.

## Deployment tiers

| Tier | Purpose | Backend | Status |
| --- | --- | --- | --- |
| dev/test | CPU-only algorithms, contracts, CI | fake backend | **available** (deterministic, NumPy only) |
| high-fidelity | MuJoCo first, Isaac Sim optional | MuJoCo / Isaac Sim | **MuJoCo headless available**; **Isaac Sim UNAVAILABLE on this machine** (published requirements) |
| physical | real Franka Panda | ROS 2 + ros2_control | out of scope; no hardware |

The project has no physical robot. Simulator results are not a safety case.

## Hardware reality (measured 2026-10-31)

Official Isaac Sim 6.2.0 requirements:
<https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html>

| Resource | Isaac Sim 6.2.0 minimum | This machine | Result |
| --- | --- | --- | --- |
| GPU | GeForce RTX 4080 | RTX 4050 Laptop | below |
| VRAM | 16 GB | 6141 MiB (6 GB) | below |
| RAM | 32 GB | 9.7 GiB visible in WSL (host: 15.3 GB) | below |
| CPU cores | 4 | 8 vCPU in WSL (host: 8 cores / 16 logical) | meets |
| Storage | 50 GB SSD | about 930 GB free | meets |
| Driver | Linux 595.58.03 | 551.76 | below tested version |

WSL limits `memory=10GB`, `swap=4GB`, `processors=8` are **active as of
2026-10-31**: `free -h` reports 9.7 GiB RAM / 4.0 GiB swap and `nproc`
reports 8. The publishing/rendering split used **2 colcon workers**; the simulator measurements were taken with
the older 5.8 GiB / 2 vCPU limits.

Graphics:

- `glxinfo -B`: Mesa llvmpipe (LLVM 20.1.2), **"Accelerated: no"**, OpenGL 4.5.
- `MUJOCO_GL=egl` (default in the backend): initialises successfully and selects
  **Mesa llvmpipe**, i.e. software rendering.
- One read-only experiment with `GALLIUM_DRIVER=d3d12` reported
  `D3D12 (AMD Radeon(TM) Graphics)` (host integrated GPU through WSL). Adding
  `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` reported
  `D3D12 (NVIDIA GeForce RTX 4050 Laptop GPU)`. Both are **opt-in** benchmark
  settings, not defaults, and are never used by CI.

Consequences:

- **Isaac Sim high-fidelity tier: UNAVAILABLE on this machine**, based on
  published requirements rather than a local test. No install is authorized;
  the guarded adapter and documentation remain.
- **SmolVLA fine-tuning feasibility is MEASURED for a two-step smoke run, not
  for a full training run.** On 2026-11-07 a 2-step LoRA run at batch 1 and
  chunk 50 used **1,117 MiB peak VRAM** and **~3.7 GiB peak host RSS** on the
  RTX 4050; losses were finite. This proves the pipeline fits, not that a long
  run or a larger batch fits. Cloud/remote GPUs remain an option for longer
  runs; see `docs/REMOTE_TRAINING.md`.
- **MuJoCo rendering plus ROS is still constrained by software GL.** The publishing/rendering split
  uses 256x256 cameras, two colcon workers with the active 9.7 GiB / 8 vCPU
  limits, and measured peak RSS; state/TF reach 20 Hz, images 2.67 Hz. See below.

## Core library vs ROS adapters

**Every algorithm lives in `src/sim2real/`.** It must remain importable without
ROS, a simulator, a GPU, or network access. This keeps algorithms CPU-testable
and reusable from scripts, notebooks, and CI.

```
src/sim2real/            pure Python, no rclpy
ros2_ws/src/*            thin adapters: subscriptions, publishers, services,
                         parameter plumbing, and message conversion only
```

ROS adapter rules:

- No algorithm or threshold constants duplicated in ROS packages.
- Message conversion belongs in the adapter; the core library receives plain
  Python types.
- Core modules must never `import rclpy`. A test enforces the source-text rule.

## Package responsibilities

| Package | Build type | Responsibility | Initial state |
| --- | --- | --- | --- |
| `sim2real_msgs` | `ament_cmake` | Messages/services for episodes, metrics, safety, reset, rollout generation | interfaces defined; builds if ROS deps present |
| `sim2real_sim` | `ament_python` | Simulator backend adapter, `/joint_states` owner, reset service | **implemented** (fake, MuJoCo, guarded Isaac) |
| `sim2real_perception` | `ament_python` | RGB-D mapping, point cloud, TSDF mesh publication | **implemented** (workspace mapper) |
| `sim2real_vla` | `ament_python` | Task instruction intake, asynchronous policy inference, raw action chunk publication | **implemented** (inference node) |
| `sim2real_control` | `ament_python` | Safety watchdog, final trajectory dispatch, e-stop services, mock-hardware launch | **implemented** (mock hardware only, no physical safety claim) |

The pure-Python `src/sim2real/orchestrator/` package owns the orchestrator's stage state
machine, seed-ledger checks, manifests, resume/quarantine, and approval gates.
It is not a ROS package and imports no `rclpy`.

## Pipeline orchestrator

### Stages and executors

| Stage | Inputs | Outputs | Default executor (shipped configs) |
| --- | --- | --- | --- |
| `GENERATE` | `pipeline.generation`, randomization/expert/sim configs | staging (`episode_*.npz`, sidecar, `manifest.jsonl`) | `local` |
| `FILTER` | staging, `configs/filtering/*` | `curated_v1` version dir, rejection log | `local` |
| `BUILD` | curated version, `configs/dataset/*` | validation summary, LeRobot dataset (lerobot mode) | `local` |
| `TRAIN` | dataset hash, `configs/training/*` | verified checkpoint + metadata | `external` (default) / `fake` (fake_e2e) |
| `EVALUATE` | checkpoint, `configs/evaluation/*` | `records.jsonl`, `manifest.json`, `pairs.json` | `local` |
| `ANALYZE_FAILURES` | eval records + pairs | hashed failure-distribution artifact | `local` |
| `TARGETED_GENERATE` | distribution artifact | targeted staging (seeds 30000-30999) | `local` |

Executors: `local` runs the existing code/script in-process or via a bounded
subprocess; `external` is TRAIN-only and writes the exact remote bundle/command,
then waits for a supplied checkpoint and verifies it; `fake` is a labelled
deterministic test double; `skip` records an explicit skip.

### Deterministic ids, resume, quarantine

Each stage id is `sha256(stage, stage-config hash, inputs, schema)[:32]`. The
stage config hash covers only that stage's config slice and executor, so an
unrelated executor change does not invalidate a completed stage. A completed
stage is reused only when its id matches **and** every recorded artifact still
matches its SHA-256. A mismatch moves the artifact and the status file into
`quarantine/<STAGE>-<timestamp>/` and fails the stage loudly. Partial outputs
from a failed attempt are quarantined before a re-run; curated writes use the
writer's atomic `.partial-*` rename.

Each cycle writes one atomic manifest with the config hash, git commit/dirty
flag, drawn seeds, source episode ids, dataset hash, checkpoint path/metadata
hash/verification, evaluation run id, failure-distribution id, flywheel
decision, per-stage statuses, and wall time. `--lineage` searches those
manifests by checkpoint path or metadata hash.

### Bounds and approval gates

`max_cycles`, `max_episodes_per_cycle`, `max_wall_time_s`, `max_write_bytes`, and
`gpu_time_limit_s` are validated at load and enforced at run time. After the
first cycle, another cycle needs both `--approve-cycle` and a **new** checkpoint
hash. TRAIN external without a checkpoint stops with the exact remote command
and the `--supply-checkpoint` instructions; a checkpoint that fails
`scripts/verify_remote_checkpoint.py` is refused. GPU time above the limit,
large writes, and large downloads require their explicit flags. The CLI default
is `--dry-run`, which writes nothing unless `--plan-file` is given.

### Flywheel reuse

The orchestrator calls the existing `FlywheelController` and appends to its
append-only ledger; it does not implement a second ledger. A resumed cycle with
the same evaluation id reuses the existing ledger record instead of appending a
duplicate STOP. `REQUEST_RETRAIN` remains reserved; the orchestrator never
retrains on its own.

### Safety profile for simulation/mock

`configs/safety/default.yaml` keeps `obstacle_mode: strict`.
`configs/safety/sim_mock.yaml` changes **only** that key to `masked` and is used
only by `pipeline_sim.launch.py`, `pipeline_mock_hw.launch.py`, and the end-to-end
tests. It is validated only on the kinematic fake backend with a synthetic map;
real hardware must use the strict default unless the operator changes it.


## Data flow

```
scripted expert
    -> /sim2real/staging_episode  (RolloutEpisode)
filter
    -> /sim2real/filtered_episode (RolloutEpisode)
    -> /sim2real/filter_metrics   (FilterMetrics)
export
    -> curated_v1 + LeRobot v3 / Open X fixtures under data/  (ignored by git)
training
    -> LoRA adapter + checkpoint metadata on disk   (ignored by git)
inference
    cameras + /joint_states + /task_instruction
    -> vla_inference_node
    -> /vla/raw_action                 (JointTrajectory, raw and UNSAFE)
    -> /vla/status                     (String, JSON diagnostics)
safety/control
    -> validate -> EMA -> retime -> final validation
    -> /joint_trajectory_controller/joint_trajectory   (safety node is the only publisher)
    -> /safety/status, /safety/diagnostics
    -> /estop, /estop_reset
    -> ros2_control (mock_components/GenericSystem in this repository)
perception
    -> /workspace/pointcloud, /workspace/tsdf_mesh
```

`/joint_states` has exactly one owner: `sim_node` **or** the ros2_control
`joint_state_broadcaster`, never both. The safety launch files refuse the
combination.

### End-to-end data flow

```mermaid
flowchart LR
    subgraph Gen["Data generation"]
        R[randomization<br/>seeded sample] --> E[scripted expert<br/>Fake/MuJoCo]
        E --> S[staging<br/>NPZ + sidecar + manifest]
    end
    subgraph Cur["Curation"]
        S --> F[trajectory filter<br/>metrics + decision]
        F -->|accepted| C[curated_v1<br/>versioned]
        F -->|rejected| RJ[rejection log]
    end
    subgraph Data["Dataset"]
        C --> B[LeRobot build<br/>stats + split]
        B --> M[mixing sampler<br/>explicit manifests]
    end
    subgraph Train["Training (external/gated)"]
        M --> T[SmolVLA + LoRA<br/>checkpoint metadata]
    end
    subgraph Eval["Evaluation"]
        T --> V[closed-loop eval<br/>paired expert]
        V --> A[failure analysis<br/>GMM/KDE/neighbour]
        A --> G[failure-targeted<br/>generation 30000-30999]
        G --> S
        V --> FW[flywheel<br/>append-only ledger]
    end
    subgraph Live["Live / inference / safety"]
        CAM[cameras + /joint_states] --> I[vla_inference_node]
        I -->|/vla/raw_action RAW| SF[safety watchdog]
        SF -->|validated| CT[/joint_trajectory_controller]
    end
    C -.-> Live
    T -.-> I
```

The orchestrator (`src/sim2real/orchestrator/`) drives the solid path as an
explicit seven-stage state machine: `GENERATE -> FILTER -> BUILD -> TRAIN ->
EVALUATE -> ANALYZE_FAILURES -> TARGETED_GENERATE`.

### Live ROS runtime (pipeline launches)

```mermaid
flowchart TB
    subgraph Sim["pipeline_sim.launch.py (no controller)"]
        SN[sim_node<br/>/joint_states owner] -->|cameras + TF + joints| MAP[workspace_mapper_node]
        SN -->|cameras + joints| VLA1[vla_inference_node<br/>policy_backend fake]
        VLA1 -->|/vla/raw_action| SAF1[safety_watchdog_node<br/>sim_mock profile]
        MAP -->|/workspace/pointcloud| SAF1
        SAF1 -->|validated| TOPIC1[/joint_trajectory_controller/joint_trajectory<br/>no subscriber]
    end
    subgraph Mock["pipeline_mock_hw.launch.py"]
        FO[fake_observation_publisher<br/>cameras + map + instruction] --> VLA2[vla_inference_node fake]
        CM[controller_manager<br/>mock_components] -->|/joint_states| VLA2
        VLA2 -->|/vla/raw_action| SAF2[safety_watchdog_node<br/>sim_mock profile]
        FO -->|/workspace/pointcloud| SAF2
        SAF2 -->|validated| JTC[joint_trajectory_controller]
        JTC --> CM
    end
```

**Documented gap:** `sim_node` has no command subscription, so the live chain
cannot close a loop through MuJoCo; closed-loop evaluation uses the in-process
runner. The mock stack has no cameras. `docs/DEPLOYMENT.md` records the smallest
bridge design as an open decision, not implemented code.

The filtering stage writes three separate areas:

- `data/staging/<run_id>/` — raw expert rollouts (arrays + sidecar + manifest);
- `data/curated/<dataset>/v<M.m.p>/` — accepted episodes in `curated_v1`;
- `data/rejected/<run_id>/` — structured rejection log and diagnostic reference.

An accepted episode never appears in the rejection log and vice versa.

Only the names and message types below are fixed. Rates and QoS are deliberately
left as `TBD` where no decision has been made.

## ROS 2 contract table

| name | type | producer | consumers | rate | QoS | safety note |
| --- | --- | --- | --- | --- | --- | --- |
| `/joint_states` | `sensor_msgs/msg/JointState` | sim node **or** ros2_control (exactly one) | recorder, VLA adapter, safety watchdog | 20 Hz (configurable) | reliable, keep-last depth 10 | Exactly one publisher at any time. Never run the sim node and ros2_control together; duplicate publishers would corrupt state estimation. |
| `/tf` | `tf2_msgs/msg/TFMessage` | sim node | perception, VLA adapter, safety watchdog | 20 Hz, same stamp as joint states | reliable, keep-last depth 10 | Dynamic transforms share the sim clock with `/joint_states`. |
| `/tf_static` | `tf2_msgs/msg/TFMessage` | sim node / robot_state_publisher | perception, VLA adapter | on startup | reliable, transient-local, depth 1 | Static camera extrinsics; a stale value silently corrupts mapping. |
| `/camera/overhead/color/image_raw` | `sensor_msgs/msg/Image` | sim node | recorder, perception | 10 Hz | reliable, keep-last 5 (RViz-compatible; best-effort subscribers also connect) | Encoding `rgb8`. Images stay on disk, not inside `RolloutEpisode`. |
| `/camera/overhead/depth/image_raw` | `sensor_msgs/msg/Image` | sim node | recorder, perception | 10 Hz | reliable, keep-last 5 | Encoding `32FC1` in metres. Never reinterpret as millimetres. |
| `/camera/overhead/camera_info` | `sensor_msgs/msg/CameraInfo` | sim node | perception | 10 Hz, identical stamp to images | reliable, keep-last 5 | Must match the depth image resolution and intrinsics. |
| `/camera/wrist/color/image_raw` | `sensor_msgs/msg/Image` | sim node | recorder, perception | 10 Hz | reliable, keep-last 5 | Encoding `rgb8`. |
| `/camera/wrist/depth/image_raw` | `sensor_msgs/msg/Image` | sim node | recorder, perception | 10 Hz | reliable, keep-last 5 | Encoding `32FC1` in metres. |
| `/camera/wrist/camera_info` | `sensor_msgs/msg/CameraInfo` | sim node | perception | 10 Hz, identical stamp to images | reliable, keep-last 5 | Must match the wrist depth image. |
| `/task_instruction` | `std_msgs/msg/String` | operator/UI, evaluation harness | VLA adapter | on change (latest wins) | reliable, keep-last 1 | Instruction changes apply to the next observation; an in-flight chunk is not retimed. Volatile durability keeps compatibility with ordinary operator publishers. |
| `/sim2real/staging_episode` | `sim2real_msgs/msg/RolloutEpisode` | expert collector / sim adapter | filter, recorder | per completed episode | reliable, transient-local, depth 10 | Unfiltered episodes are not training data. No images are embedded; late joiners receive recent completed episodes. |
| `/sim2real/filtered_episode` | `sim2real_msgs/msg/RolloutEpisode` | filter | dataset exporter, recorder | per accepted episode | reliable, keep-last 50 | Only accepted episodes may be exported. |
| `/sim2real/filter_metrics` | `sim2real_msgs/msg/FilterMetrics` | filter | recorder, evaluation | per episode (accepted, rejected, or invalid) | reliable, keep-last 50 | Metrics explain a decision; they do not override safety stops. |
| `/workspace/pointcloud` | `sensor_msgs/msg/PointCloud2` | perception | VLA adapter, safety watchdog | `publish_rate_hz` (2 Hz default) | reliable, keep-last 1 | Frame is `world`; no implicit frame. Consumers rebuild an `ObstacleQuery` from this cloud. |
| `/workspace/tsdf_mesh` | `visualization_msgs/msg/Marker` | perception | RViz, safety watchdog | `publish_rate_hz` (2 Hz default) | reliable, keep-last 1 | `TRIANGLE_LIST` marker; not a collision mesh. |
| `/vla/raw_action` | `trajectory_msgs/msg/JointTrajectory` | VLA adapter | safety/control adapter (the safety watchdog only) | on completed inference, at most `max_inference_rate_hz` (10 Hz default) | reliable, keep-last 10 | **RAW and UNSAFE.** `joint_names` = `panda_joint1..7` + `panda_finger_joint1`; `points[k].positions` = absolute targets for chunk step `k`; `time_from_start` = `k*dt` relative to `header.stamp`; `header.stamp` = the observation stamp, never the publish time. `frame_id` is empty (joint trajectories are frame-agnostic). Nothing except the safety node may forward this topic to a controller. |
| `/vla/status` | `std_msgs/msg/String` | VLA adapter | operator/UI, recorder | 1 Hz | reliable, keep-last 10 | JSON state machine, counters, last latency, and last error. Diagnostic only; never a safety signal. |
| `/joint_trajectory_controller/joint_trajectory` | `trajectory_msgs/msg/JointTrajectory` | safety watchdog (only) | ros2_control trajectory controller | on accepted chunk / hold | reliable, keep-last 10 | Only the safety watchdog may publish here; raw VLA output must never reach the controller. Header stamp is zero and point `j` is `(j+1)*command_period_s` from now. |
| `/safety/status` | `sim2real_msgs/msg/SafetyStatus` | safety watchdog | operator/UI, recorder, supervisor | 10 Hz | reliable, keep-last 10 | `NaN` means unknown, never safe. `is_safe=false` must stop dispatch. `state` maps STARTING->DEGRADED, OK->NOMINAL, UNSAFE->SAFE_STOP, ESTOP->ESTOP. |
| `/safety/diagnostics` | `std_msgs/msg/String` | safety watchdog | operator/UI, recorder | 1 Hz | reliable, keep-last 10 | Additive JSON: last decision/reason, per-reason counters, map age/coverage, EMA/retime settings. Diagnostic only; never a safety signal. |
| `/estop` | `std_srvs/srv/Trigger` | operator/UI | safety watchdog | on request | reliable service; latched **state** | Latched stop. Idempotent. Recovery requires `/estop_reset`; no automatic clearing. A software e-stop is not a safety-rated emergency stop. |
| `/estop_reset` | `std_srvs/srv/Trigger` | operator/UI | safety watchdog | on request | reliable service | Clears the latch only after joint/map inputs have been fresh and valid for `estop_reset_hold_s` and no other unsafe condition holds. No motion is commanded by the reset. |
| `/sim2real/reset_env` | `sim2real_msgs/srv/ResetEnv` | evaluation harness / operator | sim node | on request | reliable | Reset returns the applied seed; a failed reset is not treated as success. The randomization stage applies a validated profile inside the render quiesce and returns the sample plus an applied/skipped report. Unknown profiles or invalid overrides fail without mutating the scene. |
| `/sim2real/finalize_dataset` | `std_srvs/srv/Trigger` | operator/UI | filter | on request | reliable | Writes the buffered accepted episodes as a new `curated_v1` minor version. Returns `success=false` when nothing is buffered or the write fails; an existing version is never overwritten. |
| `/sim2real/generate_rollouts` | `sim2real_msgs/srv/GenerateRollouts` | dataset tooling / operator | expert collector | on request | reliable | `num_rollouts` must be `1..max_rollouts_per_call`; `SAMPLING_UNIFORM` and `SAMPLING_FAILURE_TARGETED` are supported. A targeted call needs a hash-valid `failure_distribution_ref` and a seed in 30000-30999. A batch runs on one worker thread and a concurrent call is rejected. |
| `/sim2real/run_eval` | `std_srvs/srv/Trigger` | operator/UI | closed-loop evaluator | on request | reliable | Runs the evaluation on a worker thread; a concurrent request is rejected. The node runs the backend in-process and does **not** publish `/joint_states`; a failed evaluation returns `success=false`. |
| `/sim2real/eval_summary` | `std_msgs/msg/String` | closed-loop evaluator | operator/UI, recorder | per evaluation | reliable, keep-last 10 | JSON run manifest plus aggregates (success rate, Wilson 95%, termination counts). Reporting only; never a safety signal. |
| `/workspace/reset_map` | `std_srvs/srv/Trigger` | operator/UI, orchestrator | perception | on request | reliable | Clears the TSDF and coverage. Required after `/sim2real/reset_env` when camera extrinsics did not jitter, because `/tf_static` did not change. |

QoS is now explicit in code (`src/sim2real/sim/qos.py`) and covered by a test
that parses this table. The filter's subscriber and both publishers use reliable
keep-last depth 50 (`FILTER_QOS`); the collector's staging publisher remains
reliable, transient-local, depth 10. `/tf` uses depth 10 (tf2_ros defaults to 100). Camera
topics remain **reliable keep-last 5**: `ros2 topic echo
--qos-reliability best_effort --once` receives them because a reliable publisher
serves best-effort subscribers, but reverting to best-effort would reintroduce
the RViz Camera-display reliability mismatch observed in the simulator backend work. The RViz Image
and Camera displays are already configured Best Effort; that alone was not
sufficient. The mapper's publishers use reliable keep-last depth 1 (`MAP_QOS`),
because each publication replaces the complete map rather than queueing a
stream; its camera subscribers use reliable keep-last 5, and its `/tf_static`
subscription uses reliable transient-local depth 1 (`MAP_STATIC_TF_QOS`). The
VLA inference node publishes `/vla/raw_action` reliable keep-last 10
(`VLA_RAW_ACTION_QOS`) and `/vla/status` reliable keep-last 10
(`VLA_STATUS_QOS`); it subscribes to `/task_instruction` reliable keep-last 1
(`TASK_INSTRUCTION_QOS`).

## Frames and conventions

| frame | parent | convention | notes |
| --- | --- | --- | --- |
| `world` | none (root) | z up | Single simulation world frame. |
| `panda_link0` | `world` | robot base | Identity mount in simulation; static transform. |
| `panda_link1`..`panda_link7` | previous link | robot body frames | Dynamic TF from backend forward kinematics (not in the core contract tuple). |
| `panda_hand` | `panda_link7` | EE frame | Used by `TrajectoryStep.ee_frame_id`. |
| `camera_overhead_optical_frame` | `world` | optical: x right, y down, z forward | Static overhead extrinsic. |
| `camera_wrist_optical_frame` | `panda_hand` | optical: x right, y down, z forward | Static relative to the hand; moves with the arm. |

Additional rules:

- ROS 2 frame IDs are relative, without a leading `/`.
- `/joint_states` has exactly **one** publisher: the sim node **or**
  ros2_control, never both.
- Optical frames use REP-103/REP-105 conventions: x right, y down, z forward.
  This differs from the ROS body convention (x forward, y left, z up).
- `/vla/raw_action` joint order is fixed by `contracts.CONTROLLED_JOINT_NAMES`.

## Simulator backend interface

`src/sim2real/sim/backend.py` is the single contract:

- Dataclasses: `RobotState`, `CameraIntrinsics`, `CameraFrame`, `Observation`,
  `StepResult`, `CollisionInfo`, `BackendCapabilities`, `ResetConfig`,
  `RenderSnapshot` (with a `generation` field for stale-snapshot rejection).
- Abstract `SimBackend`: `reset(seed, config)`, `step(joint_target,
  gripper_target)`, `get_observation()`, `render(camera)`,
  `get_camera_info(camera)`, `camera_pose_world(camera)`,
  `collision_report()`, `capabilities()`, `close()`.
- Non-abstract `SimBackend.apply_randomization(sample)` defaults to returning no
  executed groups, which the applier reports as `SKIPPED`. Backends that support
  randomization override it and return per-group `GroupStatus` values.
- Only **absolute joint-position targets** are accepted. There is no torque,
  velocity, or delta interface.
- `control_rate_hz`, `joint_names`, and `joint_limits` are attributes.
- `CameraFrame.depth` is float32 **metres**; `NaN` or `0` is invalid. Rendering
  uses the ROS optical convention (x right, y down, z forward), converted from
  MuJoCo's (-Z forward, +Y up) by `diag(1, -1, -1)`.

Backends:

| Backend | Purpose | Dependencies |
| --- | --- | --- |
| `FakeBackend` | deterministic CI default; seeded object poses and analytic ray-cast RGB-D | NumPy + PyYAML only |
| `MuJoCoBackend` | headless Franka tabletop, physics, RGB-D, metric depth | MuJoCo 3.17.0 (`sim` group) |
| `IsaacBackend` | guarded stub; construction raises `BackendUnavailableError` | none (Isaac not installed) |

The MuJoCo scene is `assets/mujoco/scene_tabletop.xml` (table, three cubes, two
target zones, overhead camera) and includes the unmodified Menagerie
`panda.xml`. The wrist camera is attached to the hand at compile time with
`MjSpec`. Canonical joint/frame names are mapped in `configs/sim/panda.yaml`;
the model's `joint1..joint7` / `link0..hand` names are not renamed.

### Backend capability matrix

| Capability | fake | mujoco | isaac |
| --- | --- | --- | --- |
| RGB-D | yes (analytic) | yes (`mujoco.Renderer`) | **unverified** |
| lighting | no | yes (three lights) | **unverified** |
| materials | flat colours | yes | **unverified** |
| camera extrinsics | yes (config + simple FK) | yes (compiled model) | **unverified** |
| physics mass | no | yes | **unverified** |
| physics friction | no | yes | **unverified** |
| joint damping | no (instant targets) | yes | **unverified** |
| distractors | no (randomization: SKIPPED) | no (randomization: SKIPPED) | **unverified** |
| object pose | yes (stored observation) | yes (free-joint qpos) | **unverified** |
| texture / colour | yes (flat RGBA) | yes (`geom_rgba`; `material_pool` PARTIAL) | **unverified** |

Every flag carries an explicit reason string in `BackendCapabilities.reasons`.
"Unverified" is not a claim that Isaac works; the adapter cannot be constructed.

## Time, stamps, and synchronization

- The backend owns an explicit **simulation clock**: it starts at `0` on reset
  and advances by `1 / control_rate_hz` per step. It is not wall time.
- `/clock` is **not** published. Downstream nodes must treat stamps as
  sim-relative and avoid comparing them to `node.get_clock().now()`.
- The color image, depth image, and `CameraInfo` published in one camera
  callback share **identical** `header.stamp` and optical `frame_id`.
- Dynamic TF uses the same stamp as the `/joint_states` message from that step.
- Recommended downstream sync: `message_filters.ApproximateTimeSynchronizer`
  with `queue_size=10`, `slop=0.05` s. In simulation the stamps are exact, so an
  exact synchronizer also works; the slop only matters for recorded/replayed
  data.

## Publishing/rendering decoupling

Problem measured in the simulator backend work: with `publish_images:=true`, MuJoCo's render callback
ran on the same single-threaded executor and starved the control timer
(`/joint_states` 1.87–3.28 Hz). With images off, it already reached 20 Hz.

Design (smallest change that meets the requirements):

1. **Two timer callback groups.** The control timer is in a
   `MutuallyExclusiveCallbackGroup`; the camera timer is in a
   `ReentrantCallbackGroup`. `main()` uses `MultiThreadedExecutor(num_threads=2)`.
2. **Snapshot under a short lock.** The control callback holds a backend lock
   only for `step()` + `capture_snapshot()`. `MuJoCoBackend.capture_snapshot()`
   copies `MjData` with `mj_copyData`; the fake backend copies its observation
   and object poses. The lock is released before publishing or rendering.
3. **One render thread, asynchronous submit, fair camera pairs.**
   `RenderCoordinator` owns a single worker thread because MuJoCo's EGL context
   is thread-bound. A camera callback submits a snapshot and returns
   immediately; the worker renders and publishes. If a render is already in
   flight the submission is rejected and counted as `skipped_busy`. There is no
   general queue. `CameraPairScheduler` fixes the starvation introduced by the
   first async version: it keeps one pending snapshot, submits at most one
   camera per slot, retries the same camera when the coordinator is busy, and
   advances only after every camera in the pair has been submitted. Both
   cameras therefore share the snapshot stamp (the VLA node's 0.05 s skew
   contract), while the first camera alternates round-robin between pairs so a
   slow renderer cannot serve only overhead. Per-camera `published` and
   `skipped_busy` counters are printed at shutdown.
4. **Stamp/TF ordering.** The control tick publishes `/joint_states` and dynamic
   `/tf`, then exposes the snapshot to the camera group. A camera frame uses the
   snapshot's stamp, and the colour/depth/`CameraInfo` triplet shares it. A tf2
   lookup at that stamp finds a published sample; tf2 interpolates between
   samples and would fail on extrapolation into the future.
5. **Reset quiesce.** The reset service calls `begin_reset()`, which blocks new
   renders, invalidates older snapshot generations, and waits for the in-flight
   render. The randomization stage applies model parameters and object poses inside this same
   window, then republishes static camera TF before `end_reset()`.
6. **Optional `render_only_when_subscribed`** (default `false`) skips a camera
   whose three publishers have no subscribers and counts the skip.
7. **Counters at shutdown:** `published`, `skipped_busy`, `skipped_reset`,
   `skipped_stale`, `failed`, `skipped_unsubscribed`, plus
   `published_by_camera` and `skipped_busy_by_camera`, are printed directly
   (not via rosout, which may already be invalid on SIGINT). The async submit was added after CI showed
   that a blocking camera callback could still starve control on a smaller
   runner; it is the only path used by the ROS timer. The rate test waits for a
   live subscription and measures a 3 s window, excluding discovery startup. It
   uses `FakeBackend.render_delay_only` so the injected delay is a pure sleep,
   not a CPU-heavy raycast that would compete with the control thread. The rate
   probe runs on its own node/executor so it does not compete with the sim
   node's timers for callback threads.
8. **GIL caveat.** MuJoCo's C renderer releases the GIL, but Python callbacks and
   message construction still contend for it. This design improves control
   latency; it is not a hard real-time guarantee.

`publish_images:=false` does not create the camera timer. The control path still
captures a snapshot (cheap) so the node's structure stays identical.

## Domain randomization

### Module layout

```
src/sim2real/randomization/
  config.py      validated YAML schema, scene-derived defaults, profile loading
  sampler.py     pure (seed, episode_index) sampler and sample dataclasses
  applier.py     capability gating and APPLIED / PARTIAL / SKIPPED report
  color.py       approximate kelvin_to_rgb and the flat material pool
  __init__.py    public surface
configs/randomization/{none,light,default,heavy}.yaml
```

The package has no `rclpy` dependency. The ROS node calls it only inside the
reset-quiesce window.

### Config schema and validation

A profile is a YAML mapping with `schema_version: 1` and a top-level
`randomization` mapping. Every group has an optional `enabled` flag (default
`true`):

| group | fields |
| --- | --- |
| `object_pose` | `translation_bounds_m` (x and y ranges), `yaw_range_rad`, `min_separation_m` |
| `texture` | `mode` (`color_jitter` or `material_pool`), `rgba_range` or `pool` |
| `lighting` | `intensity_range`, `direction_jitter_rad`, `color_temperature_range_k` |
| `camera` | `translation_jitter_m` (3), `rotation_jitter_rad` (3), `apply_to` |
| `physics` | `object_mass_kg`, `friction.{sliding,torsional,rolling}`, `joint_damping_scale` |
| `distractors` | `enabled`, `count_range`, `pool` |

Validation is strict and path-qualified, for example
`randomization.physics.object_mass_kg: expected [lo,hi] with 0 < lo <= hi`.
It rejects unknown keys at every level, non-finite values, wrong types,
`lo > hi`, non-positive mass/friction/damping, object bounds outside the
`scene.yaml` workspace, unknown camera or material names, and jitter magnitudes
above the documented ceilings (`MAX_CAMERA_TRANSLATION_JITTER_M = 0.10`,
`MAX_CAMERA_ROTATION_JITTER_RAD = 0.35`,
`MAX_LIGHT_DIRECTION_JITTER_RAD = 0.50`). Colour-temperature ranges must lie in
the `kelvin_to_rgb` domain `[1000, 40000] K`. Profile names are restricted to
`[A-Za-z0-9_-]+`, so a request cannot escape the profile directory.

Object height is not sampled: it is derived as
`table_top + cube.size / 2` from `scene.yaml`. `enabled: false` (or the `none`
profile) returns a nominal sample whose poses and colours equal the scene
defaults and whose jitter/physics changes are identity.

### Determinism rules

`sample(config, episode_index)` is a **pure function**. It never reads or
writes global NumPy or Python RNG state. The base seed is `config.seed`:

```python
SeedSequence([config.seed, episode_index]).spawn(6)
# fixed order: object_pose, texture, lighting, camera, physics, distractors
```

Each group draws only from its own child stream. Disabling or adding a group
therefore never changes another group's values, and a sample does not depend on
call order or on how many samples were drawn earlier. A disabled group consumes
nothing from its stream. Tests cover same-input identity, different-seed
difference, order independence, global-RNG isolation, and stream independence
(disabling lighting leaves the object poses unchanged).

The reset service uses **`episode_index=0`**; the request `seed` overrides the
profile's default seed. A per-node counter is deliberately not used, so the same
seed and profile produce byte-identical `applied_config_json` regardless of
earlier resets. Later tasks can pass an explicit episode index to the sampler.

### Profiles

| profile | enabled | intent |
| --- | --- | --- |
| `none` | no | nominal template; all groups identity |
| `light` | yes | small pose/colour/lighting/camera/physics variation |
| `default` | yes | reset-service default; wide but bounded variation |
| `heavy` | yes | wide ranges plus a flat `material_pool` |

### Backend mapping and capability matrix

| group | fake | mujoco | isaac |
| --- | --- | --- | --- |
| object pose | **APPLIED** (stored observation) | **APPLIED** (free-joint `qpos`) | **UNVERIFIED** |
| texture / colour | **APPLIED** (flat RGBA); `material_pool` **PARTIAL** (flat approximation) | **APPLIED** (`geom_rgba` colour jitter); `material_pool` **PARTIAL** (no texture-image swap) | **UNVERIFIED** |
| lighting | **SKIPPED** (unlit) | **APPLIED** (`light_intensity`, `light_diffuse`/`light_specular`, `light_dir`/`light_dir0`) | **UNVERIFIED** |
| camera | **APPLIED** (local pose jitter) | **APPLIED** (`cam_pos`/`cam_quat` local jitter) | **UNVERIFIED** |
| physics | **SKIPPED** (kinematic) | **APPLIED** (`body_mass` + proportional `body_inertia`, `geom_friction`, `dof_damping`; `mj_setConst`) | **UNVERIFIED** |
| distractors | **SKIPPED** (no pool) | **SKIPPED** (no pooled parked bodies) | **UNVERIFIED** |

The applier gates each group on `BackendCapabilities` **before** merging the
backend result. A group is reported `APPLIED` only when the backend method
actually executed and returned `APPLIED`; a backend that returns nothing is
`SKIPPED`, and a capability gap is `PARTIAL`/`SKIPPED` with the capability
reason. `FakeBackend` records applied values in `applied_randomization` so tests
can verify them. `IsaacBackend` cannot be constructed; the applier raises a
clear refusal rather than pretending.

`material_pool` is intentionally **PARTIAL**: MuJoCo can change a geom's RGBA
at runtime but cannot swap texture images, so the applier applies a flat colour
from the fixed palette and says so. Distractors are **SKIPPED** because the
scene has no pooled parked bodies and the randomization stage does not create bodies at runtime.

### Reset integration and quiesce

`sim2real.sim.reset_handler.reset_environment` is pure and does the following:

1. validate the seed, profile, and optional object-pose override **before**
   touching the backend, so a bad request cannot half-apply a scene;
2. load the profile and build the sample for `(seed, 0)`;
3. `backend.reset(seed, config)` restores nominal state and model parameters;
4. `apply_randomization(backend, sample)` applies the sample and returns the
   report;
5. an explicit override is validated against the workspace and applied as an
   object-pose-only step (to the first configured cube, `cube_red`);
6. on any application error, reset to nominal again and report the rollback.

The node calls this only inside the existing quiesce path, now holding the
backend lock across the whole window:

```
begin_reset()  -> wait for in-flight render, generation += 1
reset state    -> nominal
apply sample   -> model parameters + object poses
publish static TF (jittered cameras)
end_reset()
```

`begin_reset()` increments a scene generation. `RenderSnapshot` carries that
generation; the coordinator rejects a snapshot from an older generation and
counts `skipped_stale`. The node also clears `_latest_snapshot` during reset, so
the first camera frame after a reset comes from the new scene. This closes the
race where a camera callback read a pre-reset snapshot just before the reset and
submitted it afterwards.

Camera jitter changes static extrinsics, so the node republishes `/tf_static`
before releasing the quiesce. It uses a plain transient-local `TFMessage`
publisher rather than `tf2_ros.StaticTransformBroadcaster`, because the latter
deduplicates by child frame ID and silently ignores a changed transform. Late
joining subscribers receive the latest transient-local message.

The response keeps the existing wire fields (`success`, `message`,
`applied_seed`, `applied_config_json`). `applied_config_json` contains the
sample, the per-group report, the profile name, and the profile config hash, and
is validated by `metadata.validate_metadata_json` under the 64 KiB cap. Unknown
profiles and invalid overrides return `success=false` with a clear message and
no scene mutation.

### Known limitations (randomization)

- Reset-scoped, not continuous; there is no per-step randomization.
- `material_pool` is PARTIAL in MuJoCo and approximated in the fake backend.
- Distractors are SKIPPED; no runtime body creation.
- Isaac randomization is UNVERIFIED and refused by the applier.
- Camera jitter is applied in the camera's MuJoCo local frame, before the
  optical conversion; fake and MuJoCo use the same convention.
- The service always uses `episode_index=0`; explicit indices are available to
  the sampler for later tasks.
- The static-TF publisher is a plain transient-local publisher, not tf2's
  static broadcaster, for the reason above.

## TF ownership and URDF

- The sim node is the single `/joint_states` owner while it runs. Never run the
  sim node and ros2_control together.
- Static TF: `world -> panda_link0` (identity), `world ->
  camera_overhead_optical_frame`, and `panda_hand ->
  camera_wrist_optical_frame`.
- Dynamic TF: `panda_link0 -> panda_link1 -> ... -> panda_link7 -> panda_hand`
  from backend forward kinematics (`tf_source=backend_fk`, the only implemented
  source).
- A URDF and `robot_state_publisher` are **optional** for TF. RViz's RobotModel
  display is the exception: it needs a URDF, which this launch file does not
  provide. The TF, Image, and Camera displays work without one.

## Scripted expert and rollout generation

### Module layout

```
src/sim2real/expert/
  config.py          strict loading of configs/expert/*.yaml
  instruction.py     template parser -> TaskSpec(object_id, zone_id)
  ik.py              DampedLeastSquaresIK and IKResult
  planner.py         CartesianInterpolationPlanner + guarded MoveItPlanner
  state_machine.py   explicit states, transition table, guards, timeouts
  perturbations.py   deterministic intentional perturbations
  rollout.py         run_episode / run_episodes and EpisodeRecord
  staging.py         atomic NPZ + JSONL staging
  conversion.py      pure EpisodeRecord -> RolloutEpisode field dict
src/sim2real/sim/kinematics.py   the single Panda FK / TCP / numeric Jacobian
```

Nothing in this package imports `rclpy`, MuJoCo, or a renderer.

### One forward-kinematics source

The sim node publishes dynamic TF from `SimBackend.link_poses()` with
`tf_source=backend_fk`. Critically, `FakeBackend`'s previous FK was an explicitly
placeholder sine/cosine approximation. The scripted expert replaces it with
`sim2real.sim.kinematics.forward_kinematics`, a pure-NumPy replication of the
pinned Menagerie MJCF body tree (`link1..link7`, `hand`). The same function
object supplies:

- `FakeBackend.link_poses()` (the TF path),
- `FakeBackend` end-effector and wrist-camera poses,
- the expert's TCP pose and finite-difference Jacobian.

A test asserts object identity, not just equal values. `MuJoCoBackend` keeps the
compiled model's own FK as ground truth. At five random configurations inside
the joint limits the measured maximum discrepancy is **3.45e-8** (position and
rotation element-wise); the test tolerance is `1e-6`. The residual comes from
the decimal quaternions in the MJCF versus exact trigonometric constants.

`tcp_pose(q)` is `hand_pose(q) @ tcp_offset` with `tcp_offset=[0,0,0.1]` from
`configs/sim/panda.yaml`. The Jacobian is central finite differences with
`step_rad=1e-6` (one-sided at a joint limit), documented in
`configs/expert/default.yaml`.

### Instruction parsing

`configs/expert/instructions.yaml` is the only source of accepted phrasings. A
template may contain `{colour}` and `{side}`; matching is case-insensitive,
collapses whitespace, and ignores trailing `.`, `!`, `?`. A match resolves to
`cube_<colour>` and `zone_<side>` and is validated against the loaded scene.
Unknown colours or zones, empty/whitespace text, and unmatched text raise
`UnparseableInstructionError`. There is intentionally **no default** colour or
zone.

### IK and planning

`IKSolver.solve(target_pose, q_init, panda)` returns
`IKResult(q, success, position_error, orientation_error, iterations)`.
`DampedLeastSquaresIK` clamps to joint limits every iteration, bounds each step
by `max_step_rad`, and stops at `max_iterations` or the position/orientation
tolerances. An unreachable target returns `success=False`; it never raises for
reachability and never loops unbounded.

`CartesianInterpolationPlanner` solves each Cartesian waypoint with IK and
time-scales each joint-space segment with a quintic (minimum-jerk) profile
`10u^3 - 15u^4 + 6u^5`. Segment duration is
`max(1.875*|dq|/v_max, sqrt(5.7735*|dq|/a_max), min_duration)` using the Panda
velocity/acceleration limits from `configs/sim/panda.yaml`. This yields zero
endpoint velocity and acceleration by construction.

`MoveItPlanner` is a **guarded, unexercised adapter**. MoveIt 2 is not installed
on this machine (`ros2 pkg list` and `/opt/ros/jazzy/share` have no MoveIt
entries). Construction raises `PlannerUnavailable`; even if MoveIt were
importable, `plan_to_pose` refuses with `PlannerUnavailable` until the adapter is
implemented and verified. No claim is made that MoveIt integration works.

### State machine

```
IDLE -> APPROACH_PREGRASP -> DESCEND -> GRASP -> LIFT -> TRANSIT
     -> PLACE_DESCEND -> RELEASE -> RETREAT -> DONE
any non-terminal -> FAILED  (guard or planner/IK failure)
any non-terminal -> TIMEOUT (per-state timeout)
```

`TRANSITIONS` is an explicit `(state, event) -> (next_state, guard_name)` table.
Illegal events raise `StateMachineError`. Guards are `pose_reached`,
`grasp_confirmed`, `gripper_open`, and `success`; a failed guard transitions to
`FAILED` with a reason. `tick(dt)` enforces per-state timeouts and transitions to
`TIMEOUT`. Every transition is logged as
`{from, to, event, reason, time_s}` and stored in the episode metadata. The
machine is pure deterministic code with no global state.

The motion phases are: pregrasp above the cube, descend to the grasp pose,
close and hold, lift, transit above the zone, descend to the place pose, open and
hold, retreat. A short settle loop holds the final joint target until the TCP
reaches the phase target (MuJoCo position actuators need a few control ticks);
the fake backend settles on the first hold.

### Success definition

An episode succeeds only when the target cube is within the zone radius in xy
(+`zone_radius_tolerance_m`), at rest at table height (`table_top + cube_size/2`
within tolerance), the gripper is open, and the cube position is stable for
`stable_steps` (range <= `stability_tolerance_m`). All thresholds live in
`configs/expert/default.yaml`.

### Intentional perturbations

`configs/expert/perturbations.yaml` defines:

| name | effect | expected quality |
| --- | --- | --- |
| `jitter` | deterministic high-frequency sinusoid on joint targets | degraded |
| `hesitation` | deterministic repeated targets (pauses) after motion phases | degraded |
| `detour` | extra offset waypoint during transit | degraded |
| `overspeed` | shorter quintic durations (`time_scale`) | degraded |
| `bad_grasp` | grasp target offset beyond the grasp radius + early open during lift | failure |
| `low_sweep` | low transit clearance toward the table | degraded |

`expected_quality` is diagnostic only; the recorded outcome is measured. Selection
is a pure function of `(seed, episode_index, perturbed_fraction)` using
`SeedSequence`. `perturbed_fraction` is a node/CLI parameter; `include_perturbed:
false` forces 0.

### FakeBackend grasp heuristic (test double, not physics)

When the gripper command is below `0.01` and the TCP is within `0.05 m` of a
cube, that cube is attached at its current relative transform and follows the
TCP. Opening the gripper above `0.02` releases it at table height. A TCP below
the table top by more than `0.005 m` is reported as a table contact. These
thresholds are fixed and documented; this model exists so the full pipeline is
CPU-testable, and it must not be read as contact dynamics.

### Rollout runner

`run_episode(backend, task, seed, ...) -> EpisodeRecord`:

1. derives a per-episode randomization seed from `(run seed, episode index)` with
   `SeedSequence([seed, episode_index, 0x52414E44])` (it does **not** rely on the
   reset service's `episode_index=0`);
2. resets through `sim2real.sim.reset_handler.reset_environment` with the chosen
   profile, so the randomization stage's capability gating still governs;
3. records the post-reset observation, plans and executes each phase, and
   records every control step;
4. catches backend/runner exceptions and records `ABORTED`; planner/IK failure
   records `FAILURE`; per-state and `max_steps` overflow record `TIMEOUT`.

Unsuccessful, timed-out, and aborted episodes are always recorded, never
dropped. `run_episodes` continues with the next seed. The runner creates no
`RenderCoordinator`; nothing renders, so no reset/render overlap is possible
in-process. The ROS node is responsible for not running rendering concurrently
with its (optional) MuJoCo batch.

`EpisodeRecord` carries the task ids, seed, backend, per-step joint
positions/velocities, EE pose, action (7 joint targets + gripper), per-step
`unintended_collision` derived from `backend.collision_report()`,
state-transition log, perturbation name, outcome, failure reason, and the full
randomization report. MuJoCo contact details involving the target cube and a
finger are treated as the intended grasp; any other reported contact is
`unintended_collision=true`. The filtering stage will refine contact metrics.

### Atomic staging and conversion

`StagingBuffer` writes `episode_<id>.npz` (arrays) and `episode_<id>.json`
(metadata) to temporary files in the run directory, fsyncs, then `os.replace`s
them into place, and appends `{episode_id, seed, outcome, path, sha256,
written_at}` to `manifest.jsonl`. A crash before the rename leaves no final file.
Duplicate episode ids are rejected unless `overwrite=True`; overwrite keeps one
manifest row. Readers verify sha256, log and skip corrupt/incomplete entries, and
never abort a batch. Images are off by default. See `docs/DATASETS.md` for the
layout, size estimates, and limitations.

`episode_to_rollout_fields` is a pure conversion to the `RolloutEpisode` field
set. It rejects empty episodes, non-monotonic step stamps, invalid outcomes, and
metadata whose `num_steps` disagrees with the step list; `metadata_json` is
validated against the 64 KiB/NaN-rejecting metadata contract. Images are never
embedded.

### ROS adapter

`expert_collector_node` runs the chosen backend **in-process**. Rationale: the
expert executes at the control rate, and a ROS round-trip per step would add
scheduler latency and make trajectories depend on the executor rather than the
seed. The node is not a simulator and does **not** publish `/joint_states`;
`sim_node` remains the only `/joint_states` publisher when it runs.

It serves `/sim2real/generate_rollouts`, validates `num_rollouts` and
`sampling_mode`, runs the batch on a worker thread while the executor keeps
spinning, stages each episode, and publishes each completed `RolloutEpisode` on
`/sim2real/staging_episode` (reliable, transient-local, depth 10). A second
concurrent call is rejected rather than queued. `result_metadata_json` contains
`run_id`, seeds, requested/generated/failed counts, per-outcome counts, perturbed
count, profile, fraction, and the staging path. `FAILURE_TARGETED` loads a
hash-valid failure distribution, samples feature vectors from the seeded mixture,
maps each to a full valid `RandomizationSample`, and runs the expert with that
sample applied directly; staged episode metadata carries the distribution id and
every seed is inside 30000-30999.

## Safety watchdog and mock control

### Module layout

```
src/sim2real/safety/
  config.py      strict YAML + Panda limits, margin-shrunk effective bounds
  types.py       RawChunk, SafetyCommand, ChunkDecision, LimitRatios, reasons
  limits.py      position/velocity/acceleration/jerk finite differences
  workspace.py   TCP workspace bounds via sim.kinematics
  obstacle.py    ObstacleQuery + MapStatus gating
  smoothing.py   EMA initialised from the measured state
  retime.py      stale policy and the zero-stamp/(j+1)*dt convention
  gate.py        STARTING/OK/UNSAFE/ESTOP, counters, no latch on rejected chunks
  validator.py   end-to-end final-trajectory validation
configs/safety/default.yaml
ros2_ws/src/sim2real_control/
  safety_watchdog_node.py
  single_owner.py
  launch/{safety,control_mock}.launch.py
  urdf/panda_mock.urdf
  config/ros2_control.yaml
```

The core is ROS-free. The node converts messages, owns the map worker thread,
services, timers, status/diagnostics, and the hold command. The controller
trajectory publisher is the safety node only.

### Validation order

1. joint names/order, finite values, point count, increasing times, future stamp;
2. finger clip and counter;
3. stale policy (`reject` or `retime_if_continuous`);
4. EMA from the measured state;
5. continuity gate;
6. TCP workspace + obstacle distance;
7. position/velocity/acceleration/jerk on the **final** trajectory, with the
   measured state prepended at `t=0`.

The node never forwards raw input. A rejected chunk does not latch; a watchdog
failure enters `UNSAFE` and publishes one hold built from the current measured
state; `ESTOP` latches until `/estop_reset` succeeds after the hold time.

### Command time convention

The safety node emits `header.stamp = 0` and point `j` at
`(j+1)*command_period_s` from "now". The Jazzy controller documentation says a
zero stamp means start now (fetched 2026-11-17,
<https://control.ros.org/jazzy/doc/ros2_controllers/joint_trajectory_controller/doc/trajectory.html>).
This differs from the raw chunk's `k*dt` from the observation stamp because
inference latency makes part of the raw schedule past. The raw convention is
unchanged.

### Map ingestion

`/workspace/pointcloud` is frame `world`, which is the configured safety frame;
no tf2 lookup is used. A different frame is rejected with
`TRANSFORM_UNAVAILABLE`. A worker thread converts at most
`pointcloud_max_points`/`pointcloud_max_bytes`, builds an `ObstacleQuery` on a
grid expanded by one cell so float32 boundary points (the table top) are
indexed, and publishes no map if the cloud is malformed. Only the TCP point is
checked: no whole-arm, swept-volume, or self-collision check. The table and
manipulated object are in the map; the measured expert false-positive result is
in `docs/SAFETY.md`.

`obstacle_mode` is `strict` (default) or `masked`. Strict keeps the 2 cm grid-EDT distance. Masked is an opt-in accuracy mode: it computes the
exact distance to the surface points, ignores points within
`table_mask_band_m` of `table_surface_z_m`, and ignores points of the
commanded target object inside `target_allowance_radius_m` of its centre. The
target object comes from `/task_instruction` parsed against
`configs/sim/scene.yaml`; without a resolvable target, masked does exact
distance + table masking only. The 1 cm threshold is unchanged; default stays
strict until the user approves otherwise.

### Mock control stack

`control_mock.launch.py` starts `controller_manager`, `robot_state_publisher`,
the `joint_state_broadcaster` and `joint_trajectory_controller` spawners, and
the safety node. The URDF is a plain kinematic mock (no meshes/xacro), clearly
labelled not the official Franka description.
`mock_components/GenericSystem` is documented to mirror commands to states with
optional Euler/finite-difference dynamics; this launch leaves
`calculate_dynamics=false`. It does not model dynamics, latency, torque,
velocity enforcement, or collisions. On a real Franka the gripper is a separate
action server, so the real path must split the 8th value off (documented, not
implemented).

### Single-owner rule

`sim_launch.py` refuses `start_ros2_control:=true`; `control_mock.launch.py`
refuses `start_sim:=true`. The pure `check_single_owner` helper is tested. This
is a launch-time guard, not a runtime arbitration mechanism: an operator can
still start two processes manually, which remains a configuration error.

## Closed-loop evaluation

### Module layout

```
src/sim2real/evaluation/
  config.py            validated config, guards, seed ranges
  policy_interface.py  Policy protocol, zero/random/scripted/noisy/checkpoint
  episode_runner.py    closed loop, terminations, run_eval, run_paired_eval
  records.py           EvalEpisodeRecord, EvalRun, Wilson, aggregates
  failure_analysis.py  feature space, GMM/KDE/neighbour, artifact, sampler
  flywheel.py          guards + append-only ledger
  targeted.py          FAILURE_TARGETED generation library
  policy_protocol.py   length-prefixed JSON + raw-array frames (no pickle)
src/sim2real/randomization/features.py
configs/evaluation/default.yaml
```

The package is ROS-free and torch-free. `run_eval.py`, the ROS node, and the
collector call the same functions.

### Timing contract

The dataset is **10 Hz** (decimation 2 of the 20 Hz control loop). One policy
action is held for `control_rate_hz * policy_step_period_s = 2` backend control
steps. A chunk is re-planned every `eval.n_action_steps` policy steps; the
default is **10** (1.0 s), deliberately not the training value 50 (5.0 s, longer
than an episode). Fake/noisy policies were compared at 5/10/25 and the measured
numbers are in `docs/EVALUATION.md`. Real-model sweeps were not run.

### Terminations and records

Every episode ends as one of `SUCCESS`, `TIMEOUT`, `COLLISION`,
`LIMIT_VIOLATION`, `POLICY_ERROR`, `BACKEND_ERROR`, or `PHYSICS_INSTABILITY`.
A raising, NaN, or wrong-shape policy is a `POLICY_ERROR`; the batch continues.
Success uses the **same** definition and thresholds as the expert runner
(`_success_check`), so the paired comparison is meaningful. `collision_count` is
a run count, not a safety signal.

`EvalEpisodeRecord` (`schema_version: 1`) stores the seed, profile, full
flattened randomization sample, initial object pose, friction/mass/lighting/
camera values, task instruction, success, `task_completion` in [0,1], collision
count, termination reason, the filtering trajectory metrics (DEGENERATE handled), the
terminal state and last policy info, policy/checkpoint/config/git provenance,
`n_action_steps`, the renderer, and every control step. `EvalRun` stores the
seed list derived with `SeedSequence`, the policy info, and aggregates with a
Wilson 95% interval, termination counts, and mean completion.

### Paired reference

The MuJoCo expert fails a large fraction of clean episodes. `run_paired_eval`
evaluates the **same seeds** with `ScriptedExpertPolicy` and the candidate, and
reports expert success, policy success, policy success on expert-success seeds,
and policy-only failures. A policy trained on filtered demonstrations is not
expected to beat the expert.

### Failure analysis

The feature space is `object_x, object_y, object_yaw, friction_sliding,
object_mass, light_intensity, color_temperature, camera_jitter_norm`, normalised
to [0,1] from the profile bounds. `from_feature_vector` rebuilds a complete
sample: groups outside the space come from the normal seeded sampler, and
out-of-range inputs or a too-close target cube are clipped/repaired and
**reported**, never silently accepted.

`failure_definition` defaults to `policy_only` (expert succeeded, policy failed).
`any_failure` would also target regions where the expert fails, producing
demonstrations the filter rejects. `policy_only` without paired data is refused.

Fitting chain: at least `min_failures_gmm` (30) uses a Gaussian mixture with BIC
selection over `max_components`, a `reg_covar` floor, and a fixed seed; at least
`min_failures_kde` (10) uses a Gaussian KDE with a bandwidth floor; 1-9 uses a
bounded neighbour perturbation; zero failures is `NO_TARGETING` and no
generation. NaN/wrong-dimension rows are rejected with a report; duplicates are
collapsed and the covariance fallback is recorded. The sampler is a mixture of
`targeted_fraction` (0.7) model draws and uniform exploration, rejection-sampled
with a clip fallback that is counted. The JSON artifact carries the type,
parameters, counts, feature names/bounds, seed, source run, failure definition,
config hash, and a content hash; the collector refuses a missing, malformed, or
hash-mismatched reference.

### Flywheel guards and ledger

`data/flywheel/ledger.jsonl` is append-only. Each cycle links `cycle_id`,
`parent_cycle_id`, config hash, source dataset versions, episode ids/hash,
checkpoint hash, eval run id, failure distribution id, rollouts
requested/generated, decision, reason, and the measured success rates. Guards:
`max_cycles`, `max_total_rollouts`, `max_rollouts_per_request`,
`min_failures_to_trigger`, `min_success_improvement`,
`max_consecutive_no_improvement`, `cooldown_s`, a `STOP` file kill switch, and
refusing the same `eval_run_id` twice. Decisions are
`REQUEST_TARGETED_GENERATION`, `REQUEST_RETRAIN` (reserved; the evaluation stage never trains),
or `STOP`. Corrupt/partial lines are reported and skipped.

### Policy server (T4)

The real model needs torch (`.venv-ml`), while the simulator needs
mujoco/scipy (core `.venv`). `scripts/policy_server.py` runs in `.venv-ml` and
serves the checkpoint over stdin/stdout using 4-byte length-prefixed JSON
headers plus raw array blobs (images, action chunk). There is no pickle. The
core `CheckpointPolicy` spawns it, handshakes on protocol version, checkpoint
hash, chunk size, fps, cameras, state/action dimensions, and refuses a mismatch.
LeRobot's preprocessor/postprocessor run inside the server so nothing is
normalised twice. A fake-model mode is tested without torch. Real-checkpoint
latency was not measured because the bounded real evaluation was not run.

### Rendering

Evaluation records the renderer string (`fake-analytic` for the fake backend;
`llvmpipe` for MuJoCo by default). The opt-in D3D12 path is recorded as
`d3d12...-OPT_IN` and is never selected silently. Images are rendered only when
the policy needs them, with the same cameras and 256x256 settings as the
training dataset.

## Trajectory filtering and curated datasets

### Module layout

```
src/sim2real/filtering/
  config.py       strict YAML schema; limits read from configs/sim/panda.yaml
  validation.py   never-raising validation -> structured issues
  metrics.py      dimensionless jerk, SPARC, path, margins, collision runs
  decision.py     hard gates + soft thresholds + deterministic score
  conversion.py   pure wire-fields -> EpisodeRecord
  pipeline.py     per-run duplicate tracking
  synthetic.py    analytic episode factory for tests/diagnostics
src/sim2real/data/
  dataset_writer.py  atomic versioned curated_v1 writer
  rejection_log.py   rejections.jsonl + diagnostic reference
```

The core package stays ROS-free: the node converts messages to plain fields and
calls the same functions the CLI uses.

### Validation and decisions

Validation checks shape consistency (7 joints, 8 actions, 4x4 EE pose, scalar
gripper), finiteness, strictly increasing timestamps, dt jitter, minimum steps,
required fields, and duplicate episode ids. Malformed input returns
`INVALID`/`MALFORMED_EPISODE` (or a more specific code) and never raises.

Metrics and decisions read only recorded state. Perturbation labels are
diagnostic: a test changes `is_perturbed`, `perturbation_name`, and
`expected_quality` and asserts an identical score, decision, and reason order.

`DEGENERATE_TRAJECTORY` covers zero/near-zero path, non-positive duration, and
all-zero speed. The engine emits structured reasons
`{code, metric, value, threshold}` in a fixed order. Threshold provenance,
seeds, quantile tables, and hold-out acceptance are in `docs/FILTER_METRICS.md`.

### Curated output and rejection log

`curated_v1` is LeRobot-*style* (columns, episode/task metadata) but is **not
validated against the LeRobot loader** until the dataset-export stage. The writer is atomic:
`curated/<name>/.partial-*` is renamed only after every file is written; an
existing version is never overwritten; each write creates a new minor version
containing the prior accepted episodes plus the new ones. Episode indices are
contiguous and duplicates are refused.

Staging has no images by default, so `meta/info.json` records `images: none` and
`dataset_card.md` states prominently that the dataset cannot train a VLA until
RGB-D frames are rendered. If staging ever supplies image references, they are
recorded by relative path and SHA-256, never copied.

The rejection log lives under `data/rejected/<run_id>/` with one JSON object per
rejected/invalid episode plus a diagnostic episode reference. Staging, curated,
and rejected areas are disjoint by construction and by test.

### ROS adapter

`trajectory_filter_node` subscribes to `/sim2real/staging_episode`, publishes
`FilterMetrics` for every episode and the original `RolloutEpisode` for accepted
episodes, and buffers accepted records until `/sim2real/finalize_dataset`
(`std_srvs/Trigger`) or shutdown writes a curated version. A malformed message
produces an `INVALID` metrics message; it never crashes the node. Filter topics
use reliable keep-last depth 50 so a burst is not dropped.

`TrajectoryStep` gained two measured-state fields in the filtering stage:
`float64 gripper_position` and `bool unintended_collision`, both required by the
filter. The collector populates them; this is an interface change (see the
changelog).

### scipy and pyarrow under `.venv-ros`

`.venv-ros` uses system NumPy 1.26.4. Reproduced in a scratch
system-site-packages venv under the sourced ROS environment:

- `scipy==1.18.1` (the version `uv` resolves for the core dev group) **fails**:
  it warns that NumPy >= 2.0 is required and then raises
  `AttributeError: module 'numpy' has no attribute 'long'`.
- `pyarrow==26.0.0` **fails**: `ImportError: pyarrow requires NumPy 2.0 or newer`.
- `scipy==1.16.3` and `pyarrow==21.0.0` import and round-trip a small Parquet
  file under NumPy 1.26.4. Both are pinned in the dev group and installed into
  `.venv-ros` with `--no-deps`. `scripts/setup_envs.sh` reproduces it and a text
  test asserts the lines.

### Filtering stage runtime (2026-11-01, 8 vCPU / 9.7 GiB WSL2)

| measurement | result |
| --- | --- |
| Core suite | **257 passed, 0 failed, 6 skipped, 0 errors** |
| ROS suite (`.venv-ros`) | **268 passed, 0 failed, 0 skipped** |
| `colcon test-result --verbose` | **7 tests, 0 errors, 0 failures** |
| Analytic minimum-jerk J_d at 20 Hz | **721.1 (T=4 s)**, 724.5 (T=2 s), 738.0 (T=1 s) vs analytic 720 |
| Fake hold-out, 60 episodes | clean **31/33** accepted, bad_grasp **0/3**, jitter **0/2** |
| MuJoCo hold-out, 60 episodes | clean-success **9/11** accepted, bad_grasp **0/3**, jitter **0/2** |
| MuJoCo clean census, seeds 3000-3039 | **22 success / 18 failure** |
| Keyframe replay | **24 PNGs**, max joint replay error **0.0 rad** |

### Known limitations (filtering)

- **`unintended_collision` over-reports intended grasps (pre-existing expert
  bug).** The helper skips intended finger↔cube contacts inside the loop but
  returns `count > 0` afterwards, so any contact sets the flag. Clean successful
  MuJoCo episodes show 1-3 collision runs. Expert code was not changed; the
  MuJoCo filter config uses `max_collisions: 3` and the collision gate is not a
  physical collision test until the flag is fixed.
- **Derivatives at 20 Hz are noise-sensitive.** Savitzky-Golay window 9
  suppresses 1 mm noise by about half versus window 5 but does not remove it.
- **J_d depends on dwell time** (`T^5`); thresholds are empirical and
  per-backend.
- **Fake velocities are zero**, so fake velocity margins are always 1.0.
- **Accepted MuJoCo data skews toward easy object poses**: the expert succeeds
  22/40 on clean seeds, so filtering cannot recover the failures.
- **LeRobot-style, unvalidated loader** and **no images**; both are dataset-export
  prerequisites before VLA training.
- **Small threshold samples** (40-67 clean tuning episodes per backend); counts
  are reported with percentages.

## RGB-D workspace mapping

### Module layout

```
src/sim2real/mapping/
  config.py          strict YAML schema; workspace bounds from scene.yaml
  tsdf_fusion.py     TSDFMap: integrate / extract_point_cloud / extract_mesh / reset
  self_filter.py     coarse link-sphere robot self-filter
  transforms.py      TransformProvider protocol, StaticTransformProvider, change detection
  obstacle_query.py  ObstacleQuery + MapStatus (3-D EDT)
  mapper.py          WorkspaceMapper: TF lookups, counters, scene-change reset, status
src/sim2real/ros_utils/pointcloud.py  PointCloud2 + Marker field builders
configs/mapping/default.yaml
```

The core package stays ROS-free. The node converts messages to NumPy and calls
the same functions the tests call.

### Pipeline

1. For each camera, `message_filters.ApproximateTimeSynchronizer` (queue 10,
   slop `sync_slop_s`) matches color, depth, and `CameraInfo`. **No
   cross-camera synchronization is required**: each frame is integrated with its
   own TF lookup at its own image stamp.
2. The camera pose is looked up as `world <- camera_optical_frame` at the image
   stamp with a bounded tf2 timeout. A missing or extrapolated transform skips
   the frame, increments `skipped_no_tf`, and logs at most every 5 s. It never
   raises out of the callback.
3. Depth is sanitized: `NaN`, `inf`, `<= 0`, and values outside
   `[depth_min_m, depth_trunc_m]` become 0. Valid pixels are back-projected with
   the message intrinsics and `T_world_camera`; pixels whose world point is
   outside `workspace_bounds` are zeroed **before** integration.
4. The clean frame is fused into one workspace-bounded TSDF volume. Both cameras
   write to the same volume.
5. At `publish_rate_hz` the surface is extracted, the robot self-filter is
   applied, and `/workspace/pointcloud` (xyz+rgb, frame `world`) and
   `/workspace/tsdf_mesh` (`TRIANGLE_LIST`, frame `world`) are published.
6. `/workspace/reset_map` (std_srvs/Trigger) clears the volume and coverage.

### Extrinsic convention

Open3D's `integrate` takes the **extrinsic** matrix, which is camera-from-world:
`extrinsic = inverse(T_world_camera)`. `TSDFMap.integrate` receives
`T_world_camera` (camera pose in world) and computes the inverse explicitly.
`test_two_view_consistency_catches_inverted_extrinsic` fails if the inverse is
forgotten, and a translated-camera test pins the convention.

### Open3D and NumPy decision (evidence)

- `open3d-cpu==0.20.0` is the CPU-only wheel: **105 MB** (the CUDA wheel is
  400.8 MB) and `manylinux_2_35` x86_64 for CPython 3.12. It declares
  `numpy>=1.18.0`.
- It imports and runs **headlessly with no display** under the sourced ROS
  environment with system NumPy **1.26.4**; a synthetic frame integrated and
  extracted a point cloud and mesh. Open3D's top-level import needs `plotly`
  and `dash` (installed without NumPy).
- The newest Open3D is **not** a NumPy 2-only package, so no ABI conflict was
  found. `uv pip list` shows NumPy 2.5.4 in `.venv` and 1.26.4 in `.venv-ros`.
- **Open3D 0.20.0's legacy `ScalableTSDFVolume` is broken for metric float32
  depth.** Its activation step calls
  `CreateFromDepthImage(image.depth_, ..., 1000.0, 1000.0, stride)` on a depth
  image that `RGBDImage.create_from_color_and_depth` has already converted to
  metres; the integrator then uses the true metric depth. Volume units are
  activated at 1/1000 of the correct position, so the extracted cloud and mesh
  are empty. This reproduces with Open3D's own `SampleRedwoodRGBDImages` and is
  upstream issue <https://github.com/isl-org/Open3D/issues/7592> (open PR
  #7594). Open3D 0.19.0 is unaffected, but its eager `open3d.ml` import needs a
  large ML dependency set under Python 3.12.
- **Workaround:** use `UniformTSDFVolume` over the bounded workspace. Its
  metric-depth path is correct, and the workspace is small (a 0.6 m cube at
  1 cm is 216k voxels). This is a documented deviation from the mapping stage request
  to use `ScalableTSDFVolume`; it is not a claim that the scalable volume works.
- `tsdf_fusion.py` contains no double-scaling and no per-point Python loop.
  `cv_bridge` and `sensor_msgs_py.point_cloud2` are not used; PointCloud2 is
  built from a structured NumPy array.

### No free-space carving and ghosts

The TSDF only updates voxels within `sdf_trunc_m` of a measured surface. It is
a surface map, **not** an occupancy/free-space map. Consequences:

- Empty space is not carved; the query does not know that a region was observed
  empty.
- A moved object leaves a ghost until the map is reset.
- Unknown space is represented only through `MapStatus`. `valid=False` must be
  treated as **unsafe** by the safety watchdog; "no obstacle found" is never a safe result.
- OctoMap is **not** part of the mapping stage and remains deferred.

### Scene-change reset policy

`/sim2real/reset_env` moves objects and may jitter camera extrinsics. The mapper
subscribes to `/tf_static` directly (not the tf2 static buffer, which keeps only
the latest static transform per frame pair) and compares the camera static
transforms with the previous observation. A change beyond
`static_tf_translation_epsilon_m` (5 mm) or `static_tf_rotation_epsilon_rad`
(0.01 rad) resets the volume, increments `resets_static_tf`, and logs. The first
observation never resets. A change at or below the epsilon is ignored.

A reset **without** camera jitter does not change `/tf_static`, so the pipeline orchestrator must call `/workspace/reset_map` after `/sim2real/reset_env` as
well. At `max_integrations_before_reset` the volume is also retired to bound
map age; the next frames refill it.

### Consumers and unknown space

The safety node is a separate process: it rebuilds an `ObstacleQuery` from
`/workspace/pointcloud` (surface points after the robot self-filter) rather than
sharing memory with the mapper. `ObstacleQuery.distance` is a vectorized 3-D
Euclidean distance transform lookup, clamped by `max_query_distance_m`; points
outside the grid return the clamp and are flagged by `outside_workspace`.
`is_occupied` reports occupied cells. `MapStatus` carries `valid`, `age_s`,
`num_integrations`, `coverage_ratio`, and reasons (`NO_DATA`, `STALE`,
`LOW_COVERAGE`, `TF_FAILURES`). `NO_DATA`, `STALE`, and `LOW_COVERAGE` are
blocking: the map is invalid. `TF_FAILURES` is a warning; a map can still be
valid if coverage and age are acceptable, but the safety layer should surface it.
The mapper's default `map_stale_after_s` is 5 s, `min_coverage_ratio` is 0.25,
and the memory budget is 256 MB (the default estimate is a few MB).

### Robot self-filter

One sphere per link frame (`panda_link0` ... `panda_hand`), positions from TF.
Points inside a sphere are removed before publication and before the safety
query. This is a coarse approximation: a grasped object near the hand is removed
with the hand, geometry between link frames is not covered, and a large radius
erases nearby scene points. It is not a collision model.

### Known limitations (mapping)

- The map is a surface map; there is no free-space carving, no raycasting, and
  no OctoMap.
- Moved objects leave ghosts until a reset; a scene change without camera
  jitter needs an explicit `/workspace/reset_map`.
- The self-filter is a coarse sphere approximation.
- Open3D 0.20.0's `ScalableTSDFVolume` is not used because it is broken
  upstream (#7592); the bounded `UniformTSDFVolume` is the working path.
- **RViz and MuJoCo must not initialize GL in parallel on WSLg, and the full
  RViz config's Camera/Image displays are unstable under MuJoCo.** The mapper
  uses `rviz/mapper.rviz` (Grid, TF, PointCloud2, Marker only) and starts RViz
  8 s after the simulator; that survived a 165 s MuJoCo run with no X11 error.
  The full `sim2real.rviz` config (four Camera/Image displays) crashed WSLg at
  0.7-150 s under MuJoCo. For the two-terminal workflow, start the sim with
  `use_rviz:=false` and run RViz with the lean mapper config. The fake backend
  is unaffected.
- `open3d-cpu` adds about 105 MB plus plotly/dash to the environments; CI
  installs it through the core dev group.
- Coverage is an xy-column proxy, not a metric of surface completeness.



## Contact classification, expert guard, and replay

### Contact classification

The pinned Menagerie MJCF has named scene geoms (`table`, `cube_*_geom`,
`zone_*`) and unnamed robot collision geoms; the backend names the latter
`<body>/geom<id>`. Visual geoms use `contype=0/conaffinity=0`, and the zones are
non-colliding. `configs/sim/collision.yaml` groups arm links, hand, fingers,
cubes, table, and zones. `classify_contacts` applies these rules:

- **Allowed:** finger<->the current target cube; cube<->table; cube<->zone.
- **Unintended:** any other contact involving a robot geom (arm/hand vs
  table/cube/anything, finger vs table, finger vs a non-target cube), and
  cube<->cube (target vs non-target or two non-target cubes).
- **Robot self-contacts:** reported as `self` in details and not counted; the
  clean seeds 4000-4005 showed none, so the exclusion is not hiding observed
  collisions.
- **Unknown geom names:** reported and flagged conservatively.
- **Penetration only:** a contact counts only when `contact.dist < 0`; a
  zero/positive distance is reported as `touch` and not counted. A finger-target
  grasp at exactly 0 still confirms the grasp through the detail string.

The evidence (clean seeds 4000-4039, baseline expert, new classifier): 26/40
successful; successful clean episodes had 0.577 flagged steps on average (max 19)
and 0.308 collision runs (max 1). Categories were cube-cube 46, cube-hand 25,
table-finger 11, and finger/non-target-cube 15. The six perturbations on seeds
4100-4129 and their flag/run means are in the local, untracked status notes. The old
"any contact" bug is gone; the remaining flags are real classified contacts, not
the intended grasp.

### Runner physics guard

`_EpisodeRunner._check_physics` aborts with `OUTCOME_ABORTED` and
`PHYSICS_INSTABILITY` when a joint/velocity state is non-finite, MuJoCo `qacc`
exceeds 10,000 rad/s^2, or any tracked object leaves the scene workspace plus
0.25 m. It is tested with a fake backend that teleports a cube. It did not fire
in the 60 confirmation episodes.

### Expert reliability attempt

The baseline was 26/40 clean (Wilson [0.495, 0.779]). A pre-release 10-step
settle and a wait-until-open release loop (up to 40 steps) raised it to 28/40
and fixed the two "gripper did not release" failures. Full grasp-offset
compensation and both xy-only signs were tried and reverted (17/40, 25/40,
26/40). The one-time confirmation on seeds 4040-4099 was 36/60 (Wilson
[0.474, 0.714]); failed cube x mean 0.4356 vs success 0.4308. The improvement is
small and not material; off-zone placement and cube instability remain.

### Filter thresholds

Re-derived from 100 MuJoCo tuning episodes (seeds 1000-1099, 40% perturbed;
clean-success n=47): jerk p95 x 1.2 = **8,637,545.0**, SPARC p5 - 0.3 =
**-4.53250**, path p95 x 1.2 = **1.31059**. Collision runs 0:3, 1:30, 2:12, 3:2;
p95=2, so `max_collisions = ceil(2 x 1.2) = 3`. The fresh hold-out seeds
6000-6059 accepted 24/25 clean-success MuJoCo episodes (1 false reject) and
31/38 fake clean-success episodes (7 false rejects; fake thresholds were not
re-derived). Details and per-perturbation counts are in `docs/FILTER_METRICS.md`.

### Replay rendering

`scripts/render_replay.py` rebuilds the scene through the same reset path, steps
the recorded actions, and writes PNGs at a chosen decimation under
`<run>/images/<episode_id>/`. It reuses the `debug_keyframes.py` PNG format
(now `sim2real.expert.images.write_png`), never overwrites, and records
`path`+`sha256` in the sidecar and manifest. The script refuses an estimate above
1 GiB or 10 minutes without `--i-approved`. Measured costs and the determinism
contract are in `docs/IMAGE_REPLAY.md`; curated-dataset integration belongs to dataset export.

### Limits verification

The official Franka FER table
(<https://frankarobotics.github.io/docs/robot_specifications.html>) matches
`configs/sim/panda.yaml` exactly for position, velocity, and acceleration.
Jerk and effort limits are absent from the YAML; the table and recommendation
are in `docs/SAFETY.md`. No YAML or limit code was changed.

## Dataset builder and LeRobot export

### Two layers

```
src/sim2real/dataset_builder/
  schema.py, embodiments.py, stats.py, split.py, mixing.py, validation.py
  adapters/curated_v1.py, adapters/rlds_bridge.py
  lerobot_writer.py
configs/dataset/{default,embodiments}.yaml
configs/dataset/mixtures/example.yaml
scripts/{build_lerobot_dataset,compute_stats,preview_mixture,convert_bridge_subset}.py
```

The first layer is NumPy-only and imports no torch, LeRobot, ROS, or renderer.
It owns the unified episode schema, embodiment declarations, curated/RLDS
adapters, statistics, splitting, mixing, and validation. The second layer,
`lerobot_writer.py`, is a thin adapter around the **official**
`LeRobotDataset.create` / `add_frame` / `save_episode` / `finalize` API. It is
the only module that imports LeRobot/torch and is covered by the `ml` marker.

`.venv-ml` is an opt-in, CPU-only environment created by
`scripts/setup_envs.sh --with-ml`; it is never created by CI and never imports
ROS. The current verified pin is LeRobot 0.6.1 with format v3.0, torch
2.11.0+cpu, and `av`/`torchcodec` for the dataset extra. Image mode
(`use_videos=False`) was exercised; the video/MP4 path was not.

### Unified episodes and alignment

`UnifiedEpisode` carries `observation.state`, `action`, semantic camera images,
timestamps, task, embodiment id, source, fps, original episode id, and license.
Panda state is 7 joint angles plus the measured finger opening in metres.
`joint_position` actions are 8 absolute targets (7 joints + gripper in metres).
The derived `ee_delta` is 7: world-axis translation delta, rotation vector of
`R[t+1] R[t]^T`, and a normalized gripper in `0..1`; the last step is zero.

Default **decimation is 2**: state, action, and images are selected at the same
20 Hz source steps and stored at 10 Hz. fps is always derived, never hardcoded.
The consequence for the training pipeline was recorded in the decision log: a 50-step chunk at
10 Hz spans 5 s, longer than a typical episode, so padding/masking is required.
The training pipeline kept chunk 50 and masks the tail (Decision B).

### Images and replay

Curated `curated_v1` rows do not contain images. The adapter maps each curated
episode back to its staging sidecar, verifies every replay PNG's SHA-256, and
selects the same decimated steps. Replay uses the existing
`scripts/render_replay.py` path and `sim2real.expert.images.write_png` format.
The replay script now persists its renderer label and maximum joint/object
errors. The builder refuses mixed renderers, missing images (unless
`allow_imageless`), digest mismatches, and episodes above the configured replay
error tolerance. Depth stays off; no second renderer or image format exists.

### Statistics, split, and mixture

`stats.py` streams mean/std with a Chan/Welford merge and computes exact
quantiles for small data or reservoir quantiles for large data. It emits the
LeRobot-compatible `mean/std/min/max/count/q01/q10/q50/q90/q99` layout and
floors constant-dimension std at `1e-8`. LeRobot's `meta/stats.json` is
authoritative for training; our exact quantiles differ from LeRobot's
per-episode histogram aggregation by up to 0.064 on the two-episode demo.

`split.py` assigns episodes per source by a stable hash; train/val are disjoint
and the split manifest is stored beside the LeRobot metadata. `mixing.py`
requires an explicit manifest and returns `(source_id, episode_index,
frame_index)` references. It never concatenates incompatible action columns;
Bridge and Panda may be mixed only through the manifest and only as an auxiliary
source. The sampler is deterministic and can save/restore its RNG state,
position, counts, and seen set.

### Runtime evidence

The dataset-export stage generated 200 MuJoCo episodes (seeds 10000-10199), accepted 123 (114 of
117 clean successes), replayed the first two accepted episodes at decimation 2
(184 PNGs, 0.034 GiB, 0.0 replay error), and built
`data/lerobot/train_v1_imagedemo`: 2 episodes, 92 frames, 10 fps, 4.7 MiB. The
Bridge fixture produced 3 episodes/12 frames at 5 fps. Details and primary
source URLs are in `docs/DATASETS.md`.

## Offline VLA fine-tuning

### Module layout and boundary

```
src/sim2real/training/
  config.py         strict YAML schema + key-path validation; horizon seconds
  lora.py           resolve patterns against observed module names; fraction
  actions.py        chunk encode/decode, dimension padding, is_pad, seconds
  normalization.py  mean_std/quantile for the fake path and tests
  adapters.py       PolicyAdapter, FakePolicyAdapter, SmolVLAAdapter (lazy),
                    OpenVLAAdapter (refusing stub)
  schedule.py       constant/cosine learning-rate schedules (pure Python)
  trainer.py        deterministic loop, grad accumulation, resume, split guard
  checkpoint.py     provenance metadata and refusal on mismatch
  validation.py     offline L1, per-dimension/horizon, baselines
  tracking.py       none|wandb|mlflow, offline only, lazy imports
configs/training/{smolvla_lora,openvla7b_lora}.yaml
scripts/{train_vla,validate_checkpoint,list_lora_targets}.py
scripts/run_ml_tests.sh
```

Importing `sim2real.training` does **not** import torch, PEFT, LeRobot, wandb, or
mlflow. The real adapter imports them inside `SmolVLAAdapter.__init__` and raises
`AdapterUnavailable` with an install hint when `.venv-ml` is absent. The core
suite and CI therefore keep running without the ML environment; a dedicated
`ml` marker covers the torch-level tests, and `gpu` is a separate opt-in marker.

### Decisions A-C (details in `docs/TRAINING.md`)

- **A:** use LeRobot's library objects (`make_policy`, `wrap_with_peft`,
  `make_pre_post_processors`, `LeRobotDataset`) inside a small loop. The CLI is
  a draccus entrypoint with a different split and no training provenance.
- **B:** `chunk_size=50`, `n_action_steps=50`, horizon **5.0 s** at 10 Hz.
  `chunk_size` is weight-compatible (no learned per-chunk positional
  embedding); `n_action_steps` is the inference replanning horizon. Short
  episodes use `is_pad`.
- **C:** the real path uses LeRobot's processors with the dataset's
  authoritative stats; `normalization.py` is only for the fake adapter, offline
  validation, and tests. The ML parity test measured a maximum difference of
  **8.0e-08**.

### Verified LoRA scope

The verified target regex from LeRobot 0.6.1 resolves to **37** modules: 32
action-expert `q_proj`/`v_proj` plus 5 state/action projections. With `r=32`,
`alpha=64`, and `dropout=0.05`, the measured trainable count is **1,485,312 of
451,531,488 (0.329%)**; the 450,046,176 base parameters stay frozen. PEFT
converts a list of target modules to a set, so the adapter resolves the regex to
exact names before wrapping.

### Trainer and split

The trainer owns a seeded NumPy RNG for epoch order, gradient accumulation,
finite-loss checks, checkpoint cadence, exact resume (adapter weights +
step/epoch/offset/order/RNG), and graceful stop. It receives the dataset
episode-level split and raises if any validation episode id appears in the
training set or a batch. `exclude_perturbed` is opt-in and false by default
because the accepted set intentionally includes perturbed episodes that passed
the filter.

The learning rate is a pure function of the 1-based step counter
(`training.lr_scheduler: constant | cosine`, optional linear warm-up and a
cosine floor). `constant` is the default, so a config without the three optional
keys keeps its hash and its optimisation result. The trainer applies the step's
rate through `PolicyAdapter.optimizer_step(lr)` and records it in
`losses.jsonl` and `trainer_state.json`; a resume recomputes the rate from the
step instead of storing optimizer state.

### Checkpoint provenance

`checkpoint_metadata.json` records the base id/revision, library versions, GPU,
git commit/dirty flag, config hash and copy, dataset root/version/hash, split,
mixture manifest, stats-file hash, seed, step, LoRA config, camera rename map,
action representation, chunk/n_action, dims, fps, horizon, and creation time.
Loading refuses a mismatched stats hash, action representation, rename map, or
config hash. Adapter weights live under `adapter/`, not in git. The recorded
`config_hash` is the SHA-256 of the parsed config file, which is also
`TrainingConfig.config_hash`; the `config` object beside it is a human-readable
projection and is not hashed.

### Offline validation and tracking

`validation.py` computes per-dimension and horizon-wise L1 over non-padded
positions, in native units and normalized by the action std, with
`hold_last_state` and `mean_action` baselines. Different chunk lengths raise;
an empty validation set returns explicit zero counts. Tracking defaults to
`none`; `wandb`/`mlflow` are offline-only and imported lazily.

### Measured smoke run (2026-11-07)

| Quantity | Value |
| --- | --- |
| Stack | LeRobot 0.6.1, torch 2.11.0+cu126, PEFT 0.21.2, accelerate 1.15.0, transformers 5.5.4 |
| Steps / batch / chunk | 2 / 1 / 50 |
| Losses | 2.277515411376953 -> 3.060152530670166 (finite) |
| Step time | 5.06 s first (warm-up), 0.66 s second; steady-state 0.43-0.66 s across runs |
| Peak VRAM / host RSS | **1,117 MiB / ~3.7 GiB** |
| Trainable / total | 1,485,312 / 451,531,488 |
| Checkpoint | the two-step smoke checkpoint under `outputs/` |

Two seeded runs produced identical losses and peak VRAM. The 40-episode
`train_v1` has 1,849 frames at 10 Hz (32 train / 8 val) and 3,698 llvmpipe PNGs.
Offline L1 on 8 held-out episodes (366 windows, 8,561 valid steps) was
0.063-0.203 per dimension, comparable to the trivial baselines after two steps.
**No policy-quality or generalisation claim is made.**

### Known limitations (training)

- Only 40 episodes; accepted data skews toward easy cube poses.
- Nine accepted episodes are perturbed (detour/overspeed/jitter); they are
  included unless excluded.
- The base expects three cameras; this dataset supplies two (third slot absent,
  `empty_cameras: 0`).
- A 50-step chunk at 10 Hz spans 5 s, longer than a ~4.6 s episode.
- OpenVLA-7B is an unvalidated, refusing config; no weights were downloaded.
- bf16/fp16, gradient checkpointing, and cu128 were not tested.
- `collision_count` is not a safety signal and is not used by training.
- The smoke checkpoint was created from a dirty tree (`git_dirty: true`).

## Deferred: joint-command subscription

No joint-command topic is subscribed yet. The node holds its current
target and steps the backend. Command intake, safety filtering, and e-stop are the safety stage's responsibility; publishing raw VLA output directly to a controller remains forbidden.

## Measured runtime (2026-10-31, 8 vCPU / 9.7 GiB WSL2)

MuJoCo **3.17.0**, NumPy 2.5.4 in `.venv` and system NumPy 1.26.4 in
`.venv-ros`.

### Before/after publishing decoupling

| Backend / images | `/joint_states` before | `/joint_states` after | `/tf` after | overhead image after | peak RSS after |
| --- | --- | --- | --- | --- | --- |
| fake / on | 20.1 Hz (earlier measurement) | 20.00 Hz | 19.99 Hz | 10.0 Hz | 113,100 KiB |
| mujoco / off | 20.0 Hz (this session) | 19.99 Hz | 20.00 Hz | n/a | 340,604 KiB |
| mujoco / on | **3.28 Hz** (this session; 1.87 Hz in the earlier measurement) | **20.00 Hz** | **20.01 Hz** | **3.86 Hz** | **646,152 KiB** |

Before-fix `/tf` for mujoco/on was 1.89 Hz in this session. The pre-fix image rate
was 1.66 Hz in the earlier measurement; the exact pre-fix image average was not captured after
the WSL limits changed, so it is not restated as 3.86's baseline. The important
result is that control/TF now run at the requested 20 Hz while rendering stays
slower under llvmpipe.

### Randomization stage runtime (2026-10-31)

| Backend | seed 7 twice | seed 8 | unknown profile | report | `/joint_states` across reset |
| --- | --- | --- | --- | --- | --- |
| fake | identical JSON | differs | `success=false` | object_pose/texture/camera APPLIED; lighting/physics/distractors SKIPPED | **19.90 Hz** |
| mujoco headless | identical JSON | differs | `success=false` | object_pose/texture/lighting/camera/physics APPLIED; distractors SKIPPED | **19.70 Hz** |

Camera jitter changed the republished `/tf_static` overhead translation from
`(0.4645, -0.0132, 1.0951)` to `(0.4374, 0.0143, 1.1041)` on both backends.
The visual check wrote overhead PNGs for nominal and seeds 1-4 to
`log/task3_preview/` (git-ignored); mean RGB and cube positions varied per
seed. This is a visual sanity check, not a perception metric.

### Renderer benchmark (`scripts/bench_render.py`, 3 frames/camera)

| Configuration | Renderer string | overhead ms | wrist ms | peak RSS |
| --- | --- | --- | --- | --- |
| default `MUJOCO_GL=egl` | `llvmpipe (LLVM 20.1.2, 256 bits)` | 178.0 | 137.3 | 866,736 KiB |
| `GALLIUM_DRIVER=d3d12` | `D3D12 (AMD Radeon(TM) Graphics)` | 71.2 | 66.2 | 473,684 KiB |
| `GALLIUM_DRIVER=d3d12` + `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` | `D3D12 (NVIDIA GeForce RTX 4050 Laptop GPU)` | 83.0 | 80.4 | 442,376 KiB |

The Mesa variable is documented at
<https://docs.mesa3d.org/drivers/d3d12.html> as a case-insensitive substring
match. Both D3D12 paths name a hardware adapter; the NVIDIA path names the
RTX 4050 explicitly. Cross-renderer comparison against the llvmpipe frame of the
same seed: RGB mean absolute difference **0.08** (AMD) / **0.12** (NVIDIA) out of
255, depth MAD **1.16 mm**, with 415 of 65,536 validity-mask pixels differing
(mostly sky/edge pixels).

These are **OPT-IN** settings only: no default changed, CI never uses them, and
software rendering remains the documented baseline.


### Scripted expert runtime (2026-11-01, 8 vCPU / 9.7 GiB WSL2)

| measurement | result |
| --- | --- |
| Core suite | **232 passed, 0 failed, 5 skipped, 0 errors** |
| ROS suite (`.venv-ros`) | **242 passed, 0 failed, 0 skipped** |
| `colcon test-result --verbose` | **7 tests, 0 errors, 0 failures** |
| FK vs MuJoCo, 5 random configs | max discrepancy **3.45e-8** (tolerance 1e-6) |
| Fake backend, raw `step()` | **2,578 control steps/s** |
| MuJoCo `backend.step()` | **1,344 control steps/s = 33,611 physics steps/s** (25 substeps/control step) |
| MuJoCo raw `mj_step` | **45,927 physics steps/s** |
| MuJoCo expert, 10 clean seeded episodes | **7/10 success**, 598 control steps/s, **14,961 physics steps/s** |
| Fake CLI, 20 episodes, 30% perturbed | **18 success / 2 failure** (both intended `bad_grasp`), 1,538 steps in 1.73 s (889 control steps/s end-to-end), 0.733 MiB |
| MuJoCo CLI, 20 episodes, 30% perturbed | **9 success / 11 failure**; clean 7/13, `bad_grasp` 0/2 (intended), `hesitation` 1/1, `jitter` 1/1, `detour` 0/1, `low_sweep` 0/1; 2.66 s, 0.727 MiB |
| `/tf_static` late joiner after a jittered reset | one TFMessage with **all 3** transforms (world→panda_link0, world→overhead, hand→wrist); depth 1, transient-local |
| ROS collector runtime | 3/3 episodes generated (1 perturbed); `/sim2real/staging_episode` echo received a complete episode |

The MuJoCo success rate is **measured, not tuned to a threshold**. The main
failure mode is an off-centre grasp under randomized cube pose: the cube lands
0.06-0.12 m from the zone centre, or the fingers cannot fully reopen around a
wedged cube. Yaw-aligning the gripper was tried and made the batch worse, so it
was reverted. No test asserts a success rate.

### Known limitations (scripted expert)

- **MoveIt 2 is not installed and was not exercised.** `MoveItPlanner` raises
  `PlannerUnavailable`; no MoveIt behaviour is claimed.
- **The MuJoCo success rate is 7/10 on the clean seeded smoke and 9/20 with 30%
  perturbation.** Grasp centring and gripper reopening are the limiting factors.
  There is no retry or grasp-quality feedback.
- **`FakeBackend`'s grasp is a kinematic test double, not physics.** It attaches
  a cube within 5 cm of the TCP and ignores contact forces.
- **Perturbations are open-loop.** They vary commands; they are not a learned
  failure distribution (`FAILURE_TARGETED` belongs to the evaluation stage).
- **Images are not captured by the runner.** The staging API estimates disk and
  render time, but per-episode image capture is not wired in.
- **`unintended_collision` is coarse.** It maps the backend's contact report;
  MuJoCo cube↔finger contacts are treated as intended. The filtering stage will add real
  collision metrics.
- **The collector runs one batch at a time** and rejects a concurrent call.
- **The collector is not a `/joint_states` publisher** and must not be confused
  with `sim_node`. Only one node may own `/joint_states`.
- **Randomization regression fixed:** `mj_setConst` resets `MjData` to `qpos0`; the
  physics group now restores `qpos`/`qvel`. Before the fix, applying the `default`
  profile silently homed the arm and discarded sampled object poses in MuJoCo.

## Environment separation

| Environment | Created by | Contains | Must not contain |
| --- | --- | --- | --- |
| `.venv` | `uv sync` | core library + dev tools | ROS, torch, LeRobot |
| `.venv-ros` | `scripts/setup_envs.sh` | system Python 3.12 + ROS Jazzy via `--system-site-packages`, editable core package, pytest/pyyaml/ruff, MuJoCo 3.17.0 + rendering deps, scipy 1.16.3, pyarrow 21.0.0 (all `--no-deps`) | numpy/torch installs that shadow system packages |
| `.venv-ml` | `scripts/setup_envs.sh --with-ml` (opt-in; never CI) | Python 3.12, torch 2.11.0+cu126, torchvision, LeRobot 0.6.1, PEFT 0.21.2, accelerate, transformers, num2words, torchcodec, av, datasets; editable core | ROS, system site-packages |

Why the split:

- ROS Jazzy's `rclpy` and generated message modules are built against the
  **system** Python 3.12 and system NumPy (verified here: NumPy 1.26.4).
- A uv-managed `.venv` may install NumPy 2.x. That is fine for the core
  library because ROS is never imported there.
- `.venv-ros` must see `rclpy` from `/opt/ros/jazzy`. Installing NumPy into
  `.venv-ros` would shadow the system NumPy and can break generated message
  conversion through ABI/API differences. The setup script therefore installs
  only pytest/pyyaml/ruff plus an editable, dependency-free core package there.
- ROS ships pytest plugins (`launch_testing`, `launch_ros`) that re-import every
  collected file and break a multi-package layout. Both are disabled in
  `pyproject.toml` with `-p no:...`; they are not needed for these tests.
- Never run ROS nodes with `.venv/bin/python`. Never run core-only tests with
  `.venv-ml` if it changes NumPy semantics.

## CI and fetched assets

The core job runs `uv sync --group sim`, then `./scripts/fetch_assets.sh`, then
`pytest` with `SIM2REAL_SKIP_RENDER=1`. The ROS job does not install MuJoCo and
does not fetch assets.

Options if the Panda meshes are absent:

1. **Current CI:** fetch them (about 33 MB per run), so MuJoCo physics tests run.
2. **No fetch:** the conftest skips every `sim`/`render` test with an explicit
   reason; fake-backend tests still pass. This is verified by temporarily hiding
   the mesh directory.
3. **Prebuilt cache:** cache the mesh directory between runs. Not implemented.

No additional asset-fetch step was added in the publishing/rendering split. The existing simulator-backend step was
kept; `scripts/fetch_assets.sh` now verifies the checked-out SHA and the
Apache-2.0 LICENSE before copying.

## Decision log

| # | Date | Decision | Rationale |
| --- | --- | --- | --- |
| 1 | 2026-10-30 | All algorithms live in `src/sim2real`; ROS packages are adapters | CPU-testable, no ROS in CI core job |
| 2 | 2026-10-30 | `/joint_states` has exactly one owner: sim node OR ros2_control | Duplicate publishers silently corrupt state |
| 3 | 2026-10-30 | `/vla/raw_action` is a `JointTrajectory` with absolute joint targets, `time_from_start=(k+1)*dt`, `header.stamp` = newest observation | One representation for chunked policies and controllers |
| 4 | 2026-10-30 | `/workspace/tsdf_mesh` uses `visualization_msgs/msg/Marker` with `TRIANGLE_LIST` | RViz-friendly, no custom mesh message |
| 5 | 2026-10-30 | Services are namespaced `/sim2real/*`; `/estop` stays global and latched | Clear ownership; e-stop must not be namespaced away |
| 6 | 2026-10-30 | `curated_v1` dataset format is planned for the filtering stage, not defined now | Avoid inventing a schema before filtering exists |
| 7 | 2026-10-30 | Images stay on disk; `RolloutEpisode` carries metadata/paths only | Message size and replay performance |
| 8 | 2026-10-30 | Separate `.venv` and `.venv-ros`; never mix | ROS ABI and NumPy version constraints |
| 9 | 2026-10-30 | `metadata_json` is bounded (64 KiB) and rejects NaN/Infinity | Portable, safe transport |
| 10 | 2026-10-30 | License is Apache-2.0; `LICENSE` added 2026-10-31 | User chose Apache-2.0; official text fetched from apache.org |
| 11 | 2026-10-30 | Repository root is discovered dynamically (`git rev-parse --show-toplevel`); no fixed path is assumed | Docs and scripts must work from any checkout location; the verified checkout is `/home/kunal/Python/sim2real` |
| 12 | 2026-10-30 | Core and ROS test baselines use separate status lines | The core suite can skip ROS tests; mixing counts hid the core result (the old line recorded 113, a ROS count) |
| 13 | 2026-10-30 | Isaac Sim 6.2.0 tier marked UNAVAILABLE on this machine | Published minimums (16 GB VRAM, 32 GB RAM, 4 cores, RTX 4080) exceed measured hardware; not tested |
| 14 | 2026-10-30 | SmolVLA fine-tuning feasibility deferred to the training pipeline | 6 GB VRAM may be insufficient; must be measured, with cloud GPU as a fallback |
| 15 | 2026-10-30 | Remove `<buildtool_depend>ament_python</buildtool_depend>`; rely on `<export><build_type>ament_python</build_type>` | The official Jazzy template does not declare that buildtool dependency, and rosdep has no rule for it |
| 16 | 2026-10-31 | `FakeBackend` is the default CI backend; MuJoCo is optional via the `sim` group | CI must stay CPU-only and deterministic; physics tests run with `uv sync --group sim` |
| 17 | 2026-10-31 | Cameras are 256x256 at 10 Hz; control is 20 Hz with 2 ms physics | Software OpenGL and bounded WSL resources; the rendering-decoupling measurement reached 20 Hz, images 2.67 Hz |
| 18 | 2026-10-31 | Sim clock starts at zero and `/clock` is not published; camera triplets share one stamp | Deterministic recording; downstream uses ApproximateTimeSynchronizer (queue 10, slop 0.05 s) |
| 19 | 2026-10-31 | Menagerie meshes are git-ignored and restored by `scripts/fetch_assets.sh` | The pinned folder is 36.6 MB; only small XML, license, and attribution are committed |
| 20 | 2026-10-31 | Joint-command subscription deferred to the safety watchdog | Safety filtering and e-stop must exist before external commands reach the backend |
| 21 | 2026-10-31 | Camera topics use reliable keep-last 5, not best-effort sensor-data QoS | RViz Camera displays request reliable; a reliable publisher still serves best-effort consumers |
| 22 | 2026-10-31 | State/TF publication is decoupled from rendering with snapshots and a render worker | MuJoCo rendering on the control executor starved `/joint_states` to 1.87–3.28 Hz |
| 23 | 2026-10-31 | All MuJoCo rendering runs on one dedicated thread | EGL contexts are thread-bound; crossing executor threads caused `EGL_BAD_ACCESS` |
| 24 | 2026-10-31 | At most one render in flight; busy ticks are skipped and counted | No unbounded queue, bounded latency, observable counters at shutdown |
| 25 | 2026-10-31 | Reset quiesces rendering before mutating the scene | The randomization stage will change model parameters; overlap with rendering is unsafe |
| 26 | 2026-10-31 | D3D12 renderer paths are opt-in benchmark settings only | They name hardware adapters but are not the default and are never used in CI |
| 27 | 2026-10-31 | Camera callbacks submit renders asynchronously; the worker publishes | CI showed a blocking camera callback could still starve control on a smaller runner |
| 28 | 2026-10-31 | Randomization samples use `SeedSequence([seed, episode_index])` with one child stream per group | Pure, order-independent, and disabling one group cannot perturb another |
| 29 | 2026-10-31 | The reset service uses `episode_index=0` and the request seed overrides the profile seed | Same seed/profile must be byte-identical regardless of earlier resets |
| 30 | 2026-10-31 | Randomization is applied only inside the existing reset quiesce | Model parameters are shared with the render worker; overlap is unsafe |
| 31 | 2026-10-31 | Snapshot generations reject pre-reset snapshots | A stale snapshot must never be rendered with the new model |
| 32 | 2026-10-31 | `/tf_static` uses a plain transient-local publisher, not `StaticTransformBroadcaster` | tf2's static broadcaster deduplicates by child frame ID and ignores a changed camera extrinsic |
| 33 | 2026-10-31 | `material_pool` is reported PARTIAL in MuJoCo; distractors are SKIPPED | Runtime texture-image swaps and runtime body creation are not supported by the scene |
| 34 | 2026-10-31 | The ROS rate test uses a 60% CI floor and keeps the 80% local floor | Shared CI runners are noisier; 60% still catches the 4.98-6.5 Hz starvation regressions |
| 35 | 2026-11-01 | One pure-NumPy Panda FK is shared by `FakeBackend` TF and the expert; MuJoCo remains ground truth | The old fake FK was a placeholder; duplicating FK would let TF and the planner disagree. Measured discrepancy vs MuJoCo is 3.45e-8 |
| 36 | 2026-11-01 | Default expert planner is Cartesian waypoint IK plus bounded joint quintics; MoveIt is a guarded, unexercised adapter | MoveIt 2 is not installed; a runnable, testable planner is required now, and no MoveIt claim may be made |
| 37 | 2026-11-01 | The expert state machine uses an explicit transition table with guards and per-state timeouts | Illegal transitions raise; guard failures become `FAILED` with a reason; timeouts become `TIMEOUT` |
| 38 | 2026-11-01 | Perturbation choice is a pure function of `(seed, episode_index, fraction)`; `expected_quality` is diagnostic only | Reproducible demonstrations; the measured outcome is recorded, not the label |
| 39 | 2026-11-01 | Staging writes atomic NPZ + JSON sidecar + sha256 manifest; images are off by default | Crash-safe iteration and verification; image capture needs size/time approval and becomes video in the dataset-export stage |
| 40 | 2026-11-01 | The collector runs the backend in-process, does not publish `/joint_states`, and uses a worker thread per batch | Deterministic control-rate execution without ROS latency; `sim_node` stays the only `/joint_states` owner; the executor keeps spinning |
| 41 | 2026-11-01 | `/sim2real/staging_episode` is reliable, transient-local, depth 10 | A filter/recorder starting just after a batch still receives recent completed episodes; no images are embedded |
| 42 | 2026-11-01 | MuJoCo physics randomization saves/restores `qpos`/`qvel` around `mj_setConst` | `mj_setConst` resets `MjData` to `qpos0`; without the fix the physics group homed the arm and discarded sampled object poses |
| 43 | 2026-11-01 | Pin `open3d-cpu==0.20.0` and use a workspace-bounded `UniformTSDFVolume` | 0.20.0 imports headlessly under system NumPy 1.26.4, but its legacy `ScalableTSDFVolume` produces empty geometry from metric float32 depth (upstream #7592). The workspace is bounded and the default memory estimate is a few MB, far below the 256 MB budget; a uniform volume is adequate and correct. This is not a claim that the scalable volume works |
| 44 | 2026-11-01 | Mapping publishers use reliable keep-last 1; camera subscribers use reliable keep-last 5 | The latest map replaces the previous complete map; camera subscribers must stay compatible with the sim's reliable keep-last 5 publishers |
| 45 | 2026-11-01 | Scene-change reset compares camera `/tf_static` transforms directly, with 5 mm / 0.01 rad epsilons | tf2 keeps only the latest static transform per frame pair; a jittered camera must not keep ghosts. A reset without jitter needs an explicit `/workspace/reset_map` |
| 46 | 2026-11-01 | `ObstacleQuery` is a 3-D EDT over surface points; `MapStatus` carries validity, not free space | There is no carving; unknown space is expressed as `NO_DATA`/`STALE`/`LOW_COVERAGE`, and an invalid status is unsafe for the safety watchdog |
| 47 | 2026-11-01 | The ROS-free core run is the official baseline (`env -u PYTHONPATH -u AMENT_PREFIX_PATH`) | A module-level ROS name once broke CI collection while local runs passed because system `rclpy` was visible |
| 48 | 2026-11-02 | Contacts are classified by geom groups and explicit rules; only `dist < 0` counts | The old "any contact" flag counted the intended grasp. A pure classifier is testable without MuJoCo and shared by both backends; zero-distance touches still confirm a grasp through the detail text |
| 49 | 2026-11-02 | Robot self-contacts are reported as `self`, not counted; unknown geoms are flagged | Parent/child and neighbouring links are not environment collisions. No self-contact appeared in the clean survey, so the exclusion hides nothing observed |
| 50 | 2026-11-02 | The runner aborts with `PHYSICS_INSTABILITY` on non-finite/huge state or an object outside the workspace plus 0.25 m | A 14 m cube displacement must not be recorded as a normal failure; the staged record keeps the reason |
| 51 | 2026-11-02 | Add a pre-release settle and a wait-until-open release guard; revert grasp-offset compensation | The fixed 5-step release failed when the position actuators needed longer. Offset compensation was worse in all three variants (17/40, 25/40, 26/40) and was reverted |
| 52 | 2026-11-02 | Re-derive MuJoCo filter thresholds from seeds 1000-1099; `max_collisions=3` from p95 x 1.2 | The collision semantics and expert changed. Clean-success n=47; jerk 8,637,545.0, SPARC -4.53250, path 1.31059; collision runs p95=2, so ceil(2.4)=3 |
| 53 | 2026-11-02 | Replay writes the shared PNG format, records path+sha256 in the sidecar/manifest, and refuses >1 GiB/10 min without approval | Deterministic replay is the only practical way to add images here (llvmpipe is ~0.2 s/camera frame); curated integration is the dataset-export stage |
| 54 | 2026-11-02 | Franka position/velocity/acceleration limits verified; jerk/effort remain absent | The official FER table matches the YAML; the safety watchdog needs the missing jerk/effort values, which must be added deliberately |
| 55 | 2026-11-02 | LeRobot export uses the official 0.6.1/v3.0 creation API in an opt-in CPU `.venv-ml`; image mode is the default | Hand-writing Parquet/MP4 metadata would drift from the loader; image mode avoids an unexercised codec path for 2-episode/local data |
| 56 | 2026-11-02 | Default dataset decimation is 2, so Panda is 10 Hz; state/action/images use the same steps and fps is derived | Rendering is the expensive step; absolute joint targets subsample without losing meaning. The training pipeline must handle 50-step/5 s chunks with padding/masking |
| 57 | 2026-11-02 | One renderer per dataset; replay records renderer and fidelity; mixed renderers/errors above tolerance are refused | A dataset mixing PNGs from llvmpipe and D3D12 would silently change appearance; replay must prove it reproduced the episode |
| 58 | 2026-11-02 | Bridge is an auxiliary, fixture-first source; official slug is `bridge`, not `bridge_orig`; real data stays git-ignored | The official Open X bucket and spreadsheet use `bridge`; BridgeData V2 is CC BY 4.0 and no real subset was downloaded |
| 59 | 2026-11-02 | Stats are our exact/streaming cross-check; LeRobot `meta/stats.json` is authoritative for training | LeRobot aggregates per-episode histogram quantiles; mean/std agreed to ~1e-6 but q01/q99 differed by up to 0.064 on the demo |
| 60 | 2026-11-02 | Train/val is an episode-level stable-hash split stored in `meta/sim2real_split.json`; mixtures are explicit manifests | The LeRobot loader sees all episodes; the training pipeline must apply the split. The sampler returns references only, never concatenated cross-embodiment action columns |
| 61 | 2026-11-07 | Decision A: wrap LeRobot's library objects (`make_policy`, `wrap_with_peft`, `make_pre_post_processors`, `LeRobotDataset`) in a small loop; do not spawn `lerobot_train.py` | The 0.6.1 CLI is a draccus entrypoint with `eval_split`, not our stored episode split, and it emits no training provenance/offline L1 report. The library objects are stable and still do the preprocessing/PEFT |
| 62 | 2026-11-07 | Decision B: `chunk_size=50`, `n_action_steps=50`, horizon 5.0 s at 10 Hz; pad/mask short episodes | `chunk_size` is a runtime sequence length with no learned per-chunk positional embedding, so smaller values are weight-compatible. 50 matches pretraining and fits in 1.1 GiB. `n_action_steps` only controls inference replanning |
| 63 | 2026-11-07 | Decision C: the real path uses LeRobot's processors and dataset stats; `training/normalization.py` is fake/test-only | One normalization path per tensor. The parity test measured a maximum difference of 8.0e-08 versus `NormalizerProcessorStep`; applying both would normalize twice |
| 64 | 2026-11-07 | LoRA targets are resolved against the loaded model and passed to PEFT as exact module names | PEFT 0.21.2 turns a list into a set and loses regex matching; the verified 37-module scope is 1,485,312 trainable parameters (0.329%) |
| 65 | 2026-11-07 | torch 2.11.0+cu126 is the verified GPU wheel for driver 551.76 | A scratch-venv 2048x2048 CUDA matmul passed (sum 141957.375); cu124 has no CPython 3.12 torch satisfying `>=2.7,<2.12`; cu128 was not tested |
| 70 | 2026-11-17 | Camera rendering uses a same-snapshot pair scheduler with round-robin first camera; state/TF stay independent of rendering | Since `51fc817` the single-slot coordinator always submitted overhead first, starving wrist under llvmpipe (pre-fix: overhead 3.25 Hz, wrist color/depth/info 0; `skipped_busy` 600 in 20 s). The pair scheduler serves both cameras from one stamp (0.0 s skew measured over 100 pairs) and gives 67/67 overhead/wrist renders in the live check; 20 Hz control unchanged (20.00 Hz in 3/3 isolated rate runs) |
| 66 | 2026-11-17 | `/vla/raw_action` uses `time_from_start = k*dt` (k=0 is the first action) and `header.stamp` = observation stamp | Matches the evaluation runner's default linear execution: action k is applied at observation time + k*dt, with linear interpolation between consecutive actions. A JointTrajectory controller conventionally uses `(k+1)*dt`; the safety watchdog owns the retiming decision, and the raw chunk keeps the stamp plus per-point offsets so it can be retimed without information loss |
| 67 | 2026-11-17 | Inference uses a single-slot, latest-observation-wins mailbox and one worker thread | The measured throttled call is ~1.33-1.39 s versus a 0.1 s policy period; an unbounded queue would publish obsolete actions. Callbacks only copy data, so the executor is never blocked |
| 68 | 2026-11-17 | No torch in the ROS process; the model lives behind the verified policy-server protocol | Keeps ROS and ML ABI/install constraints separate and makes the node testable with fake servers. The node asserts `torch` is absent from `sys.modules` |
| 69 | 2026-11-17 | The launch file defaults to `policy_backend:=fake` | Nothing heavy starts by default; selecting a checkpoint is explicit. The fake backend holds the current state and makes no policy-quality claim |
| 71 | 2026-11-17 | Safety command convention is `header.stamp=0` + `(j+1)*command_period_s` from now | The official Jazzy controller docs say zero means start now. The raw chunk's observation-stamped `k*dt` schedule is partly past after inference latency; the safety node retimes only the final command, leaving `/vla/raw_action` unchanged |
| 72 | 2026-11-17 | `stale_chunk_policy=reject` by default; `retime_if_continuous` is opt-in | With the measured 1.88 s median / 5.90 s max calls, every real 0.9 s chunk is older than the 0.5 s limit; the default deliberately refuses motion rather than replaying stale targets. Reject keeps surviving original offsets; retime replays from now and still passes the continuity/limit checks |
| 73 | 2026-11-17 | Validate the final smoothed/retimed trajectory, with the measured state at `t=0` | Checking raw input would miss the EMA first step and the controller's interpolation from the current state to the first command point |
| 74 | 2026-11-17 | On `UNSAFE`/`ESTOP`, publish one hold from the measured state, never zeros or the last chunk | A hold cancels the running trajectory. If the measured state is invalid, publish nothing and report; a fabricated fallback would be unvalidated motion |
| 75 | 2026-11-17 | `ESTOP` latches; reset requires fresh valid inputs for `estop_reset_hold_s` since the e-stop and no other unsafe condition | A single service call must not clear a stop while the map/joint state is stale. Reset commands no motion; a new validated chunk is required |
| 76 | 2026-11-17 | `/joint_states` has one owner; launch files refuse `sim_node` + `ros2_control` | Two reliable publishers corrupt state estimation for every consumer. The guard is tested; manual process starts remain a configuration error |
| 77 | 2026-11-17 | Map query grid is expanded by one cell; point cloud is frame `world` and rejected otherwise | Float32 table-top points sit a few microns below `z=0.42`; expanding the query grid keeps them indexed. The mapper already publishes `world`, so rejecting a different frame is smaller and clearer than adding an unexercised tf2 path |
| 78 | 2026-11-18 | The default obstacle gate stays `strict`; `masked` is opt-in | Strict still rejects the 10/40 safety chunks. Masked removes all 40/40 false positives on both the original and held-out seed sets with the same 1 cm threshold. The user must approve any default change after seeing the measured table |
| 79 | 2026-11-18 | Masked mode uses exact surface distance + table band + target-object allowance, not a smaller threshold | The safety watchdog rejections were the target cube, and the 2 cm EDT reported 0.0 for a TCP 1.86-1.97 cm from the surface. The measured minimum clearance is 4.51 mm; a 4 mm threshold would pass but would also allow an unexpected object at 4.4 mm. Exact distance plus a task-conditioned target exception keeps the 1 cm threshold for everything else |
| 80 | 2026-11-18 | The orchestrator is an explicit seven-stage state machine in `src/sim2real/orchestrator/`, not an implicit script chain | Every stage has declared inputs/outputs, an environment, an executor, and a deterministic id; a cycle writes one lineage manifest. This makes resume, quarantine, bounds, and approval gates testable on the CPU |
| 81 | 2026-11-18 | Executors are `local`, `external` (TRAIN only), `fake`, and `skip`; fake outputs are labelled | Training needs a GPU host while everything else is CPU. The fake executor keeps the whole pipeline testable without pretending a fake checkpoint is a trained model (`verification: fake_executor`) |
| 82 | 2026-11-18 | Approval gates are explicit flags and fail closed; the default CLI mode is a dry run | Training, GPU time, large writes/downloads, and extra cycles must never start by accident. A stage that needs approval prints the exact command/flag and stops |
| 83 | 2026-11-18 | `configs/safety/sim_mock.yaml` changes only `obstacle_mode: strict -> masked` and is limited to simulation/mock launches and end-to-end tests | The masked mode's measured 40/0 vs strict's 30/10 is fake-backend/synthetic-map evidence. Keeping the strict default for hardware preserves the conservative gate while allowing the measured simulation false positives to be removed |

## Interface changelog

| Version | Date | Change | Reason |
| --- | --- | --- | --- |
| v0 | 2026-10-30 | Initial six interfaces: `TrajectoryStep`, `RolloutEpisode`, `FilterMetrics`, `SafetyStatus`, `ResetEnv`, `GenerateRollouts` | Initial-scaffold proposal accepted without field/type refinements |
| v1 | 2026-11-01 | `TrajectoryStep` adds measured `gripper_position` and `unintended_collision`; new `/sim2real/finalize_dataset` `std_srvs/Trigger` service | Trajectory filtering needs measured gripper state and collision flags; the finalize trigger writes curated output |
| v2 | 2026-11-01 | New `/workspace/reset_map` `std_srvs/Trigger` service; `/workspace/pointcloud` and `/workspace/tsdf_mesh` now have fixed reliable keep-last 1 QoS and are produced by `sim2real_perception` | Workspace mapping: consumers need an explicit reset after a scene change without camera jitter, and the latest complete map replaces the previous one |
| v3 | 2026-11-17 | `/joint_trajectory_controller/joint_trajectory` is produced only by `sim2real_control`; `/safety/status` is reliable keep-last 10; new additive `/safety/diagnostics` `std_msgs/String`; `/estop` and `/estop_reset` are implemented `std_srvs/Trigger` services | Safety watchdog: the controller needs one validated command source, supervisors need a fixed status rate, and the additive diagnostics keep per-decision counters without changing `SafetyStatus` |

Wire types in `ros2_ws/src/sim2real_msgs` are the source of truth for ROS.
`src/sim2real/contracts.py` mirrors names and enum values for the pure-Python
core. Any change must update both, this table, and `tests/test_contracts.py`.

## Deviations from the scaffold request

1. **Repository path is not assumed.** Scripts resolve their own root, and
   readers should use `git rev-parse --show-toplevel`. The initial checkout was
   `/home/kunal/Python/sim2real` on the Linux filesystem (not `/mnt/c`); that is
   a verified fact, not a required location.
2. **`uv` installed during the initial setup** from the official installer into
   `~/.local/bin` (approved by the user). No sudo was used.
3. **`src/sim2real/status.py` added and extended.** It parses the mandatory
   core status line and the optional ROS status line; the core line format is
   unchanged.
4. **Docker image not built or pulled.** The tag `ros:jazzy-ros-base` was
   verified against Docker Hub (HTTP 200) and the Dockerfile was reviewed by
   reading it. Building requires separate approval and Docker Desktop WSL
   integration.
5. **CI action refs:** `actions/checkout@v7` (floating major exists) and
   `astral-sh/setup-uv@v10.3.3`. `setup-uv` publishes version tags but **no
   floating `v10` tag**, which caused the first CI failure; it is now pinned to
   the exact verified release. Commit-SHA pinning is an open decision.
6. **Design brief kept locally.** The original design brief is kept on disk
   outside the tracked repository and is not part of it; git history still
   contains an earlier copy.
7. **`LICENSE` added.** Apache-2.0 text fetched from
   <https://www.apache.org/licenses/LICENSE-2.0.txt> (11,358 bytes) and stored
   verbatim; `pyproject.toml`, every `package.xml`, and the README agree.
8. **ROS build verified locally and in CI**: `colcon build --symlink-install
   --parallel-workers 1` and `colcon test` passed on 2026-10-31 with ROS Jazzy.
   The simulator backend adds the `sim` group to the core CI job and fetches Menagerie assets;
   rendering tests skip in CI via `SIM2REAL_SKIP_RENDER=1`.
9. **`.venv-ros` includes an editable install of the core package** so the same
   suite can run with ROS available. It installs no dependencies (`--no-deps`),
   preserving the system NumPy.
10. **`ament_python` buildtool dependency removed.** The official
    `ros2 pkg create --build-type ament_python` template declares only
    `<export><build_type>ament_python</build_type>`. Removing our extra
    `<buildtool_depend>` let `rosdep install --from-paths ros2_ws/src
    --ignore-src --simulate` succeed **without** `--skip-keys`; `colcon build`
    and `colcon test` still pass.
