# Remote-GPU training runbook (documentation only)

Status: **documentation only.** No account was created, nothing was uploaded,
and no provider's GPU, limits, or pricing was tested or is claimed here. The
local RTX 4050 smoke run fits in about **1.1 GiB VRAM**, so a remote GPU is not
required for the current two-step smoke; this runbook is for longer runs or a
machine where a larger batch/chunk is needed.

## When to use it

- A longer run (many steps/epochs), a larger batch, or a different precision
  does not fit locally.
- You need a GPU architecture or driver that this machine does not have.
- The pinned stack must stay identical; a remote run that changes LeRobot,
  torch, PEFT, or the dataset semantics is a different experiment.

## What to export

| Item | Detail |
| --- | --- |
| Code | The exact git commit; include the uncommitted diff only if it is part of the experiment. Record `git rev-parse HEAD` and `git status --porcelain`. |
| Dataset | `data/lerobot/train_v1/` as built here: **92 MB**, 40 episodes, 1,849 frames, 10 fps, 32/8 split. Include `meta/info.json`, `meta/stats.json`, `meta/sim2real_split.json`, `meta/sim2real_build.json`, and the `data/`/`images/` trees. |
| Config | `configs/training/smolvla_lora.yaml` (and the dataset/embodiments configs it depends on). |
| Environment | `pyproject.toml` and `uv.lock`; the pinned versions are LeRobot 0.6.1, torch 2.11.0 with a compatible CUDA backend, PEFT 0.21.2, accelerate 1.15.0, transformers 5.5.4. |
| Checksums | `sha256sum` of the dataset metadata files and the config. `scripts/validate_checkpoint.py` compares the stats hash. |

Do **not** upload model weights: download `lerobot/smolvla_base` at revision
`5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` and the
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct` backbone at revision
`7b375e1b73b11138ff12fe22c8f2822d8fe03467` on the remote machine. They are
~2.9 GB and belong in that machine's Hugging Face cache.

## What NOT to upload

- Credentials, tokens, SSH keys, `.env` files, or Hugging Face/W&B logins.
- Unrelated datasets, personal files, or the repository's git-ignored caches.
- `outputs/`, `wandb/`, `mlruns/`, `.venv*`, `data/staging/`, or any model
  weights/checkpoints from a different run.
- Any data whose license you have not checked. This dataset is synthetic
  (Apache-2.0 project data); Bridge remains CC BY 4.0 and is not included.

## Run

The exact install command depends on the provider's CUDA/driver and is **not
verified here**. On a machine whose driver supports CUDA 12.6 or newer:

```bash
git clone <your-repo-url> sim2real && cd sim2real
git checkout <exact-commit>
# choose a torch build compatible with that driver; do not silently change
# LeRobot/PEFT/transformers versions
ML_TORCH_BACKEND=cu126 ./scripts/setup_envs.sh --with-ml
# or reproduce the pins manually in a fresh venv

# copy the dataset tree to data/lerobot/train_v1 and verify the hashes
sha256sum data/lerobot/train_v1/meta/{info,stats,sim2real_split}.json

.venv-ml/bin/python scripts/train_vla.py \
  --config configs/training/smolvla_lora.yaml \
  --max-steps <N> --output-dir outputs/task8/remote
```

If the remote GPU/driver needs a different wheel index, record which one worked
and the actual `torch.version.cuda` and `torch.cuda.get_device_name(0)` in the
run notes. Do not claim a wheel works without a matmul/step test.

## What to bring back

| Artifact | Why |
| --- | --- |
| `outputs/.../checkpoint-<step>/adapter/` | PEFT adapter weights and `adapter_config.json` |
| `checkpoint_metadata.json` | Base revision, versions, GPU, git commit, config hash, dataset/stats hash, split, seed, step, LoRA config, rename map, chunk/n_action, dims, fps, horizon |
| `trainer_state.json` | Step/epoch/offset/order/RNG for an exact resume |
| `losses.jsonl` | Per-step loss and step time |
| The stdout summary | Final step, losses, peak VRAM/RSS, parameter counts |
| `lora_targets.json` | The resolved module list actually adapted |

Bring them back under `outputs/` (git-ignored). Never commit weights.

## Verify locally

```bash
.venv-ml/bin/python scripts/validate_checkpoint.py \
  --checkpoint outputs/task8/remote/checkpoint-<step> \
  --config configs/training/smolvla_lora.yaml
```

The validator refuses the checkpoint if the stats-file hash, action
representation, camera rename map, or config hash differs from the local
dataset/config. If the remote dataset was regenerated, the stats hash will
differ by design; rebuild the local dataset or record the new hash explicitly
rather than bypassing the check.

## Unverified items (marked, not claimed)

- Any provider's GPU model, VRAM, driver, CUDA version, pricing, free tier,
  session limit, or network policy.
- Whether a specific cloud image ships a PyTorch/CUDA combination that matches
  this driver-tested cu126 build.
- Remote filesystem performance and dataset upload time.
- Whether the remote environment can reach the Hugging Face Hub; if not,
  pre-download the two pinned repositories and mount the cache.

## Remote-bundle runbook (2026-11-13)

This section supersedes the older export list above. It is still **documentation
only**: no upload, account, provider test, or remote training happened in this
session. The local GPU is treated as degraded/untrusted: it measured **210 MHz**
under load in the GPU-gate and bundle-preparation checks (SW Power Cap + SW Thermal Slowdown), even though bundle-hardening's
idle reading was 2130 MHz. It is not used for training.

### What to upload

One archive, built locally from a **clean** pushed commit:

```bash
python scripts/export_remote_bundle.py \
  --dataset data/lerobot/train_v1 \
  --config configs/training/smolvla_lora_overfit_remote.yaml \
  --config configs/training/smolvla_lora_train_v1.yaml \
  --output-dir outputs/remote_bundle
```

The exporter prints the payload size **before** writing, refuses a dirty tree,
scans for forbidden files, and writes:

| Content | Detail |
| --- | --- |
| `data/lerobot/train_v1/` | Full 40-episode dataset, 91.09 MiB / 95,519,481 bytes before archiving. The authoritative archive is `sim2real_remote_d7a0c90_20261115T131152Z.tar.gz`, **95,909,403 bytes (91.47 MiB)**, sha256 `658df5514c7345c97343fc0dc6681f6d3d6adc5367a12a6f4660f4d0770afe4e`; its payload has 13 files and `repo.bundle` is 771,044 bytes. |
| `outputs/remote_bundle_payload/configs/training/` | The overfit protocol config and the full `train_v1` config |
| `outputs/remote_bundle_payload/requirements.txt` | Exact versions read from `.venv-ml`, with `--extra-index-url https://download.pytorch.org/whl/cu126` |
| `outputs/remote_bundle_payload/repo.bundle` | Git bundle of the exact commit for the offline clone fallback (about 5-6 MiB) |
| `outputs/remote_bundle_payload/remote_train.sh` | The preflight/training script, so the extracted bundle can bootstrap itself |
| `outputs/remote_bundle_payload/MANIFEST.json` | sha256 + size of every file, git commit, dataset stats/dataset hashes, expected `checkpoint_metadata` fields, model revisions, Python major.minor and `lerobot` Requires-Python, repo.bundle hash |

The archive name includes the commit prefix and UTC timestamp. The exporter
also prints its own sha256. `outputs/` is git-ignored.

### What NOT to upload

- Credentials, tokens, SSH keys, `.env` files, HF/W&B logins, or account data.
- Hugging Face caches or model weights. The remote machine downloads
  `lerobot/smolvla_base` at revision
  `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` and the backbone
  `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` at
  `7b375e1b73b11138ff12fe22c8f2822d8fe03467` itself.
- `outputs/`, existing checkpoints, `logs/`, `.venv*`, unrelated datasets,
  `data/staging/`, `data/curated/`, or W&B/MLflow directories.
- The repository's `.git` directory; the remote clones the public repo.

### Exact remote commands

The real extracted layout is exactly two top-level entries: `data/` and
`outputs/`. The payload directory is **`outputs/remote_bundle_payload/`**
(containing `MANIFEST.json`, `requirements.txt`, `repo.bundle`,
`remote_train.sh`, and `configs/`). Both `data/` and `outputs/` are git-ignored.

**GitHub clone variant** (after uploading the archive):

```bash
git clone https://github.com/KuNaL8103/sim2real.git sim2real
cd sim2real
git checkout <EXACT_COMMIT_FROM_MANIFEST>   # d7a0c90 for this archive, not HEAD
tar -xzf /path/to/sim2real_remote_<commit7>_<UTC>.tar.gz -C .

# Preflight only: no venv, no pip, no download, no training.
scripts/remote_train.sh --check-only \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_remote.yaml

# Full run after the preflight passes.
scripts/remote_train.sh \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_remote.yaml \
  --output-dir outputs/remote/overfit_remote
```

**Offline bundle variant** (GitHub unavailable). Extract the archive somewhere
first, then let the payload script bootstrap a local clone from `repo.bundle`:

```bash
tar -xzf /path/to/sim2real_remote_<commit7>_<UTC>.tar.gz -C .
outputs/remote_bundle_payload/remote_train.sh --check-only \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_remote.yaml
```

Without `--from-bundle`, the script automatically uses
`outputs/remote_bundle_payload/repo.bundle` when it is not inside a git
checkout. It clones to a unique temp workdir, verifies the bundle and that HEAD
equals the manifest commit, then re-runs from the clone. To force it, add
`--from-bundle outputs/remote_bundle_payload/repo.bundle`. Remove the same
`--check-only` line and add `--output-dir outputs/remote/overfit_remote` for the
full run.

`tar` extracts the dataset under `data/` and the payload under `outputs/`; both
are git-ignored, so `git status --porcelain` stays empty. `--check-only`
verifies the Python major.minor, `lerobot` Requires-Python, manifest hashes,
commit and tree, and prints GPU/driver/CUDA identity, then exits before any
venv, pip, network or training step. The full run additionally checks the
network endpoints, prints the pinned downloads, and runs a CUDA matmul. It fails
loudly if the tree is dirty, HEAD differs from the manifest commit, a manifest
hash mismatches, CUDA is unavailable, the GPU has less than **8 GiB**, or the
median SM clock under load is below **1,000 MHz**.

### Network actions, printed before they run

0. HEAD requests with an 8 s timeout to PyPI, the PyTorch cu126 index, and
   `huggingface.co/lerobot/smolvla_base`; blocked endpoints fail the run with
   a notebook/outbound-traffic message.
1. `pip install -r outputs/remote_bundle_payload/requirements.txt` from PyPI
   plus the pinned PyTorch cu126 index.
2. Hugging Face downloads of the two pinned repositories above, unless already
   cached.

No upload, Hub push, account/login, W&B, or MLflow traffic is used. The script
does not call `sudo` or `apt`.

### Expected output

The script prints, in order:

- `MANIFEST verified: N files`;
- `code commit <sha> is checked out clean`;
- Python major.minor and `lerobot` Requires-Python checks;
- GPU name, driver version and nvidia-smi CUDA version (measured, not a
  compatibility claim);
- in `--check-only`: `CHECK ONLY: ...` and exit;
- in a full run: the network check, the network actions above, and a preflight
  JSON containing those values;
- a GPU JSON block with the matmul checksum, total memory, median/min/max SM
  clock, power, temperature, and throttle reasons;
- the training summary JSON and per-step `losses.jsonl`;
- `RUN_REPORT.json` with steps, wall time, final loss, last-20 mean loss, median
  step time, peak VRAM/RSS, GPU telemetry, the full preflight (Python, driver,
  CUDA, network, matmul) and checkpoint hashes.

Checkpoints are written every 100 steps: `checkpoint-00000100`,
`checkpoint-00000200`, ..., and the end (`checkpoint-00001000` for this config).

### Bring the result back

```bash
rsync -av <remote-user>@<remote-host>:~/sim2real/outputs/remote/overfit_remote/ \
  ./outputs/remote/overfit_remote/
```

This downloads the checkpoint folders, `losses.jsonl`, `train.log`,
`gpu_monitor.csv`, `preflight.json`, `network.json`, `matmul.json`, and
`RUN_REPORT.json`. Keep the run name
`overfit_remote` (or use a unique `outputs/remote/<run_name>/` for every run).

### Verify locally

```bash
scripts/verify_remote_checkpoint.py \
  --checkpoint outputs/remote/overfit_remote/checkpoint-00001000 \
  --config configs/training/smolvla_lora_overfit_remote.yaml \
  --run-report outputs/remote/overfit_remote/RUN_REPORT.json
```

It refuses `git_dirty=true`, a commit absent from local history, a config hash,
stats/dataset hash, rename map, chunk/fps/`n_action_steps` mismatch, an adapter
hash mismatch, or a policy-server handshake refusal. A RUN_REPORT is required by
default; `--no-run-report` prints **UNVERIFIED: no run report** and is never the
default. The default handshake is CPU with `CUDA_VISIBLE_DEVICES` empty; it
prints which handshake was used. A `--handshake cuda` run is a short throttled
diagnostic and is not a performance figure.

Then run the pre-registered teacher-forced rule:

```bash
.venv-ml/bin/python scripts/eval_teacher_forced.py \
  --checkpoint outputs/remote/overfit_remote/checkpoint-00001000 \
  --dataset data/lerobot/train_v1 \
  --episodes 0,1 \
  --rule configs/evaluation/overfit_rule.yaml \
  --output outputs/remote/overfit_remote/teacher_forced.json
```

It prints PASS/FAIL for the three pre-registered criteria and keeps the training
loss advisory. The closed-loop follow-up (seeds 10000/10004, three repeats,
linear, `n_action_steps=10`) is the snippet in `docs/TRAINING.md` section 15.

### Bundle-commit reconciliation

The remote-bundle preparation runbook once named `c3802a5` as the bundle commit. That was a
docs-only commit and is **superseded**; the 9f archive that actually exists was
built from `b620c91` (95,133,660 bytes, sha256 `967dc109...41b8`). The
authoritative archive is `sim2real_remote_d7a0c90_20261115T131152Z.tar.gz`
(95,909,403 bytes, sha256 `658df5514c7345c97343fc0dc6681f6d3d6adc5367a12a6f4660f4d0770afe4e`),
whose MANIFEST commit is `d7a0c90c4077a8f9bf4ffbbe79aa841c1b0f51a5`. **The
remote checks out the MANIFEST commit, not the repository HEAD**: later
docs-only commits after `d7a0c90` are safe and do not invalidate this bundle.
Do not use `c3802a5` as a remote checkout.

### Remote GPU decision rule

**Accept the machine only if:** under load, the median SM clock is not capped
and memory is at least **8 GiB**.

Why 8 GiB: the measured peak at batch 16 was **4,377 MiB**, and batch 4 was
1,733 MiB. Eight GiB leaves roughly 3.6 GiB of headroom for the driver,
allocator fragmentation, the base model, and the checkpoint/evaluation
processes. The script enforces 8,192 MiB and a conservative 1,000 MHz median
floor and prints the throttle reasons; a 210 MHz capped device fails. This
floor rejects the known-degraded local GPU, not a claim that every GPU above it
is suitable.

**UNVERIFIED provider claims.** No provider documentation was fetched in this
session. Every claim about a specific provider's GPU model, VRAM, session
limit, quota, pricing, network policy, or CUDA image is **UNVERIFIED** and is
not made here. The runbook applies to any free notebook GPU or rented GPU VM
that the user operates and that passes the gate above.

### Overfit protocol

The exact protocol (episodes, batch/steps arithmetic, convergence rule,
checkpoints, local closed-loop evaluation and interpretation table) is in
`docs/TRAINING.md` section 15. Do not redefine convergence after seeing the
loss curve.

## First remote overfit result and provenance audit (2026-11-17)

The first real remote overfit run returned. This section records what was
checked locally, every deviation from the bundle protocol, and what remains
unverified. The pre-registered rule in `docs/TRAINING.md` section 17 and
`configs/evaluation/overfit_rule.yaml` was **not** edited.

### What is verified locally (file hashes)

Returned tree: `outputs/remote/overfit_remote/` (10 checkpoints at steps
100-1,000, `RUN_REPORT.json`, `losses.jsonl` with 1,000 rows, `train.log`,
`gpu_monitor.csv` with 1,289 samples, `preflight.json`, `network.json`,
`matmul.json`, `eval_teacher_forced.json`, and two closed-loop run directories).
There is **no** `as_used/` directory: the requirements.txt and MANIFEST.json
that the remote actually used were **not saved**, so their "as used" hashes are
**UNVERIFIED**.

Checked in this session:

- All 10 `checkpoint_metadata.json` hashes and all 10 adapter-directory hashes
  equal the values in `RUN_REPORT.json` (`ALL_MATCH True`).
- `stats_file_hash` `a25f62ab...21dd5` equals the local `train_v1/meta/stats.json`
  and the d7a0c90 bundle's recorded stats hash.
- `config_hash` `4bf236f2...84a4a` equals the d7a0c90 bundle's
  `expected_checkpoint_metadata.config_hash` for the overfit config.
- `scripts/verify_remote_checkpoint.py --handshake cpu` printed
  `checkpoint verified` for `checkpoint-00001000` (43 s CPU load).
- Bundle copies (the baseline, not what the remote used): archive sha256
  `658df551...0afe4e`, `requirements.txt` sha256 `9084c93b...bb632e00`
  (contains `torch==2.11.0+cu126`, `torchvision==0.26.0+cu126`,
  `torchcodec==0.11.1+cpu`), `MANIFEST.json` sha256 `b5cbcc3d...8c5cf97c`.

`RUN_REPORT.json` records `git_commit d7a0c90c4077a8f9bf4ffbbe79aa841c1b0f51a5`,
`git_dirty false` (per checkpoint), T4 / driver 580.82.07 / CUDA 13.0,
`median_sm_clock_mhz` **705** in preflight and **915** during training,
`peak_vram_mib 1725.03`, `final_loss 0.14529`, `last20_mean_loss 0.24210`,
`wall_time_s 1305`, `step_time_s.median 1.21300`.

**The `git_dirty=false` field does not prove the training code matched
d7a0c90.** It was produced after `git update-index --skip-worktree` hid local
edits to `requirements.txt` and `MANIFEST.json`; `git status --porcelain` is
therefore blind to those files, and the trainer reads only the flag. The
config hash and dataset stats hash are independently consistent with the bundle,
but the **code identity is unverified**.

### Deviations from the bundle protocol

| # | Deviation (what) | Why (as reported) | Expected effect on results | Evidence |
| --- | --- | --- | --- | --- |
| 1 | Launcher's low-clock exit patched to pass | T4 measured 705 MHz median in preflight, below the 1,000 MHz floor | **No numerical effect** (clock speed changes wall time, not arithmetic); makes the run **not healthy-GPU** by the gate | `preflight.json`/`matmul.json`: median 705, min 645, max 765 MHz; `RUN_REPORT.gpu.median_sm_clock_mhz` 915 |
| 2 | `requirements.txt` edited (`torchcodec 0.11.1+cpu` did not resolve) | Local-version pin is not published for that platform; see the exporter fix below | No expected numerical effect: torchcodec is a video decoder and this dataset is read from parquet images; **environment is not the pinned one** | Bundle ships `torchcodec==0.11.1+cpu`; as-used file not saved (`as_used/` absent) |
| 3 | `MANIFEST.json` hash edited to match the edited requirements | Hash guard would otherwise fail | Makes the manifest guard pass while the payload differs; **as-used manifest hash is therefore UNVERIFIED** | Same: as-used files were not saved; bundle MANIFEST sha256 `b5cbcc3d...` |
| 4 | A different Python 3.12 environment created with `uv` | Interpreter route differed from `pip`/`--venv` | Package set may differ from the pins. Metadata records python 3.12.3, torch 2.11.0+cu126, lerobot 0.6.1, peft 0.21.2 | `checkpoint_metadata.json.library_versions` |
| 5 | `git update-index --skip-worktree` used to hide the dirty tree | Let the clean-tree guard pass | **Invalidates `git_dirty=false`** as evidence; see above | Reported by the user; not independently reproducible in this clone |
| 6 | Closed loop run on evaluation seeds 20000/20004, not training seeds 10000/10004 | Not stated | Those 6 episodes are **generalisation to new poses**, not the pre-registered secondary check. All 6 were `POLICY_ERROR` with 0 control steps | `eval_closed_loop_seed20000/`, `..._seed20004/`: 3 + 3 records, all `PolicyError: policy server timed out after 30.0 s` |
| 7 | `.venv-ml` locally gained `scipy 1.18.1` and `mujoco 4.0.1` (+ `mujoco-core`, `mujoco-studio`, `mujoco-studio-wasm`) | Needed to run the local evaluation scripts | Local evaluation only; the design says `.venv-ml` must not contain them. Results produced in this venv could hide an import dependency | `uv pip list --python .venv-ml/bin/python`; guarded test in `tests/test_ml_env_independence.py` |

Deviation 7 is a **local** environment deviation, not a remote one. The two
scripts that must run there (`scripts/eval_teacher_forced.py`,
`scripts/verify_remote_checkpoint.py`) were executed in this session with
`scipy`, `mujoco` and `open3d` blocked via `sys.modules` stubs under
`PYTHONPATH=src`, and their `--help` paths returned 0. That proves **import
independence for the exercised paths**, not that every runtime branch avoids
those modules. A clean rebuild from `scripts/setup_envs.sh --with-ml` is
required before the final validation (release validation); that rebuild is a download and
needs separate approval. `scripts/setup_envs.sh` was **not** modified.

### The 1,000 MHz clock floor

The 1,000 MHz median floor was a **threshold chosen by the planner**, not a
measured hardware specification and not derived from provider documentation. It
is a conservative discriminator chosen to reject the known-degraded 210 MHz
local GPU. It is retained as a **hard-stop default**; the explicit
`--allow-low-clock` escape hatch records `overrides: ["low_clock"]` so a
low-clock result can never be mistaken for a healthy one.

Clock speed changes **wall time, not numerical results**: the same kernels and
reductions run in the same order, with the same fp32 rounding; only throughput
differs. This is **reasoning about the arithmetic, not a measurement** made in
this session, and it does not make a throttled run suitable evidence of
performance.

### What remains USER-REPORTED / UNVERIFIED

- The remote machine identity (Tesla T4 15360 MiB, driver 580.82.07, CUDA 13.0)
  comes from the returned JSON; no remote access was used.
- The as-used `requirements.txt` and `MANIFEST.json` bytes, and therefore the
  true remote package set.
- That the trained code was exactly `d7a0c90` (see `git_dirty` above).
- The 20000/20004 closed-loop runs' seeds, expert 3/3 per eval seed, and the
  reported "0/6" — verified from the returned records, which all show
  `POLICY_ERROR` with zero steps.
- The local teacher-forced result (`first-step arm L1 0.0333`, gripper
  `0.00688 m`) is reproduced from the returned `eval_teacher_forced.json`
  (locally recomputed, not re-run on the remote).

### Gate 0 note: untracked config copy

At Gate 0 of this session an untracked file `./smolvla_lora_overfit_remote.yaml`
was found at the repository root. It was **byte-identical** to
`configs/training/smolvla_lora_overfit_remote.yaml` (both sha256
`ab7a7730...f2d27ba`, verified with `sha256sum` and `cmp`), it was **not**
git-ignored, and no other untracked or modified file existed. It was moved (not
deleted) to `/tmp/smolvla_lora_overfit_remote.yaml.stray`, and the tree was then
clean with no skip-worktree/assume-unchanged flags. A likely cause is a stray
copy from a file transfer; that is a guess, not a finding. The file was not
added to Git and `.gitignore` was not changed.

### Tooling changes in this task

- `--allow-low-clock` replaces the code-patchable clock exit. Default is still
  a hard stop. With the flag, a loud `WARNING: LOW CLOCK OVERRIDE` is printed,
  `overrides: ["low_clock"]` is written to `RUN_REPORT.json`, and the matmul
  report carries the same list. The **memory floor is never overridable**.
- `preflight.json` now records `bundle.manifest.sha256` and
  `bundle.requirements.sha256` **as used**, so a later comparison is possible.
- The exporter writes `<archive>.bundle_info.json` with the archive, manifest
  and requirements hashes, and strips PEP 440 local labels (`+cu126`, `+cpu`)
  from the requirement pins, keeping the torch wheel index on its own
  documented line.
- The verifier prints the `overrides` list, exits non-zero on any override
  unless `--accept-overrides` is passed, and with `--bundle-info` compares the
  as-used hashes to the sidecar; without it, it prints
  `UNVERIFIED: bundle provenance not checked`.
- A `uv`-managed Python 3.12 is a supported route for the remote interpreter
  (`uv python install 3.12`), but it is a **download** and needs approval. The
  launcher's `--venv DIR` selects the environment directory and `--python PATH`
  selects the interpreter used to create it.

### Prepared follow-up run (not run, not uploaded)

Archive: `outputs/remote_bundle/sim2real_remote_3ddf112_20261117T084815Z.tar.gz`
(95,934,401 bytes, sha256
`3103d5a631efc0ef07164b9725baa7315510e52eceebb50f1217413311dcaa44`; MANIFEST
commit `3ddf1123234a98e7a882092e143d6fc1c4121de9`; sidecar
`...tar.gz.bundle_info.json`). It changes only `training.max_steps`
(1,000 -> 2,000) via
`outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_remote_2000.yaml`.

Laptop (WSL, repository root):

```bash
sha256sum outputs/remote_bundle/sim2real_remote_3ddf112_20261117T084815Z.tar.gz
scp outputs/remote_bundle/sim2real_remote_3ddf112_20261117T084815Z.tar.gz \
    outputs/remote_bundle/sim2real_remote_3ddf112_20261117T084815Z.tar.gz.bundle_info.json \
    <USER@REMOTE>:~/
ssh <USER@REMOTE> 'mkdir -p ~/sim2real_remote'
```

Remote machine:

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.sm,clocks.max.sm --format=csv
python3 --version
sha256sum ~/sim2real_remote_3ddf112_20261117T084815Z.tar.gz
cd ~/sim2real_remote
tar -xzf ~/sim2real_remote_3ddf112_20261117T084815Z.tar.gz
# preflight only (does not check VRAM/clock; it exits before those guards)
outputs/remote_bundle_payload/remote_train.sh --check-only \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_remote_2000.yaml \
  --output-dir outputs/remote/overfit_remote_2000
# full run in tmux; the default clock gate is a hard stop
tmux new -s sim2real
outputs/remote_bundle_payload/remote_train.sh \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_remote_2000.yaml \
  --output-dir outputs/remote/overfit_remote_2000
# clock monitor in a second pane
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,utilization.gpu \
  --format=csv,noheader,nounits -l 2
```

If a low clock is genuinely acceptable for a diagnostic only, add
`--allow-low-clock`; the run then prints a warning and records
`overrides: ["low_clock"]`, and the verifier rejects it unless
`--accept-overrides` is passed. Do **not** use that flag for evidence.

Laptop, after the run:

```bash
mkdir -p outputs/remote/overfit_remote_2000
rsync -av <USER@REMOTE>:~/sim2real_remote/outputs/remote/overfit_remote_2000/ \
    outputs/remote/overfit_remote_2000/
PYTHONPATH=src .venv-ml/bin/python scripts/verify_remote_checkpoint.py \
  --checkpoint outputs/remote/overfit_remote_2000/checkpoint-00002000 \
  --config configs/training/smolvla_lora_overfit_remote_2000.yaml \
  --run-report outputs/remote/overfit_remote_2000/RUN_REPORT.json \
  --bundle-info outputs/remote_bundle/sim2real_remote_3ddf112_20261117T084815Z.tar.gz.bundle_info.json
```


## Cosine + full-action-expert probe (prepared, not exported, not run) — 2026-11-21

`configs/training/smolvla_lora_overfit_cosine.yaml` is the schedule/capacity
probe: same two episodes, batch 4, fp32, chunk 50, seed 0, but `lr 3e-4` with a
50-step warm-up and cosine decay to 5%, LoRA `r 64 / alpha 128`, and action-expert
targets `q/k/v/o/gate/up/down` (resolved to **117 modules**, **14,054,400**
trainable parameters, 3.028%). It is validated and CPU-tested, and a 3-step real
smoke produced finite losses (`docs/TRAINING.md` section 21). The local GPU is
still capped at 10 W / 210 MHz, so this run belongs on a machine that passes the
clock gate.

**Bundle (exported and verified 2026-11-21).**
`outputs/remote_bundle/sim2real_remote_473931e_20261121T150730Z.tar.gz`,
**96,748,499 bytes (92.27 MiB)**, sha256
`912da649cccd3595a79f313c8415a0d7c53f4573fea3bef265f12f4e63e69ae7`, MANIFEST
commit `473931e555fa0bf5e9c51a78fab156a13f35ac72`, `git_dirty=false`, 12
manifest files, dataset 40 episodes / 1,849 frames, config hash
`0711b45caebbce8197861245305ac639ca879b28d14d9683275de678c1ab43db`. Sidecar:
`...tar.gz.bundle_info.json`. `--check-only` was run on the extracted payload
(placed at `outputs/remote_bundle_payload/`): **MANIFEST verified: 12 files**,
**code commit `473931e…` is checked out clean**, Python 3.12 matches, `lerobot`
Requires-Python satisfied, GPU identity printed, and it exited before any
install, download or training. The run was exported from the clean commit after
the schedule/LoRA changes, so `repo.bundle` contains that code.

**Colab (T4) commands**, after uploading the archive to `/content`:

```python
%cd /content
!sha256sum sim2real_remote_473931e_20261121T150730Z.tar.gz   # expect 912da649…69ae7
!git clone https://github.com/KuNaL8103/sim2real.git sim2real
%cd /content/sim2real
!git checkout 473931e555fa0bf5e9c51a78fab156a13f35ac72
!tar -xzf /content/sim2real_remote_473931e_20261121T150730Z.tar.gz -C .

# preflight: manifest, commit, interpreter, GPU identity; no install/download/train
!bash outputs/remote_bundle_payload/remote_train.sh --check-only \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_cosine.yaml

# full run: pinned requirements install, two pinned HF downloads, 1,000 steps;
# the 8 GiB memory floor and the 1,000 MHz clock floor are hard stops
!bash outputs/remote_bundle_payload/remote_train.sh \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_cosine.yaml \
  --output-dir outputs/remote/overfit_cosine

# package the returned evidence
!tar -czf /content/overfit_cosine_results.tar.gz outputs/remote/overfit_cosine
```

Do **not** add `--allow-low-clock` for evidence. The offline variant is
unchanged: extract anywhere, then
`outputs/remote_bundle_payload/remote_train.sh --check-only …` lets the payload
bootstrap a clone from `repo.bundle`. The earlier generic export command below
still applies to a future commit (the archive name follows the commit prefix):

```bash
python scripts/export_remote_bundle.py \
  --dataset data/lerobot/train_v1 \
  --config configs/training/smolvla_lora_overfit_cosine.yaml \
  --output-dir outputs/remote_bundle
```

The archive name, MANIFEST commit and `.bundle_info.json` then follow the same
pattern as above. Remote preflight and full run:

```bash
outputs/remote_bundle_payload/remote_train.sh --check-only \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_cosine.yaml \
  --output-dir outputs/remote/overfit_cosine

tmux new -s sim2real
outputs/remote_bundle_payload/remote_train.sh \
  --bundle-dir outputs/remote_bundle_payload \
  --config outputs/remote_bundle_payload/configs/training/smolvla_lora_overfit_cosine.yaml \
  --output-dir outputs/remote/overfit_cosine
```

Estimated wall time: **~25-30 min** of compute on the T4 that measured 1.21
s/step for the smaller adapter (the wider adapter is an estimate; `RUN_REPORT.json`
records the real step time). Local verification after bringing the folder back:

```bash
PYTHONPATH=src .venv-ml/bin/python scripts/verify_remote_checkpoint.py \
  --checkpoint outputs/remote/overfit_cosine/checkpoint-00001000 \
  --config configs/training/smolvla_lora_overfit_cosine.yaml \
  --run-report outputs/remote/overfit_cosine/RUN_REPORT.json \
  --bundle-info outputs/remote_bundle/<archive>.bundle_info.json
.venv-ml/bin/python scripts/eval_teacher_forced.py \
  --checkpoint outputs/remote/overfit_cosine/checkpoint-00001000 \
  --dataset data/lerobot/train_v1 --episodes 0,1 \
  --rule configs/evaluation/overfit_rule.yaml
```

`--allow-low-clock` remains a diagnostic-only escape hatch and must not be used
for evidence. The pre-registered rule and bars are unchanged.

### Returned cosine probe run (2026-11-22): result and the clock deviation

The run was executed on a **Tesla T4** from the bundle above and returned as
`outputs/remote/overfit_cosine/` (checkpoints 200/400/600/800/1,000,
`losses.jsonl`, `RUN_REPORT.json`, `preflight.json`, `train.log`,
`gpu_monitor.csv`, `matmul.json`, `network.json`). Every checkpoint's adapter
hash matches the RUN_REPORT, metadata `git_commit` is
`473931e555fa0bf5e9c51a78fab156a13f35ac72` with **`git_dirty=false`**, and the
config hash is `0711b45c…43db`.

| Item | Value |
| --- | --- |
| `overrides` | **`["low_clock"]`** |
| Preflight 10 s matmul SM clock | **median 705 MHz** (min 630, max 915) |
| Training monitor SM clock | **median 1,005 MHz** over 1,227 samples (max power 80.13 W, max temp 79 C) |
| Throttle reasons at preflight | HW Slowdown, SW Power Cap, SW Thermal Slowdown |
| Wall time / median step | 1,242 s (20.7 min) / **1.161 s** |
| Peak VRAM / host RSS | 1,961.7 MiB (max used 2,143 MiB) / 3,972.1 MiB |
| Last-20-step mean loss | **0.0933** (minimum 0.01628 at step 996) |

**This is a labelled low-clock protocol deviation, not a healthy-GPU or
performance result.** The preflight matmul median (705 MHz) was below the
1,000 MHz floor, so the run continued only with `--allow-low-clock` and recorded
the override. The sustained training median (1,005 MHz) was higher than the
preflight matmul reading; both are reported because they differ. The verifier
refuses this run unless `--accept-overrides` is passed, and the decision numbers
are presented as low-clock numbers in `docs/TRAINING.md` section 22.

Verification performed locally:

```bash
PYTHONPATH=src .venv-ml/bin/python scripts/verify_remote_checkpoint.py \
  --checkpoint outputs/remote/overfit_cosine/checkpoint-00001000 \
  --config configs/training/smolvla_lora_overfit_cosine.yaml \
  --run-report outputs/remote/overfit_cosine/RUN_REPORT.json \
  --bundle-info outputs/remote_bundle/sim2real_remote_473931e_20261121T150730Z.tar.gz.bundle_info.json \
  --accept-overrides
```

Result: **passes all file-level checks with the recorded `low_clock` override.**
The pre-registered evaluation on that checkpoint is recorded in
`docs/TRAINING.md` sections 22-23 and `docs/EVALUATION.md`: criterion 1 fails
(0.02283 rad vs 0.010), criteria 2 and 3 pass, and the rule remains unmet.

**Corrected secondary check (2026-11-26).** The first closed-loop measurement
used the dataset position as the episode index, which reset seed 10004 at
generation index 0 instead of its recorded 4 (see `docs/TRAINING.md` section 23).
Re-measured on the recorded scenes, linear, `n_action_steps=10`, 3 deterministic
repeats, 600-step cap, `startup_timeout_s=180`: **seed 10000 (ep0000) 2/3**,
**seed 10004 (ep0004) 1/3**, and the baseline `overfit_remote` checkpoint
**0/12 across four recorded scenes**. The pre-registered secondary condition
(>= 1 of 3 on each of seeds 10000 and 10004) therefore **passes**; the overall
rule still fails on criterion 1. The same section records the ep0008 borderline
artifact (0.05511 m against a 0.055 m radius after a 5.9 mm nudge), which is
excluded from the genuine count.

### Returned 3,000-step budget run (2026-11-27)

Executed on a **Tesla T4** from the bundle above and returned as
`outputs/remote/overfit_cosine_3000/` (checkpoints 500/1,000/1,500/2,000/2,500/
3,000, `losses.jsonl`, `RUN_REPORT.json`, `preflight.json`, `train.log`,
`gpu_monitor.csv`, `matmul.json`, `network.json`). The uploaded archive is kept
at `outputs/remote/overfit_cosine_3000_results.tar.gz` (312,796,243 bytes) after
extraction; it had no `:Zone.Identifier` files.

| Item | Value |
| --- | --- |
| MANIFEST commit | `8496a07…f882` (checked out clean from `repo.bundle`) |
| `overrides` | **`["low_clock"]`** |
| Preflight matmul SM clock | **median 630 MHz** (min 585, max 720) |
| Training monitor SM clock | **median 870 MHz** over 3,869 samples, max power 81.65 W, max 81 C |
| Wall / median step | **3,920 s = 65.3 min** / **1.284 s** |
| Peak VRAM / host RSS | 1,961.7 MiB (max used 2,143 MiB) / 3,956.4 MiB |
| Last-20-step mean loss | **0.0300** (final step 0.01008; minimum 0.00376 at step 2,691) |

The previous run measured 1.161 s/step (58.1 min for 3,000 steps); this one
measured 1.284 s/step because the T4 ran at **870 MHz median (3,869 samples)**
instead of **1,005 MHz (1,227 samples)**, so the recorded wall time is
**65.3 min**. Both figures are kept; both are low-clock numbers, not performance
figures.

Verification performed locally:

```bash
PYTHONPATH=src .venv-ml/bin/python scripts/verify_remote_checkpoint.py \
  --checkpoint outputs/remote/overfit_cosine_3000/checkpoint-00003000 \
  --config configs/training/smolvla_lora_overfit_cosine_3000.yaml \
  --run-report outputs/remote/overfit_cosine_3000/RUN_REPORT.json \
  --bundle-info outputs/remote_bundle/sim2real_remote_8496a07_20261126T161255Z.tar.gz.bundle_info.json \
  --accept-overrides
```

Result: **checkpoint verified**; config `e910e507…94f9`, stats `a25f62ab…1dd5`,
dataset `25339efb…e051da4`, adapter `efb62a49…2cfdcb`, metadata `e4d45cd7…987968a`;
run report and bundle provenance verified; `overrides: ["low_clock"]`.

Pre-registered result (unchanged bars): criterion 1 fails at **0.01479 rad**
(1.48x), criteria 2 and 3 pass, and the recorded-scene closed loop is **3/3 on
seed 10000 and 3/3 on seed 10004** (6/12 genuine across the four scenes, with
ep0008/ep0009 at 0/3; those two episodes are outside `episode_indices: [0, 1]`,
so their 0/3 is generalisation on unseen episodes, not a criterion). The rule
remains unmet; the curve is still falling (~0.71 per doubling), so the next
single change is an 8,000-step run at the same shape. Details in
`docs/TRAINING.md` section 24 and `docs/EVALUATION.md`.
