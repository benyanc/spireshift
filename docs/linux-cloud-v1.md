# Entity training on Linux (container on the Mac, or a cloud machine)

The Mac setup is unchanged. On the Mac nothing in this document runs unless you start it.
`SPIRESHIFT_PLATFORM` must stay unset there, and the trainer and game workers build and
check their context exactly as before.

## What differs on Linux

The game build is managed .NET, so the same files run on Linux. Only the programs that
execute them change:

| Mac (pinned) | Linux (declared in `configs/entity-learning/linux-platform-v1.json`) |
|---|---|
| .NET runtime 9.0.7 osx-arm64 | .NET runtime 9.0.7 linux-arm64 / linux-x64 |
| frozen node 24.22.1 darwin-arm64 | node 24.22.1 linux-arm64 / linux-x64 |
| `/usr/bin/sandbox-exec` (macOS sandbox) | a shim that checks the profile file exists and runs the game; the container is the isolation, and it holds no personal game profile |
| Python 3.11.14, torch 2.15.0, MPS | Python 3.11.14, torch 2.15.0, CUDA or CPU |

`src/spireshift/entity_platform.py` checks every declared tool byte for byte before any
game starts. The game assembly, host build, Godot stub and helper add-on are the same
files as on the Mac. The node worker still checks their fingerprints when each game
starts.

### Why the Mac takes a snapshot

The frozen-input chain behind each worker's context also pins the machine it ran on:
system, kernel, Python, uv and node executables, and numpy's files. By design it refuses
any other machine, including Linux. So the Mac builds the context once, exactly as a game
worker and the trainer's guard do:

```bash
uv run python -m spireshift.entity_platform snapshot main-v21
```

It saves the context together with the SHA-256 of every file the build read. That is
about 14,300 files and 3.1 GB: recipes, evidence, the frozen game archive, host and
add-on builds and frozen code. It goes in
`artifacts/entity-learning/linux-context/<key>/`. On Linux, the trainer re-hashes that
whole list at start and at end, just as the Mac guard re-checks its frozen inputs, and
the workers load the saved context. A missing or changed file stops the run. A plan
with a new projection, host, game build or add-on needs a new snapshot, which takes
about 30 seconds on the Mac. A new plan that only changes training settings reuses the
existing one.

The repository and the archive must sit at the Mac's absolute paths
(`/Users/benjamin/.codex/.../spireshift` and
`/Users/benjamin/Library/Application Support/SpireShift/frozen-games`), so every pinned
path matches. `scripts/linux/run-container.sh` mounts them that way.

## Checks done (2026-12-13)

- **Same games (arm64 Linux in Docker on the Mac):**
  `python -m spireshift.entity_linux_check mac|linux|compare main-v21 --checkpoint
  artifacts/entity-learning/main-v20/weights/play-r0036.pt` played 68 games on both
  machines: 6 sampled runs, 2 greedy, 1 capped, 11 practice fights and 48 paired branch
  games of every kind. That is 11,809 decisions. **All 68 play the same:** every game
  state, model input, answer, status, fight and choice is equal. Only the model's
  floating-point outputs differ, because the CPU math libraries round differently
  (Accelerate on macOS, OpenBLAS on Linux). The largest gaps were 1.1e-5 in log
  probabilities, 1.1e-6 in values and 7e-7 in branch weights. None of them changed an
  answer. Results are in `artifacts/entity-learning/linux-check-v1/play-r0036/summary.json`.
- **Whole training loop:** `linux-control-v21` is control-v21 in its own area (the same
  worlds and settings, continuing from main-v20's latest state). It ran both rounds in the
  container with 4 processes, fitting on the CPU. Both rounds match the Mac's control-v21
  exactly: 8 games each, the same floors (26.375, 27.75), act clears, decisions (2,975,
  3,407), practice results and pairs (0, 24), with no failures. `control-check
  linux-control-v21` passes. The CPU fit took 11–14 minutes a round against 20–25 seconds
  on MPS, so a cloud run needs the GPU (or many cores) for fitting.
- **x86 (amd64):** the image builds, and its tools are pinned in the declaration. The
  game could not be checked on the Mac. Under Docker's x86 emulation every .NET game
  process aborted at start (SIGABRT, 21 of 21; `summary-linux-amd64.json`). That is a
  limit of the emulator, not a game difference. So the first job on an x86 cloud machine
  is the same check, natively:
  `scripts/linux/run-container.sh cuda python -m spireshift.entity_linux_check linux main-v21 --checkpoint artifacts/entity-learning/main-v20/weights/play-r0036.pt`,
  then `compare --linux-side linux-amd64` on the Mac. Upload the check folder
  (`jobs.pkl`, `mac.pkl`) with the packing list. After that, run `linux-control-v21`.
- **Mac unchanged:** with the final code, the Mac replayed the check's first two games
  byte for byte (`mac-smoke-after-port`). It still uses its own pinned runtime, node,
  sandbox and checks. `SPIRESHIFT_PLATFORM` is refused on the Mac.

## Running it

### In Docker on the Mac (for checks only; it is slower than native)

```bash
scripts/linux/build-image.sh cpu
scripts/linux/run-container.sh cpu python -m spireshift.entity_training train linux-control-v21 --processes 4
```

Docker Desktop's VM has about 8 GB here, so keep to 4 processes. Do not run it while a
Mac training run is going: heavy load caused game failures before.

### On a cloud machine (x86 + NVIDIA GPU)

1. On the Mac: `uv run python -m spireshift.entity_platform snapshot <plan>`.
2. Make the packing list (already done for main-v21 in the snapshot folder):
   `uv run python -m spireshift.entity_platform pack <plan> --traces <trace folder> --exclude <check output folders>`.
   The trace folder comes from running the plan's Linux control with
   `SPIRESHIFT_DOCKER_ENV="-e SPIRESHIFT_TRACE_OPENS=<folder>"`.
   This writes `upload-repository.txt` and `upload-archive.txt`. For main-v21 (and
   linux-control-v21) that is 13,413 repository files (1.7 GB) and 436 archive files
   (2.4 GB). The lists cover what the check read: the snapshot's frozen inputs, the
   training sources, human-run critic examples and main-v20's latest state. To continue
   a run already started on the Mac, also upload its own area (for example
   `artifacts/entity-learning/main-v21/`).
3. On the cloud machine, use an image with Docker and the NVIDIA container toolkit
   (for example AWS's "Deep Learning Base" AMI). Then:
   ```bash
   sudo mkdir -p /Users/benjamin/.codex/.chatgpt-projects/g-p-6aadf2d496f48191b3d64a1e8aac269a "/Users/benjamin/Library/Application Support/SpireShift"
   sudo chown -R $USER /Users/benjamin
   git clone <repo> /Users/benjamin/.codex/.chatgpt-projects/g-p-6aadf2d496f48191b3d64a1e8aac269a/spireshift
   ```
4. From the Mac, upload the files the lists name, about 4.1 GB. Data going into the cloud is free:
   ```bash
   rsync -aR --files-from=<folder>/upload-repository.txt ./ host:<same repo path>/
   rsync -aR --files-from=<folder>/upload-archive.txt / host:/
   ```
5. On the cloud machine:
   ```bash
   scripts/linux/build-image.sh cuda
   scripts/linux/run-container.sh cuda python -m spireshift.entity_training train linux-control-v21 --processes 32
   ```
   Run the control check first, then the main plan with `--processes` set to about the
   machine's core count (the plan file caps it; see below).
6. Bring the run area back with `rsync -a host:<repo>/artifacts/entity-learning/<area>/ ...`.
   It can then continue on the Mac.

### Before the first cloud run

- On Linux `--processes` may go up to 256 (the Mac stays at 16). Games start at most
  `SPIRESHIFT_STARTUP_SLOTS` at a time; the default is one slot per 4 cores (the Mac keeps
  3). Pass it with `SPIRESHIFT_DOCKER_ENV="-e SPIRESHIFT_STARTUP_SLOTS=24"`.
- The GPU fit path (`cuda`) has not run yet. Only CPU and MPS fits have. The control
  check on the cloud machine is its first test.
- Weights and the full optimizer state keep the same format, and `torch.load(map_location="cpu")`
  loads them on any device.

## Licence

No Steam or Mega Crit term found covers cloud use either way. Keep the game archive only
on private machines you control. Never put it in a shared image, public bucket or
registry. The Docker image itself contains no game files; they are mounted.
