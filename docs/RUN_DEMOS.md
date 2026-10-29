# Running the demos

English | [简体中文](RUN_DEMOS.zh-CN.md)

This guide distinguishes three different operations: playing an existing video, using a running microphone demo, and starting a GPU allocation. Opening a local URL does not allocate GPUs.

## 1. Watch an existing recording

Open either MP4 under [assets/demos](../assets/demos/). No model, Conda environment, SSH connection or GPU is required. Both files include input speech and generated output.

## 2. Use an already started HPC3 demo

The operator must first supply the current run's verified local URL and end time. Default historical mappings are:

| Version | Local address when its tunnel is running | Input |
| --- | --- | --- |
| dh-engine r13 | `http://127.0.0.1:18580/` | Click **开始对话**, allow the microphone, speak; speak over an answer to interrupt; **结束** ends the conversation. |
| LiveAct r6b | `http://127.0.0.1:18190/` | Connect/start a session, then **开启语音**. |
| MuseTalk R8c | `http://127.0.0.1:18224/` | Start a session and enable the microphone; recorded-input controls are a separate test mode. |

Use headphones for controlled tests and keep the browser visible. A refused local connection usually means the matching job/tunnel is not running; a static poster is not proof of generation. Do not substitute a different server behind the same URL.

The **CPU校准 / 固定录音** client is for deterministic testing. Its “输入这段录音” button sends a prerecorded test input; it does not enable your physical microphone.

## 3. Start development from the clone

The application source is now in [demos/](../demos/README.md). Teammates do not need a separate machine to obtain it. Each version has development entry points, dependency notes and source locks.

```bash
conda env create -f environment-cpu.yml
conda activate fyp-avatar-cpu
python -B tools/check_demo_sources.py
git switch -c feature/continuity-change
```

This verifies source without starting models. For r13, edit `demos/dh-engine-r13/app/engine/`, `app/web/` or `app/third_party/liveact/`; HPC3 adaptations are under its `hpc3/` directory. r6b and R8c have separate application directories.

Existing frozen server runtimes remain available for reproduction and acceptance. Models, Conda, containers and permitted reference media must still be installed/configured. Historical scripts retain original paths and strict job identity checks; old job bindings cannot be copied to a new allocation. A fresh-machine cold install, cache rebuild and self-service allocation have not been independently qualified; that is distinct from missing application source.

## 4. Operator workflow for a fresh launch

1. Obtain permitted access to the exact prepared runtime and dependency inventory. Verify its manifest and actual CPU imports without a GPU. Preserve the frozen application; make a **new run/operation directory**.
2. Create the per-run budget approval and job binding using the shared mixed-rate ledger. Count all held reservations as well as money already spent. A terminated job cannot be resumed.
3. Before requesting/releasing GPUs, validate the actual extension-controlled browser audio/video, recording save, reconnection and visible rendering. Do not use a native window interface.
4. Submit **held first** with a hard duration and `--no-requeue`, then inspect the exact job. Use normal HPC3 allocation checks, verified device UUIDs and the prepared Conda/container runtime.
5. Release only while supervised. If resources are not available soon, re-hold and verify no GPU is allocated. Never leave a startable pending allocation unattended.
6. Once running, start the run's supervisor, wait for model warmup plus real service readiness, and establish its verified tunnel. Use the microphone URL above only after actual audio/video acceptance.
7. Save recordings/events inside the project, stop that exact job, verify terminal accounting plus empty queue, settle actual time and close only that job's tunnel.

**Current limitation:** this clone does not contain a reviewed self-service launcher for a fresh historical allocation. The retained operators are bound to earlier job/reservation identities and old ceilings; they must not be copied into a README “one-click start” recipe or have their safeguards disabled. Fresh launch/re-recording preparation remains an operator task. Teammates can now edit the imported application source; a fresh deployment still needs configured external dependencies and a current allocation.

### Safe inspection example on the original operator machine

In PowerShell, set the workspace path locally, then use its existing Conda Python:

```powershell
$FypWorkspace = Read-Host 'Path to the prepared parent FYP workspace'
$FypPython = Join-Path $FypWorkspace 'environments/liveact-validation/python.exe'
$R13Operator = Join-Path $FypWorkspace 'deployment/dh-engine-r13-recording-20261028-r1/full_operator_r13.py'
& $FypPython -X utf8 -I -B $R13Operator budget
& $FypPython -X utf8 -I -B $R13Operator status
```

These inspect the stored binding; they do not launch a new demo. The duplicate r13 recording allocation associated with this wrapper was cancelled with zero allocated time. Do not run its old `submit-held` or treat `release` as a restart. A fresh operator needs its own reviewed binding and budget. Older r6b/R8c operators also use earlier budget assumptions.

Ending a browser conversation, closing a tab or shutting a tunnel does **not** necessarily release the Slurm allocation. The terminal/empty-queue receipt is the completion criterion.

## 5. Public-source candidates

The public track is a different runtime; it does not recreate the historical r13 from the Git clone. See [PUBLIC_BASELINES](PUBLIC_BASELINES.md) for exact dependency records.

The following prepares commands/configuration only, after sources, models and the Conda prefixes have been installed under an independent Linux runtime root:

```bash
python -m tools.prepare_runtime --runtime-root /path/to/prepared-public-runtime --run-directory /path/to/prepared-public-runtime/runs/new-run
```

It deliberately does not execute the plan. The login node is not an inference node. Its GPU-slot placeholders still require allocation-relative identity mapping and supervised startup. Full public three-model GPU/browser qualification remains pending.
