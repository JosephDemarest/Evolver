# Running on a GPU

The GPU is used to benchmark candidates, not to run the LLM. So Evolver runs on the GPU machine, calls a
backend over the network to write code, and times the result locally.

Tasks use the GPU when `torch.cuda.is_available()` is true, and time with CUDA events. ROCm builds of
PyTorch expose AMD cards through the same `torch.cuda` API, so there is no separate AMD code path.

Check what Evolver can see:

```bash
uv run evolver gpu
```

## Docker or subprocess

The default sandbox image is CPU only. To use a GPU in the sandbox you need an NVIDIA card, the NVIDIA
Container Toolkit, an image with a CUDA build of PyTorch, and one of these:

```bash
export EVOLVER_SANDBOX_GPUS=auto     # use a GPU if one is found
export EVOLVER_SANDBOX_GPUS=all      # always pass --gpus all
```

It is off by default because `docker run --gpus` fails on a host without the toolkit.

`EVOLVER_SANDBOX=subprocess` also reaches the GPU, on any vendor, but candidate code then runs with your
user's full access. Only do that for code you wrote, or on a machine you can afford to lose.

## NVIDIA

```bash
uv sync --extra gpu
uv run evolver gpu
```

On Windows, install a CUDA build of PyTorch from the [PyTorch index](https://pytorch.org/get-started/locally/).
The default wheel there is CPU only.

## AMD on WSL2

This was used with a Radeon RX 7900 XTX and ROCm 6.1. Check AMD's
[ROCm on WSL guide](https://rocm.docs.amd.com/projects/radeon/en/latest/docs/install/wsl/install-radeon.html)
for current versions.

1. On Windows, install the current Adrenalin driver and `wsl --install -d Ubuntu-24.04`.
2. In Ubuntu, install the ROCm runtime with AMD's `amdgpu-install`:

   ```bash
   sudo amdgpu-install -y --usecase=wsl,rocm --no-dkms
   ```

3. Clone Evolver into the Linux filesystem, not `/mnt/c`, and install a PyTorch wheel that matches your
   ROCm version:

   ```bash
   uv venv --python 3.12 && uv pip install -e .
   uv pip install torch --index-url https://download.pytorch.org/whl/rocm6.1
   ```

4. Replace the HSA runtime that ships in the wheel. It targets native Linux and cannot see the GPU under
   WSL, so `torch.cuda.is_available()` stays false until you do this:

   ```bash
   L=$(.venv/bin/python -c "import torch, os; print(os.path.dirname(torch.__file__))")/lib
   mv "$L/libhsa-runtime64.so" "$L/libhsa-runtime64.so.orig"
   cp /opt/rocm/lib/libhsa-runtime64.so.1.2 "$L/libhsa-runtime64.so"
   ```

   Repeat this after every PyTorch upgrade.

After that, use `uv run --no-sync` so uv does not put the default PyTorch wheel back.

On native Linux, skip step 4. RDNA2 cards such as the RX 6900 XT often need
`export HSA_OVERRIDE_GFX_VERSION=10.3.0`.

## KernelBench on the GPU

```bash
git clone https://github.com/ScalingIntelligence/KernelBench ~/KernelBench
export EVOLVER_KERNELBENCH_DIR=~/KernelBench
uv run evolver tasks                                             # every problem is now a kb_* task
uv run evolver init --task kb_l1_<problem>
uv run evolver run  --task kb_l1_<problem> --backend <name> --workers 1
```

Keep `--workers 1` unless you have more than one GPU. Two candidates timed on the same card at once
measure each other. `EVOLVER_GPU_MAX_CONCURRENT=1` enforces that whatever the worker count.

## Several GPU machines

Point them at one Postgres database and they share a queue and a champion. See [DEPLOY.md](DEPLOY.md).
Latencies from different cards are not comparable, so use one task per GPU model.
