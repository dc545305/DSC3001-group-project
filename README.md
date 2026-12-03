# Quantization benchmark pipeline

This project compares an FP16 baseline, AWQ, GPTQ, and several simulated FP4
rounding strategies. All benchmark runs share the same generation, telemetry,
WikiText-2 perplexity, and BoolQ evaluation helpers. FP4 sweeps evaluate BoolQ
at the configured percentage interval and always on their final point.

FP4 weights are packed for storage and reconstructed as FP16 for inference.
These results do **not** measure execution with native FP4 inference kernels.
AWQ runs without fused layers and GPTQ disables the ExLlama backends, so their
latencies describe the configured fallback paths rather than optimized kernels.

## Project layout

- `config/benchmark.yaml` — model, dataset, generation, quantization, sweep,
  evaluation, profiler, and output settings.
- `src/benchmark_core.py` — shared model loading, evaluation, profiling, and
  result-writing functions.
- `src/fp4_runner.py` — shared FP4 sweeps and the extracted random-rounding
  selection routine.
- `scripts/pipeline.py` — main entry point; comment out any method call in its
  final block to skip that method.
- `scripts/baseline_awq_gptq.py` — grouped entry point for baseline, AWQ, and
  GPTQ.
- `scripts/fp4_*.py` — distinct FP4 random, boundary-exclusion,
  projection-exclusion, and selective-rounding entry points.

## Linux / AWS EC2 setup

Use an EC2 instance with an NVIDIA GPU and a compatible NVIDIA driver. The
benchmark expects exactly one visible GPU and a working `nvidia-smi`. Python
3.10 or 3.11 is recommended. Before run the test, if you are using EC2, I
recommend you to start a cheap instance to prepare all codes, then switch to
some expensive instances. For example, use a `t3.micro` first. Based on 
my experience, instances with 0.5GiB memory is not enough to handle the
environment building. 

If `python3.11` is not ready, please run the following code to prepare your Python before you start the next step:

```bash
sudo apt update
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev build-essential
```

Notice that some codes might failed. If failed, please `Ctrl+C` to stop it, then run again.

AWQ uses Triton, which compiles a helper against the Python development headers. If Python 3.11 is already installed, install the missing headers and compiler tools with `sudo apt install -y python3.11-dev build-essential`.

If using Python 3.10 instead, install the matching `python3.10-dev` package. From this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
BUILD_CUDA_EXT=0 python -m pip install -r requirements.txt
```

The requirements pin PyTorch and install AutoAWQ/AutoGPTQ with their CUDA
extensions disabled. PyArrow is constrained to 15.x to stay compatible with
the NumPy 1.x requirement. The PyTorch Linux wheel supplies its CUDA runtime
dependencies; the host still needs a compatible NVIDIA driver. If updating an
existing environment, rerun the requirements install command above so pip
replaces any incompatible PyArrow version.

Install any custom model **Python package/code** into this same environment
while it is activated:

```bash
python -m pip install -e /path/to/your/custom-model-code
```

Keep model weight files and Hugging Face caches outside `.venv` (for example,
on an EBS volume). Point `model.id` in `config/benchmark.yaml` to the Hugging
Face model ID or local model directory. Install any dependencies required by
your custom model package into the activated environment as well.

## Configure and run

Edit `config/benchmark.yaml` to select the model and adjust all benchmark
hyperparameters. Important settings include:

- Generation prompts, repetitions, and maximum generated tokens.
- WikiText-2 token limit and perplexity window size.
- BoolQ `interval_percent`. For example, `10` measures every 10 percentage
  points; the final point of each FP4 sweep is always measured regardless of
  this interval.
- AWQ/GPTQ quantization and calibration settings.
- FP4 group/chunk sizes, random seed, and sweep range. Random rounding is run
  only by `fp4_random_rounding`; the other FP4 variants use lowest-error
  rounding.
- `fp4.profile_fractions` and `fp4.profile_final` for selecting which FP4 sweep
  points receive profiler reports.

The pipeline runs each call left enabled in `scripts/pipeline.py`. For example,
to skip baseline testing, comment out `baseline()` in that file. Run the
pipeline from this directory with one visible GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.pipeline
```

Each method creates a unique directory under `output.directory`. A method
runner can also be started directly, for example:

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.baseline_awq_gptq
CUDA_VISIBLE_DEVICES=0 python -m scripts.fp4_random_rounding
CUDA_VISIBLE_DEVICES=0 python -m scripts.fp4_exclude_boundary
CUDA_VISIBLE_DEVICES=0 python -m scripts.fp4_exclude_projections
CUDA_VISIBLE_DEVICES=0 python -m scripts.fp4_selective_rounding
```

The grouped baseline/AWQ/GPTQ entry point runs all three tests. FP4 selection
modes are set under `fp4.methods` in the YAML file: only `random` uses random
rounding; the boundary, projection, and selective variants use lowest-error
rounding. Sweeps can take a long time and use temporary checkpoints, which are
deleted after each evaluated point.

## Results and profiler reports

Each method's output directory contains:

- `quantization_benchmark_results.csv` — aggregate metrics.
- `quantization_benchmark_runs.csv` — per-prompt, per-repetition generation
  measurements.
- `benchmark_details.json` — run metadata and BoolQ results.
- `profiler/` — profiler output in the baseline and FP4 method directories for
  selected points when `profiler.enabled` is true. AWQ and GPTQ are not
  currently profiled.

Profiler collection is a separate generation pass and is excluded from timed
benchmark repetitions. Each profiled point writes a Chrome trace (`*.trace.json`)
for Chrome tracing tools and a readable text summary sorted by CPU and CUDA
operator time (`*.summary.txt`). Traces include CPU and CUDA activities, shapes,
and memory events; profiler overhead means they should be used to investigate
where time is spent, not as the reported latency.

AWQ and GPTQ latency can be investigated further by comparing their per-run
CSV timings with their operator implementation and profiler traces from the
FP16/FP4 paths. If profiling those backends is needed later, add them to the
same isolated profiling selection rather than mixing profiler overhead into
timed runs.
