# CUDA-Accelerated ML Kernels

A collection of CUDA kernels for common machine-learning operations, written to explore how memory access patterns, shared-memory caching, and thread-level tiling affect GPU performance.

The repository includes standalone programs for:

- **SAXPY** — computes `z = alpha * x + y` for FP32 vectors.
- **SGEMM** — computes `C = alpha * (A @ B) + beta * C` for row-major FP32 matrices, with a CPU reference and five progressively optimized CUDA kernels.
- **Depthwise Conv1D** — applies same-padded, per-channel 1D convolution to FP32 tensors using short odd-length filters.

Each executable initializes its own inputs, runs the selected implementation, checks the result against a reference, and reports kernel runtime.

## Implementations

### SAXPY

The SAXPY program uses a one-dimensional CUDA grid with one thread per output element. It handles input lengths that are not exact multiples of the block size.

### SGEMM

The SGEMM driver provides six selectable implementations:

| Number | Implementation | Main idea |
| ---: | --- | --- |
| `0` | Sequential CPU | Reference implementation |
| `1` | Naive CUDA | One output element per thread |
| `2` | Global-memory coalescing | Maps adjacent threads to adjacent output columns |
| `3` | Shared-memory cache | Tiles both input matrices in shared memory |
| `4` | 1D thread tiling | Computes multiple output rows per thread |
| `5` | 2D thread tiling | Computes an output tile per thread using register accumulators |

Every SGEMM result is checked against cuBLAS. The driver also prints the runtime relative to cuBLAS for the chosen matrix dimensions.

### Depthwise Conv1D

The convolution kernel accepts an input of shape `(B, D, L)`, filters of shape `(D, K)`, and a bias of shape `(D)`. It uses stride 1, dilation 1, and `K / 2` implicit zero-padding so the output has the same shape as the input. Supported filter lengths are odd values up to 5.

The test harness also builds a PyTorch extension from the same kernel and compares its correctness and performance with `torch.nn.Conv1d` using `groups=D`.

## Requirements

- A CUDA-capable NVIDIA GPU
- NVIDIA CUDA Toolkit with `nvcc` and cuBLAS
- `clang++` (the compiler selected by the included `Makefile`)
- GNU Make
- Python 3.10 or newer
- Python packages in `requirements.txt` (`torch` and `prettytable`)
- Nsight Systems (`nsys`) for profiling GPUs with compute capability 7.0 or newer, or `nvprof` for older GPUs

The supplied configuration helper recognizes NVIDIA compute capabilities through 8.6.

## Build

Clone the repository and compile all three executables:

```bash
git clone https://github.com/jqzhou233/CUDA-Accelerated-ML-Kernels.git
cd CUDA-Accelerated-ML-Kernels
make
```

This creates `saxpy`, `sgemm`, and `conv1d` in the repository root. To remove them and rebuild from scratch:

```bash
make clean
make
```

To inspect register and shared-memory usage during compilation, uncomment the `--ptxas-options=-v` line in the `Makefile` and rebuild.

## Usage

### SAXPY

```bash
./saxpy -n 1000000
```

`-n` sets the number of elements in each vector. The default is 100,000,000 elements.

### SGEMM

```bash
./sgemm 5 -M 1024 -K 1024 -N 1024
```

The positional argument selects an implementation from `0` through `5`. Matrices have shapes `A: M x K`, `B: K x N`, and `C: M x N`. All three dimensions default to 4096.

For example, compare the shared-memory and 2D thread-tiled kernels on the same input:

```bash
./sgemm 3 -M 1024 -K 1024 -N 1024
./sgemm 5 -M 1024 -K 1024 -N 1024
```

### Depthwise Conv1D

```bash
./conv1d -B 1 -D 2048 -L 4096 -K 3
```

The flags specify batch size, channel depth, signal length, and filter length. Run any executable with `-h` to see its complete command-line help.

The default problem sizes are intentionally large for performance measurement and can require substantial host and GPU memory. Start with the smaller examples above when checking a new setup.

## Testing and benchmarking

Create a Python environment and install the test dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Build the executables, then run an individual suite:

```bash
make
python3 run_tests.py saxpy_correct
python3 run_tests.py sgemm5
python3 run_tests.py conv1d_correct
```

Available suite selectors are:

| Selector | What it runs |
| --- | --- |
| `saxpy_correct` | SAXPY correctness across several vector sizes |
| `saxpy_perf` | Profile a 10-million-element SAXPY run |
| `sgemm_all` | Correctness tests for SGEMM implementations 0–5 |
| `sgemm0` … `sgemm5` | Correctness and detailed performance for selected implementations |
| `sgemm_perf` | Performance comparison for all SGEMM implementations |
| `nondivisible` | SGEMM correctness with dimensions that do not divide the tile sizes |
| `conv1d_correct` | Depthwise Conv1D correctness across supported shapes and filters |
| `conv1d_perf` | PyTorch correctness and performance comparison |
| `all` | All correctness and performance suites |

Multiple selectors can be passed in one command. With no selector, the test runner defaults to `all`:

```bash
python3 run_tests.py saxpy_correct sgemm3 nondivisible
python3 run_tests.py
```

Performance suites invoke `nsys` or `nvprof` automatically and may take significantly longer than a single executable run. `conv1d_perf` also compiles the PyTorch CUDA extension on first use.

The included `make check ...` target forwards selectors to `run_tests.py`, but it expects a course-specific virtual environment at `~/cs1390-venv`. Use the direct Python commands above for a portable local setup, or update that path in the `Makefile`.

## GPU configuration

Use the helper script to print occupancy-related limits for the active GPU:

```bash
python3 query_config.py
```

The script reports values such as threads and warps per multiprocessor, shared memory, register capacity, and maximum block size for the detected compute capability.

On Brown's Hydra cluster, `./interact` can be used to request an interactive GPU session before building or testing. This helper is cluster-specific and requires Slurm.

## Repository layout

```text
.
├── vector_addition/
│   └── saxpy.cu                 # SAXPY kernel and standalone driver
├── matrix_multiply/
│   ├── kernels.cuh              # CPU and CUDA SGEMM implementations
│   └── sgemm.cu                 # SGEMM driver and cuBLAS validation
├── depth_conv1d/
│   ├── conv1d_kernel.cuh        # Depthwise Conv1D CUDA kernel
│   ├── conv1d_cuda.cu           # Standalone Conv1D driver
│   └── conv1d_pytorch.cu        # PyTorch extension binding
├── cuda_error.cuh               # CUDA and cuBLAS error handling
├── perf.py                      # FLOP and memory-traffic calculations
├── query_config.py              # GPU resource-limit lookup
├── run_tests.py                 # Correctness and performance suites
└── Makefile
```
