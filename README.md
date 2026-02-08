# NVIDIA DALI Custom Operator Development

> Build, compile, and integrate custom C++/CUDA GPU operators into NVIDIA DALI data pipelines.

## Overview

### What is this?

A complete workflow for extending [NVIDIA DALI](https://github.com/NVIDIA/DALI) with custom operators written in C++ and CUDA. When DALI's built-in operator library doesn't cover a specific data transformation, this project shows you how to implement one from scratch and load it into a Python pipeline at runtime.

### Why use this?

DALI ships with hundreds of image, video, and audio operators, but real-world projects often need domain-specific transformations — custom histogram computations, proprietary data format parsing, specialized augmentations, or hardware-specific kernels. Writing these as native DALI operators (rather than falling back to CPU-side Python) keeps the entire data pipeline on the GPU, avoiding host-device transfer overhead and maintaining throughput.

### When to use this?

Use this workflow when:

- You need a data transformation that doesn't exist in DALI's built-in operator set
- You have a Python preprocessing step that is a bottleneck and want to move it to GPU
- You want your custom transformation to participate in DALI's graph optimization and pipelining

**Example use cases:**

- Computing custom image statistics (histograms, entropy, frequency analysis)
- Implementing domain-specific augmentations (medical imaging, satellite imagery)
- Parsing proprietary binary data formats directly on GPU
- Integrating existing CUDA kernels into a DALI preprocessing pipeline

---

## Quick Start

### Prerequisites

- **GPU**: NVIDIA GPU with compute capability 8.0+ (Ampere or newer)
- **CUDA Toolkit**: 11.x or 12.x
- **CMake**: 3.25.2+
- **C++ Compiler**: GCC with C++20 support
- **Python**: 3.10+
- **NVIDIA DALI**: Installed via pip (see below)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-dali-custom-operator-development.git
cd workflow-nvidia-dali-custom-operator-development

# Install DALI (choose the version matching your CUDA toolkit)
pip install nvidia-dali-cuda120    # For CUDA 12.x
# pip install nvidia-dali-cuda110  # For CUDA 11.x

pip install -r requirements.txt
```

### Build the operators

```bash
python scripts/build.py
```

This compiles all custom operators into shared libraries under `build/`.

### Run a pipeline

```bash
python scripts/run_pipeline.py \
    --plugin build/libnaivehistogram.so \
    --images /path/to/jpeg/images \
    --n-bins 24 \
    --batch-size 4
```

---

## Project Structure

```
workflow-nvidia-dali-custom-operator-development/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml                 # Default pipeline and build parameters
├── build_system/
│   └── CMakeLists.txt               # Top-level CMake for building all operators
├── src/
│   └── operators/
│       ├── naive_histogram/         # GPU histogram operator (example)
│       │   ├── naive_histogram.h    # Operator class definition
│       │   ├── naive_histogram.cc   # Schema registration
│       │   ├── naive_histogram.cu   # CUDA kernel implementation
│       │   └── CMakeLists.txt       # Per-operator build config
│       └── custom_copy/             # CPU copy operator (minimal template)
│           ├── custom_copy.h        # Operator class definition
│           ├── custom_copy.cc       # Implementation + schema registration
│           └── CMakeLists.txt       # Per-operator build config
├── scripts/
│   ├── build.py                     # Build script (wraps CMake)
│   ├── run_pipeline.py              # Run a pipeline with a custom operator
│   └── validate_operator.py         # Validate operator against NumPy reference
├── tests/
│   └── test_naive_histogram.py      # pytest test suite
└── examples/
    ├── histogram_pipeline.py        # End-to-end histogram example
    └── custom_copy_pipeline.py      # End-to-end CPU copy example
```

**Why this structure?** Custom DALI operators are C++/CUDA shared libraries loaded at runtime by Python pipelines. The repository separates concerns into: operator source code (`src/operators/`), build configuration (`build_system/`), Python entry points (`scripts/`), and usage examples (`examples/`). Each operator has its own directory with a self-contained CMakeLists.txt so it can be built independently or as part of the full project.

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `n_bins` | Number of histogram bins for NaiveHistogram | `24` |
| `batch_size` | Samples per mini-batch | `4` |
| `num_threads` | CPU worker threads for pipeline | `4` |
| `device_id` | GPU device index | `0` |
| `cuda_architectures` | Target GPU compute capabilities | `"80;90"` |

See `config/default.yaml` for the full configuration reference.

---

## Detailed Usage

### Step-by-Step: Creating a Custom Operator

The workflow follows six steps:

#### 1. Define the Operator Class

Create a C++ class inheriting from `dali::Operator<Backend>`. Implement three methods:

- **Constructor**: Extract parameters from `OpSpec`
- **`SetupImpl`**: Declare output tensor shapes and types
- **`RunImpl`**: Execute the computation

```cpp
template<typename Backend>
class MyOperator : public ::dali::Operator<Backend> {
 public:
  explicit MyOperator(const ::dali::OpSpec &spec)
      : ::dali::Operator<Backend>(spec),
        my_param_(spec.GetArgument<int>("my_param")) {}

 protected:
  bool SetupImpl(std::vector<::dali::OutputDesc> &output_desc,
                 const ::dali::Workspace &ws) override;
  void RunImpl(::dali::Workspace &ws) override;

 private:
  int my_param_;
};
```

See: `src/operators/naive_histogram/naive_histogram.h`

#### 2. Register the Operator Schema

Use `DALI_SCHEMA` and `DALI_REGISTER_OPERATOR` macros to make the operator callable from Python:

```cpp
DALI_SCHEMA(MyOperator)
    .DocStr("Description of what this operator does.")
    .AddOptionalArg("my_param", "Parameter description", 42)
    .NumInput(1)
    .NumOutput(1);

DALI_REGISTER_OPERATOR(MyOperator, MyOperator<GPUBackend>, GPU);
```

The schema name determines the Python name: `MyOperator` becomes `fn.my_operator()`.

See: `src/operators/naive_histogram/naive_histogram.cc`

#### 3. Implement the Computation Kernel

For GPU operators, write a CUDA kernel and launch it from `RunImpl`:

```cpp
__global__ void my_kernel(const uint8_t *input, int size, int32_t *output) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= size) return;
    // ... computation ...
}

template<>
void MyOperator<GPUBackend>::RunImpl(Workspace &ws) {
    const auto &input = ws.Input<GPUBackend>(0);
    auto &output = ws.Output<GPUBackend>(0);
    // Launch kernel on the workspace's CUDA stream
    my_kernel<<<grid, block, 0, ws.stream()>>>(/* args */);
}
```

See: `src/operators/naive_histogram/naive_histogram.cu`

#### 4. Build as a Shared Library

```bash
# Build all operators
python scripts/build.py

# Build a single operator
python scripts/build.py --operator naive_histogram

# Target specific GPU architectures
python scripts/build.py --cuda-arch "70;80;90"
```

See: `build_system/CMakeLists.txt`

#### 5. Load and Use in a Pipeline

```python
import nvidia.dali.plugin_manager as plugin_manager
from nvidia.dali import pipeline_def
import nvidia.dali.fn as fn

plugin_manager.load_library("build/libnaivehistogram.so")

@pipeline_def
def my_pipeline():
    jpegs, labels = fn.readers.file(file_root="/data/images", name="Reader")
    images = fn.decoders.image(jpegs, device="mixed", output_type=DALIImageType.GRAY)
    histograms = fn.naive_histogram(images.gpu(), n_bins=24)
    return histograms
```

See: `examples/histogram_pipeline.py`

#### 6. Validate the Operator

```bash
python scripts/validate_operator.py \
    --plugin build/libnaivehistogram.so \
    --images /path/to/jpeg/images \
    --n-bins 24
```

This compares the operator output against a NumPy reference implementation.

### Adding a New Operator

1. Create a new directory under `src/operators/your_operator/`
2. Add `.h`, `.cc`, and optionally `.cu` files following the patterns above
3. Add a `CMakeLists.txt` (copy from an existing operator and modify)
4. Add the operator to `build_system/CMakeLists.txt`
5. Build and test

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

Tests require a compiled plugin and test images. Set `DALI_EXTRA_PATH` to the DALI test data directory, or place JPEG files in the `examples/` directory.

### Building Individual Operators

Each operator under `src/operators/` has its own `CMakeLists.txt` and can be built independently:

```bash
python scripts/build.py --operator naive_histogram
python scripts/build.py --operator custom_copy
```

---

## References

- [NVIDIA DALI GitHub Repository](https://github.com/NVIDIA/DALI)
- [DALI Documentation](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/index.html)
- [DALI Custom Operators Guide](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/examples/custom_operations/index.html)
- [DALI Python API Reference](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/supported_ops.html)

---

## License

This project contains code adapted from [NVIDIA DALI examples](https://github.com/NVIDIA/DALI), licensed under the Apache License 2.0.
