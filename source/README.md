# MWDLP C Inference Library

High-performance C streaming inference library for MWDLP (Multi-Band WaveRNN with Data-Driven Linear Prediction) neural vocoder.

**Tested on:** Ubuntu (GCC, Clang).

## Model Architecture

| Component | Details |
|---|---|
| **Sample rate** | 24 kHz |
| **Mel channels** | 80 |
| **Subbands** | 6 (PQMF 6-band) |
| **μ-law quantization** | 10-bit (Q=1024, QH=32) |
| **AR steps per frame** | 40 |
| **Output per frame** | 240 audio samples (40 × 6) |

### Neural Network

```
mel (80) → feat_in (80)
         → Conv1D (K=7, non-causal) + GLU + residual
         → feat_embed (320) + LayerNorm
         → GRU A (1024, sparse recurrent) → GRU B (32) → Coarse DuaLinear
         → GRU C (32) → Fine DualFC (LPC delta) → PQMF synthesis
```

### SIMD Acceleration

| Platform | Backend | Vector Width |
|---|---|---|
| x86_64 (AVX2 + FMA) | `vec_avx.h` | 256-bit (8 floats) |
| ARM (NEON) | `vec_neon.h` | 128-bit (4 floats) |
| Fallback | `vec_scalar.h` | — |

## Build

### Prerequisites

- CMake ≥ 3.10
- C11 compiler (MSVC, GCC, Clang)
- AVX2-capable CPU (or disable with `-DMWDLP_ENABLE_AVX=OFF`)

### Quick Start

```bash
mkdir build && cd build
cmake ..
cmake --build . --config Release    # Visual Studio generator
cmake --build .                      # Makefile / Ninja
```

### CMake Options

| Option | Default | Description |
|---|---|---|
| `MWDLP_ENABLE_AVX` | `ON` | Enable AVX2 + FMA (x86_64) |
| `MWDLP_ENABLE_NEON` | `ON` | Enable NEON (ARM) |
| `MWDLP_ENABLE_SCALAR` | `ON` | Enable scalar fallback |
| `CMAKE_BUILD_TYPE` | `Release` | Build type (single-config generators) |

### Output

| Platform | Library File |
|---|---|
| Windows (MSVC) | `build/Release/mwdlp.dll` |
| Linux | `build/libmwdlp.so` |
| macOS | `build/libmwdlp.dylib` |

### Generate Weights

The weight data (`nnet_data.c` / `nnet_data.h`) and model config (`model_config.h`) are auto-generated from a trained PyTorch checkpoint:

```bash
python extract_weights.py <path/to/checkpoint.pth> .
```

This also generates the mel normalization parameters (`mel_gain`, `mel_bias`).

## API Reference

All functions are `extern "C"` with `MWDLP_API` export. Include `mwdlp.h`.

### Lifecycle

```c
MWDLPContext* ctx = mwdlp_create();   // allocate + initialize
mwdlp_reset(ctx, init_frame);          // reset for new utterance
mwdlp_free(ctx);                       // free all resources
```

### Synthesis

```c
// Per-frame streaming synthesis (call once per mel frame)
int n = mwdlp_synthesize_frame(ctx, mel_frame, output, sampling_method);
// Returns: 0 (warm-up) or SAMPLES_PER_FRAME (240)

// Drain remaining output after last mel frame
int n = mwdlp_flush(ctx, output, sampling_method);
// Returns: 0 or SAMPLES_PER_FRAME (240)
```

**Sampling methods** (see [Sampling](#sampling-methods)):

| Value | Name | Description |
|---|---|---|
| 0 | Mix | Coarse=softmax(τ=0.5), Fine=gumbel |
| 1 | Max | Argmax (deterministic) |
| 2 | Gumbel | Gumbel-max (stochastic) |
| 3 | Softmax | Coarse=softmax(τ=0.5), Fine=softmax(τ=0.7) |

### Version

```c
const char* ver = mwdlp_full_version();
// e.g. "0.2.0 (5a3da3e, main, 2026-05-27)"
```

## Python Usage

```python
import numpy as np
from inference import MWDLPInference

engine = MWDLPInference()

mel = np.load("input_mel.npy")                    # shape (frames, 80)
audio = engine.synthesize(mel, sampling_method=2)  # gumbel sampling

# Output: float32 numpy array at 24 kHz
```

## File Layout

```
source/
├── mwdlp.h              # Public API header
├── model.h              # Context struct definition
├── model_config.h       # Model hyperparameters (auto-generated)
├── model.c              # Streaming inference implementation
├── nnet.h               # Neural network layer types + kernel declarations
├── nnet.c               # Dense, GRU, Conv1D, LayerNorm, sampling, μ-law
├── nnet_data.h          # Weight extern declarations (auto-generated)
├── nnet_data.c          # Weight data (auto-generated, ~38MB)
├── arch.h               # Compiler detection, alignment, utility macros
├── vec_avx.h            # AVX2 SIMD vector kernels
├── vec_neon.h           # NEON SIMD vector kernels
├── vec_scalar.h         # Scalar fallback kernels
├── gumbel_table.h       # Pre-computed Gumbel noise table
├── inference.py         # Python ctypes wrapper + CLI
├── extract_weights.py   # PyTorch checkpoint → C weight exporter
├── CMakeLists.txt       # Build system
├── git_version.h.in     # Git version template (CMake configured)
└── README.md            # This file
```

## Demo

The `demo/` directory (at project root) contains synthesis examples for different sampling methods:

| File | Description |
|---|---|
| `XXXX.npy` | Input mel spectrogram |
| `XXXX.wav` | Ground truth audio |
| `XXXX_gen-sampling0.wav` | Mix: coarse=softmax(τ=0.5), fine=gumbel |
| `XXXX_gen-sampling2.wav` | Gumbel sampling |
| `XXXX_gen-sampling3.wav` | Softmax: coarse(τ=0.5), fine(τ=0.7) |

## Performance

Typical performance on an AVX2-capable CPU (single-threaded):

| Metric | Value |
|---|---|
| RTF | ~0.3–0.5 |
| First-frame latency | ~4–6 ms |
| Output latency | 10 ms per frame (240 samples @ 24 kHz) |

Run `python inference.py --mel <file.npy>` to measure RTF and latency on your hardware.
