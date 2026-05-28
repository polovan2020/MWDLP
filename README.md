# MWDLP

**UNOFFICIAL** PyTorch implementation of [MWDLP](https://arxiv.org/pdf/2105.09856.pdf) — a high-fidelity, real-time, low-latency universal neural vocoder with Multi-Band WaveRNN using Data-Driven Linear Prediction (DDLP).

Features a high-performance C streaming inference library with AVX2 SIMD acceleration.

**Tested on:** Ubuntu (GCC, Clang).

## Model Specs

| Item | Value |
|---|---|
| Sample rate | 24 kHz |
| Mel channels | 80 |
| Subbands | 6 (PQMF) |
| μ-law quantization | 10-bit (Q=1024) |
| AR steps per mel frame | 40 |
| GRU A | 1024 units (sparse recurrent) |
| GRU B / C | 32 units each |

## Preparation

1. Extract mel-spectrogram and preprocess audio:
```bash
python extract_mel_spectrogram.py --rootdir input/wav/dir/ --dumpdir your/out/dir
python preprocess.py --rootdir input/wav/dir/ --dumpdir your/out/dir --config configs/conf24k.json
```

2. Make SCP file for training:
```
your/out/dir/audio.wav|your/out/dir/mel.npy
...
```

## Training

```bash
python train.py --conf configs/conf24k.json --train-scp data/train.scp --dev-scp data/valid.scp --outdir output
```

## C Inference Library

The `source/` directory contains an optimized C streaming inference library with AVX2 SIMD.

### Build

```bash
cd source
mkdir build && cd build
cmake ..
cmake --build . --config Release    # Visual Studio generator
cmake --build .                      # Linux / macOS
```

### Export Weights

```bash
python source/extract_weights.py output/checkpoint.pth source/
```

This generates `source/nnet_data.c`, `source/nnet_data.h`, and `source/model_config.h`.

### Python Inference

```bash
python source/inference.py --mel input_mel.npy --output output.wav --sampling 2
```

Sampling methods: `0=mix`, `1=max`, `2=gumbel`, `3=softmax`.

```python
from source.inference import MWDLPInference
import numpy as np

engine = MWDLPInference()
mel = np.load("input_mel.npy")                    # (frames, 80)
audio = engine.synthesize(mel, sampling_method=2)  # float32 @ 24 kHz
```

### C API

```c
#include "mwdlp.h"

MWDLPContext* ctx = mwdlp_create();
mwdlp_reset(ctx, init_mel_frame);

for (each mel frame) {
    int n = mwdlp_synthesize_frame(ctx, mel_frame, output, method);
    // n = 0 (warm-up) or 240 (SAMPLES_PER_FRAME)
}
int n = mwdlp_flush(ctx, output, method);

mwdlp_free(ctx);
```

See [source/README.md](source/README.md) for full API documentation.

## Demo

The `demo/` directory contains synthesis examples for different sampling methods:

| File | Description |
|---|---|
| `XXXX.npy` | Input mel spectrogram |
| `XXXX.wav` | Ground truth audio |
| `XXXX_gen-sampling0.wav` | Mix: coarse=softmax(τ=0.5), fine=gumbel |
| `XXXX_gen-sampling2.wav` | Gumbel sampling |
| `XXXX_gen-sampling3.wav` | Softmax: coarse(τ=0.5), fine(τ=0.7) |

## References

- [MWDLP Paper](https://arxiv.org/abs/2105.09856)
- [LPCNet](https://github.com/mozilla/LPCNet)
- [MWDLP (original)](https://github.com/patrickltobing/cyclevae-vc-neuralvoco)
