# MWDLP implementation with Pytorch


This repository provides **UNOFFICIAL** [MWDLP](https://arxiv.org/pdf/2105.09856.pdf) implementations with Pytorch. MWDLP is a High-fidelity, real-time, and low-latency universal neural vocoder with multiband WaveRNN using data-driven linear prediction.
You can compile the state-of-the-art autoregressive neural vocoder to build-in your own project!


## Preparation

1. Extract mel-spectrogram feature by using `extract_mel_spectrogram.py` and audio frequency division by using `preprocess.py`.
```bash
$ python ./extract_mel_spectrogram.py --rootdir input/wav/dir/ --dumpdir your/out/dir
$ python ./preprocess.py --rootdir input/wav/dir/ --dumpdir your/out/dir --config configs/conf24k.json
```

2. Make SCP file for training.
```bash
your/out/dir/audio.wav|your/out/dir/mel.npy
...
```


## Training model

```bash
# 
$ python train.py --conf configs/conf24k.json --train-scp data/train.scp --dev-scp data/valid.scp --outdir output
```


## Inference model




## How to build c code




## References

- [LPCNet](https://github.com/mozilla/LPCNet)
- [MWDLP](https://github.com/patrickltobing/cyclevae-vc-neuralvoco)



