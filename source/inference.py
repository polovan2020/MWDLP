#!/usr/bin/env python3
"""
Python interface for MWDLP C inference library (streaming API).

Usage:
    python inference.py --mel <mel_npy_file> --output <output_wav>
"""

import ctypes
import os
import sys
import time
import argparse
import numpy as np


def find_library():
    """Find the mwdlp shared library."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    build_dir = os.path.join(script_dir, "build")

    if sys.platform == "win32":
        candidates = [
            os.path.join(build_dir, "Release", "mwdlp.dll"),
            os.path.join(build_dir, "Debug", "mwdlp.dll"),
            os.path.join(build_dir, "mwdlp.dll"),
            os.path.join(script_dir, "mwdlp.dll"),
        ]
    elif sys.platform == "darwin":
        candidates = [
            os.path.join(build_dir, "libmwdlp.dylib"),
            os.path.join(script_dir, "libmwdlp.dylib"),
        ]
    else:
        candidates = [
            os.path.join(build_dir, "libmwdlp.so"),
            os.path.join(script_dir, "libmwdlp.so"),
        ]

    for path in candidates:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(
        f"Could not find mwdlp library. Searched:\n" +
        "\n".join(f"  {p}" for p in candidates) +
        "\nPlease build the library first with cmake."
    )


class MWDLPInference:
    """Python wrapper for MWDLP C streaming inference library."""

    FEAT_CHANNELS = 80
    REPEAT_FACTOR = 40
    NUM_BAND = 6
    FEAT_INSPECTIVE_PREV = 5
    FEAT_INSPECTIVE_FUTURE = 1
    SAMPLES_PER_FRAME = REPEAT_FACTOR * NUM_BAND  # 240

    def __init__(self, lib_path=None):
        if lib_path is None:
            lib_path = find_library()

        self.lib = ctypes.CDLL(lib_path)

        # Function signatures
        self.lib.mwdlp_create.argtypes = []
        self.lib.mwdlp_create.restype = ctypes.c_void_p

        self.lib.mwdlp_free.argtypes = [ctypes.c_void_p]
        self.lib.mwdlp_free.restype = None

        self.lib.mwdlp_reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self.lib.mwdlp_reset.restype = None

        self.lib.mwdlp_full_version.argtypes = []
        self.lib.mwdlp_full_version.restype = ctypes.c_char_p

        self.lib.mwdlp_synthesize_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),  # mel_frame (FEAT_CHANNELS)
            ctypes.POINTER(ctypes.c_float),  # output (SAMPLES_PER_FRAME)
            ctypes.c_int,                    # sampling_method
        ]
        self.lib.mwdlp_synthesize_frame.restype = ctypes.c_int

        self.lib.mwdlp_flush.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),  # output
            ctypes.c_int,                    # sampling_method
        ]
        self.lib.mwdlp_flush.restype = ctypes.c_int

        # Create context
        self.ctx = self.lib.mwdlp_create()
        if not self.ctx:
            raise RuntimeError("Failed to create MWDLP context")

        version = self.lib.mwdlp_full_version()
        print(f"MWDLP version: {version.decode() if isinstance(version, bytes) else version}")

    def __del__(self):
        if hasattr(self, 'ctx') and self.ctx:
            self.lib.mwdlp_free(self.ctx)

    def reset(self, init_frame=None):
        """Reset the context for a new utterance.
        Args:
            init_frame: Initial mel frame for replicate padding (FEAT_CHANNELS values),
                        or None to use default padding.
        """
        if init_frame is not None:
            init_frame = np.ascontiguousarray(init_frame, dtype=np.float32)
            ptr = init_frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        else:
            ptr = None
        self.lib.mwdlp_reset(self.ctx, ptr)

    def synthesize(self, mel, sampling_method=0, verbose=True):
        """
        Streaming synthesis from mel spectrogram.

        Uses 1-frame look-ahead PQMF for exact batch equivalence.
        Each frame may return 0 or SAMPLES_PER_FRAME audio samples.
        The final buffered frame is output during flush.

        Args:
            mel: numpy array of shape (feat_frames, 80), raw mel features
                 (NOT yet gain/bias normalized - the C library handles that).
            sampling_method: 0=max, 1=gumbel, 2=mix (default)
            verbose: if True, print RTF and first-frame latency

        Returns:
            numpy array of float32 audio samples.
        """
        assert mel.ndim == 2, f"Expected 2D mel, got {mel.ndim}D"
        assert mel.shape[1] == self.FEAT_CHANNELS, \
            f"Expected {self.FEAT_CHANNELS} mel channels, got {mel.shape[1]}"

        mel = np.ascontiguousarray(mel, dtype=np.float32)
        feat_frames = mel.shape[0]

        # Reset with first frame as init_frame for replicate padding
        self.reset(init_frame=mel[0])

        # Allocate output buffer
        # With 1-frame PQMF look-ahead: total output frames =
        #   (feat_frames - 1 warm-up) + FEAT_INSPECTIVE_FUTURE + 1 (flushed buffer)
        num_output_frames = max(0, feat_frames - 1) + self.FEAT_INSPECTIVE_FUTURE + 1
        total_audio_samples = num_output_frames * self.SAMPLES_PER_FRAME
        audio = np.zeros(total_audio_samples, dtype=np.float32)

        # Allocate per-frame output buffer
        frame_output = np.zeros(self.SAMPLES_PER_FRAME, dtype=np.float32)
        frame_out_ptr = frame_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        offset = 0
        first_frame_latency = None
        t_start = time.perf_counter()

        # Process each mel frame
        for i in range(feat_frames):
            mel_ptr = mel[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            t_frame = time.perf_counter()
            n = self.lib.mwdlp_synthesize_frame(self.ctx, mel_ptr, frame_out_ptr, sampling_method)
            if first_frame_latency is None and n > 0:
                first_frame_latency = time.perf_counter() - t_frame
            if n > 0:
                end = min(offset + n, total_audio_samples)
                audio[offset:end] = frame_output[:end - offset]
                offset = end

        # Flush: process remaining tail frames + emit last PQMF buffer
        flush_output = np.zeros((self.FEAT_INSPECTIVE_FUTURE + 1) * self.SAMPLES_PER_FRAME, dtype=np.float32)
        flush_out_ptr = flush_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        n = self.lib.mwdlp_flush(self.ctx, flush_out_ptr, sampling_method)
        if n > 0:
            end = min(offset + n, total_audio_samples)
            audio[offset:end] = flush_output[:end - offset]
            offset = end

        t_total = time.perf_counter() - t_start
        audio_duration = offset / 24000.0  # 24 kHz sample rate

        if verbose:
            rtf = t_total / audio_duration if audio_duration > 0 else float('inf')
            print(f"RTF: {rtf:.4f} ({t_total:.3f}s compute / {audio_duration:.3f}s audio)")
            if first_frame_latency is not None:
                audio_ms = self.SAMPLES_PER_FRAME / 24000.0 * 1000
                print(f"First-frame latency: {first_frame_latency*1000:.2f} ms "
                      f"(audio chunk {audio_ms:.1f} ms, ratio {first_frame_latency/audio_ms*1000:.1f}‰)")

        return audio[:offset].copy()


def main():
    parser = argparse.ArgumentParser(description="MWDLP C streaming inference")
    parser.add_argument("--mel", required=True, help="Path to mel spectrogram .npy file")
    parser.add_argument("--output", default="output.wav", help="Output WAV file path")
    parser.add_argument("--sampling", type=int, default=2, choices=[0, 1, 2, 3],
                        help="Sampling method: 0=mix, 1=max, 2=gumbel, 3=softmax")
    parser.add_argument("--lib", default=None, help="Path to mwdlp shared library")
    args = parser.parse_args()

    mel = np.load(args.mel)
    print(f"Mel shape: {mel.shape}")

    engine = MWDLPInference(lib_path=args.lib)
    audio = engine.synthesize(mel, sampling_method=args.sampling)

    try:
        import soundfile as sf
        sf.write(args.output, audio, 24000, "PCM_16")
        print(f"Saved to {args.output}")
    except ImportError:
        raw_path = args.output.replace(".wav", ".raw")
        audio.astype(np.float32).tofile(raw_path)
        print(f"soundfile not available, saved raw audio to {raw_path}")


if __name__ == "__main__":
    main()
