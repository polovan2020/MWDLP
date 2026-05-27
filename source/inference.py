#!/usr/bin/env python3
"""
Python interface for MWDLP C inference library (streaming API).

Usage:
    python inference.py --mel <mel_npy_file> --output <output_wav>
"""

import ctypes
import os
import sys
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

        self.lib.mwdlp_version.argtypes = []
        self.lib.mwdlp_version.restype = ctypes.c_char_p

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

        version = self.lib.mwdlp_version()
        print(f"MWDLP library version: {version.decode() if isinstance(version, bytes) else version}")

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

    def synthesize(self, mel, sampling_method=2):
        """
        Streaming synthesis from mel spectrogram.

        Args:
            mel: numpy array of shape (feat_frames, 80), raw mel features
                 (NOT yet gain/bias normalized - the C library handles that).
            sampling_method: 0=max, 1=gumbel, 2=mix (default)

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

        # Allocate output buffers
        frame_output = np.zeros(self.SAMPLES_PER_FRAME, dtype=np.float32)
        flush_output = np.zeros(self.SAMPLES_PER_FRAME * self.FEAT_INSPECTIVE_FUTURE, dtype=np.float32)
        audio_chunks = []

        frame_out_ptr = frame_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        flush_out_ptr = flush_output.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        # Process each mel frame
        for i in range(feat_frames):
            mel_ptr = mel[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            n = self.lib.mwdlp_synthesize_frame(self.ctx, mel_ptr, frame_out_ptr, sampling_method)
            if n > 0:
                audio_chunks.append(frame_output[:n].copy())

        # Flush remaining output
        n = self.lib.mwdlp_flush(self.ctx, flush_out_ptr, sampling_method)
        if n > 0:
            audio_chunks.append(flush_output[:n].copy())

        if not audio_chunks:
            return np.zeros(0, dtype=np.float32)

        return np.concatenate(audio_chunks)


def main():
    parser = argparse.ArgumentParser(description="MWDLP C streaming inference")
    parser.add_argument("--mel", required=True, help="Path to mel spectrogram .npy file")
    parser.add_argument("--output", default="output.wav", help="Output WAV file path")
    parser.add_argument("--sampling", type=int, default=2, choices=[0, 1, 2],
                        help="Sampling method: 0=max, 1=gumbel, 2=mix")
    parser.add_argument("--lib", default=None, help="Path to mwdlp shared library")
    args = parser.parse_args()

    mel = np.load(args.mel)
    print(f"Mel shape: {mel.shape}")

    engine = MWDLPInference(lib_path=args.lib)
    audio = engine.synthesize(mel, sampling_method=args.sampling)
    print(f"Generated {len(audio)} audio samples ({len(audio)/24000:.2f}s)")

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
