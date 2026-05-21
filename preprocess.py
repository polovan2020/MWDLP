# -*- coding: utf-8 -*-

"""Perform preprocessing and raw feature extraction."""

import os
import argparse
import logging
import json
import numpy as np
import soundfile as sf
import librosa
import torch
import multiprocessing

from pqmf import PQMF
from utils import find_files


def logmelfilterbank(
    audio: np.ndarray,
    mel_filter: np.ndarray,
    sampling_rate: int,
    fft_size: int = 1024,
    win_size: int = None,
    hop_size: int = 256,
    f0_min: int = None,
    f0_max: int = None,
    eps: float = 1e-7,
):
    """Compute log-Mel filterbank feature.

    Args:
        audio (ndarray): Audio signal (T,).
        sampling_rate (int): Sampling rate.
        fft_size (int): FFT size.
        hop_size (int): Hop size.
        f0_min (int): Minimum frequency in mel basis calculation.
        f0_max (int): Maximum frequency in mel basis calculation.

    Returns:
        ndarray: Log Mel filterbank feature (#frames, num_mel).

    """
    # get amplitude spectrogram
    D = librosa.stft(audio, n_fft=fft_size, hop_length=hop_size, win_length=win_size, center=True)
    S = np.abs(D)
    
    # get mel basis
    f0_min = 70 if f0_min is None else f0_min
    f0_max = sampling_rate / 2 if f0_max is None or f0_max > sampling_rate / 2 else f0_max
    #mel_filter = librosa.filters.mel(sr=sampling_rate, n_fft=fft_size, n_mels=num_mel, fmin=f0_min, fmax=f0_max)
    
    M = np.log(np.matmul(mel_filter, S) + eps).T # (T,d)
    M = np.clip(M, -10., 10.)
    
    return M.astype(np.float32)

def process_wav_files(wav_files_part, dump_dir, config):
    """
    Process a part of wav files, extract mel spectrograms and save them
    
    Args:
        wav_files_part (dict): Dictionary containing part of wav file paths
        dump_dir (str): Directory to save mel spectrograms
        config (dict): Configuration dictionary
    """
    # Define pqmf
    pqmf = PQMF(subbands=config["num_band"], taps=config["taps"], beta=config["beta"])
    mel_filter = librosa.filters.mel(sr=config["sampling_rate"], n_fft=config["fft_size"], n_mels=config["num_mel"], fmin=config["f0_min"], fmax=config["f0_max"])
    for utt_id, wav_path in wav_files_part.items():
        try:
            # Read audio file
            x, _ = librosa.load(wav_path, sr=config["sampling_rate"], res_type="fft")

            # Check audio is mono
            assert x.ndim == 1, f"{utt_id} seems to be multi-channel signal."

            # Normalization and add noise
            x = x / abs(x).max()
            x = x + np.random.random(size=x.shape) * 2e-6 - 1e-6

            # Preemphasis
            x = x[1:] - config["alpha"] * x[:-1]
            
            # Extract mel spectrogram
            mel = logmelfilterbank(x, mel_filter,
                sampling_rate=config["sampling_rate"], fft_size=config["fft_size"], hop_size=config["hop_size"],
                win_size=config["win_size"], f0_min=config["f0_min"], f0_max=config["f0_max"])
            
            # Save mel spectrogram
            mel_path = os.path.join(dump_dir, f"{utt_id}.npy")
            np.save(mel_path, mel)

            # Divide frequency
            x = torch.tensor(x, dtype=torch.float).view(1, 1, -1)
            x_mb = pqmf.analysis(x) # (1, band, T)
            x_mb = x_mb[0].numpy().T # (T, band)

            # Save x_mb
            x_mb_path = os.path.join(dump_dir, f"{utt_id}.wav")
            sf.write(x_mb_path, x_mb, config["sampling_rate"], subtype="PCM_16")
            
            # Print progress information
            # logging.info(f"Processed {utt_id}")
        except Exception as e:
            logging.error(f"Error processing {utt_id}: {e}")


def split_dict(d, n):
    """
    Split a dictionary into n dictionaries
    :param d: Original dictionary
    :param n: Number of parts to split into
    :return: List containing n sub-dictionaries
    """
    # Check input type
    if not isinstance(d, dict):
        raise TypeError("Input must be a dictionary")
    
    # Get list of dictionary items (maintaining order)
    items = list(d.items())
    total = len(items)
    
    # Calculate basic size for each sub-dictionary
    size = total // n
    # Calculate remainder
    remainder = total % n
    
    result = []
    start = 0
    
    for i in range(n):
        # Allocate one more item to the first 'remainder' dictionaries
        end = start + size + (1 if i < remainder else 0)
        # Slice from items list and create new dictionary
        result.append(dict(items[start:end]))
        start = end
    
    return result


def main():
    """Run preprocessing process."""
    parser = argparse.ArgumentParser(
        description="Audio frequency division by pqmf (See detail in preprocess.py).")
    parser.add_argument("--wav-scp", "-s", default=None, type=str,
                        help="kaldi-style wav.scp file. you need to specify either scp or wav-dir.")
    parser.add_argument("--wav-dir", "-d", default=None, type=str,
                        help="directory including wav files. you need to specify either scp or wav-dir.")
    parser.add_argument("--out-dir", "-o", type=str, required=True,
                        help="directory to dump feature files.")
    parser.add_argument("--config", "-c", type=str, required=True,
                        help="json format configuration file.")
    parser.add_argument("--max-jobs", "-j", type=int, default=1,
                        help="Maximum number of parallel jobs to run. (default: 1)\n"
                            "Recommended: set to the number of CPU cores for optimal performance.")
    parser.add_argument("--verbose", "-v", type=int, default=1,
                        help="logging level. higher is more logging. (default=1)")
    args = parser.parse_args()

    # set logger
    if args.verbose > 1:
        logging.basicConfig(
            level=logging.DEBUG, format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
    elif args.verbose > 0:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
    else:
        logging.basicConfig(
            level=logging.WARN, format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
        logging.warning('Skip DEBUG/INFO messages')
    
    # check arguments
    if (args.wav_scp is not None and args.wav_dir is not None) or \
            (args.wav_scp is None and args.wav_dir is None):
        parser.error("Please specify exactly one input source: either --wav-dir or --wav-scp.")

    # get wav files
    wav_files = dict()
    if args.wav_dir is not None:
        for filename in find_files(args.wav_dir, "*.wav"):
            utt_id = os.path.splitext(os.path.basename(filename))[0]
            wav_files[utt_id] = filename
        logging.info("From {} find {} wav files.".format(args.wav_dir, len(wav_files)))
    else:
        with open(args.wav_scp) as fid:
            for fn in fid:
                fn = fn.strip()
                if fn.endswith(".wav"):
                    utt_id = os.path.splitext(os.path.basename(fn))[0]
                    wav_files[utt_id] = fn
        logging.info("From {} find {} wav files.".format(args.wav_scp, len(wav_files)))

    # check directly existence
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir, exist_ok=True)

    # Split wav_files into multiple parts
    wav_files_parts = split_dict(wav_files, args.max_jobs)

    # load config
    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    config.update(vars(args))
    
    # Process each part with multiprocessing# Prepare parameters
    tasks = [(part, args.out_dir, config) for part in wav_files_parts]
    
    # Use with statement to manage process pool
    with multiprocessing.Pool(args.max_jobs) as pool:
        # Process in parallel
        pool.starmap(process_wav_files, tasks)
        
    logging.info("All Done!")


if __name__ == "__main__":
    main()

