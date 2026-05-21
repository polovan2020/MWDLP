#coding=utf-8

import os
import wave
import logging
import numpy as np
import soundfile as sf
import torch

from torch.utils.data import Dataset
from utils import encode_mulaw_numpy

def _load_scpfn(filename, split="|"):
    with open(filename, 'rt', encoding='utf-8') as f:
        lines = f.readlines()
    
    scplist = []
    for line in lines:
        line = line.strip()
        if line.startswith("#"):
            continue
        elif line.startswith("!"):
            scplist += _load_scpfn(line[1:].strip())
        elif len(line) > 0:
            scplist.append(line.split(split))
    
    return scplist


class AudioMelSCPDataset(Dataset):
    """PyTorch compatible audio and mel dataset based on scp files."""

    def __init__(
        self,
        *,
        scpfn : str,
        sampling_rate : int,
        segment_size: int,
        hop_size : int,
        num_band : int,
        num_lpc : int,
        quantized_bit : int,
        feat_inspective : dict,
        mel_gain : list,
        mel_bias : list,
    ):
        """Initialize dataset.
        """
        assert hop_size % num_band == 0, f"hop_size must be divisible by num_band={num_band}"
        hop_size = hop_size // num_band
        if segment_size % hop_size != 0:
            segment_size += hop_size - (segment_size % hop_size)
        
        _scplist = _load_scpfn(scpfn, "|") # [(wavfn_mb, melfn_fb), ...]
        self.scplist = []
        _ndrop = 0
        for i in range(len(_scplist)):
            wavfn, featfn = _scplist[i]
            if not os.path.exists(wavfn) or not os.path.exists(featfn):
                _ndrop += 1
                logging.warning(f"[{wavfn}] or [{featfn}] do not exist")
                continue

            with wave.open(wavfn, "r") as f:
                sr = f.getframerate()
                nc = f.getnchannels()
                nf = f.getnframes()
                
            if sr != sampling_rate:
                _ndrop += 1
                logging.warning(f"[{wavfn}] are dropped due to sr={sr} != {sampling_rate}")
            elif nc != num_band:
                _ndrop += 1
                logging.warning(f"[{wavfn}] are dropped due to band number={nc} != {num_band}")
            elif nf <= segment_size:
                _ndrop += 1
                #logging.warning(f"[{wavfn}] are dropped due to length={nf} <= {segment_size}")
            else:
                self.scplist.append(_scplist[i])

        logging.warning(f"{_ndrop} files are dropped, and the left files are used "
            f"({len(_scplist)} -> {len(self.scplist)}).")
        
        self.sampling_rate = sampling_rate
        self.segment_size = segment_size
        self.hop_size = hop_size
        self.num_band = num_band
        self.num_lpc = num_lpc
        self.quantized_bit = quantized_bit
        self.feat_inspective = feat_inspective
        self.mel_gain = np.array(mel_gain, dtype=np.float32)
        self.mel_bias = np.array(mel_bias, dtype=np.float32)
        self.Q, self.Qh = 2**self.quantized_bit, 2**(self.quantized_bit//2)

    def __getitem__(self, idx):
        """Get specified idx items.

        Args:
            idx (int): Index of the item.

        Returns:
            ndarray: Feature (T', C).
            ndarray: Audio coarse (T, M).
            ndarray: Audio fine (T, M).
        """
        wavfn, featfn = self.scplist[idx]
        audio, sr = sf.read(wavfn, dtype=np.float32) # (T, M)
        feat = np.load(featfn) # (T', C)
        assert len(feat) > self.segment_size // self.hop_size, f"len(feat) = {len(feat)} > {self.segment_size // self.hop_size}"

        # random cutting feat and audio
        start = np.random.randint(0, len(feat) - self.segment_size//self.hop_size)
        end = start + self.segment_size//self.hop_size

        start_frames = start * self.hop_size - self.num_lpc
        end_frames = end * self.hop_size
        p0, p1 = 0, 0
        if start_frames < 0:
            p0 = -start_frames
            start_frames = 0

        if end_frames >= len(audio):
            p1 = end_frames - len(audio)
            end_frames = len(audio)

        audio = audio[start_frames:end_frames]
        if p0 + p1 != 0:
            audio = np.pad(audio, ((p0, p1), (0, 0)), mode="constant", constant_values=0)            
        
        start -= self.feat_inspective["previous"]
        end += self.feat_inspective["future"]
        p0, p1 = 0, 0
        if start < 0:
            p0 = -start
            start = 0
        
        if end >= len(feat):
            p1 = end - len(feat)
            end = len(feat)
        
        #logging.info(f"start={start}, end={end}, p0={p0}, p1={p1}")
        feat = feat[start:end]
        if p0 + p1 != 0:
            feat = np.pad(feat, ((p0, p1), (0, 0)), mode="edge")

        assert len(audio) == self.segment_size + self.num_lpc, f"len(audio): {len(audio)} != {self.segment_size + self.num_lpc}, wavfn={wavfn}"
        assert len(feat) == self.segment_size//self.hop_size + sum(self.feat_inspective.values()) - 1, f"len(feat) = {len(feat)}, wavfn={wavfn}"

        # quantize audio
        audio = encode_mulaw_numpy(audio, self.Q)
        audio_coarse = audio // self.Qh
        audio_fine = audio % self.Qh

        # normalize feat
        feat = self.mel_gain * feat + self.mel_bias

        # convert to tensor
        feat = torch.from_numpy(feat).float() # (T', C)
        audio_coarse = torch.from_numpy(audio_coarse).long() # (T+K, M)
        audio_fine = torch.from_numpy(audio_fine).long() # (T+K, M)

        return feat, audio_coarse, audio_fine

    def __len__(self):
        return len(self.scplist)

