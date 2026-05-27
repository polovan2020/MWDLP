#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Decode with trained MWDLP model."""

import os
import torch
import numpy as np

import networks
from pqmf import PQMF


class MWDLPInterface(object):
    def __init__(self, ckpt_path=None):
        
        if ckpt_path is None:
            ckpt_path = os.path.join(os.path.dirname(__file__), "checkpoint/checkpoint.pkl")
        
        # setup device
        self.device = torch.device('cpu')
        
        # setup model
        state_dict = torch.load(ckpt_path, map_location=self.device)
        model_type = state_dict["model_type"]
        model_params = state_dict["model_params"]
        model = getattr(networks, model_type)(**model_params)
        model.load_state_dict(state_dict["model"])
        model.remove_weight_norm()
        self.model = model.eval().to(self.device)

        # setup useful variables
        self.sampling_rate = model_params["sampling_rate"]
        self.hop_size = model_params["hop_size"]
        self.feat_channels = model_params["feat_channels"]
        self.feat_inspective = model_params["feat_inspective"]
        self.quantized_bit = model_params["quantized_bit"]
        self.num_band = model_params["num_band"]
        self.num_lpc = model_params["num_lpc"]
        self.taps = model_params["taps"]
        self.beta = model_params["beta"]
        self.alpha = model_params["alpha"]
        self.mel_gain = torch.FloatTensor(model_params["mel_gain"], device=self.device) if "mel_gain" in model_params else None
        self.mel_bias = torch.FloatTensor(model_params["mel_bias"], device=self.device) if "mel_bias" in model_params else None
        
        # get PQMF filter
        self.pqmf = PQMF(model_params["num_band"], taps=model_params["taps"], beta=model_params["beta"])
        self.synthesis_filter = self.pqmf.synthesis_filter.data.cpu().numpy() # (Cout=1, Cin=M, Kernel=2*taps+1)
        
        # alias inference
        self.inference = self.infer
    
    @torch.no_grad()
    def infer(self, feat):
        # feat: (T', dim)
        # padding feat
        feat = torch.from_numpy(feat).float() # (T', dim)
        p1d = (self.feat_inspective["previous"], self.feat_inspective["future"])
        feat = torch.nn.functional.pad(feat.unsqueeze(0), (0, 0, *p1d), mode="replicate")
        feat = torch.clamp(feat, -10., 10.) # (B=1, T', dim)
        feat = feat.to(self.device)
        if self.mel_gain is not None and self.mel_bias is not None:
            feat = feat * self.mel_gain + self.mel_bias

        # inference by torch
        x_mb = self.model.infer(feat) # (M, T)
        x_mb = x_mb.cpu().numpy()

        '''# pqmf synthesis
        x_fb = self.pqmf.synthesis(x_mb.unsqueeze(0))  # (B=1, 1, t)
        x_fb = x_fb.flatten()

        # de-emphasis
        x_fb_ = torch.zeros_like(x_fb)
        for i in range(1, len(x_fb)):
            x_fb_[i] = x_fb[i-1] + x_fb_[i-1] * self.alpha'''
        
        # pqmf synthesis by numpy
        taps, weight = self.taps, self.synthesis_filter
        M = x_mb.shape[0]
        x_mb_up = np.zeros((M, x_mb.shape[1]*M), dtype=np.float32) # (M,T*M)
        for i in range(x_mb.shape[1]):
            x_mb_up[:,i*M] = x_mb[:,i] * M
        x_mb_up = np.pad(x_mb_up, ((0,0),(taps//2,taps//2)), mode="constant") # (M,T*M+hw)
        x_fb = np.zeros(x_mb.shape[1]*M, dtype=np.float32)
        for i in range(x_fb.shape[0]):
            for k in range(weight.shape[2]):
                t = weight[:,:,k] @ x_mb_up[:,i+k] # (Cout,Cin) @ (Cin,)
                x_fb[i] += t[0]
        
        # de-emphasis
        x_fb_ = np.zeros_like(x_fb)
        for i in range(1, len(x_fb)):
            x_fb_[i] = x_fb[i-1] + x_fb_[i-1] * self.alpha
        
        return x_fb_

    def stat_sparsity(self):
        mask_a = self.model.coarse_gru_a.weight_hh_l0_mask.data
        mask_b = self.model.coarse_gru_b.weight_ih_l0_mask.data
        pa = mask_a.sum() / (mask_a.shape[0] * mask_a.shape[1])
        pb = mask_b.sum() / (mask_b.shape[0] * mask_b.shape[1])
        print(f"sparsity of coarse_gru_a = {pa:.2f}, sparsity of coarse_gru_b = {pb:.2f}\n")


if __name__ == "__main__":
    
    import argparse
    import logging
    import time
    
    import soundfile as sf
    
    from tqdm import tqdm
    from utils import find_files
    
    """Run decoding process."""
    parser = argparse.ArgumentParser(
        description="Decode dumped features with trained Neural Vocoder (See detail in synthesize.py).")
    parser.add_argument("--feats-scp", "-s", default=None, type=str,
                        help="feats.scp file. "
                             "you need to specify either feats-scp or dumpdir.")
    parser.add_argument("--dump-dir", "-d", default=None, type=str,
                        help="directory including feature files. "
                             "you need to specify either feats-scp or dumpdir.")
    parser.add_argument("--out-dir", "-o", type=str, required=True,
                        help="directory to save generated speech.")
    parser.add_argument("--ckpt-path", "-c", default=None, type=str, 
                        help="checkpoint file to be loaded.")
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
        logging.warning("Skip DEBUG/INFO messages")

    # check directory existence
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    # setup model
    model = MWDLPInterface(args.ckpt_path)
    model.stat_sparsity()
            
    # check arguments
    if (args.feats_scp is not None and args.dump_dir is not None) or \
            (args.feats_scp is None and args.dump_dir is None):
        raise ValueError("Please specify either --dump-dir or --feats-scp.")

    # get dataset
    dataset = {}
    if args.dump_dir is not None:
        for featfn in find_files(args.dump_dir, f"*.npy"):
            utt_id = os.path.splitext(os.path.basename(featfn))[0]
            dataset[utt_id] = featfn
    else:
        with open(args.feats_scp, "r") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("#") and line.endswith(".npy"):
                    utt_id = os.path.splitext(os.path.basename(line))[0]
                    dataset[utt_id] = line
    
    logging.info(f"The number of features to be decoded = {len(dataset)}.")

    # start generation
    num_mel = model.feat_channels
    sampling_rate = model.sampling_rate
    total_rtf = 0.0
    with torch.no_grad(), tqdm(dataset.items(), desc="[decode]") as pbar:
        for idx, (utt_id, featfn) in enumerate(pbar, 1):

            feat = np.load(featfn) # (T, num_mel)
            assert feat.shape[1] == num_mel, f"mel feature dimension is not {num_mel}: {feat.shape[1]}"

            start = time.time()
            y = model.infer(feat)
            rtf = (time.time() - start) / (len(y) / sampling_rate)
            pbar.set_postfix({"RTF": rtf})
            total_rtf += rtf

            # save as PCM 16 bit wav file
            y = y / abs(y).max()
            sf.write(os.path.join(args.out_dir, f"{utt_id}_gen.wav"), y, sampling_rate, "PCM_16")            

    # report average RTF
    logging.info(f"Finished generation of {idx} utterances (RTF = {total_rtf / idx:.03f}).")
