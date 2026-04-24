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
        state_dict = torch.load(ckpt_path)
        model_type = state_dict["model_type"]
        model_params = state_dict["model_params"]
        model = getattr(networks, model_type)(**model_params)
        model.load_state_dict(state_dict["model"])
        model.remove_weight_norm()
        self.model = model.eval().to(self.device)
        self.model_params = model_params
        
        # get PQMF filter
        #self.pqmf = PQMF(model_params["num_band"], taps=model_params["taps"], beta=model_params["beta"])
        self.pqmf = PQMF(model_params["num_band"], taps=46, beta=6.0)
        self.taps = self.pqmf.taps
        self.synthesis_filter = self.pqmf.synthesis_filter.data.cpu().numpy() # (Cout=1, Cin=M, Kernel=2*taps+1)
        
        # alias inference
        self.inference = self.infer

    def stat_gflops_per_frame(self):
        model = self.model
        M = model.num_band
        
        gf = 0
        for n, m in model.named_modules():
            if "gnet" in n or "dualfc" in n or "sparsity" in n: continue
            #print(">>>>>", n)
            if isinstance(m, torch.nn.Linear):
                o, i = m.weight.data.shape
                gf += 2 * i * o
            elif isinstance(m, torch.nn.Conv1d):
                o, i, k = m.weight.data.shape
                gf += 2 * i * o * k
        
        o = model.feat_embedding.weight.data.shape[0]
        h_a = model.coarse_gru_a.weight_hh_l0.shape[1]
        h_b = model.coarse_gru_b.weight_hh_l0.shape[1]
        h_c = model.fine_gru_c.weight_hh_l0.shape[1]
        gf += 2 * o * h_a * 3
        gf += 2 * o * h_b * 3
        gf += 2 * o * h_c * 3
        
        d_a = model.sparsity_gru_a.densities
        d_b = model.sparsity_gru_b.densities
        df_c1 = model.coarse_dualfc.linear1.weight.data.shape[0]
        df_c2 = model.coarse_dualfc.linear2.weight.data.shape[0]
        df_f1 = model.fine_dualfc.linear1.weight.data.shape[0]
        df_f2 = model.fine_dualfc.linear2.weight.data.shape[0]
        
        gf0 = 0
        gf0 += h_a * 3 * (M + M + 2)
        gf0 += 2 * h_a * h_a * sum(d_a)
        gf0 += 2 * h_a * h_b * sum(d_b) + h_b * 3
        gf0 += 2 * h_b * h_b * 3
        gf0 += h_c * 3 * (M + M + 2)
        gf0 += 2 * h_c * h_c * 3
        gf0 += 2 * h_b * df_c1 + 2 * df_c1 * df_c2
        gf0 += 2 * h_c * df_f1 + 2 * df_f1 * df_f2
        gf += gf0 * model.band_upsampling_factor
        
        gf = gf / 1.0e+9
        return gf
    
    def stat_params(self):
        model = self.model
        M = model.num_band
        
        p = 0
        for n, m in model.named_modules():
            if "gnet" in n or "sparsity" in n: continue
            if isinstance(m, torch.nn.Linear):
                o, i = m.weight.data.shape
                p += i * o + o
            elif isinstance(m, torch.nn.Conv1d):
                o, i, k = m.weight.data.shape
                p += i * o * k + o

        o = model.feat_embedding.weight.data.shape[0]
        d_a = model.sparsity_gru_a.densities
        d_b = model.sparsity_gru_b.densities
        i_a, h_a = model.coarse_gru_a.weight_hh_l0.shape
        i_b, h_b = model.coarse_gru_b.weight_hh_l0.shape
        i_c, h_c = model.fine_gru_c.weight_hh_l0.shape
        
        p += model.Qh * h_a * 3 + model.Qh * h_a * 3
        p += o * h_a * 3
        p += h_a * h_a * sum(d_a)
        p += h_a * 3 * 2
        
        p += o * h_b * 3
        p += h_a * h_b * sum(d_b)
        p += h_b * h_b * 3
        p += h_b * 3 * 2
        
        p += model.Qh * h_c * 3
        p += (o + h_b) * h_c * 3
        p += h_c * h_c * 3
        p += h_c * 3 * 2
        
        p = p * 4 / 1.0e+6
        return p
    
    @torch.no_grad()
    def infer(self, c):
        # c: (T', dim)
        if isinstance(c, torch.Tensor):
            c = c.cpu().numpy()
        p1d = (self.model_params["feat_inspective"]["previous"], self.model_params["feat_inspective"]["future"])
        c = np.pad(c, (p1d, (0, 0)), mode="edge")
        c = np.clip(c, -10., 10.)
        
        flag = False
        if flag:
            # generate 
            x_mb = self.model.generate(c) # (M,T)
            
            # pqmf filter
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
        else:
            x_mb = self.model.infer(c) # (M,T)
            x_fb = self.pqmf.synthesis(x_mb.unsqueeze(0))  # (B=1,1,T)
            x_fb = x_fb.numpy().flatten()
        
        # de-emphasis
        alpha = 0.85 # self.model_params["alpha"]
        x_fb_ = np.zeros_like(x_fb)
        for i in range(1, len(x_fb)):
            x_fb_[i] = x_fb[i-1] + x_fb_[i-1] * alpha
        
        return x_fb_


def main():
    
    import argparse
    import logging
    import time
    
    import soundfile as sf
    
    from tqdm import tqdm
    from utils import find_files
    
    """Run decoding process."""
    parser = argparse.ArgumentParser(
        description="Decode dumped features with trained Neural Vocoder (See detail in synthesize.py).")
    parser.add_argument("--feats-scp", "--scp", default=None, type=str,
                        help="feats.scp file. "
                             "you need to specify either feats-scp or dumpdir.")
    parser.add_argument("--dumpdir", default=None, type=str,
                        help="directory including feature files. "
                             "you need to specify either feats-scp or dumpdir.")
    parser.add_argument("--outdir", type=str, required=True,
                        help="directory to save generated speech.")
    parser.add_argument("--ckpt", default=None, type=str, 
                        help="checkpoint file to be loaded.")
    parser.add_argument("--verbose", type=int, default=1,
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
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)

    # setup model
    model = MWDLPInterface(args.ckpt)
    
    # statistical model
    # gf = model.stat_gflops_per_frame() * model.model_params["sampling_rate"] / model.model_params["hop_size"]
    # pm = model.stat_params()
    # logging.info(f"The GFLOPS of model is {gf:.3f} !")
    # logging.info(f"The model size is {pm:.3f} MB!")
        
    # check arguments
    if (args.feats_scp is not None and args.dumpdir is not None) or \
            (args.feats_scp is None and args.dumpdir is None):
        raise ValueError("Please specify either --dumpdir or --feats-scp.")

    # get dataset
    if args.dumpdir is not None:
        dataset = find_files(args.dumpdir, f"*.npy")
    else:
        dataset = []
        with open(args.feats_scp, "r") as f:
            for line in f:
                line = line.strip()
                if len(line) == 0 or line.startswith("#"):
                    continue
                dataset.append(line)
    
    logging.info(f"The number of features to be decoded = {len(dataset)}.")

    # start generation
    num_mel = model.model_params["feat_channels"]
    sampling_rate = 24000 #model.model_params["sampling_rate"]
    total_rtf = 0.0
    with torch.no_grad(), tqdm(dataset, desc="[decode]") as pbar:
        for idx, melfn in enumerate(pbar, 1):
            start = time.time()
            c = np.load(melfn)
            assert c.shape[1] == num_mel, f"mel feature dimension is not {num_mel}: {c.shape[1]}"
            utt_id = os.path.splitext(os.path.basename(melfn))[0]
            
            y = model.inference(c)
            rtf = (time.time() - start) / (len(y) / sampling_rate)
            pbar.set_postfix({"RTF": rtf})
            total_rtf += rtf

            # save as PCM 16 bit wav file
            y = y / abs(y).max()
            sf.write(os.path.join(args.outdir, f"{utt_id}_gen.wav"), y, sampling_rate, "PCM_16")

    # report average RTF
    logging.info(f"Finished generation of {idx} utterances (RTF = {total_rtf / idx:.03f}).")


if __name__ == "__main__":
    main()
