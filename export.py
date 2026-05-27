#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import logging
import os
import sys

import numpy as np
import torch

import networks


def main():
    """Run training process."""
    parser = argparse.ArgumentParser(
        description="Export Neural Vocoder Generator (See detail in wmdlp/bin/export.py).")
    parser.add_argument("-o", "--outdir", type=str, required=True,
                        help="directory to save checkpoints.")
    parser.add_argument("-c", "--checkpoint", type=str, required=True,
                        help="checkpoint file to be loaded.")
    args = parser.parse_args()
    
    # check directory existence
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)
    
    # set logger
    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
        format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")

    # load model
    state_dict = torch.load(args.checkpoint, map_location="cpu")
    model_type = state_dict["model_type"]
    model_params = state_dict["model_params"]
    model = getattr(networks, model_type)(**model_params)
    model.load_state_dict(state_dict["model"])
    # model.remove_weight_norm()
    model = model.eval()
    logging.info(model)
    
    # save model to outdir
    checkpoint_path = os.path.join(args.outdir, "checkpoint.pkl")
    state_dict = {
        "model_type": model_type,
        "model_params": model_params,
        "model": model.state_dict(),
    }
    torch.save(state_dict, checkpoint_path)
    logging.info(f"Successfully export model parameters from [{args.checkpoint}] to [{checkpoint_path}].")



if __name__ == "__main__":
    main()
