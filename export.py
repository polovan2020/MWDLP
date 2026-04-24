#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import logging
import os
import sys

import numpy as np
import torch
import yaml

import mwdlp
import mwdlp.models


def main():
    """Run training process."""
    parser = argparse.ArgumentParser(
        description="Export Neural Vocoder Generator (See detail in wmdlp/bin/export.py).")
    parser.add_argument("--outdir", type=str, required=True,
                        help="directory to save checkpoints.")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="checkpoint file to be loaded.")
    parser.add_argument("--config", default=None, type=str,
                        help="yaml format configuration file.")
    parser.add_argument("--verbose", type=int, default=1,
                        help="logging level. higher is more logging. (default=1)")
    args = parser.parse_args()
    
    # check directory existence
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)
    
    # set logger
    if args.verbose > 1:
        logging.basicConfig(
            level=logging.DEBUG, stream=sys.stdout,
            format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
    elif args.verbose > 0:
        logging.basicConfig(
            level=logging.INFO, stream=sys.stdout,
            format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
    else:
        logging.basicConfig(
            level=logging.WARN, stream=sys.stdout,
            format="%(asctime)s (%(module)s:%(lineno)d) %(levelname)s: %(message)s")
        logging.warning("Skip DEBUG/INFO messages")

    # load config
    config_path = args.config
    if config_path is None:
        dirname = os.path.dirname(args.checkpoint)
        config_path = os.path.join(dirname, "config.yml")
    with open(config_path) as f:
        config = yaml.load(f, Loader=yaml.Loader)
    
    # save config to outdir
    config["version"] = mwdlp.__version__   # add version info
    with open(os.path.join(args.outdir, "config.yml"), "w") as f:
        yaml.dump(config, f, Dumper=yaml.Dumper)
    for key, value in config.items():
        logging.info(f"{key} = {value}")

    # load generator
    generator_class = getattr(
        mwdlp.models,
        config["generator_type"]
    )
    generator = generator_class(**config["generator_params"])
    generator.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu")["model"]["generator"]
    )
    logging.info(generator)
    
    # save generator to outdir
    checkpoint_path = os.path.join(args.outdir, "checkpoint.pkl")
    state_dict = {
        "model": {"generator": generator.state_dict()}
    }
    torch.save(state_dict, checkpoint_path)
    logging.info(f"Successfully export generator parameters from [{args.checkpoint}] to [{checkpoint_path}].")



if __name__ == "__main__":
    main()
