#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Train MWDLP vocoder."""

import os, sys
import random
import json
import argparse
import logging
import numpy as np

import torch
import torch.nn.functional as F

from collections import defaultdict
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm

import networks
from utils import encode_mulaw_numpy, decode_mulaw_torch
from dataset import AudioMelSCPDataset


class Trainer(object):
    """Customized trainer module for training."""

    def __init__(
        self,
        steps,
        epochs,
        data_loader,
        sampler,
        model,
        optimizer,
        scheduler,
        config,
        device=torch.device("cpu"),
    ):
        """Initialize trainer.
        """
        self.steps = steps
        self.epochs = epochs
        self.data_loader = data_loader
        self.sampler = sampler
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.writer = SummaryWriter(config["outdir"])
        self.finish_train = False
        self.total_train_loss = defaultdict(float)
        self.total_eval_loss = defaultdict(float)
        

    def run(self):
        """Run training."""
        self.tqdm = tqdm(initial=self.steps, total=self.config["train_max_steps"], desc="[train]")
        while True:
            # train one epoch
            self._train_epoch()

            # check whether training is finished
            if self.finish_train:
                break

        self.tqdm.close()
        logging.info("Finished training.")

    def save_checkpoint(self, checkpoint_path):
        state_dict = {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "steps": self.steps,
            "epochs": self.epochs,
            "model_type": self.config["model_type"],
            "model_params": self.config["model_params"],
        }
        if self.config["distributed"]:
            state_dict["model"] = self.model.module.state_dict()
        else:
            state_dict["model"] = self.model.state_dict()

        if not os.path.exists(os.path.dirname(checkpoint_path)):
            os.makedirs(os.path.dirname(checkpoint_path))

        torch.save(state_dict, checkpoint_path)

    def load_checkpoint(self, checkpoint_path, load_only_params=False):
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if self.config["distributed"]:
            self.model.module.load_state_dict(state_dict["model"])
        else:
            self.model.load_state_dict(state_dict["model"])
        if not load_only_params:
            self.steps = state_dict["steps"]
            self.epochs = state_dict["epochs"]
            self.optimizer.load_state_dict(state_dict["optimizer"])
            self.scheduler.load_state_dict(state_dict["scheduler"])

    def _train_step(self, batch):
        """Train model one step."""
        # parse batch
        batch = [x.to(self.device) for x in batch]
                
        # logits_c/logits_f: (B,T,M,Q)
        loss_coarse, loss_fine, loss_L1, loss_var = self.model(*batch, steps=self.steps, **self.config["sparsity_train_steps"])
        
        # cross entropy loss
        self.total_train_loss["train/loss_coarse"] += loss_coarse.item()
        self.total_train_loss["train/loss_fine"] += loss_fine.item()
        self.total_train_loss["train/loss_L1"] += loss_L1.item()
        self.total_train_loss["train/loss_var"] += loss_var.item()
        total_loss = self.config["lambda_loss_coarse"] * loss_coarse + \
            self.config["lambda_loss_fine"] * loss_fine + \
            self.config["lambda_loss_L1"] * loss_L1 + \
            self.config["lambda_loss_var"] * loss_var
        
        self.total_train_loss["train/total_loss"] += total_loss.item()

        # update generator
        self.optimizer.zero_grad()
        total_loss.backward()
        if self.config["grad_norm"] > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config["grad_norm"])
        self.optimizer.step()
        self.scheduler.step()
        
        # update counts
        self.steps += 1
        self.tqdm.update(1)
        self._check_train_finish()

    def _train_epoch(self):
        """Train model one epoch."""
        for train_steps_per_epoch, batch in enumerate(self.data_loader["train"], 1):
            # train one step
            self._train_step(batch)

            # check interval
            if self.config["rank"] == 0:
                self._check_save_interval()
                self._check_log_interval()
                self._check_eval_interval()

            # check whether training is finished
            if self.finish_train:
                return

        # update
        self.epochs += 1
        self.train_steps_per_epoch = train_steps_per_epoch
        logging.info(f"(Steps: {self.steps}) Finished {self.epochs} epoch training "
                     f"({self.train_steps_per_epoch} steps per epoch).")

        # record learning rate
        if self.config["rank"] == 0:
            lr_per_epoch = defaultdict(float)
            lr_per_epoch["learning_rate"] = self.scheduler.get_last_lr()[0]
            self._write_scalar_to_tensorborad(lr_per_epoch)

        # needed for shuffle in distributed training
        if self.config["distributed"]:
            self.sampler["train"].set_epoch(self.epochs)

    @torch.no_grad()
    def _eval_step(self, batch):
        """Evaluate model one step."""
        # parse batch
        batch = [x.to(self.device) for x in batch]
        
        # logits_c/logits_f: (B,T,M,Q)
        loss_coarse, loss_fine, loss_L1, loss_var = self.model(*batch, steps=self.steps, **self.config["sparsity_train_steps"])
        
        # cross entropy loss
        self.total_eval_loss["eval/loss_coarse"] += loss_coarse.item()
        self.total_eval_loss["eval/loss_fine"] += loss_fine.item()
        self.total_eval_loss["eval/loss_L1"] += loss_L1.item()
        self.total_eval_loss["eval/loss_var"] += loss_var.item()
        
        total_loss = self.config["lambda_loss_coarse"] * loss_coarse + \
            self.config["lambda_loss_fine"] * loss_fine + \
            self.config["lambda_loss_L1"] * loss_L1 + \
            self.config["lambda_loss_var"] * loss_var
        
        self.total_eval_loss["eval/total_loss"] += total_loss.item()
        
    def _eval_epoch(self):
        """Evaluate model one epoch."""
        logging.info(f"(Steps: {self.steps}) Start evaluation.")
        # change mode
        self.model.eval()

        # calculate loss for each batch
        for eval_steps_per_epoch, batch in enumerate(tqdm(self.data_loader["valid"], desc="[eval]"), 1):
            # eval one step
            self._eval_step(batch)

        logging.info(f"(Steps: {self.steps}) Finished evaluation "
                     f"({eval_steps_per_epoch} steps per epoch).")

        # average loss
        for key in self.total_eval_loss.keys():
            self.total_eval_loss[key] /= eval_steps_per_epoch
            logging.info(f"(Steps: {self.steps}) {key} = {self.total_eval_loss[key]:.4f}.")

        # record
        self._write_scalar_to_tensorborad(self.total_eval_loss)

        # reset
        self.total_eval_loss = defaultdict(float)

        # restore mode
        self.model.train()

    def _write_scalar_to_tensorborad(self, loss):
        """Write to tensorboard."""
        for key, value in loss.items():
            self.writer.add_scalar(key, value, self.steps)

    def _check_save_interval(self):
        if self.steps % self.config["save_interval_steps"] == 0:
            self.save_checkpoint(
                os.path.join(self.config["outdir"], f"checkpoint-{self.steps:07d}steps.pkl"))
            logging.info(f"Successfully saved checkpoint @ {self.steps} steps.")

    def _check_eval_interval(self):
        if self.steps % self.config["eval_interval_steps"] == 0:
            self._eval_epoch()

    def _check_log_interval(self):
        if self.steps % self.config["log_interval_steps"] == 0:
            for key in self.total_train_loss.keys():
                self.total_train_loss[key] /= self.config["log_interval_steps"]
                logging.info(f"(Steps: {self.steps}) {key} = {self.total_train_loss[key]:.4f}.")
            self._write_scalar_to_tensorborad(self.total_train_loss)

            # reset
            self.total_train_loss = defaultdict(float)

    def _check_train_finish(self):
        if self.steps >= self.config["train_max_steps"]:
            self.finish_train = True


def main():
    """Run training process."""
    parser = argparse.ArgumentParser(
        description="Train Neural Vocoder (See detail in train.py).")
    parser.add_argument("--train-scp", type=str, required=True,
                        help="train.scp file for training.")
    parser.add_argument("--valid-scp", type=str, required=True,
                        help="valid.scp file for validation. ")
    parser.add_argument("--outdir", type=str, required=True,
                        help="directory to save checkpoints.")
    parser.add_argument("--config", type=str, required=True,
                        help="json format configuration file.")
    parser.add_argument("--pretrain", default="", type=str, nargs="?",
                        help="checkpoint file path to load pretrained params. (default=\"\")")
    parser.add_argument("--resume", default="", type=str, nargs="?",
                        help="checkpoint file path to resume training. (default=\"\")")
    parser.add_argument("--verbose", type=int, default=1,
                        help="logging level. higher is more logging. (default=1)")
    parser.add_argument("--rank", "--local_rank", default=0, type=int,
                        help="rank for distributed training. no need to explictly specify.")
    args = parser.parse_args()

    # suppress logging for distributed training
    if args.rank != 0:
        sys.stdout = open(os.devnull, "w")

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
    
    # set random seed
    seed = 1234
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # set for device and distributed training
    args.distributed = False
    if not torch.cuda.is_available():
        logging.warning("GPU training is not allowed.")
        device = torch.device("cpu")
    else:
        device = torch.device("cuda")
        # effective when using fixed size inputs
        # see https://discuss.pytorch.org/t/what-does-torch-backends-cudnn-benchmark-do/5936
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_device(args.rank)
        # setup for distributed training
        # see example: https://github.com/NVIDIA/apex/tree/master/examples/simple/distributed
        if "WORLD_SIZE" in os.environ:
            args.world_size = int(os.environ["WORLD_SIZE"])
            args.distributed = args.world_size > 1
        if args.distributed:
            torch.distributed.init_process_group(backend="nccl", init_method="env://")
        torch.cuda.manual_seed_all(seed)

    # check directory existence
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)

    # load config
    with open(args.config, 'r', encoding='utf-8') as f:
        config = json.load(f)
    config.update(vars(args))

    # get dataset
    dataset_params = {
        "sampling_rate": config["sampling_rate"],
        "segment_size": config["segment_size"],
        "hop_size": config["hop_size"],
        "num_band": config["num_band"],
        "num_lpc": config["num_lpc"],
        "quantized_bit": config["quantized_bit"],
        "feat_inspective": config["feat_inspective"],
        "mel_gain": config["mel_gain"],
        "mel_bias": config["mel_bias"]
    }
    train_dataset = AudioMelSCPDataset(scpfn=args.train_scp, **dataset_params)
    logging.info(f"The number of training files = {len(train_dataset)}.")
    valid_dataset = AudioMelSCPDataset(scpfn=args.valid_scp, **dataset_params)
    logging.info(f"The number of validation files = {len(valid_dataset)}.")
    dataset = {
        "train": train_dataset,
        "valid": valid_dataset,
    }

    # get data loader
    sampler = {"train": None, "valid": None}
    if args.distributed:
        # setup sampler for distributed training
        from torch.utils.data.distributed import DistributedSampler
        sampler["train"] = DistributedSampler(
            dataset=dataset["train"],
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=True,
        )
        sampler["valid"] = DistributedSampler(
            dataset=dataset["valid"],
            num_replicas=args.world_size,
            rank=args.rank,
            shuffle=False,
        )
    data_loader = {
        "train": DataLoader(
            dataset=dataset["train"],
            shuffle=False if args.distributed else True,
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
            sampler=sampler["train"],
            pin_memory=config["pin_memory"],
        ),
        "valid": DataLoader(
            dataset=dataset["valid"],
            shuffle=False if args.distributed else True,
            batch_size=config["batch_size"],
            num_workers=1,
            sampler=sampler["valid"],
            pin_memory=config["pin_memory"],
        ),
    }

    # define model
    config["model_params"].update({
        "feat_channels": config["num_mel"],
        "feat_inspective": config["feat_inspective"],
        "repeat_factor": config["hop_size"],
        "num_band": config["num_band"],
        "num_lpc": config["num_lpc"],
        "quantized_bit": config["quantized_bit"],
        "beta": config["beta"],
        "taps": config["taps"],
        "alpha": config["alpha"],
        "sampling_rate": config["sampling_rate"],
        "hop_size": config["hop_size"],
        "mel_gain": config["mel_gain"],
        "mel_bias": config["mel_bias"]
    })
    model = getattr(networks, config["model_type"])(**config["model_params"]).to(device)
    logging.info(model)

    # print parameters size
    total_params, trainable_params, nontrainable_params = 0, 0, 0
    for param in model.parameters():
        num_params = np.prod(param.size())
        total_params += num_params
        if param.requires_grad:
            trainable_params += num_params
        else:
            nontrainable_params += num_params
    logging.info(f"Total parameters: {total_params}")
    logging.info(f"Trainable parameters: {trainable_params}")
    logging.info(f"Non-trainable parameters: {nontrainable_params}")

    # define optimizer and scheduler
    optimizer = getattr(torch.optim, config["optimizer_type"])(model.parameters(), **config["optimizer_params"])
    scheduler = getattr(torch.optim.lr_scheduler, config["scheduler_type"])(optimizer=optimizer, **config["scheduler_params"])
        
    # wrap model for distributed training
    if args.distributed:
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model)
    
    # print config and save it
    for key, value in config.items():
        logging.info(f"{key} = {value}")
    with open(os.path.join(args.outdir, "config.json"), "w", encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    # define trainer
    trainer = Trainer(
        steps=0,
        epochs=0,
        data_loader=data_loader,
        sampler=sampler,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
    )

    # load pretrained parameters from checkpoint
    if len(args.pretrain) != 0:
        trainer.load_checkpoint(args.pretrain, load_only_params=True)
        logging.info(f"Successfully load parameters from {args.pretrain}.")

    # resume from checkpoint
    if len(args.resume) != 0:
        trainer.load_checkpoint(args.resume)
        logging.info(f"Successfully resumed from {args.resume}.")
    
    # run training loop
    try:
        trainer.run()
    except KeyboardInterrupt:
        logging.info(f"KeyboardInterrupt @ {trainer.steps}steps.")
        trainer.save_checkpoint(
            os.path.join(config["outdir"], f"checkpoint-{trainer.steps:07d}steps.pkl")
        )
        logging.info(f"Successfully saved checkpoint @ {trainer.steps}steps.")


if __name__ == "__main__":
    main()
