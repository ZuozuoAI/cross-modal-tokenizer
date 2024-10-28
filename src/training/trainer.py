import os
import time
import logging
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class CrossModalTrainer:
    """
    Trainer for cross-modal tokenizer.

    Handles:
      - single-GPU and multi-GPU (DDP) training
      - gradient checkpointing
      - mixed precision (bf16/fp16)
      - learning rate warmup + cosine annealing
      - checkpoint save/load
    """

    def __init__(self, cfg: DictConfig, model: nn.Module, loss_fn: nn.Module):
        self.cfg = cfg
        self.model = model
        self.loss_fn = loss_fn
        self.device = torch.device(cfg.training.device)
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.is_main = self.rank == 0

        # Move model to device
        self.model.to(self.device)

        if self.world_size > 1:
            self.model = DDP(self.model, device_ids=[self.rank], find_unused_parameters=True)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.training.lr,
            betas=(0.9, 0.999),
            weight_decay=cfg.training.weight_decay,
        )

        # AMP scaler
        self.use_amp = getattr(cfg.training, "use_amp", False)
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        self.global_step = 0
        self.best_val_loss = float("inf")

        if self.is_main:
            Path(cfg.training.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    def _build_scheduler(self, n_steps: int):
        warmup_steps = self.cfg.training.warmup_steps
        return torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    self.optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=n_steps - warmup_steps, eta_min=1e-6
                ),
            ],
            milestones=[warmup_steps],
        )

    def train(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None):
        cfg = self.cfg.training
        total_steps = cfg.epochs * len(train_loader)
        scheduler = self._build_scheduler(total_steps)

        for epoch in range(cfg.epochs):
            self.model.train()
            if self.world_size > 1 and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)

            epoch_loss = 0.0
            t0 = time.time()

            for batch in train_loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

                with torch.cuda.amp.autocast(enabled=self.use_amp):
                    losses = self._forward_step(batch)
                    loss = losses["total"]

                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                scheduler.step()

                self.global_step += 1
                epoch_loss += loss.item()

                if self.is_main and self.global_step % cfg.log_interval == 0:
                    lr = scheduler.get_last_lr()[0]
                    logger.info(
                        f"step={self.global_step} loss={loss.item():.4f} lr={lr:.2e} "
                        f"elapsed={time.time()-t0:.1f}s"
                    )

            if val_loader is not None and (epoch + 1) % cfg.eval_every == 0:
                val_loss = self.evaluate(val_loader)
                if self.is_main and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint("best.ckpt")

            if self.is_main:
                self.save_checkpoint(f"epoch_{epoch+1:03d}.ckpt")

    def _forward_step(self, batch: Dict) -> Dict:
        # Subclasses / model wrappers should define this
        raise NotImplementedError

    def evaluate(self, loader: DataLoader) -> float:
        self.model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                losses = self._forward_step(batch)
                total += losses["total"].item()
                count += 1
        return total / max(count, 1)

    def save_checkpoint(self, name: str):
        path = Path(self.cfg.training.checkpoint_dir) / name
        state = {
            "model": (self.model.module if self.world_size > 1 else self.model).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "step": self.global_step,
            "best_val_loss": self.best_val_loss,
        }
        torch.save(state, path)
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: str):
        state = torch.load(path, map_location=self.device)
        model = self.model.module if self.world_size > 1 else self.model
        model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.global_step = state["step"]
        self.best_val_loss = state.get("best_val_loss", float("inf"))
        logger.info(f"Loaded checkpoint: {path} (step={self.global_step})")
