#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from configs.config import DEVICE, FT_GRAD_CLIP
from src.utils.metrics import calculate_binary_metrics


@dataclass
class TrainerConfig:
    max_epochs: int
    patience: int
    grad_clip: float = FT_GRAD_CLIP


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: Optimizer,
        loss_fn: torch.nn.Module,
        cfg: TrainerConfig,
        scheduler: Optional[_LRScheduler] = None,
        logger=None,
    ) -> None:
        self.model = model.to(DEVICE)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.cfg = cfg
        self.scheduler = scheduler
        self.logger = logger

        self.best_f1 = -1.0
        self.best_state: Optional[Dict[str, Any]] = None
        self.no_improve_epochs = 0

    # ---------------------------------------------------------------
    def train_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_samples = 0

        all_true = []
        all_score = []

        for batch in loader:
            x, y = batch
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            loss = self.loss_fn(logits, y)

            if torch.isnan(loss):
                if self.logger:
                    self.logger.warning("NaN loss ở epoch %d, skip batch", epoch)
                continue

            loss.backward()
            if self.cfg.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()

            bs = x.size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs

            all_true.append(y.detach().cpu().numpy())
            all_score.append(torch.sigmoid(logits).detach().cpu().numpy())

        if n_samples == 0:
            return {"loss": float("nan"), "f1": 0.0}

        y_true = np.concatenate(all_true, axis=0)
        y_score = np.concatenate(all_score, axis=0)

        # mặc định threshold 0.5 ở train
        metrics = calculate_binary_metrics(y_true, y_score, threshold=0.5)
        avg_loss = total_loss / n_samples
        metrics["loss"] = avg_loss
        return metrics

    # ---------------------------------------------------------------
    def evaluate(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Tính loss + các metric (F1, precision, recall, ...) trên tập validation.
        Có grid-search threshold để lấy F1 tốt nhất.
        """
        self.model.eval()
        total_loss = 0.0
        n_samples = 0

        all_true = []
        all_score = []

        with torch.no_grad():
            for x, y in loader:
                x = x.to(DEVICE)
                y = y.to(DEVICE)

                logits = self.model(x)
                loss = self.loss_fn(logits, y)

                if torch.isnan(loss):
                    if self.logger:
                        self.logger.warning(
                            "NaN loss (val) ở epoch %d, skip batch", epoch
                        )
                    continue

                bs = x.size(0)
                total_loss += float(loss.item()) * bs
                n_samples += bs

                score = torch.sigmoid(logits)
                all_true.append(y.cpu().numpy())
                all_score.append(score.cpu().numpy())

        if n_samples == 0 or not all_true:
            return {"loss": float("nan"), "f1": 0.0, "threshold": 0.5}

        y_true = np.concatenate(all_true, axis=0)
        y_score = np.concatenate(all_score, axis=0)

        # Grid search threshold để tối ưu F1
        best_f1 = -1.0
        best_thr = 0.5
        for t in np.linspace(0.1, 0.9, 17):
            m = calculate_binary_metrics(y_true, y_score, threshold=float(t))
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_thr = float(t)

        metrics = calculate_binary_metrics(y_true, y_score, threshold=best_thr)
        metrics["threshold"] = best_thr
        metrics["loss"] = total_loss / n_samples
        return metrics

    # ---------------------------------------------------------------
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
    ) -> Dict[str, float]:
        for epoch in range(1, self.cfg.max_epochs + 1):
            train_metrics = self.train_epoch(train_loader, epoch)
            val_metrics = self.evaluate(val_loader, epoch)

            if self.logger:
                self.logger.info(
                    "Epoch %03d | "
                    "Train loss: %.4f F1: %.4f | "
                    "Val loss: %.4f F1: %.4f (thr=%.2f)",
                    epoch,
                    train_metrics.get("loss", float("nan")),
                    train_metrics.get("f1", 0.0),
                    val_metrics.get("loss", float("nan")),
                    val_metrics.get("f1", 0.0),
                    val_metrics.get("threshold", 0.5),
                )

            # LR scheduler (nếu có) – dùng loss val
            if self.scheduler is not None:
                val_loss = val_metrics.get("loss", float("nan"))
                if not np.isnan(val_loss):
                    self.scheduler.step(val_loss)

            # Early stopping theo F1 val
            val_f1 = val_metrics.get("f1", 0.0)
            if val_f1 > self.best_f1:
                self.best_f1 = val_f1
                self.no_improve_epochs = 0
                self.best_state = {
                    "model": self.model.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                }
            else:
                self.no_improve_epochs += 1

            if self.no_improve_epochs >= self.cfg.patience:
                if self.logger:
                    self.logger.info(
                        "Early stopping sau %d epoch không cải thiện.",
                        self.cfg.patience,
                    )
                break

        return {"best_f1": self.best_f1}
