#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def boundary_length(mask: np.ndarray) -> float:
    """
    Độ dài biên của vùng cháy (binary 0/1, shape (H, W)).

    Dùng chênh lệch 4-neighbour:
        - so sánh với ảnh dịch theo trục x, y.
    """
    mask = (mask > 0).astype(np.int32)

    diff_h = np.abs(mask[:, 1:] - mask[:, :-1]).sum()
    diff_v = np.abs(mask[1:, :] - mask[:-1, :]).sum()
    return float(diff_h + diff_v)


def confusion_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[int, int, int, int]:
    y_true = (y_true > 0).astype(int).ravel()
    y_pred = (y_pred > 0).astype(int).ravel()

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tp, fp, tn, fn


def calculate_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """
    Tính Precision, Recall, F1, IoU cho binary classification.
    """
    y_pred = (y_score >= threshold).astype(int)
    tp, fp, tn, fn = confusion_binary(y_true, y_pred)

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    acc = (tp + tn) / (tp + fp + tn + fn + eps)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "accuracy": float(acc),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
