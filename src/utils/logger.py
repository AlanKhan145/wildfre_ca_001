#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    save_dir: Optional[Path] = None,
    filename: str = "log.txt",
) -> logging.Logger:
    """
    Tạo logger với 2 handler:
        - StreamHandler: in ra console
        - FileHandler  : ghi ra file trong save_dir/filename
    """
    logger = logging.getLogger(name)

    if getattr(logger, "_configured", False):
        return logger

    logger.setLevel(logging.INFO)
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(save_dir / filename, encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    logger._configured = True
    return logger
