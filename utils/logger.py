"""
utils/logger.py
---------------
Logging utilities for recording simulation and training metrics.
Handles CSV logging, Tensorboard setups, and terminal logs.
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def setup_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """Sets up a standardized console and file logger."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers if logger is re-initialized
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Optional file handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


class CSVMetricsLogger:
    """Logs structured metrics to a CSV file dynamically."""

    def __init__(self, filepath: Path, fieldnames: List[str]):
        self.filepath = filepath
        self.fieldnames = fieldnames
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._init_file()

    def _init_file(self) -> None:
        """Initializes the CSV with headers if it doesn't exist."""
        # Overwrite/Create the file and write headers
        with open(self.filepath, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()

    def log_row(self, data: Dict[str, Any]) -> None:
        """Appends a row of metrics to the CSV file."""
        filtered_data = {k: v for k, v in data.items() if k in self.fieldnames}
        with open(self.filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(filtered_data)
