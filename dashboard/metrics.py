"""
dashboard/metrics.py
--------------------
Helper functions to aggregate and load metrics from CSV logs
for display in the Streamlit dashboard.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import pandas as pd


def load_training_history(filepath: Path) -> Optional[pd.DataFrame]:
    """Loads and formats the reinforcement learning training log history."""
    if not filepath.exists():
        return None
    try:
        df = pd.read_csv(filepath)
        if df.empty:
            return None
        return df
    except Exception:
        return None


def load_comparison_data(filepath: Path) -> Optional[pd.DataFrame]:
    """Loads performance comparison between Fixed and AI Signals."""
    if not filepath.exists():
        return None
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception:
        return None


def calculate_kpis(training_df: pd.DataFrame) -> Dict[str, Any]:
    """Computes high-level training performance metrics."""
    if training_df is None or training_df.empty:
        return {
            "total_episodes": 0,
            "best_reward": 0.0,
            "avg_waiting_time": 0.0,
            "avg_queue_length": 0.0,
            "total_throughput": 0
        }
    
    return {
        "total_episodes": int(training_df["episode"].max()),
        "best_reward": float(training_df["reward"].max()),
        "avg_waiting_time": float(training_df["avg_waiting_time"].mean()),
        "avg_queue_length": float(training_df["avg_queue_length"].mean()),
        "total_throughput": int(training_df["throughput"].sum())
    }
