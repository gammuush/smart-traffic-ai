"""
utils/config.py
---------------
Central configuration for the Smart Traffic AI simulation.
All hyperparameters, paths, and environment settings are defined here.
Modify this file to tune training and simulation behaviour.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
RESULTS_DIR: Path = ROOT_DIR / "results"
LOGS_DIR: Path = RESULTS_DIR / "logs"
MODELS_DIR: Path = RESULTS_DIR / "models"
GRAPHS_DIR: Path = RESULTS_DIR / "graphs"
SUMO_CONFIG_DIR: Path = ROOT_DIR / "simulation" / "sumo_config"

# Ensure result directories exist at import time
for _d in (LOGS_DIR, MODELS_DIR, GRAPHS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Simulation configuration
# ---------------------------------------------------------------------------
@dataclass
class SimulationConfig:
    """Parameters that control the SUMO / Python traffic simulation."""

    # Number of simulation steps per episode
    max_steps: int = 5400                      # ~1.5 hours of simulated time
    # Seconds per simulation step
    step_length: float = 1.0
    # Traffic density preset: "low" | "medium" | "high" | "rush_hour"
    traffic_density: str = "medium"
    # Vehicles spawned per step at each entry point (density multiplier)
    spawn_probability: float = 0.3
    # Number of lanes per direction
    num_lanes: int = 2
    # Whether to render the SUMO GUI (requires SUMO installed)
    use_gui: bool = False
    # Path to the main SUMO config file
    sumo_cfg: Path = SUMO_CONFIG_DIR / "intersection.sumocfg"
    # Use the pure-Python fallback if SUMO is unavailable
    sumo_fallback: bool = True
    # Seed for reproducibility
    seed: int = 42

    # Phase definitions: list of (green_directions, duration_seconds)
    # Directions: N=North, S=South, E=East, W=West
    phases: List[Tuple[str, int]] = field(default_factory=lambda: [
        ("NS", 30),   # Phase 0 – North-South green
        ("NSL", 10),  # Phase 1 – North-South left-turn green
        ("EW", 30),   # Phase 2 – East-West green
        ("EWL", 10),  # Phase 3 – East-West left-turn green
    ])

    # Minimum green time before a phase switch is allowed (seconds)
    min_green_time: int = 10
    # Maximum green time before forced phase switch (seconds)
    max_green_time: int = 60
    # Yellow transition time (seconds)
    yellow_time: int = 4


# ---------------------------------------------------------------------------
# RL / Agent configuration
# ---------------------------------------------------------------------------
@dataclass
class AgentConfig:
    """Hyperparameters for the Reinforcement Learning agent."""

    # Algorithm: "ppo" | "dqn"
    algorithm: str = "ppo"
    # Total training timesteps
    total_timesteps: int = 200_000
    # Number of parallel environments
    n_envs: int = 1
    # Discount factor
    gamma: float = 0.99
    # Learning rate
    learning_rate: float = 3e-4
    # PPO-specific: number of steps per update
    n_steps: int = 2048
    # PPO-specific: number of minibatches
    batch_size: int = 64
    # PPO-specific: number of epochs per update
    n_epochs: int = 10
    # PPO-specific: clip range
    clip_range: float = 0.2
    # DQN-specific: replay buffer size
    buffer_size: int = 50_000
    # DQN-specific: epsilon start (exploration)
    epsilon_start: float = 1.0
    # DQN-specific: epsilon end
    epsilon_end: float = 0.05
    # DQN-specific: epsilon decay steps
    epsilon_decay: int = 10_000
    # DQN-specific: target network update frequency
    target_update_freq: int = 500
    # Evaluation frequency (timesteps)
    eval_freq: int = 10_000
    # Number of evaluation episodes
    n_eval_episodes: int = 5
    # Model checkpoint frequency (timesteps)
    checkpoint_freq: int = 25_000
    # Verbose level (0=silent, 1=info, 2=debug)
    verbose: int = 1
    # Seed
    seed: int = 42
    # Path to save trained model
    model_save_path: Path = MODELS_DIR / "ppo_traffic_agent"
    # TensorBoard log directory
    tensorboard_log: Path = LOGS_DIR / "tensorboard"


# ---------------------------------------------------------------------------
# Reward function weights
# ---------------------------------------------------------------------------
@dataclass
class RewardConfig:
    """Weights used to compute the RL reward signal."""

    # Penalty per vehicle-second of waiting time (negative)
    waiting_time_weight: float = -0.5
    # Penalty per vehicle in queue (negative)
    queue_length_weight: float = -0.3
    # Bonus per vehicle that passed through this step (positive)
    throughput_weight: float = 1.0
    # Penalty for unnecessary phase switches (negative)
    phase_switch_penalty: float = -2.0
    # Bonus for emergency vehicle clearance
    emergency_bonus: float = 10.0


# ---------------------------------------------------------------------------
# Dashboard configuration
# ---------------------------------------------------------------------------
@dataclass
class DashboardConfig:
    """Settings for the Streamlit visualisation dashboard."""

    # Refresh rate in seconds
    refresh_interval: int = 2
    # Maximum data points shown in rolling charts
    max_chart_points: int = 300
    # Path to the live metrics CSV written by the simulation
    live_metrics_csv: Path = LOGS_DIR / "live_metrics.csv"
    # Path to training history CSV
    training_csv: Path = LOGS_DIR / "training_history.csv"
    # Comparison CSV (fixed vs AI)
    comparison_csv: Path = LOGS_DIR / "comparison_results.csv"


# ---------------------------------------------------------------------------
# Convenience accessor
# ---------------------------------------------------------------------------
@dataclass
class Config:
    """Aggregate config object — import this to access all settings."""

    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)


# Singleton instance for easy import
cfg = Config()
