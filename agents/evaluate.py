"""
agents/evaluate.py
------------------
Evaluation pipeline for loading trained models (PPO or DQN) and benchmarking 
them against the Fixed-Time traffic light controller.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add workspace to path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import cfg
from utils.logger import setup_logger
from utils.helpers import set_seed
from simulation.environment import TrafficEnv
from agents.rl_agent import DQNAgent

logger = setup_logger("agents.evaluate")


def run_evaluation(env: TrafficEnv, model_type: str = "ppo") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Runs a full simulation evaluation for both Fixed Signal and AI Signal."""
    # 1. Run Fixed Baseline
    logger.info("Running Fixed Signal Evaluation Baseline...")
    env.reset()
    fixed_wait_history = []
    fixed_queue_history = []
    
    phase_schedule = [0, 1, 2, 3]
    phase_durations = [30, 10, 30, 10]
    current_phase_idx = 0
    phase_timer = 0
    
    for step in range(env.max_steps):
        active_phase = phase_schedule[current_phase_idx]
        obs, _, done, _, _ = env.step(active_phase)
        
        fixed_wait_history.append(np.mean(obs[[1, 4, 7, 10]]))
        fixed_queue_history.append(np.mean(obs[[0, 3, 6, 9]]))
        
        phase_timer += 1
        if phase_timer >= phase_durations[current_phase_idx]:
            phase_timer = 0
            current_phase_idx = (current_phase_idx + 1) % len(phase_schedule)
            
        if done:
            break
            
    fixed_throughput = env.total_throughput
    
    # 2. Run AI Signal Signal Controller
    logger.info("Running Trained AI Traffic Signal Evaluation...")
    env.reset()
    ai_wait_history = []
    ai_queue_history = []
    
    is_sb3_loaded = False
    model = None
    
    # Attempt to load stable-baselines PPO model
    if model_type == "ppo":
        try:
            from stable_baselines3 import PPO
            model_zip = cfg.agent.model_save_path.with_suffix(".zip")
            if model_zip.exists():
                model = PPO.load(str(cfg.agent.model_save_path))
                is_sb3_loaded = True
                logger.info("PPO Model successfully loaded.")
        except ImportError:
            pass

    if not is_sb3_loaded:
        # Fallback to loading PyTorch DQNAgent
        dqn_path = cfg.agent.model_save_path.with_suffix(".pth")
        if dqn_path.exists():
            model = DQNAgent(state_dim=12, action_dim=4)
            model.load(dqn_path)
            logger.info("DQN Model successfully loaded.")
        else:
            logger.error("No trained models found! Please run training script first.")
            sys.exit(1)

    obs, _ = env.reset()
    for step in range(env.max_steps):
        if is_sb3_loaded and model:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
        elif model:
            action = model.select_action(obs, evaluate=True)
        else:
            action = 0
            
        obs, _, done, _, _ = env.step(action)
        
        ai_wait_history.append(np.mean(obs[[1, 4, 7, 10]]))
        ai_queue_history.append(np.mean(obs[[0, 3, 6, 9]]))
        
        if done:
            break
            
    ai_throughput = env.total_throughput

    # Align arrays lengths
    min_length = min(len(fixed_wait_history), len(ai_wait_history))
    
    time_steps = list(range(min_length))
    metrics_df = pd.DataFrame({
        "Step": time_steps,
        "Fixed_WaitingTime": fixed_wait_history[:min_length],
        "AI_WaitingTime": ai_wait_history[:min_length],
        "Fixed_QueueLength": fixed_queue_history[:min_length],
        "AI_QueueLength": ai_queue_history[:min_length]
    })
    
    summary_df = pd.DataFrame([
        {
            "Metric": "Average Waiting Time (s)",
            "Fixed Signal": np.mean(fixed_wait_history),
            "AI Signal (RL)": np.mean(ai_wait_history)
        },
        {
            "Metric": "Average Queue Length (vehicles)",
            "Fixed Signal": np.mean(fixed_queue_history),
            "AI Signal (RL)": np.mean(ai_queue_history)
        },
        {
            "Metric": "Throughput (vehicles)",
            "Fixed Signal": fixed_throughput,
            "AI Signal (RL)": ai_throughput
        }
    ])
    
    return metrics_df, summary_df


def generate_graphs(metrics_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    """Generates and saves performance comparison charts."""
    cfg.graph_path = cfg.simulation.sumo_cfg.parent.parent.parent / "results" / "graphs"
    cfg.graph_path.mkdir(parents=True, exist_ok=True)
    
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    
    # Chart 1: Waiting time comparison
    plt.figure(figsize=(10, 5))
    plt.plot(metrics_df["Step"], metrics_df["Fixed_WaitingTime"], label="Fixed-Time Signal", alpha=0.7, color="#d9534f")
    plt.plot(metrics_df["Step"], metrics_df["AI_WaitingTime"], label="Adaptive AI Signal", alpha=0.8, color="#5cb85c")
    plt.title("Vehicle Waiting Time Comparison")
    plt.xlabel("Simulation Steps")
    plt.ylabel("Average Waiting Time (seconds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(cfg.graph_path / "waiting_time_comparison.png", dpi=150)
    plt.close()

    # Chart 2: Queue Lengths comparison
    plt.figure(figsize=(10, 5))
    plt.plot(metrics_df["Step"], metrics_df["Fixed_QueueLength"], label="Fixed-Time Signal", alpha=0.7, color="#d9534f")
    plt.plot(metrics_df["Step"], metrics_df["AI_QueueLength"], label="Adaptive AI Signal", alpha=0.8, color="#5cb85c")
    plt.title("Intersection Queue Length Comparison")
    plt.xlabel("Simulation Steps")
    plt.ylabel("Average Queue Length (vehicles)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(cfg.graph_path / "queue_length_comparison.png", dpi=150)
    plt.close()

    # Chart 3: Performance summary bar plot
    metrics = ["Avg Wait Time", "Avg Queue Length", "Total Throughput"]
    fixed_vals = [
        summary_df.loc[0, "Fixed Signal"],
        summary_df.loc[1, "Fixed Signal"],
        summary_df.loc[2, "Fixed Signal"]
    ]
    ai_vals = [
        summary_df.loc[0, "AI Signal (RL)"],
        summary_df.loc[1, "AI Signal (RL)"],
        summary_df.loc[2, "AI Signal (RL)"]
    ]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    titles = ["Average Waiting Time (s)", "Average Queue Length", "Total Throughput"]
    
    for i, ax in enumerate(axes):
        ax.bar(["Fixed", "AI Agent"], [fixed_vals[i], ai_vals[i]], color=["#d9534f", "#5cb85c"])
        ax.set_title(titles[i])
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
    plt.suptitle("AI Agent vs. Fixed Signal Traffic Controller Performance Summary", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(cfg.graph_path / "performance_summary.png", dpi=150)
    plt.close()
    
    logger.info(f"Evaluation graphs generated successfully in: {cfg.graph_path}")


def main():
    set_seed(42)
    
    # Initialize environment
    env = TrafficEnv(
        use_gui=False,
        density="medium",
        sumo_fallback=True,
        seed=42
    )
    
    # Standard evaluation script run (detects available trained models)
    model_choice = "ppo"
    if not cfg.agent.model_save_path.with_suffix(".zip").exists() and cfg.agent.model_save_path.with_suffix(".pth").exists():
        model_choice = "dqn"

    metrics_df, summary_df = run_evaluation(env, model_type=model_choice)
    
    # Save evaluation csv
    eval_csv = cfg.simulation.sumo_cfg.parent.parent.parent / "results" / "logs" / "evaluation_metrics.csv"
    eval_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(eval_csv, index=False)
    
    # Generate charts
    generate_graphs(metrics_df, summary_df)
    
    print("\n====================================================")
    print("EVALUATION PERFORMANCE SUMMARY:")
    print("====================================================")
    print(summary_df.to_string(index=False))
    print("====================================================\n")
    
    env.close()


if __name__ == "__main__":
    main()
