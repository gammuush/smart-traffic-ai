"""
agents/train.py
---------------
Training coordinator script for training the adaptive AI traffic light agent.
Supports both PPO (via Stable-Baselines3) and PyTorch DQNAgent fallback.
Includes a comparative evaluation run against a fixed-time signal baseline.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

# Add workspace directories to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import cfg
from utils.logger import setup_logger, CSVMetricsLogger
from utils.helpers import set_seed
from simulation.environment import TrafficEnv
from agents.rl_agent import DQNAgent

logger = setup_logger("agents.train")


def train_dqn(env: TrafficEnv, total_timesteps: int) -> DQNAgent:
    """Custom DQN agent training loop."""
    logger.info("Starting Custom DQN Training...")
    agent = DQNAgent(state_dim=12, action_dim=4)
    
    # Track metrics in a list for CSV logging
    history_logger = CSVMetricsLogger(
        filepath=cfg.dashboard.training_csv,
        fieldnames=["episode", "step", "reward", "avg_waiting_time", "avg_queue_length", "epsilon", "throughput"]
    )
    
    steps = 0
    episode = 1
    
    while steps < total_timesteps:
        state, _ = env.reset()
        episode_reward = 0.0
        episode_steps = 0
        done = False
        
        while not done:
            action = agent.select_action(state, evaluate=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            agent.memory.push(state, action, reward, next_state, done)
            loss = agent.train_step(batch_size=cfg.agent.batch_size)
            
            state = next_state
            episode_reward += reward
            episode_steps += 1
            steps += 1
            
            if steps >= total_timesteps:
                break
                
        # Log episode metrics
        avg_wait = np.mean(env.waiting_times_history)
        avg_queue = np.mean(env.queue_lengths_history)
        
        history_logger.log_row({
            "episode": episode,
            "step": steps,
            "reward": float(episode_reward),
            "avg_waiting_time": float(avg_wait),
            "avg_queue_length": float(avg_queue),
            "epsilon": float(agent.epsilon),
            "throughput": int(env.total_throughput)
        })
        
        logger.info(
            f"Episode {episode} | Steps: {steps}/{total_timesteps} | "
            f"Reward: {episode_reward:.2f} | Wait: {avg_wait:.2f}s | Queue: {avg_queue:.2f} | Epsilon: {agent.epsilon:.3f}"
        )
        
        # Save checkpoints
        if episode % 10 == 0 or steps >= total_timesteps:
            agent.save(cfg.agent.model_save_path.with_suffix(".pth"))
            
        episode += 1

    return agent


def train_ppo(env: TrafficEnv, total_timesteps: int) -> Any:
    """Stable-Baselines3 PPO Training integration."""
    logger.info("Attempting PPO training with Stable-Baselines3...")
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        
        # Custom logging callback for dashboard CSV sync
        class DashboardLoggerCallback(BaseCallback):
            def __init__(self, check_freq: int = 1000):
                super().__init__(verbose=0)
                self.check_freq = check_freq
                self.history_logger = CSVMetricsLogger(
                    filepath=cfg.dashboard.training_csv,
                    fieldnames=["episode", "step", "reward", "avg_waiting_time", "avg_queue_length", "epsilon", "throughput"]
                )
                self.episode_count = 0

            def _on_step(self) -> bool:
                # If an episode is complete
                if "dones" in self.locals and self.locals["dones"][0]:
                    self.episode_count += 1
                    env_ref = self.training_env.envs[0].unwrapped
                    avg_wait = np.mean(env_ref.waiting_times_history) if env_ref.waiting_times_history else 0.0
                    avg_queue = np.mean(env_ref.queue_lengths_history) if env_ref.queue_lengths_history else 0.0
                    total_reward = sum(env_ref.rewards_history) if env_ref.rewards_history else 0.0
                    throughput = env_ref.total_throughput
                    
                    self.history_logger.log_row({
                        "episode": self.episode_count,
                        "step": self.num_timesteps,
                        "reward": float(total_reward),
                        "avg_waiting_time": float(avg_wait),
                        "avg_queue_length": float(avg_queue),
                        "epsilon": 0.0,  # Not applicable to PPO
                        "throughput": int(throughput)
                    })
                    
                    logger.info(
                        f"Episode {self.episode_count} | Steps: {self.num_timesteps}/{total_timesteps} | "
                        f"Reward: {total_reward:.2f} | Wait: {avg_wait:.2f}s | Queue: {avg_queue:.2f}"
                    )
                return True
        
        # Build PPO model
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=cfg.agent.learning_rate,
            n_steps=cfg.agent.n_steps,
            batch_size=cfg.agent.batch_size,
            n_epochs=cfg.agent.n_epochs,
            gamma=cfg.agent.gamma,
            tensorboard_log=str(cfg.agent.tensorboard_log),
            verbose=1,
            seed=cfg.agent.seed
        )
        
        callback = DashboardLoggerCallback()
        model.learn(total_timesteps=total_timesteps, callback=callback)
        
        # Save SB3 Model
        model.save(str(cfg.agent.model_save_path))
        logger.info(f"PPO Model saved successfully at: {cfg.agent.model_save_path}")
        return model
        
    except ImportError:
        logger.warning("Stable-Baselines3 is not installed. Falling back to Custom DQN implementation.")
        return train_dqn(env, total_timesteps)


def run_fixed_baseline(env: TrafficEnv, steps: int = 1000) -> Dict[str, float]:
    """Runs a benchmark simulation using a simple fixed traffic signal phase cycle."""
    logger.info("Running baseline simulation with FIXED traffic lights...")
    env.reset()
    
    # Phase cycle: NS -> NSL -> EW -> EWL
    phase_schedule = [0, 1, 2, 3]
    phase_durations = [30, 10, 30, 10]
    
    current_phase_idx = 0
    phase_timer = 0
    
    for s in range(steps):
        active_phase = phase_schedule[current_phase_idx]
        _, _, done, _, _ = env.step(active_phase)
        
        phase_timer += 1
        if phase_timer >= phase_durations[current_phase_idx]:
            phase_timer = 0
            current_phase_idx = (current_phase_idx + 1) % len(phase_schedule)
            
        if done:
            break
            
    avg_wait = np.mean(env.waiting_times_history)
    avg_queue = np.mean(env.queue_lengths_history)
    throughput = env.total_throughput
    
    logger.info(f"Fixed-Time Signal complete | Avg Wait: {avg_wait:.2f}s | Avg Queue: {avg_queue:.2f} | Throughput: {throughput}")
    
    return {
        "avg_waiting_time": float(avg_wait),
        "avg_queue_length": float(avg_queue),
        "throughput": float(throughput)
    }


def main():
    set_seed(cfg.agent.seed)
    
    # Initialize environment
    # By default, use fallback mode if SUMO is not fully active
    env = TrafficEnv(
        use_gui=cfg.simulation.use_gui,
        density=cfg.simulation.traffic_density,
        sumo_fallback=cfg.simulation.sumo_fallback,
        seed=cfg.agent.seed
    )
    
    # Determine the number of training steps (use a smaller count for initial training check)
    total_steps = cfg.agent.total_timesteps
    # Override for quick prototype demo run if requested via command parameters
    if "--demo" in sys.argv:
        total_steps = 10000
        logger.info("DEMO Mode: Setting total training steps to 10,000.")

    # 1. Run Fixed Baseline first
    fixed_metrics = run_fixed_baseline(env, steps=1000)
    
    # 2. Train AI agent
    train_start = time.time()
    _ = train_ppo(env, total_timesteps=total_steps)
    train_duration = time.time() - train_start
    
    # 3. Evaluate AI agent
    logger.info("Evaluating AI Agent performance...")
    env.reset()
    
    # Load AI model
    is_sb3_available = False
    try:
        from stable_baselines3 import PPO
        is_sb3_available = True
    except ImportError:
        pass
        
    if is_sb3_available and cfg.agent.model_save_path.with_suffix(".zip").exists():
        model = PPO.load(str(cfg.agent.model_save_path), env=env)
        obs, _ = env.reset()
        for _ in range(1000):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, _ = env.step(int(action))
            if done:
                break
    else:
        # DQN agent eval fallback
        dqn_path = cfg.agent.model_save_path.with_suffix(".pth")
        if dqn_path.exists():
            agent = DQNAgent(state_dim=12, action_dim=4)
            agent.load(dqn_path)
            obs, _ = env.reset()
            for _ in range(1000):
                action = agent.select_action(obs, evaluate=True)
                obs, _, done, _, _ = env.step(action)
                if done:
                    break
        else:
            logger.warning("No saved AI model found for final evaluation.")

    ai_metrics = {
        "avg_waiting_time": float(np.mean(env.waiting_times_history)),
        "avg_queue_length": float(np.mean(env.queue_lengths_history)),
        "throughput": float(env.total_throughput)
    }
    
    logger.info(f"AI Signal complete | Avg Wait: {ai_metrics['avg_waiting_time']:.2f}s | Avg Queue: {ai_metrics['avg_queue_length']:.2f} | Throughput: {ai_metrics['throughput']}")

    # 4. Save and compare results
    comparison_data = pd.DataFrame([
        {
            "Metric": "Average Waiting Time (s)",
            "Fixed Signal": fixed_metrics["avg_waiting_time"],
            "AI Signal (RL)": ai_metrics["avg_waiting_time"],
            "Improvement (%)": ((fixed_metrics["avg_waiting_time"] - ai_metrics["avg_waiting_time"]) / max(1, fixed_metrics["avg_waiting_time"])) * 100
        },
        {
            "Metric": "Average Queue Length (vehicles)",
            "Fixed Signal": fixed_metrics["avg_queue_length"],
            "AI Signal (RL)": ai_metrics["avg_queue_length"],
            "Improvement (%)": ((fixed_metrics["avg_queue_length"] - ai_metrics["avg_queue_length"]) / max(1, fixed_metrics["avg_queue_length"])) * 100
        },
        {
            "Metric": "Throughput (vehicles)",
            "Fixed Signal": fixed_metrics["throughput"],
            "AI Signal (RL)": ai_metrics["throughput"],
            "Improvement (%)": ((ai_metrics["throughput"] - fixed_metrics["throughput"]) / max(1, fixed_metrics["throughput"])) * 100
        }
    ])
    
    comparison_data.to_csv(cfg.dashboard.comparison_csv, index=False)
    logger.info(f"Comparison results successfully written to: {cfg.dashboard.comparison_csv}")
    logger.info(f"Training completed successfully in {train_duration/60:.2f} minutes.")
    
    env.close()


if __name__ == "__main__":
    main()
