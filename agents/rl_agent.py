"""
agents/rl_agent.py
------------------
Custom DQN (Deep Q-Network) PyTorch agent and PPO (Proximal Policy Optimization) 
stable-baselines3 wrappers.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from utils.config import cfg
from utils.logger import setup_logger

logger = setup_logger("agents.rl_agent")


class DQNReplayBuffer:
    """Standard Replay Buffer for storing agent trajectories."""

    def __init__(self, capacity: int = 50000):
        self.capacity = capacity
        self.buffer: List[Tuple[np.ndarray, int, float, np.ndarray, bool]] = []
        self.position = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ) -> None:
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        
        return (
            torch.FloatTensor(np.array(state)),
            torch.LongTensor(action),
            torch.FloatTensor(reward),
            torch.FloatTensor(np.array(next_state)),
            torch.FloatTensor(done)
        )

    def __len__(self) -> int:
        return len(self.buffer)


class QNetwork(nn.Module):
    """Deep Q-Network Model Architecture."""

    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DQNAgent:
    """Custom Deep Q-Network Agent."""

    def __init__(self, state_dim: int = 12, action_dim: int = 4):
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.agent.learning_rate)
        self.memory = DQNReplayBuffer(cfg.agent.buffer_size)
        
        self.epsilon = cfg.agent.epsilon_start
        self.epsilon_end = cfg.agent.epsilon_end
        self.epsilon_decay = cfg.agent.epsilon_decay
        self.gamma = cfg.agent.gamma
        self.steps_done = 0

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """Epsilon-greedy action selection."""
        if evaluate or random.random() > self.epsilon:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                return int(self.policy_net(state_tensor).argmax(dim=1).item())
        else:
            return random.randint(0, self.action_dim - 1)

    def decay_epsilon(self) -> None:
        """Steps dynamic epsilon value."""
        self.epsilon = max(
            self.epsilon_end,
            cfg.agent.epsilon_start - (self.steps_done / self.epsilon_decay) * (cfg.agent.epsilon_start - self.epsilon_end)
        )

    def train_step(self, batch_size: int) -> Optional[float]:
        """Calculates loss and optimizes model gradients."""
        if len(self.memory) < batch_size:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(batch_size)
        
        states = states.to(self.device)
        actions = actions.unsqueeze(1).to(self.device)
        rewards = rewards.unsqueeze(1).to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.unsqueeze(1).to(self.device)

        # Get Q values
        current_q = self.policy_net(states).gather(1, actions)
        
        # Calculate target Q values
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * self.gamma * max_next_q

        # Compute Huber loss
        loss = nn.functional.smooth_l1_loss(current_q, target_q)
        
        # Optimize network parameters
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.steps_done += 1
        self.decay_epsilon()
        
        # Periodic update of target network
        if self.steps_done % cfg.agent.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        return float(loss.item())

    def save(self, filepath: Path) -> None:
        """Saves current weights state to disk."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done
        }, filepath)
        logger.info(f"DQN Model checkpoint saved successfully: {filepath}")

    def load(self, filepath: Path) -> None:
        """Loads weights state from disk."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
        logger.info(f"DQN Model loaded successfully: {filepath}")
