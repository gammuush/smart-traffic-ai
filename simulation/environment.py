"""
simulation/environment.py
-------------------------
Gymnasium-compatible Reinforcement Learning Environment for Traffic Lights.
Supports SUMO (via TraCI) and runs a custom high-fidelity Python fallback simulation
if SUMO is not available, ensuring absolute portability.
"""

from __future__ import annotations

import os
import sys
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from utils.config import cfg
from utils.logger import setup_logger
from utils.helpers import check_sumo, get_sumo_binary
from simulation.traffic_generator import TrafficGenerator

logger = setup_logger("simulation.environment")


class TrafficEnv(gym.Env):
    """
    Gymnasium traffic light signal control environment.
    Integrates with SUMO/TraCI or falls back to a high-fidelity Python simulation.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        use_gui: bool = False,
        density: str = "medium",
        sumo_fallback: bool = True,
        seed: int = 42
    ):
        super().__init__()
        self.use_gui = use_gui
        self.density = density
        self.sumo_fallback = sumo_fallback
        self.seed_val = seed
        
        # Generator for traffic route XMLs or procedural rates
        self.traffic_gen = TrafficGenerator(seed=self.seed_val)
        
        # Determine SUMO availability
        self.sumo_available = False
        try:
            tools = check_sumo()
            if tools is not None:
                import traci
                self.traci = traci
                self.sumo_available = True
                logger.info("SUMO found! Running with SUMO backend.")
        except Exception as e:
            logger.warning(f"Could not initialize TraCI/SUMO: {e}. Fallback to pure Python mode.")

        if not self.sumo_available and not self.sumo_fallback:
            raise RuntimeError("SUMO is unavailable and fallback mode is disabled.")

        if not self.sumo_available:
            logger.info("Running in PURE PYTHON fallback simulation mode.")

        # State dimensions:
        # We track 4 approaches: North, South, East, West
        # For each approach, we track 3 metrics:
        # [queue_length, average_waiting_time, vehicle_count]
        # Total = 4 * 3 = 12 elements
        self.observation_space = spaces.Box(
            low=0.0,
            high=100.0,
            shape=(12,),
            dtype=np.float32
        )

        # Action Space: Select one of the 4 phases
        # Phase 0: NS Green
        # Phase 1: NS Left-Turn Green
        # Phase 2: EW Green
        # Phase 3: EW Left-Turn Green
        self.action_space = spaces.Discrete(4)

        # Config variables
        self.max_steps = cfg.simulation.max_steps
        self.yellow_time = cfg.simulation.yellow_time
        
        # Environment state tracking
        self.current_step = 0
        self.current_phase = 0
        self.green_duration = 0
        self.total_throughput = 0
        
        # Track statistics for analytics
        self.waiting_times_history: List[float] = []
        self.queue_lengths_history: List[float] = []
        self.rewards_history: List[float] = []
        
        # Mock / Fallback backend state variables
        self.python_queues = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
        self.python_wait_times = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
        self.python_counts = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
        self.emergency_present = {"N": False, "S": False, "E": False, "W": False}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.seed_val = seed
            random.seed(seed)
            np.random.seed(seed)
            
        self.current_step = 0
        self.current_phase = 0
        self.green_duration = 0
        self.total_throughput = 0
        self.waiting_times_history = []
        self.queue_lengths_history = []
        self.rewards_history = []

        # Reset Python simulation state
        self.python_queues = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
        self.python_wait_times = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
        self.python_counts = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
        self.emergency_present = {"N": False, "S": False, "E": False, "W": False}

        if self.sumo_available:
            self._reset_sumo()
        
        obs = self._get_observation()
        return obs, {}

    def _reset_sumo(self) -> None:
        """Helper to safely start or restart the SUMO simulation environment."""
        # Generate clean route files on reset to guarantee varied density flows
        self.traffic_gen.generate_route_file(
            output_path=cfg.simulation.sumo_cfg.parent / "intersection.rou.xml",
            max_steps=self.max_steps,
            density=self.density
        )

        sumo_bin = get_sumo_binary(self.use_gui)
        sumo_cmd = [
            sumo_bin,
            "-c", str(cfg.simulation.sumo_cfg),
            "--step-length", str(cfg.simulation.step_length),
            "--waiting-time-memory", "300"
        ]
        
        # Stop existing traci connection if running
        try:
            self.traci.close()
        except Exception:
            pass

        self.traci.start(sumo_cmd)
        # Verify SUMO is started
        self.traci.simulationStep()

    def step(
        self,
        action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        # Map selected action to phase changes
        prev_phase = self.current_phase
        is_phase_changed = (action != prev_phase)

        if is_phase_changed:
            self._handle_yellow_transition(prev_phase, action)
            self.current_phase = action
            self.green_duration = 0
        else:
            self.green_duration += 1

        # Advance backend simulation by 1 step
        if self.sumo_available:
            self.traci.simulationStep()
            # In SUMO, track throughput by departures
            arrived_cars = self.traci.simulation.getArrivedNumber()
            self.total_throughput += arrived_cars
        else:
            self._step_python_simulation(action)

        self.current_step += 1
        
        # Calculate states, reward and check termination
        obs = self._get_observation()
        reward = self._calculate_reward(is_phase_changed, obs)
        
        # Metrics reporting
        avg_wait = np.mean(obs[[1, 4, 7, 10]])
        avg_queue = np.mean(obs[[0, 3, 6, 9]])
        self.waiting_times_history.append(float(avg_wait))
        self.queue_lengths_history.append(float(avg_queue))
        self.rewards_history.append(reward)

        terminated = (self.current_step >= self.max_steps)
        truncated = False
        
        info = {
            "step": self.current_step,
            "average_waiting_time": avg_wait,
            "average_queue_length": avg_queue,
            "reward": reward,
            "throughput": self.total_throughput,
            "phase": self.current_phase
        }

        return obs, reward, terminated, truncated, info

    def _handle_yellow_transition(self, from_phase: int, to_phase: int) -> None:
        """Simulates transition safety phases."""
        if self.sumo_available:
            # Set yellow state in SUMO traffic light controller (typically 'y' values in signal definition)
            # In simple setup, let's manually transition state phases
            # Assuming junction "C" holds our signals
            try:
                # Custom quick yellow change using TraCI
                self.traci.trafficlight.setPhase("C", from_phase * 2 + 1)
                for _ in range(self.yellow_time):
                    self.traci.simulationStep()
                self.traci.trafficlight.setPhase("C", to_phase * 2)
            except Exception:
                pass
        else:
            # Python simulation sleep/delay transition step
            pass

    def _step_python_simulation(self, action: int) -> None:
        """Procedural state transition simulator for fallback runs."""
        probs = self.traffic_gen.get_spawn_probabilities(self.density)
        
        # Directions configuration
        directions = ["N", "S", "E", "W"]
        
        # Phase boundaries for green:
        # Phase 0: NS Green, Phase 1: NS Left Green, Phase 2: EW Green, Phase 3: EW Left Green
        green_dirs = []
        if action == 0:
            green_dirs = ["N", "S"]
        elif action == 1:
            green_dirs = ["N", "S"] # simplified left turn
        elif action == 2:
            green_dirs = ["E", "W"]
        elif action == 3:
            green_dirs = ["E", "W"] # simplified left turn

        for d in directions:
            # Vehicle generation
            flow_prob = probs["NS"] if d in ["N", "S"] else probs["EW"]
            if random.random() < flow_prob:
                self.python_queues[d] += 1
                self.python_counts[d] += 1
                # Emergency vehicle probability spawn
                if random.random() < 0.02:
                    self.emergency_present[d] = True

            # Waiting times tracking
            if self.python_queues[d] > 0:
                self.python_wait_times[d] += self.python_queues[d] * random.uniform(0.8, 1.2)
            else:
                self.python_wait_times[d] = 0.0

            # Traffic Light action clearance logic
            if d in green_dirs:
                # Green signal lets cars flow through
                clearance = random.randint(1, 3) if not self.emergency_present[d] else random.randint(2, 4)
                cleared = min(int(self.python_queues[d]), clearance)
                self.python_queues[d] -= cleared
                self.total_throughput += cleared
                
                # If queue drops, decrease waiting time proportionally
                if self.python_queues[d] == 0:
                    self.python_wait_times[d] = 0.0
                    self.emergency_present[d] = False

    def _get_observation(self) -> np.ndarray:
        """Retrieves real-time traffic statistics from backend."""
        obs = np.zeros(12, dtype=np.float32)

        if self.sumo_available:
            try:
                # SUMO directions maps
                # N: "N2C_0", "N2C_1" | S: "S2C_0", "S2C_1"
                # E: "E2C_0", "E2C_1" | W: "W2C_0", "W2C_1"
                lanes = {
                    "N": ["N2C_0", "N2C_1"],
                    "S": ["S2C_0", "S2C_1"],
                    "E": ["E2C_0", "E2C_1"],
                    "W": ["W2C_0", "W2C_1"]
                }
                
                idx = 0
                for d, d_lanes in lanes.items():
                    queue_len = sum(self.traci.lane.getLastStepHaltingNumber(l) for l in d_lanes)
                    wait_time = sum(self.traci.lane.getWaitingTime(l) for l in d_lanes)
                    veh_count = sum(self.traci.lane.getLastStepVehicleNumber(l) for l in d_lanes)

                    obs[idx] = float(queue_len)
                    obs[idx + 1] = float(wait_time) / max(1, veh_count)
                    obs[idx + 2] = float(veh_count)
                    idx += 3
            except Exception:
                # Fallback to local python variables if SUMO errors during fetch
                self._fill_fallback_obs(obs)
        else:
            self._fill_fallback_obs(obs)

        # Scale observation inputs to regularised space
        return np.clip(obs, 0.0, 100.0)

    def _fill_fallback_obs(self, obs: np.ndarray) -> None:
        idx = 0
        for d in ["N", "S", "E", "W"]:
            obs[idx] = float(self.python_queues[d])
            obs[idx + 1] = float(self.python_wait_times[d]) / max(1, self.python_queues[d])
            obs[idx + 2] = float(self.python_counts[d])
            idx += 3

    def _calculate_reward(self, is_phase_changed: bool, obs: np.ndarray) -> float:
        """Computes customized negative reward function."""
        # Extracts: indices corresponding to wait times and queue lengths
        q_N, w_N, _, q_S, w_S, _, q_E, w_E, _, q_W, w_W, _ = obs
        
        total_waiting_time = w_N + w_S + w_E + w_W
        total_queue_length = q_N + q_S + q_E + q_W

        # Penalty components
        reward = (
            cfg.reward.waiting_time_weight * total_waiting_time +
            cfg.reward.queue_length_weight * total_queue_length
        )

        # Apply switch penalty
        if is_phase_changed:
            reward += cfg.reward.phase_switch_penalty

        # Emergency vehicle bonus clearance
        if not self.sumo_available:
            for d in ["N", "S", "E", "W"]:
                if self.emergency_present[d] and self.python_queues[d] == 0:
                    reward += cfg.reward.emergency_bonus

        return float(reward)

    def close(self) -> None:
        if self.sumo_available:
            try:
                self.traci.close()
            except Exception:
                pass
