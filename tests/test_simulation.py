"""
tests/test_simulation.py
------------------------
Automated tests for validating configurations, generators, 
and Gymnasium environment operations.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

from utils.config import cfg
from simulation.traffic_generator import TrafficGenerator
from simulation.environment import TrafficEnv


def test_config_initialization():
    """Validates configuration fields load correctly."""
    assert cfg.simulation.max_steps > 0
    assert cfg.agent.gamma == 0.99
    assert cfg.reward.waiting_time_weight < 0


def test_traffic_generator(tmp_path):
    """Validates route generation file output formatting."""
    gen = TrafficGenerator(seed=42)
    output_xml = tmp_path / "test_intersection.rou.xml"
    
    gen.generate_route_file(output_path=output_xml, max_steps=100, density="medium")
    
    assert output_xml.exists()
    assert output_xml.stat().st_size > 0


def test_environment_reset_and_steps():
    """Validates Gymnasium observations, rewards, and simulation steps transitions."""
    env = TrafficEnv(use_gui=False, density="low", sumo_fallback=True, seed=10)
    
    obs, info = env.reset(seed=10)
    assert obs.shape == (12,)
    assert isinstance(info, dict)
    
    # Step the environment
    action = 0  # Phase 0
    next_obs, reward, terminated, truncated, next_info = env.step(action)
    
    assert next_obs.shape == (12,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "average_waiting_time" in next_info
    
    env.close()
