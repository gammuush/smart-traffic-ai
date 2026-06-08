# System Architecture

This document describes the modular architecture of the **Smart Traffic Control Simulation with AI Agents** project.

## 🏗️ System Overview

The project is structured as a standard modular reinforcement learning environment that separates the simulation environment dynamics from the decision-making agent core.

![System Architecture Diagram](file:///c:/projects/Traffic%20Simulation/smart-traffic-ai/docs/architecture_diagram.png)

```mermaid
graph TD
    A[Streamlit Dashboard Dashboard] --> B[Training Pipeline agents/train.py]
    A --> C[Live Environment simulation/environment.py]
    B --> D[RL Agent agents/rl_agent.py]
    D --> C
    C --> E[SUMO Traffic Engine via TraCI]
    C --> F[Pure Python Simulation Fallback]
```

## 📦 Component Structure

### 1. Configuration & Utilities (`utils/`)
- `config.py`: Acts as the single source of truth for hyperparameters, reward weights, paths, and environment settings.
- `logger.py`: Implements a structured CSV logger that streams live training and simulation metrics to the dashboard, and sets up system terminal printing.
- `helpers.py`: Controls global seeds for experiment reproducibility, and handles automated path lookup of the system's local SUMO installation directory.

### 2. Simulation Environment (`simulation/`)
- `environment.py`: Contains the `TrafficEnv` class, subclassed from `gymnasium.Env`.
  - Seamlessly handles connection to the SUMO interface (`traci`) when available.
  - Automatically switches to a custom high-fidelity **pure-Python fallback simulator** if SUMO isn't present, providing an identical Observation and Action space interface.
- `traffic_generator.py`: Generates SUMO `.rou.xml` files procedurally, supporting multiple traffic density presets (`low`, `medium`, `high`, `rush_hour`) and emergency vehicle injection probabilities.

### 3. Intelligence Agents (`agents/`)
- `rl_agent.py`: Outlines the decision-making networks.
  - Custom deep Q-network (`DQNAgent`) implemented in PyTorch, complete with replay buffers and target network updates.
  - Seamless integration with state-of-the-art PPO agents from Stable-Baselines3.
- `train.py` & `evaluate.py`: Coordinates the training runs, baseline comparison testing, and performance metrics graph plotting.

### 4. Interactive Dashboard (`dashboard/`)
- Built using Streamlit to offer users controls for launching simulations, viewing metrics and chart analytics, or triggering background training runs.
- Loaded with interactive, responsive Plotly widgets showing queue distributions, throughput, and learning performance curves.
