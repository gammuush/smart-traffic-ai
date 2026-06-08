# 🚦 Smart Traffic Simulation with AI Agents

[![GitHub-Ready](https://img.shields.io/badge/GitHub-Ready-success.svg?style=flat-square&logo=github)](https://github.com/)
[![CI Pipeline](https://img.shields.io/badge/CI-Passed-brightgreen.svg?style=flat-square)](https://github.com/)
[![SUMO Integration](https://img.shields.io/badge/SUMO-Supported-blue.svg?style=flat-square)](https://sumo.dlr.de/)
[![RL-Based](https://img.shields.io/badge/RL-PPO%20%7C%20DQN-orange.svg?style=flat-square)](https://gymnasium.farama.org/)

An advanced, production-quality, and modular Reinforcement Learning traffic control system. Intelligent agents learn to dynamically optimize 4-way intersection traffic lights signal phases to minimize delays, reduce congestion, and prioritize emergency vehicles.

---

## 📖 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Quick Start Setup](#-quick-start-setup)
- [SUMO Traffic Engine Integration](#-sumo-traffic-engine-integration)
- [How to Train & Evaluate](#-how-to-train--evaluate)
- [Interactive Dashboard Guide](#-interactive-dashboard-guide)
- [Research Motivation](#-research-motivation)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 🌟 Project Overview

Traditional traffic lights operate on rigid, fixed-time schedules, leading to unnecessary delays and severe traffic backups. This project builds a smart solution using **Reinforcement Learning (RL)**, where an adaptive traffic light agent learns how to schedule green signals dynamically based on continuous real-time lane telemetry (waiting times, queue lengths, vehicle count).

This repository is designed to be highly modular, educational, and suitable for showcase portfolios, PhD research, and smart city simulations. It works **out-of-the-box on any computer** thanks to a custom high-fidelity **pure-Python fallback simulator**, while supporting complete integration with **DLR SUMO (Simulation of Urban Mobility)** via the TraCI API.

---

## ✨ Key Features

- 🚦 **Dual-Engine Support**: Operates with high-fidelity SUMO backend or our modular pure-Python fallback.
- 🧠 **Multi-Agent Signal Optimization**: Trains agents using state-of-the-art **PPO (Stable-Baselines3)** or custom **DQN (PyTorch)** value networks.
- 🏎️ **Dynamic Traffic Generation**: Procedurally spawns vehicles matching various density configurations (`low`, `medium`, `high`, `rush_hour`).
- 🚑 **Emergency Vehicle Priority**: Identifies arriving emergency priority units and implements adaptive signals clearance behavior.
- 📺 **Streamlit Control Panel**: Fully functional dashboard that streams live telemetry and reward progress curves using interactive Plotly widgets.
- 📊 **Comparative Benchmarking**: Compares AI results directly against standard fixed-cycle traffic signals.

---

## 🏗️ System Architecture

Our environment formulation splits intelligence from simulation. Check out the flowchart below representing the modular ecosystem:

![System Architecture Diagram](docs/architecture_diagram.png)

```mermaid
graph TD
    A[Streamlit Dashboard Dashboard] --> B[Training Pipeline agents/train.py]
    A --> C[Live Environment simulation/environment.py]
    B --> D[RL Agent agents/rl_agent.py]
    D --> C
    C --> E[SUMO Traffic Engine via TraCI]
    C --> F[Pure Python Simulation Fallback]
```

Detailed architectural explanations and diagrams are available inside [docs/architecture.md](file:///c:/projects/Traffic%20Simulation/smart-traffic-ai/docs/architecture.md).

---

## ⚡ Quick Start Setup

To run the simulation **immediately** on any system without installing SUMO:

1. **Clone the repository**:
   ```bash
   git clone https://github.com/your-username/smart-traffic-ai.git
   cd smart-traffic-ai
   ```

2. **Install Pip dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the Dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```
   *Your browser will automatically open to http://localhost:8501. Click **"Run Live Simulation Demo"** to watch the signals adapt dynamically!*

---

## 🚦 SUMO Traffic Engine Integration

For high-fidelity academic simulations using real physics and GUI layout tools:

1. **Install SUMO**:
   - **Ubuntu/Debian**:
     ```bash
     sudo apt-get update && sudo apt-get install -y sumo sumo-tools sumo-doc
     ```
   - **macOS**:
     ```bash
     brew tap osrf/simulation
     brew install sumo
     ```
   - **Windows**: Download the installer from the [Official SUMO Website](https://sumo.dlr.de/docs/Downloads.php). Make sure to set your system environment variable `SUMO_HOME` to your installation directory (e.g. `C:\Program Files (x86)\DLR\SUMO`).

2. **Configure path variables**:
   Add `%SUMO_HOME%\bin` or `$SUMO_HOME/bin` to your system `PATH`.

Detailed verification procedures are covered in [docs/setup.md](file:///c:/projects/Traffic%20Simulation/smart-traffic-ai/docs/setup.md).

---

## 🏋️ How to Train & Evaluate

### Training the Agent
To start the training loop:
```bash
python agents/train.py
```
This script will:
1. Run a benchmark evaluation using traditional fixed-time cycles.
2. Launch RL training (using PPO or custom DQN fallback) for $200,000$ steps.
3. Automatically write episode logs and save checkpoints in the `results/` folder.

To trigger a fast demo training run of 10,000 steps, execute:
```bash
python agents/train.py --demo
```

### Evaluating performance
To run a comparative evaluation of the trained model and view printed matrices:
```bash
python agents/evaluate.py
```
This prints metrics and generates three PNG charts in `results/graphs/` comparing average waiting times, queue sizes, and vehicle throughput.

## 📺 Interactive Dashboard Guide

The Streamlit dashboard contains three modules:

1. **📺 Live Simulator Display**: Launch step-by-step simulations. Tweak traffic density, toggle backends, select green signals, and watch real-time line charts update.
2. **📈 Performance Analytics**: Compare AI vs. Fixed Signals. It displays comparative KPIs, improvement percentages, and dual grouped bar charts.
3. **🧠 Learning Insights**: View training statistics, rolling reward curves, and historical wait times over all trained episodes.

### System Screenshot:
![Smart Traffic Control Dashboard Screenshot](docs/dashboard_screenshot.png)

---

## 🔬 Research Motivation

Optimizing urban intersections is a fundamental challenge in smart city infrastructure. Fixed controllers fail under dynamic, fluctuating traffic patterns, resulting in millions of hours wasted idling and increased carbon emissions. Reinforcement Learning formulated on Markov Decision Processes (MDP) presents a powerful paradigm: agents learn optimal control policies from trial-and-error, adapting to complex traffic states.

Mathematical MDP formulations are detailed in [docs/reinforcement_learning.md](file:///c:/projects/Traffic%20Simulation/smart-traffic-ai/docs/reinforcement_learning.md).

---

## 🔮 Future Improvements

- **Multi-Agent Traffic Signals (MARL)**: Coordinate grid systems containing multiple adjacent intersections using cooperative algorithms like QMIX.
- **Accident and Lane Obstruction Simulation**: Force lanes shutdown during run-time, prompting agents to optimize routes around dynamic bottlenecks.
- **V2X Communication**: Allow vehicles to communicate acceleration intentions to the signal box for earlier green lights scheduling.

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more details.
