# Reinforcement Learning Formulation

This document details the Reinforcement Learning (RL) mathematical formulation, state representations, actions, and rewards designed for the adaptive traffic signal agent.

---

## 🧠 MDP Formulation

We formulate the traffic signal control problem as a Markov Decision Process (MDP) represented by the tuple $(S, A, P, R, \gamma)$, where:

### 1. State Space ($S$)
To optimize the junction effectively, the agent must observe the physical configuration and traffic accumulation of all approaches. We define a **12-dimensional continuous state space vector**:
$$s = [q_N, w_N, c_N, q_S, w_S, c_S, q_E, w_E, c_E, q_W, w_W, c_W]$$

For each approach ($d \in \{\text{North, South, East, West}\}$), we observe:
- **Queue Length ($q_d$)**: The total number of vehicles currently halting/waiting on the incoming lanes.
- **Average Waiting Time ($w_d$)**: The accumulated waiting time of vehicles currently on that approach.
- **Vehicle Count ($c_d$)**: The overall density/number of vehicles present on the approach edges.

This balanced feature vector gives the model structural indicators to prevent both localized blockages (queue sizes) and severe individual vehicle delays (average waiting time).

### 2. Action Space ($A$)
The agent controls the phase configuration of the 4-way intersection. At each decision point, the agent selects one of **4 discrete actions**:

| Action | Active Green Phase | Target Directions |
| :---: | :--- | :--- |
| **0** | North-South Green | High-speed flow for vehicles travelling N $\leftrightarrow$ S |
| **1** | North-South Left Turn | Safe left turns crossing opposite lanes |
| **2** | East-West Green | High-speed flow for vehicles travelling E $\leftrightarrow$ W |
| **3** | East-West Left Turn | Safe left turns crossing opposite lanes |

Selecting a new action automatically schedules a short safety transition (yellow phase) before opening the target lanes.

### 3. Reward Function ($R$)
The goal is to maximize cumulative rewards, which corresponds to minimizing travel delays. The custom reward function is defined as:
$$R = - \left( \alpha \sum_{d} w_d + \beta \sum_{d} q_d \right) + \omega_{switch} \cdot \mathbb{I}_{switch} + \phi_{emergency}$$

Where:
- $\alpha = 0.5$: Penalty multiplier for vehicle waiting times.
- $\beta = 0.3$: Penalty multiplier for overall queue lengths.
- $\omega_{switch} = -2.0$: Action switch penalty, preventing the agent from rapidly oscillating signals, which would disrupt physical traffic flow.
- $\phi_{emergency} = 10.0$: Positive reward bonus given when emergency priority vehicles are successfully cleared from waiting approaches.

---

## 🤖 Optimization Algorithms

The system implements and supports two primary paradigms:

### A. Deep Q-Networks (DQN)
DQN is a value-based off-policy algorithm that learns to approximate the optimal action-value function:
$$Q^*(s, a) = \mathbb{E} \left[ r + \gamma \max_{a'} Q^*(s', a') \mid s, a \right]$$

Features implemented in the custom PyTorch DQNAgent:
- **Experience Replay Buffer**: Decouples consecutive experiences and breaks temporal correlations by sampling randomly from past memories.
- **Target Network**: Employs a secondary target network updated periodically to stabilize the training targets.

### B. Proximal Policy Optimization (PPO)
PPO is an on-policy actor-critic algorithm that optimizes policy gradients directly. It uses a clipped objective function to ensure training updates are conservative, preventing policy collapse:
$$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta)\hat{A}_t, \, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right]$$

PPO is highly stable, hyperparameter resilient, and serves as our default recommended agent backend for complex SUMO simulations.
