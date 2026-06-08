# Installation & Setup Guide

This document contains step-by-step setup guides for running the adaptive smart traffic simulation on different platforms.

## 🚀 Quick Start (No SUMO required)

If you don't have SUMO installed, you can still run the simulation immediately using the **pure-Python high-fidelity fallback backend**!

1. Clone or download the repository.
2. In your terminal, run:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the dashboard immediately:
   ```bash
   streamlit run dashboard/app.py
   ```
4. Click **Run Live Simulation Demo** to see the custom Python environment control cycles in real time!

---

## 🚦 Full Installation (With SUMO Traffic Engine)

To run the simulation using the actual high-fidelity urban mobility simulator (SUMO) and view traffic movements in GUI windows:

### 1. Install SUMO
- **Windows**:
  - Download the official installer from the [DLR SUMO Releases Page](https://sumo.dlr.de/docs/Downloads.php).
  - Run the `.msi` file.
  - Set the system environment variable `SUMO_HOME` to point to your installation path: e.g., `C:\Program Files (x86)\DLR\SUMO`.
  - Add `%SUMO_HOME%\bin` to your system `PATH` environment variable.

- **Linux (Ubuntu/Debian)**:
  ```bash
  sudo apt-get update
  sudo apt-get install -y sumo sumo-tools sumo-doc
  ```
  Set system environment variables (add this to your `~/.bashrc` or `~/.zshrc`):
  ```bash
  export SUMO_HOME=/usr/share/sumo
  export PATH=$SUMO_HOME/bin:$PATH
  ```

- **macOS (via Homebrew)**:
  ```bash
  brew tap osrf/simulation
  brew install sumo
  ```
  Set system environment variables (add this to your profile):
  ```bash
  export SUMO_HOME=/opt/homebrew/opt/sumo/share/sumo
  export PATH=$SUMO_HOME/bin:$PATH
  ```

### 2. Verify SUMO Installation
Open a new terminal window and type:
```bash
sumo
```
If configured correctly, you should see the SUMO version printed.

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run Training
Train the AI agent inside the SUMO environment:
```bash
python agents/train.py
```
This will train the agent, evaluate it against a fixed-time traffic light baseline, and save all graphs and metrics to the `results/` folder!

### 5. Launch the Dashboard
```bash
streamlit run dashboard/app.py
```
Use the sidebar options to toggle the SUMO backend simulator, choose traffic densities, and inspect performance improvements!
