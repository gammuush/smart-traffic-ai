"""
dashboard/app.py
----------------
Interactive Streamlit dashboard for real-time visualization, 
live simulation control, training operations, and analytics comparison.
"""

from __future__ import annotations

import os
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# Add workspace path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.config import cfg
from utils.logger import setup_logger
from simulation.environment import TrafficEnv
from dashboard.metrics import load_training_history, load_comparison_data, calculate_kpis
from dashboard.charts import plot_reward_trend, plot_waiting_time_trend, plot_queue_length_trend, plot_comparison_chart

# Page Setup
st.set_page_config(
    page_title="Smart Traffic Simulation AI Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 32px;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 5px;
    }
    .sub-title {
        font-size: 16px;
        color: #64748B;
        margin-bottom: 25px;
    }
    .metric-card {
        background-color: #F8FAFC;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #0284C7;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-label {
        font-size: 13px;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #0F172A;
    }
</style>
""", unsafe_allow_html=True)

# Central Title
st.markdown("<div class='main-title'>🚦 Smart Traffic Control with AI Agents</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Reinforcement Learning adaptive signal control optimization dashboard and real-time simulator.</div>", unsafe_allow_html=True)

# Sidebar Configuration Controls
st.sidebar.header("🕹️ Simulation Settings")
backend_mode = st.sidebar.selectbox("Simulation Backend", ["Pure Python Fallback Mode", "SUMO Simulation Mode"])
density = st.sidebar.selectbox("Traffic Density", ["low", "medium", "high", "rush_hour"], index=1)
algorithm = st.sidebar.selectbox("RL Algorithm", ["ppo", "dqn"], index=0)

st.sidebar.markdown("---")
st.sidebar.header("🚀 Model Operations")

# Initialize Session States
if "training_active" not in st.session_state:
    st.session_state.training_active = False
if "sim_active" not in st.session_state:
    st.session_state.sim_active = False

# Action buttons in sidebar
if st.sidebar.button("⚙️ Train Adaptive AI Agent", use_container_width=True):
    st.session_state.training_active = True

if st.sidebar.button("🎬 Run Live Simulation Demo", use_container_width=True):
    st.session_state.sim_active = True

# Main Page Tabs
tab_live, tab_analytics, tab_learning = st.tabs([
    "📺 Live Simulator Display",
    "📈 Performance Analytics",
    "🧠 Learning Insights"
])

# ===========================================================================
# TAB 1: Live Simulator Display
# ===========================================================================
with tab_live:
    if st.session_state.sim_active:
        st.subheader("📺 Real-Time Traffic Environment Telemetry")
        
        # Instantiate environment dynamically based on configurations
        use_sumo = (backend_mode == "SUMO Simulation Mode")
        
        env = TrafficEnv(
            use_gui=False,
            density=density,
            sumo_fallback=True,
            seed=42
        )
        
        env.reset()
        
        # Create UI containers for live updates
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        m1 = col_m1.empty()
        m2 = col_m2.empty()
        m3 = col_m3.empty()
        m4 = col_m4.empty()
        
        col_c1, col_c2 = st.columns(2)
        c1 = col_c1.empty()
        c2 = col_c2.empty()
        
        stop_btn = st.button("⏹️ Stop Simulation", use_container_width=True)
        
        # Simulation cycle loop
        steps_history = []
        wait_history = []
        queue_history = []
        
        # Simulate active intersections flow
        for step in range(120): # Short runs for telemetry illustration
            if stop_btn:
                break
                
            # Basic cycle agent selection for demonstration
            # Cycles through phases: 0, 1, 2, 3
            action = (step // 15) % 4
            obs, reward, done, _, info = env.step(action)
            
            steps_history.append(step)
            current_avg_wait = np.mean(obs[[1, 4, 7, 10]])
            current_avg_queue = np.mean(obs[[0, 3, 6, 9]])
            wait_history.append(current_avg_wait)
            queue_history.append(current_avg_queue)
            
            # Update metrics cards
            m1.markdown(f"<div class='metric-card'><div class='metric-label'>Sim Step</div><div class='metric-value'>{step} / 120</div></div>", unsafe_allow_html=True)
            m2.markdown(f"<div class='metric-card'><div class='metric-label'>Average Delay</div><div class='metric-value'>{current_avg_wait:.2f} s</div></div>", unsafe_allow_html=True)
            m3.markdown(f"<div class='metric-card'><div class='metric-label'>Average Queue Length</div><div class='metric-value'>{current_avg_queue:.1f} veh</div></div>", unsafe_allow_html=True)
            m4.markdown(f"<div class='metric-card'><div class='metric-label'>Vehicle Throughput</div><div class='metric-value'>{env.total_throughput}</div></div>", unsafe_allow_html=True)
            
            # Update rolling lines charts
            fig_wait = px.line(
                x=steps_history, y=wait_history,
                title="Live Average Waiting Time (s)",
                labels={"x": "Simulation steps", "y": "Waiting Time (seconds)"},
                color_discrete_sequence=["#28a745"]
            )
            fig_wait.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
            c1.plotly_chart(fig_wait, use_container_width=True)
            
            fig_queue = px.line(
                x=steps_history, y=queue_history,
                title="Live Average Queue Length (vehicles)",
                labels={"x": "Simulation steps", "y": "Vehicles in Queue"},
                color_discrete_sequence=["#dc3545"]
            )
            fig_queue.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=40, b=20))
            c2.plotly_chart(fig_queue, use_container_width=True)
            
            time.sleep(0.05)
            
        env.close()
        st.session_state.sim_active = False
        st.success("Simulation Demo finished successfully!")
        
    else:
        st.info("💡 Select settings on the sidebar and click 'Run Live Simulation Demo' to visualize agent signals controls in real-time!")

# ===========================================================================
# TAB 2: Performance Analytics
# ===========================================================================
with tab_analytics:
    st.subheader("📊 Comparative Benchmarks: Fixed Signals vs. AI Adaptive Agent")
    
    comp_df = load_comparison_data(cfg.dashboard.comparison_csv)
    if comp_df is not None:
        # High level KPI comparison cards
        col1, col2, col3 = st.columns(3)
        
        # Waiting Time
        wt_fixed = comp_df.loc[0, "Fixed Signal"]
        wt_ai = comp_df.loc[0, "AI Signal (RL)"]
        wt_imp = comp_df.loc[0, "Improvement (%)"]
        col1.markdown(f"<div class='metric-card'><div class='metric-label'>Avg Waiting Time (s)</div><div class='metric-value'>{wt_ai:.2f}s <span style='font-size:14px;color:#28a745;'>(-{wt_imp:.1f}% reduction)</span></div></div>", unsafe_allow_html=True)

        # Queue Length
        q_fixed = comp_df.loc[1, "Fixed Signal"]
        q_ai = comp_df.loc[1, "AI Signal (RL)"]
        q_imp = comp_df.loc[1, "Improvement (%)"]
        col2.markdown(f"<div class='metric-card'><div class='metric-label'>Avg Queue Length</div><div class='metric-value'>{q_ai:.2f} veh <span style='font-size:14px;color:#28a745;'>(-{q_imp:.1f}% reduction)</span></div></div>", unsafe_allow_html=True)

        # Throughput
        tp_fixed = comp_df.loc[2, "Fixed Signal"]
        tp_ai = comp_df.loc[2, "AI Signal (RL)"]
        tp_imp = comp_df.loc[2, "Improvement (%)"]
        col3.markdown(f"<div class='metric-card'><div class='metric-label'>Total Throughput</div><div class='metric-value'>{int(tp_ai)} veh <span style='font-size:14px;color:#28a745;'>(+{tp_imp:.1f}% increase)</span></div></div>", unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Comparison plot
        fig_comp = plot_comparison_chart(comp_df)
        st.plotly_chart(fig_comp, use_container_width=True)
        
        st.dataframe(comp_df, hide_index=True, use_container_width=True)
    else:
        st.warning("⚠️ No comparative benchmarks found. Please run a training or evaluation cycle first to populate graphs.")

# ===========================================================================
# TAB 3: Learning Insights
# ===========================================================================
with tab_learning:
    st.subheader("🧠 Reinforcement Learning Agent Training Metrics")
    
    train_df = load_training_history(cfg.dashboard.training_csv)
    if train_df is not None:
        # Calculate summary values
        kpis = calculate_kpis(train_df)
        
        col_k1, col_k2, col_k3, col_k4 = st.columns(4)
        col_k1.metric("Episodes Trained", kpis["total_episodes"])
        col_k2.metric("Best Learning Reward", f"{kpis['best_reward']:.2f}")
        col_k3.metric("Overall Waiting Time", f"{kpis['avg_waiting_time']:.2f}s")
        col_k4.metric("Cumulative Throughput", kpis["total_throughput"])
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Plots training charts
        fig_rew = plot_reward_trend(train_df)
        st.plotly_chart(fig_rew, use_container_width=True)
        
        col_g1, col_g2 = st.columns(2)
        fig_w_trend = plot_waiting_time_trend(train_df)
        col_g1.plotly_chart(fig_w_trend, use_container_width=True)
        
        fig_q_trend = plot_queue_length_trend(train_df)
        col_g2.plotly_chart(fig_q_trend, use_container_width=True)
    else:
        st.warning("⚠️ No training history available yet. Select 'Train Adaptive AI Agent' in the sidebar to start.")

# Handle background training triggers
if st.session_state.training_active:
    st.session_state.training_active = False
    with st.spinner("🚀 Training AI Signal Agent in progress... This may take up to 2-3 minutes."):
        # Execute python training process
        try:
            train_script = Path(__file__).resolve().parent.parent / "agents" / "train.py"
            result = subprocess.run([sys.executable, str(train_script), "--demo"], capture_output=True, text=True)
            if result.returncode == 0:
                st.success("🎉 AI Agent Training completed successfully! Reloading metrics charts...")
                st.rerun()
            else:
                st.error(f"❌ Training error:\n{result.stderr}")
        except Exception as e:
            st.error(f"❌ Execution failed: {e}")
