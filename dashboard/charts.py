"""
dashboard/charts.py
------------------
Interactive Plotly charts for the Streamlit dashboard.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional


def plot_reward_trend(df: pd.DataFrame) -> go.Figure:
    """Plots training reward trends over episodes with rolling averages."""
    fig = go.Figure()
    
    # Raw rewards
    fig.add_trace(go.Scatter(
        x=df["episode"],
        y=df["reward"],
        mode="lines",
        name="Episode Reward",
        line=dict(color="rgba(0, 123, 255, 0.4)", width=1.5)
    ))
    
    # Rolling average (window of 10 episodes)
    if len(df) >= 10:
        rolling_avg = df["reward"].rolling(window=10).mean()
        fig.add_trace(go.Scatter(
            x=df["episode"],
            y=rolling_avg,
            mode="lines",
            name="10-Episode Rolling Avg",
            line=dict(color="#007bff", width=3)
        ))
        
    fig.update_layout(
        title="Agent Learning Reward Curve",
        xaxis_title="Episodes",
        yaxis_title="Cumulative Reward",
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_waiting_time_trend(df: pd.DataFrame) -> go.Figure:
    """Plots average waiting times across training episodes."""
    fig = px.line(
        df,
        x="episode",
        y="avg_waiting_time",
        title="Average Vehicle Waiting Time Trend",
        labels={"episode": "Episodes", "avg_waiting_time": "Average Waiting Time (seconds)"},
        color_discrete_sequence=["#28a745"]
    )
    fig.update_layout(template="plotly_white")
    return fig


def plot_queue_length_trend(df: pd.DataFrame) -> go.Figure:
    """Plots average vehicle queue lengths across training episodes."""
    fig = px.line(
        df,
        x="episode",
        y="avg_queue_length",
        title="Average Queue Length Trend",
        labels={"episode": "Episodes", "avg_queue_length": "Average Queue Length (vehicles)"},
        color_discrete_sequence=["#dc3545"]
    )
    fig.update_layout(template="plotly_white")
    return fig


def plot_comparison_chart(df: pd.DataFrame) -> go.Figure:
    """Plots direct comparison between Fixed Signal vs Trained AI Agent."""
    fig = go.Figure()
    
    # Set bar categories
    categories = df["Metric"].tolist()
    fixed_vals = df["Fixed Signal"].tolist()
    ai_vals = df["AI Signal (RL)"].tolist()
    
    fig.add_trace(go.Bar(
        name="Fixed-Time Signal",
        x=categories,
        y=fixed_vals,
        marker_color="#dc3545"
    ))
    
    fig.add_trace(go.Bar(
        name="Adaptive AI Agent (RL)",
        x=categories,
        y=ai_vals,
        marker_color="#28a745"
    ))
    
    fig.update_layout(
        title="Performance Comparison: Fixed-Time vs. AI Signal Agent",
        barmode="group",
        template="plotly_white",
        yaxis_title="Value",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig
