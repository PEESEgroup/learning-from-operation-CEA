"""Figure builders for CEA in-context-MPC experiments.

Each function takes plain arrays / dicts and writes a figure to ``figures/``.
Kept decoupled from the model/controller so an agent can regenerate figures from
saved results without re-running experiments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt

from plotting.style import set_style, PALETTE


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_climate_trajectory(
    t_days,
    ys,
    cons=None,
    path="figures/climate.png",
    title="Indoor climate",
    color=None,
):
    """ys: [N,4] = [W_g, CO2_ppm, T_C, RH_pct]."""
    set_style()
    color = color or PALETTE["in_context_mpc"]
    fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    ax[0].plot(t_days, ys[:, 2], color=color)
    ax[0].set_ylabel("T [°C]")
    ax[1].plot(t_days, ys[:, 3], color=color)
    ax[1].set_ylabel("RH [%]")
    ax[2].plot(t_days, ys[:, 1], color=color)
    ax[2].set_ylabel("CO$_2$ [ppm]")
    ax[2].set_xlabel("time [days]")
    if cons is not None:
        ax[1].axhline(cons.RH_max, ls="--", color=PALETTE["violation"], lw=0.8)
        ax[2].axhline(cons.CO2_max, ls="--", color=PALETTE["violation"], lw=0.8)
    ax[0].set_title(title)
    return _save(fig, path)


def plot_growth(t_days, W_g, path="figures/growth.png"):
    set_style()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t_days, W_g, color=PALETTE["biomass"])
    ax.set_xlabel("time [days]")
    ax.set_ylabel("dry weight [g m$^{-2}$]")
    ax.set_title("Lettuce biomass accumulation")
    return _save(fig, path)


def plot_control_actions(
    t_days, us, path="figures/control.png", title="Control actions", color=None
):
    """us: [N,3] = [u_co2, u_vent, u_heat]."""
    set_style()
    color = color or PALETTE["in_context_mpc"]
    fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    labels = ["CO$_2$ inj. [mg m$^{-2}$ s$^{-1}$]", "vent [mm s$^{-1}$]", "heat [W m$^{-2}$]"]
    for i in range(3):
        ax[i].plot(t_days, us[:, i], color=color)
        ax[i].set_ylabel(labels[i])
    ax[2].set_xlabel("time [days]")
    ax[0].set_title(title)
    return _save(fig, path)


def plot_controller_comparison(metrics: Dict[str, Dict], path="figures/comparison.png"):
    """metrics: {name: {'profit':.., 'energy':.., 'viol_T':.., 'yield':..}}."""
    set_style()
    names = list(metrics.keys())
    keys = ["profit", "energy", "viol_T", "yield"]
    titles = [
        "Profit [$ m$^{-2}$]",
        "Energy cost [$ m$^{-2}$]",
        "Temp. violation [%]",
        "Yield [g m$^{-2}$]",
    ]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3))
    for j, (k, ttl) in enumerate(zip(keys, titles)):
        vals = [metrics[n].get(k, np.nan) for n in names]
        colors = [PALETTE.get(n, "#777") for n in names]
        ax[j].bar(range(len(names)), vals, color=colors)
        ax[j].set_xticks(range(len(names)))
        ax[j].set_xticklabels(names, rotation=30, ha="right")
        ax[j].set_title(ttl)
    return _save(fig, path)


def plot_evolution_capture(
    s_progress,
    err_icl,
    err_static,
    path="figures/evolution_capture.png",
    *,
    xlabel="developmental progress  s $\\in$ [0,1]",
    title="Context effect across the simulated crop cycle",
):
    """Plot contextual and zero-context error across a normalized sequence."""
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(s_progress, err_icl, label="in-context surrogate", color=PALETTE["in_context_mpc"])
    ax.plot(
        s_progress, err_static, label="static surrogate (no context)", color=PALETTE["pid"], ls="--"
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("one-step prediction error")
    ax.set_title(title)
    ax.legend()
    return _save(fig, path)
