"""Journal-quality matplotlib style (Applied Energy friendly)."""

from __future__ import annotations
import matplotlib as mpl

PALETTE = {
    "in_context_mpc": "#1f77b4",
    "det_mpc": "#ff7f0e",
    "oracle_mpc": "#555555",
    "pid": "#2ca02c",
    "thermostat": "#9467bd",
    "on_off": "#8c564b",
    "reference": "#555555",
    "violation": "#d62728",
    "biomass": "#2a9d8f",
}


def set_style():
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "lines.linewidth": 1.6,
            "figure.constrained_layout.use": True,
        }
    )
