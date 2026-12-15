"""Plotting and figure generation."""

from .style import set_style, PALETTE
from .figures import (
    plot_climate_trajectory,
    plot_growth,
    plot_control_actions,
    plot_controller_comparison,
    plot_evolution_capture,
)

__all__ = [
    "set_style",
    "PALETTE",
    "plot_climate_trajectory",
    "plot_growth",
    "plot_control_actions",
    "plot_controller_comparison",
    "plot_evolution_capture",
]
