"""Shared building blocks: parameters, config loading, seeding, logging.

Kept dependency-light (numpy + stdlib) so the physical model can run without
torch / gurobipy installed.
"""

from .params import (
    VanHentenParams,
    StanghelliniParams,
    EconomicParams,
    ClimateConstraints,
    ActuatorLimits,
)
from .seeding import seed_everything

__all__ = [
    "VanHentenParams",
    "StanghelliniParams",
    "EconomicParams",
    "ClimateConstraints",
    "ActuatorLimits",
    "seed_everything",
    "load_config",
    "save_config",
    "validate_config",
    "ExperimentConfig",
]


def __getattr__(name):
    if name in {"load_config", "save_config", "validate_config", "ExperimentConfig"}:
        from .config import ExperimentConfig, load_config, save_config, validate_config

        return {
            "ExperimentConfig": ExperimentConfig,
            "load_config": load_config,
            "save_config": save_config,
            "validate_config": validate_config,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
