"""Control algorithms.

In-context MPC and its components, plus baselines.
(Method background & provenance: docs/algorithm_mapping.md.)

Heavy deps (torch, gurobipy) are imported *lazily* via PEP-562 ``__getattr__`` so
that numpy-only pieces (``linearizer``, ``baselines``, ``forecasting``) -- and
the whole modeling layer -- stay importable on a machine without torch.
"""

import importlib

_LAZY = {
    "InContextTransformer": "algorithm.incontext_transformer",
    "ICTConfig": "algorithm.incontext_transformer",
    "ICLSurrogate": "algorithm.icl_surrogate",
    "PersistenceForecaster": "algorithm.forecasting",
    "PerfectForecaster": "algorithm.forecasting",
    "LSTMForecaster": "algorithm.lstm_forecaster",  # optional (needs torch)
    "AnalyticLinearizer": "algorithm.linearizer",
    "InContextMPC": "algorithm.in_context_mpc",
    "PIDController": "algorithm.baselines",
    "ThermostatController": "algorithm.baselines",
    "evaluate_checkpoint": "algorithm.evaluate_icl",
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        module = importlib.import_module(_LAZY[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
