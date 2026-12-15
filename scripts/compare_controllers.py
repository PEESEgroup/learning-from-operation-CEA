"""Run several controllers on the same (evolving) plant and compare KPIs.

Produces figures/comparison.png -- the headline benchmark table for the paper.
"""

import _bootstrap  # noqa
import copy
from pathlib import Path
from modeling import GreenhouseEnv, RegimeBank
from algorithm.baselines import PIDController, ThermostatController
from algorithm.linearizer import AnalyticLinearizer
from algorithm.forecasting import PersistenceForecaster
from algorithm.in_context_mpc import InContextMPC
from experiments.metrics import episode_metrics
from plotting.figures import plot_controller_comparison
from common.config import load_config
from experiments.runner import build_controller


def run(factory, days=15, seed=1, idx=0):
    env = GreenhouseEnv(horizon_days=days, seed=seed)
    env.reset(regime=RegimeBank(seed=0).get("eval", idx))
    ctrl = factory(env)
    ys, us, infos = env.rollout(ctrl)
    return episode_metrics(ys, us, infos)


if __name__ == "__main__":
    results = {}
    results["thermostat"] = run(lambda env: ThermostatController())
    results["pid"] = run(lambda env: PIDController())
    results["det_mpc"] = run(
        lambda env: InContextMPC(
            AnalyticLinearizer(model=env.model), PersistenceForecaster(), horizon=12
        )
    )
    root = Path(__file__).resolve().parents[1]
    cfg = copy.deepcopy(load_config(root / "configs/experiment_default.yaml"))
    checkpoint = Path(cfg.controller.surrogate_checkpoint).expanduser()
    if not checkpoint.is_absolute():
        checkpoint = root / checkpoint
    if checkpoint.exists():
        cfg.controller.forecaster = "persistence"
        cfg.controller.horizon = 12
        results["in_context_mpc"] = run(lambda env: build_controller(cfg, env))
    else:
        print(f"SKIP learned ICL: checkpoint not found at {checkpoint}")
    plot_controller_comparison(results, path="figures/comparison.png")
    for k, m in results.items():
        print(
            f"{k:12s} profit=${m['profit']:.3f} energy=${m['energy']:.3f} "
            f"yield={m['yield']:.1f} T-viol={m['viol_T']:.1f}%"
        )
