"""End-to-end smoke test (no training, no GPU, torch optional).

Runs the greenhouse-lettuce model under (a) a PID baseline and (b) an explicitly
labelled analytic-oracle MPC, over a short horizon, then
writes a comparison figure.  Proves the whole modeling+control+plotting stack
imports and runs.  Full ICL training is a separate step (scripts/train_surrogate.py).
"""

import _bootstrap  # noqa
import numpy as np

from modeling import GreenhouseEnv, RegimeBank
from algorithm.baselines import PIDController
from algorithm.linearizer import AnalyticLinearizer
from algorithm.forecasting import PerfectForecaster
from algorithm.in_context_mpc import InContextMPC
from experiments.metrics import episode_metrics
from plotting.figures import plot_controller_comparison, plot_climate_trajectory


def run_controller(ctrl, days=5, seed=1, regime_idx=0):
    env = GreenhouseEnv(horizon_days=days, seed=seed)
    env.reset(regime=RegimeBank(seed=0).get("eval", regime_idx))
    ys, us, infos = env.rollout(ctrl)
    return ys, us, infos, episode_metrics(ys, us, infos)


def main():
    print("[1/3] PID baseline ...")
    _, _, _, m_pid = run_controller(PIDController(), days=5)

    print("[2/3] Analytic oracle MPC ...")
    mpc = InContextMPC(AnalyticLinearizer(), PerfectForecaster(), horizon=10, sync_crop_mult=True)
    ys, us, infos, m_mpc = run_controller(mpc, days=5)

    print("[3/3] Figures ...")
    t_days = (np.arange(len(ys)) + 1) * 900.0 / 86400.0
    plot_climate_trajectory(t_days, ys, path="figures/smoke_climate.png")
    plot_controller_comparison(
        {"pid": m_pid, "oracle_mpc": m_mpc}, path="figures/smoke_comparison.png"
    )

    print("\n=== SMOKE METRICS ===")
    for name, m in [("PID", m_pid), ("analytic oracle", m_mpc)]:
        print(
            f"{name:16s} profit=${m['profit']:.3f}  energy=${m['energy']:.3f} "
            f"yield={m['yield']:.1f} g/m2  T-viol={m['viol_T']:.1f}%"
        )
    print("\nSMOKE OK -> figures/smoke_climate.png, figures/smoke_comparison.png")


if __name__ == "__main__":
    main()
