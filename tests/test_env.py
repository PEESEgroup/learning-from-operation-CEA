import numpy as np
from modeling import GreenhouseEnv, RegimeBank


def test_reset_and_step():
    env = GreenhouseEnv(horizon_days=1, seed=0)
    y = env.reset(regime=RegimeBank(seed=0).get("train", 0))
    assert y.shape == (4,)
    y, r, done, info = env.step(np.array([0.5, 1.0, 50.0]))
    assert y.shape == (4,) and hasattr(info, "energy_cost")


def test_biomass_accumulates_over_cycle():
    env = GreenhouseEnv(horizon_days=10, seed=0)
    env.reset(regime=RegimeBank(seed=0).get("train", 1))

    class Const:
        def act(self, y, env):
            day = env.disturbance()[0] > 10
            return np.array([1.0 if day else 0.0, 1.0, 60.0])

    ys, us, infos = env.rollout(Const())
    assert ys[-1, 0] > ys[0, 0]  # dry weight grows


def test_regime_changes_response():
    """Different biological regimes must give different one-step responses."""
    from modeling.van_henten import VanHentenModel

    m = VanHentenModel()
    bank = RegimeBank(seed=0)
    x = np.array([0.08, 1.2e-3, 20.0, 0.012])
    u = np.array([1.0, 1.0, 60.0])
    d = np.array([400.0, 7.4e-4, 10.0, 0.006])
    r0 = bank.get("train", 0).multipliers(10 * 86400.0)
    r1 = bank.get("eval", 0).multipliers(10 * 86400.0)
    x0 = m.step(x, u, d, 900.0, crop_mult=r0)
    x1 = m.step(x, u, d, 900.0, crop_mult=r1)
    assert not np.allclose(x0, x1)
