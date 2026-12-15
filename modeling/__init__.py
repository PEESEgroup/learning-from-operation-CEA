"""CEA physical and biological modeling.

Best-of-breed synthesis of the Fengqi You group CEA papers:
  * Van Henten (1994) 4-state lettuce greenhouse model  -> integrated crop+climate
  * Stanghellini transpiration (Kim & You 2025)          -> optional humidity fidelity
  * Biological-evolution regimes                          -> the ICL adaptation target
  * Profit economics (plant-factory objective)           -> the control objective
"""

from .van_henten import VanHentenModel, saturation_vapour_conc
from .crop_evolution import BiologicalRegime, RegimeBank
from .weather import SyntheticWeather
from .koidra_lettuce import KoidraLettuceDataset, KoidraLettuceWeather, KoidraTransitions
from .energy import EnergyEconomics, ResourceSchedule
from .greenhouse_env import GreenhouseEnv, EnvInfo
from .actuator_gain import EffectiveActionModel

__all__ = [
    "VanHentenModel",
    "saturation_vapour_conc",
    "BiologicalRegime",
    "RegimeBank",
    "SyntheticWeather",
    "KoidraLettuceDataset",
    "KoidraLettuceWeather",
    "KoidraTransitions",
    "EnergyEconomics",
    "ResourceSchedule",
    "GreenhouseEnv",
    "EnvInfo",
    "EffectiveActionModel",
]
