"""Physical, biological, and economic parameters for the CEA model.

All numbers carry a citation and a unit. Core values were cross-checked against
the primary-source tables on 2026-07-12. The implemented temperature balance is
explicitly latent-heat augmented and is not a claim of an unchanged canonical
Van Henten calibration.

References
----------
[VH1994]  E. J. van Henten, "Greenhouse Climate Management: an Optimal Control
          Approach", PhD thesis, Wageningen University, 1994.
[VH1994b] E. J. van Henten, "Validation of a dynamic lettuce growth model for
          greenhouse climate control", Agricultural Systems 45(1):55-72, 1994.
[Morcego2023] J. M. Morcego et al., "Reinforcement Learning versus Model
          Predictive Control on greenhouse climate control", Computers and
          Electronics in Agriculture, 2023. (Benchmark reproduction + EPI.)
[Kim2025] Kim & You, "Energy-efficient greenhouse ... Learning-based MPC via
          Gaussian process", Applied Energy 391 (2025) 125841.  (Stanghellini
          transpiration coefficients, Table 1.)
[Hu2024]  Hu & You, "AI-enabled cyber-physical-biological systems ... plant
          factory", Applied Energy 356 (2024) 122334. (Profit objective.)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict


# --------------------------------------------------------------------------- #
#  Van Henten (1994) four-state lettuce greenhouse model
#
#  States   x = [W, C_co2, T, H]
#      W      lettuce dry weight            [kg m^-2]
#      C_co2  indoor CO2 concentration      [kg m^-3]
#      T      indoor air temperature        [deg C]
#      H      indoor humidity (vapour conc) [kg m^-3]
#  Controls u = [u_co2, u_vent, u_heat]
#      u_co2  CO2 supply rate               [mg m^-2 s^-1]
#      u_vent ventilation rate              [mm s^-1]
#      u_heat heating power                 [W m^-2]
#  Disturbances d = [I, C_out, T_out, H_out]
#      I      incoming shortwave radiation  [W m^-2]
#      C_out  outdoor CO2                    [kg m^-3]
#      T_out  outdoor temperature           [deg C]
#      H_out  outdoor humidity              [kg m^-3]
# --------------------------------------------------------------------------- #
@dataclass
class VanHentenParams:
    # --- biomass / photosynthesis ---------------------------------------- #
    c_ab: float = 0.544  # [-]        yield factor CH2O -> structural DW      [VH1994]
    c_resp: float = 2.65e-7  # [s^-1]     maintenance respiration rate            [VH1994]
    c_lai: float = 53.0  # [m^2 kg^-1] effective canopy area per unit DW      [VH1994]
    c_rad_photo: float = 3.55e-9  # [kg J^-1] radiation use efficiency            [VH1994]
    c_co2_1: float = 5.11e-6  # [m s^-1 C^-2] temp effect on canopy CO2 conductance [VH1994]
    c_co2_2: float = 2.3e-4  # [m s^-1 C^-1] temperature effect, linear           [VH1994]
    c_co2_3: float = 6.29e-4  # [m s^-1]      temperature effect, constant         [VH1994]
    c_gamma: float = 5.2e-5  # [kg m^-3]     CO2 compensation point               [VH1994]

    # --- CO2 mass balance ------------------------------------------------- #
    c_cap_co2: float = 4.1  # [m]        CO2 capacity of the air (height)        [VH1994]
    c_resp_co2: float = (
        4.87e-7  # [s^-1]   respiration CO2 release factor                   [VH1994]
    )
    # Thesis Table 3.3 value; Morcego Table 8 reports a 10x lower variant.
    c_leak: float = 7.5e-5  # [m s^-1]   ventilation / infiltration leakage      [VH1994]

    # --- thermal balance -------------------------------------------------- #
    c_cap_q: float = 3.0e4  # [J m^-2 C^-1] heat capacity of greenhouse air     [VH1994]
    c_vent_q: float = 1290.0  # [J m^-3 C^-1] ventilation heat-transfer coeff     [VH1994]
    c_trans_q: float = 6.1  # [W m^-2 C^-1] aggregate non-vent heat-loss coeff  [VH1994]
    c_rad_q: float = 0.2  # [-]        fraction of radiation converted to heat [VH1994]

    # --- humidity / vapour balance --------------------------------------- #
    c_cap_h: float = 4.1  # [m]        vapour capacity of the air (height)     [VH1994]
    c_trans_mass: float = 3.6e-3  # [m s^-1] canopy transpiration mass-transfer [VH1994]
    # saturation-vapour coefficients. c_v0 is the calibrated transpiration
    # multiplier in van Henten Eq. 3.32; it must NOT be used for RH conversion
    # in Eq. 3.33.
    c_v0: float = 0.85  # [-] calibration multiplier for canopy transpiration
    c_v1: float = 611.0  # [Pa] reference saturation vapour pressure             [VH1994]
    c_h2o: float = 18.0  # [kg kmol^-1] molecular mass of water
    c_v2: float = 8314.0  # [J K^-1 kmol^-1] universal gas constant              [VH1994]
    c_v3: float = 273.15  # [K]  0 degC offset
    c_v4: float = 17.4  # [-]  Magnus coefficient
    c_v5: float = 239.0  # [degC] Magnus coefficient

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Stanghellini transpiration (higher-fidelity humidity coupling, optional)
#  Fully-valued from [Kim2025] Table 1 - use when you want richer humidity
#  dynamics than the lumped Van Henten transpiration term.
# --------------------------------------------------------------------------- #
@dataclass
class StanghelliniParams:
    alpha1: float = 0.7  # [-]        cover shortwave transmission         [Kim2025]
    alpha2: float = 10.0  # [W m^-2 C^-1] cover heat-transfer coeff         [Kim2025]
    rho_air: float = 1.225  # [kg m^-3]  internal air density                 [Kim2025]
    gamma_crop: float = 0.008  # [-]        stomatal radiation sensitivity       [Kim2025]
    eta_lamp: float = 0.52  # [-]        LED electric -> heat conversion       [Kim2025]
    c_air: float = 1000.0  # [J kg^-1 C^-1] specific heat of air             [Kim2025]
    height: float = 7.0  # [m]        greenhouse height                    [Kim2025]
    latent_heat: float = 2.45e6  # [J kg^-1] latent heat of vaporisation         [Kim2025]
    p_gc: float = 0.0018  # [m C^-1/3 s^-1] condensation surface property   [Kim2025]
    p_heat: float = 300.0  # [W m^-2]   rated heating power                  [Kim2025]
    r_b: float = 150.0  # [s m^-1]   boundary-layer resistance            [Kim2025]
    u_fan_max: float = 0.02  # [m s^-1]   max fan speed                        [Kim2025]
    volume: float = 336.0  # [m^3]      greenhouse volume                    [Kim2025]
    lai: float = 2.0  # [-]        (nominal) leaf area index            [Kim2025]
    p_lamp: float = 100.0  # [W m^-2]   rated LED electrical power (assumed)

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Economic / energy parameters (profit objective)
#  Historical benchmark coefficients from the classic Van Henten / Tap setup,
#  as reproduced by [Morcego2023]. The currency is Dutch guilders (Hfl), and
#  the crop price is defined directly against modeled dry mass. These values
#  are useful for controlled comparisons, not current commercial accounting.
# --------------------------------------------------------------------------- #
@dataclass
class EconomicParams:
    price_fixed: float = 1.8  # [Hfl m^-2] fixed crop-value term (c_pri1)
    price_per_kg: float = 16.0  # [Hfl kg^-1 dry mass] marginal term (c_pri2)
    cost_heat: float = 6.35e-9  # [Hfl J^-1] heating cost (c_q)
    cost_co2: float = 0.42  # [Hfl kg^-1 CO2] enrichment cost (c_co2)

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Common experimental comparison envelope. The day/night temperature structure
#  follows [Morcego2023]; RH and CO2 bounds are study settings, not literature
#  benchmark claims. Day/night is switched on incoming radiation.
# --------------------------------------------------------------------------- #
@dataclass
class ClimateConstraints:
    # temperature [deg C]
    T_min_day: float = 15.0
    T_max_day: float = 20.0  # daytime upper bound (Morcego benchmark)
    T_min_night: float = 10.0
    T_max_night: float = 15.0
    # relative humidity [%]
    RH_min: float = 50.0
    RH_max: float = 85.0
    # CO2 [ppm]
    CO2_min: float = 0.0
    CO2_max: float = 1000.0  # daytime upper bound; enrichment daytime only
    radiation_day_threshold: float = 10.0  # [W m^-2] I above which it is "day"

    def as_dict(self) -> Dict[str, float]:
        return asdict(self)


# --------------------------------------------------------------------------- #
#  Actuator limits (control box), matching the benchmark scaling.
# --------------------------------------------------------------------------- #
@dataclass
class ActuatorLimits:
    u_co2_max: float = 1.2  # [mg m^-2 s^-1]
    u_vent_max: float = 7.5  # [mm s^-1]
    u_heat_max: float = 150.0  # [W m^-2]
    du_max_frac: float = 0.1  # [-] max per-step change as a fraction of u_max (rate limit)

    def as_array_max(self):
        import numpy as np

        return np.array([self.u_co2_max, self.u_vent_max, self.u_heat_max], dtype=float)

    def as_array_min(self):
        import numpy as np

        return np.zeros(3, dtype=float)


DEFAULTS = {
    "van_henten": VanHentenParams(),
    "stanghellini": StanghelliniParams(),
    "economics": EconomicParams(),
    "constraints": ClimateConstraints(),
    "actuators": ActuatorLimits(),
}
