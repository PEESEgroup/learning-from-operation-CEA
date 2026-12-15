"""Baseline controllers for benchmarking the in-context MPC.

* PIDController      -- classic per-variable PID (the ubiquitous CEA baseline).
* ThermostatController -- rule-based on/off (small-greenhouse baseline).
* OnOffController    -- textbook two-position (relay) climate control with
                        explicit hysteresis, a heat/vent dead zone, minimum
                        cycle dwell times, and a CO2 enrichment interlock.
* DeterministicMPC   -- the same QP MPC but with the analytic white-box model and
                        no contextual transition adaptation (primary ablation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.params import ClimateConstraints, ActuatorLimits


class ThermostatController:
    def __init__(self, cons: ClimateConstraints = None, limits: ActuatorLimits = None):
        self.cons = cons or ClimateConstraints()
        self.limits = limits or ActuatorLimits()

    def act(self, y, env):
        _, co2, T, rh = y
        radiation = env.disturbance()[0]
        day = radiation >= self.cons.radiation_day_threshold
        T_min = self.cons.T_min_day if day else self.cons.T_min_night
        T_max = self.cons.T_max_day if day else self.cons.T_max_night
        u_heat = self.limits.u_heat_max if T < T_min else 0.0
        u_vent = self.limits.u_vent_max if (T > T_max or rh > self.cons.RH_max) else 0.3
        u_co2 = self.limits.u_co2_max if (day and co2 < self.cons.CO2_max) else 0.0
        return np.array([u_co2, u_vent, u_heat])


class PIDController:
    def __init__(
        self,
        cons: ClimateConstraints = None,
        limits: ActuatorLimits = None,
        kp=(0.02, 8.0),
        ki=(1e-4, 0.05),
        kd=(0.0, 0.0),
    ):
        self.cons = cons or ClimateConstraints()
        self.limits = limits or ActuatorLimits()
        self.kp, self.ki, self.kd = kp, ki, kd
        self._i = np.zeros(2)
        self._e_prev = np.zeros(2)

    def act(self, y, env):
        _, co2, T, rh = y
        radiation = env.disturbance()[0]
        day = radiation >= self.cons.radiation_day_threshold
        T_set = 0.5 * (
            (self.cons.T_min_day + self.cons.T_max_day)
            if day
            else (self.cons.T_min_night + self.cons.T_max_night)
        )
        rh_set = 0.5 * (self.cons.RH_min + self.cons.RH_max)
        e = np.array([T_set - T, rh - rh_set])  # heat if cold; vent if humid
        self._i += e
        de = e - self._e_prev
        self._e_prev = e
        heat = self.kp[0] * e[0] + self.ki[0] * self._i[0] + self.kd[0] * de[0]
        vent = self.kp[1] * e[1] + self.ki[1] * self._i[1] + self.kd[1] * de[1]
        u_heat = np.clip(heat * self.limits.u_heat_max, 0, self.limits.u_heat_max)
        u_vent = np.clip(vent, 0, self.limits.u_vent_max)
        u_co2 = self.limits.u_co2_max if (day and co2 < self.cons.CO2_max) else 0.0
        return np.array([u_co2, u_vent, u_heat])


# --------------------------------------------------------------------------- #
#  Traditional two-position (on/off) climate control
#
#  This is the pre-predictive industry practice a classical greenhouse climate
#  computer implements: independent relays per actuator, each with its own
#  setpoint and hysteresis band, a dead zone that separates the heating and
#  ventilation temperature setpoints, minimum cycle dwell times against relay
#  short-cycling, and a CO2 enrichment interlock on the vents.  It has no plant
#  model, no weather preview, and no optimisation.
#
#  Deliberate scope limits, so this cannot be read as more than it is:
#   * Commands are binary (full scale or the configured idle level).  The shared
#     plant-side actuator rate limit in ``GreenhouseEnv.clip_action`` then ramps
#     every commanded step change, identically for every controller in the
#     comparison, so the delivered action is a rate-limited relay rather than an
#     instantaneous switch.
#   * The relay reads only the current measured output.  Day and night bands are
#     switched on measured incoming radiation, like a classical light switch.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class OnOffTuning:
    """Commissioning settings of a two-position greenhouse climate controller.

    Every field is a quantity a grower sets on a classical climate computer.
    Setpoints are expressed as margins *inside* the study climate envelope so
    one tuning is meaningful under both the day and the night band.
    """

    # [degC] heating setpoint above the band floor (T_min_day / T_min_night)
    heat_setpoint_margin_c: float = 0.75
    # [degC] ventilation setpoint below the band ceiling (T_max_day / T_max_night)
    vent_setpoint_margin_c: float = 0.75
    # [degC] total relay hysteresis on temperature (switch points at +/- half)
    deadband_t_c: float = 1.0
    # [%] dehumidification setpoint below RH_max
    rh_setpoint_margin_pct: float = 5.0
    # [%] total relay hysteresis on relative humidity
    deadband_rh_pct: float = 4.0
    # [ppm] enrichment setpoint below CO2_max
    co2_setpoint_margin_ppm: float = 100.0
    # [ppm] total relay hysteresis on CO2
    deadband_co2_ppm: float = 100.0
    # [-] continuous minimum ventilation as a fraction of u_vent_max; 0.0 is a
    # pure relay, small positive values are the common minimum-vent practice
    vent_min_frac: float = 0.0
    # [steps] minimum ON and OFF dwell per relay (anti short-cycling)
    min_dwell_steps: int = 1
    # classical interlock: suppress enrichment while the vents are open
    co2_inhibit_when_venting: bool = True

    def as_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)


class _Relay:
    """A two-position element with hysteresis and a minimum dwell time.

    ``update(value, on_below, off_above)`` implements a *direct* relay that
    switches on when the measurement falls below ``on_below`` and off when it
    rises above ``off_above``; the reverse-acting form is obtained by negating
    the measurement and the two thresholds, which is how ventilation and
    dehumidification demands are expressed below.
    """

    def __init__(self, min_dwell_steps: int = 1, initial: bool = False):
        if isinstance(min_dwell_steps, bool) or not isinstance(min_dwell_steps, int):
            raise TypeError("min_dwell_steps must be an integer number of steps")
        if min_dwell_steps < 1:
            raise ValueError("min_dwell_steps must be at least one step")
        self.min_dwell_steps = min_dwell_steps
        self.state = bool(initial)
        self.dwell = min_dwell_steps  # commissioning starts free to switch
        self.switches = 0

    def update(self, value: float, on_below: float, off_above: float) -> bool:
        if not np.isfinite([value, on_below, off_above]).all():
            raise ValueError("relay inputs must be finite")
        if off_above < on_below:
            raise ValueError(
                "relay off threshold must not sit below its on threshold: "
                f"on_below={on_below}, off_above={off_above}"
            )
        # Count the elapsed step first, so ``min_dwell_steps`` is exactly the
        # number of steps a state is held before a switch is permitted.
        self.dwell += 1
        demand = self.state
        if value < on_below:
            demand = True
        elif value > off_above:
            demand = False
        if demand != self.state and self.dwell >= self.min_dwell_steps:
            self.state = demand
            self.dwell = 0
            self.switches += 1
        return self.state


class OnOffController:
    """Textbook two-position (relay) greenhouse climate control."""

    def __init__(
        self,
        cons: ClimateConstraints = None,
        limits: ActuatorLimits = None,
        tuning: OnOffTuning = None,
    ):
        self.cons = cons or ClimateConstraints()
        self.limits = limits or ActuatorLimits()
        self.tuning = tuning or OnOffTuning()
        _validate_on_off_tuning(self.tuning, self.cons)
        dwell = int(self.tuning.min_dwell_steps)
        self._heat = _Relay(dwell)
        self._vent_thermal = _Relay(dwell)
        self._vent_humidity = _Relay(dwell)
        self._co2 = _Relay(dwell)

    # ------------------------------------------------------------------ #
    def setpoints(self, day: bool) -> dict:
        """Resolved switch points for the active day or night band."""
        t = self.tuning
        T_min = self.cons.T_min_day if day else self.cons.T_min_night
        T_max = self.cons.T_max_day if day else self.cons.T_max_night
        heat_set = T_min + t.heat_setpoint_margin_c
        vent_set = T_max - t.vent_setpoint_margin_c
        rh_set = self.cons.RH_max - t.rh_setpoint_margin_pct
        co2_set = self.cons.CO2_max - t.co2_setpoint_margin_ppm
        return {
            "heat_on_below": heat_set - 0.5 * t.deadband_t_c,
            "heat_off_above": heat_set + 0.5 * t.deadband_t_c,
            "vent_on_above": vent_set + 0.5 * t.deadband_t_c,
            "vent_off_below": vent_set - 0.5 * t.deadband_t_c,
            "dehumidify_on_above": rh_set + 0.5 * t.deadband_rh_pct,
            "dehumidify_off_below": rh_set - 0.5 * t.deadband_rh_pct,
            "co2_on_below": co2_set - 0.5 * t.deadband_co2_ppm,
            "co2_off_above": co2_set + 0.5 * t.deadband_co2_ppm,
        }

    def act(self, y, env):
        _, co2, T, rh = y
        radiation = env.disturbance()[0]
        day = radiation >= self.cons.radiation_day_threshold
        sp = self.setpoints(day)

        heat_on = self._heat.update(T, sp["heat_on_below"], sp["heat_off_above"])
        # Reverse-acting demands: negate the measurement and swap the bounds.
        vent_thermal_on = self._vent_thermal.update(
            -T, -sp["vent_on_above"], -sp["vent_off_below"]
        )
        vent_humidity_on = self._vent_humidity.update(
            -rh, -sp["dehumidify_on_above"], -sp["dehumidify_off_below"]
        )
        # Enrichment is a daytime action; the night relay is held open so the
        # dwell counter cannot carry a stale daytime demand into the night.
        co2_demand = (
            self._co2.update(co2, sp["co2_on_below"], sp["co2_off_above"])
            if day
            else self._co2.update(
                sp["co2_off_above"] + 1.0,
                sp["co2_on_below"],
                sp["co2_off_above"],
            )
        )
        vent_on = bool(vent_thermal_on or vent_humidity_on)
        # Classical interlock: enriching into an open vent wastes CO2.  Heating
        # is *not* interlocked, because holding temperature while venting
        # moisture out is standard dehumidification practice.
        co2_on = bool(co2_demand and day and not (
            self.tuning.co2_inhibit_when_venting and vent_on
        ))

        u_vent_idle = self.tuning.vent_min_frac * self.limits.u_vent_max
        return np.array(
            [
                self.limits.u_co2_max if co2_on else 0.0,
                self.limits.u_vent_max if vent_on else u_vent_idle,
                self.limits.u_heat_max if heat_on else 0.0,
            ]
        )

    # ------------------------------------------------------------------ #
    @property
    def relay_switch_counts(self) -> dict:
        """Commanded relay transitions, for a short-cycling audit."""
        return {
            "heat": self._heat.switches,
            "vent_thermal": self._vent_thermal.switches,
            "vent_humidity": self._vent_humidity.switches,
            "co2": self._co2.switches,
        }


def on_off_tuning_is_feasible(
    tuning: OnOffTuning, cons: ClimateConstraints = None
) -> bool:
    """Whether a tuning keeps a heat/vent dead zone in both climate bands."""
    try:
        _validate_on_off_tuning(tuning, cons or ClimateConstraints())
    except ValueError:
        return False
    return True


def _validate_on_off_tuning(tuning: OnOffTuning, cons: ClimateConstraints) -> None:
    """Reject commissioning settings that make the relays fight each other.

    A two-position controller is only well posed when the heating setpoint sits
    strictly below the ventilation setpoint by at least the shared hysteresis
    width, in *both* the day and the night band.  Otherwise the two temperature
    relays can demand heating and full ventilation in the same step, which is a
    configuration error rather than a controller behaviour worth benchmarking.
    """
    for name in (
        "heat_setpoint_margin_c",
        "vent_setpoint_margin_c",
        "deadband_t_c",
        "rh_setpoint_margin_pct",
        "deadband_rh_pct",
        "co2_setpoint_margin_ppm",
        "deadband_co2_ppm",
        "vent_min_frac",
    ):
        value = getattr(tuning, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"OnOffTuning.{name} must be a non-negative finite number")
    if not 0.0 <= tuning.vent_min_frac <= 1.0:
        raise ValueError("OnOffTuning.vent_min_frac must lie in [0, 1]")
    if isinstance(tuning.min_dwell_steps, bool) or not isinstance(
        tuning.min_dwell_steps, int
    ):
        raise TypeError("OnOffTuning.min_dwell_steps must be an integer")
    if tuning.min_dwell_steps < 1:
        raise ValueError("OnOffTuning.min_dwell_steps must be at least one step")
    if not isinstance(tuning.co2_inhibit_when_venting, bool):
        raise TypeError("OnOffTuning.co2_inhibit_when_venting must be boolean")
    if tuning.deadband_co2_ppm >= 2.0 * tuning.co2_setpoint_margin_ppm + 2.0 * (
        cons.CO2_max - cons.CO2_min
    ):
        raise ValueError("OnOffTuning CO2 hysteresis exceeds the admissible CO2 range")
    for label, T_min, T_max in (
        ("day", cons.T_min_day, cons.T_max_day),
        ("night", cons.T_min_night, cons.T_max_night),
    ):
        heat_set = T_min + tuning.heat_setpoint_margin_c
        vent_set = T_max - tuning.vent_setpoint_margin_c
        if vent_set - heat_set < tuning.deadband_t_c:
            raise ValueError(
                f"OnOffTuning leaves no {label} dead zone: heating setpoint "
                f"{heat_set:.3f} degC and ventilation setpoint {vent_set:.3f} degC "
                f"are closer than the {tuning.deadband_t_c:.3f} degC hysteresis "
                f"inside the [{T_min:.1f}, {T_max:.1f}] degC band"
            )
