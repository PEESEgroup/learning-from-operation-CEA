"""Treatment-level lettuce growth responses from destructive harvest data."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


INPUT_NAMES = (
    "days_after_transplanting",
    "cumulative_PAR_mol_per_plant",
    "air_temperature_C",
    "root_temperature_C",
    "PPFD_umol_m2_s",
    "RH_photoperiod_pct",
    "RH_dark_pct",
)
OUTPUT_NAMES = (
    "shoot_fresh_mass_g_plant",
    "total_dry_mass_g_plant",
    "leaf_area_cm2_plant",
)
_GROUP = ["Experiment", "T_air", "T_root", "PPFD"]
_DAP = "Days after Transplanting"

# Carotti et al. (2021) excluded these eight factor combinations from their
# nominal analysis after more than 50% tip-burn was observed from DAT 6.  The
# raw workbook is intentionally kept intact; callers constructing a nominal
# biological prior must apply this published treatment-level rule explicitly.
OTHILIE_TIPBURN_EXCLUSION_RULE = {
    "air_temperature_min_C": 28.0,
    "root_temperature_max_C": 24.0,
    "ppfd_min_umol_m2_s": 400.0,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_lettuce_response_path(path: Optional[str | Path] = None) -> Path:
    if path:
        candidate = Path(path).expanduser().resolve()
    elif os.environ.get("CEA_LETTUCE_RESPONSE_PATH"):
        candidate = Path(os.environ["CEA_LETTUCE_RESPONSE_PATH"]).expanduser().resolve()
    else:
        matches = sorted((_repo_root() / "data").rglob("original_dataset_lettuce.xlsx"))
        if not matches:
            raise FileNotFoundError(
                "lettuce response workbook not found; set CEA_LETTUCE_RESPONSE_PATH"
            )
        candidate = matches[0].resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"lettuce response workbook not found: {candidate}")
    return candidate


@dataclass(frozen=True)
class LettuceTreatment:
    experiment: str
    treatment_id: str
    inputs: np.ndarray
    outputs: np.ndarray
    replicate_counts: np.ndarray


def is_othilie_tipburn_excluded(treatment: LettuceTreatment) -> bool:
    """Return whether a treatment meets the paper's excessive-tip-burn rule.

    Air temperature, root-zone temperature, and PPFD are treatment constants in
    this workbook.  This helper deliberately identifies whole treatments rather
    than dropping only later harvests: that matches the source paper's nominal
    analysis and prevents stress-damaged cohorts from defining the mean prior.
    """

    inputs = np.asarray(treatment.inputs, dtype=float)
    if inputs.ndim != 2 or inputs.shape[1] < 5 or inputs.shape[0] == 0:
        raise ValueError("lettuce treatment inputs must contain T_air, T_root, and PPFD")
    factors = inputs[:, [2, 3, 4]]
    if not np.allclose(factors, factors[0], rtol=0.0, atol=1e-12):
        raise ValueError("T_air, T_root, and PPFD must be constant within a treatment")
    air_temperature, root_temperature, ppfd = factors[0]
    rule = OTHILIE_TIPBURN_EXCLUSION_RULE
    return bool(
        air_temperature >= rule["air_temperature_min_C"]
        and root_temperature <= rule["root_temperature_max_C"]
        and ppfd >= rule["ppfd_min_umol_m2_s"]
    )


class LettuceResponseDataset:
    """Aggregate four destructively sampled plants at each treatment/DAP."""

    def __init__(self, path: Optional[str | Path] = None):
        self.path = resolve_lettuce_response_path(path)

    def _frame(self) -> pd.DataFrame:
        frame = pd.read_excel(self.path, sheet_name="data")
        required = set(
            _GROUP
            + [
                _DAP,
                "cum par (mol/pl)",
                "RH_photo",
                "RH_dark",
                "FW_Shoot",
                "DW_Shoot",
                "DW_Root",
                "DW_Total",
                "Leaf area",
            ]
        )
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"lettuce workbook missing columns: {missing}")
        if frame[list(required)].isna().any().any():
            raise ValueError("lettuce response fields contain missing values")
        component_total = frame["DW_Shoot"].to_numpy(dtype=float) + frame[
            "DW_Root"
        ].to_numpy(dtype=float)
        reported_total = frame["DW_Total"].to_numpy(dtype=float)
        if not np.allclose(reported_total, component_total, rtol=1e-9, atol=1e-9):
            raise ValueError(
                "Othilie DW_Total must equal DW_Shoot + DW_Root; it represents "
                "total dry mass per plant, not marketable head dry mass"
            )
        return frame

    def experiments(self) -> tuple[str, ...]:
        return tuple(sorted(self._frame()["Experiment"].astype(str).unique()))

    def treatments(self) -> tuple[LettuceTreatment, ...]:
        frame = self._frame()
        count = frame.groupby(_GROUP + [_DAP], observed=True).size().rename("replicates")
        numeric = [
            "cum par (mol/pl)",
            "RH_photo",
            "RH_dark",
            "FW_Shoot",
            "DW_Total",
            "Leaf area",
        ]
        aggregated = (
            frame.groupby(_GROUP + [_DAP], observed=True)[numeric]
            .mean()
            .join(count)
            .reset_index()
        )
        records = []
        for key, group in aggregated.groupby(_GROUP, sort=True, observed=True):
            experiment, air, root, ppfd = key
            group = group.sort_values(_DAP)
            treatment_id = f"{experiment}:Tair={air:g}:Troot={root:g}:PPFD={ppfd:g}"
            inputs = np.column_stack(
                [
                    group[_DAP],
                    group["cum par (mol/pl)"],
                    np.full(len(group), air),
                    np.full(len(group), root),
                    np.full(len(group), ppfd),
                    group["RH_photo"],
                    group["RH_dark"],
                ]
            ).astype(float)
            outputs = group[["FW_Shoot", "DW_Total", "Leaf area"]].to_numpy(dtype=float)
            replicates = group["replicates"].to_numpy(dtype=int)
            if len(group) < 7:
                raise ValueError(f"treatment has fewer than seven harvest dates: {treatment_id}")
            if not np.all(replicates == 4):
                raise ValueError(f"expected four destructive replicates: {treatment_id}")
            records.append(
                LettuceTreatment(str(experiment), treatment_id, inputs, outputs, replicates)
            )
        return tuple(records)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.path.read_bytes())
        return digest.hexdigest()


__all__ = [
    "INPUT_NAMES",
    "OTHILIE_TIPBURN_EXCLUSION_RULE",
    "OUTPUT_NAMES",
    "LettuceResponseDataset",
    "LettuceTreatment",
    "is_othilie_tipburn_excluded",
    "resolve_lettuce_response_path",
]
