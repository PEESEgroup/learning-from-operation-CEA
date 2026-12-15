# `data/` — external datasets are linked, not redistributed

This directory is empty by design. None of the measured data below is redistributed here;
each is published and maintained by its original provider. Obtain what you need from the
links, point the loaders at your local copy, and cite the original providers. Everything
under `data/` except this file is gitignored.

The five sources are the ones listed in the article's *Availability of data and code*, in the
same order.

One narrow exception, for figure reproduction only: `paper/source_data/` contains the specific
measured channels that appear in Figs. 3 and 4 — unit-converted, time-aligned, fingerprinted
excerpts, not the datasets themselves. They exist so the published figures can be redrawn
without downloading anything.

---

## 1. Autonomous Greenhouse Challenge lettuce records — recorded weather and prediction audit

**Dataset:** <https://doi.org/10.4121/21960932.v1> — 3rd Autonomous Greenhouse Challenge,
time-series data on realized climate with annotated crop lettuce-images (Wageningen University
& Research), published on 4TU.ResearchData.

Provides the recorded outdoor weather sequence for the primary 35-day replay and the measured
indoor climate used for the one-step and 15-step prediction audit.

## 2. The processed release of those records used here

**Pinned path:**
<https://github.com/CEAOD/Data/tree/181aed2a0969d0d6e7a5574efe07ae676f87e998/GH_Lettuce/Koidra.AGC2022.1>
(CEA Open Data; processed and contributed by the Koala Team, Koidra Tech Inc.)

Pin the commit rather than tracking `master` — the loaders record each raw file's SHA-256 in
every checkpoint, so a later revision of the dataset fails those guards.

```bash
git clone https://github.com/CEAOD/Data.git ceaod-data
cd ceaod-data && git checkout 181aed2a0969d0d6e7a5574efe07ae676f87e998
```

Then copy `GH_Lettuce/Koidra.AGC2022.1` to `data/external/koidra_lettuce_2022_1/`, or point at
it directly:

```bash
export CEA_KOIDRA_LETTUCE_ROOT=/absolute/path/to/ceaod-data/GH_Lettuce/Koidra.AGC2022.1
```

`model.data_root` in the YAML config overrides both. `CEAOD/Data` carries no licence file —
check with the providers before redistributing any part of it.

### Two distinct roles

| Role | File | What it drives |
|---|---|---|
| Prediction audit | team climate records | measured indoor `[C, T, H]` one-step and 15-step evaluation |
| Closed-loop forcing | `weather.csv`, SHA-256 `cb60a6ec…7933358` | recorded outdoor radiation, temperature, humidity for the primary 35-day replay |

Team split is whole-team and fixed: DigitalCucumbers, Koala, MondayLettuce, and VeggieMight
train; CVA is validation-only; Reference is test-only.

### Channel mapping

| Project field | Koidra source | Unit handling |
|---|---|---|
| `I` | `weather.csv::Iglob` | W m⁻², clipped non-negative |
| `C_out` | fixed outdoor CO₂ assumption | 420 ppm → kg m⁻³ via ideal gas |
| `T_out` | `weather.csv::Tout` | °C |
| `H_out` | `weather.csv::AbsHumOut` | g m⁻³ → kg m⁻³; RH fallback if absent |
| `C` | `GreenhouseClimate::CO2air` | ppm → kg m⁻³ at measured `Tair` |
| `T` | `GreenhouseClimate::Tair` | °C |
| `H` | `GreenhouseClimate::Rhair` + `Tair` | RH → kg m⁻³ with physical saturation concentration |
| `u_CO2` | realised `CO2reg` enum 1/2 | proxy 0 / maximum supply |
| `u_vent` | realised mean `VentLee`, `VentWind` | percent → model ventilation range |
| `u_heat` | realised `Tpipe − Tair` | positive difference × 5 W m⁻² K⁻¹, clipped to model range |

Each model input is `[C, T, H, u_proxy(3), weather(4)]` and each target is the next measured
`[C, T, H]` — a strict 10→3 tensor contract.

> **The three action fields are proxies, tagged `koidra_proxy_v1`.** The dataset contains no
> metered CO₂ mass flow, air-exchange rate, or heating power in van Henten units. They are
> valid regressors for transition learning but must not be read as measured energy or cost.

`PlantWeight.csv` is loaded only as timestamped sparse audit metadata — destructive dry weight
is never interpolated into a 15-min state and enters neither inputs nor targets.
`PlantDensity.csv` is unused. Because this checkpoint carries no biomass state, it supports
climate-prediction evaluation only and is rejected by the four-state `[W, C, T, H]` MPC runner.

---

## 3. Othilie destructive-harvest measurements — crop-response variation

**Dataset:** <https://doi.org/10.4121/5a7472f0-8a67-4ec0-84c9-9d032990d654.v1> — Meinen, E.,
Carotti, L., Graamans, L., Puksic, F., Butturini, M., & Stanghellini, C. (2025), *Data
underlying the publication: Plant Factories Are Heating Up*, 4TU.ResearchData.
**Companion paper:** Carotti et al. (2021), *Plant factories are heating up*, Frontiers in
Plant Science 11, 592171.

Place `original_dataset_lettuce.xlsx` under `data/external/` and run:

```bash
python scripts/calibrate_biological_prior.py
```

This constrains only the effective canopy-area (`c_lai`) and effective carbon-gain (`c_I`)
stage curves. After applying the source paper's eight-treatment excessive-tip-burn exclusion,
calibration v3 retains 40 of 48 treatments, 356 treatment-harvest means, and 316 adjacent
destructive-harvest intervals.

> Treatment rows are **cohort/destructive** measurements, aggregated by treatment and days
> after transplanting. They are never presented as repeated observations of the same plant.

---

## 4. eGRID2023 grid emission factors — electrified accounting

**Source:** <https://www.epa.gov/egrid/summary-data> — US EPA, eGRID2023 Summary Tables,
Table 1 "Subregion Output Emission Rates" (rev. 2, June 2025).

Nothing to download. Subregion NYUP total output rate 242.8 lb CO2e MWh⁻¹ is read from that
table into `modeling/energy_accounting.py` as a named constant, alongside the non-baseload
rate of 911.8 retained as an explicit sensitivity.

## 5. Average retail electricity prices — used with those factors

**Source:** <https://www.eia.gov/electricity/sales_revenue_price/pdf/table_4.pdf> — US EIA,
Electric Power Sales, Revenue, and Energy Efficiency, Table 4 (forms EIA-861).

Nothing to download. The New York 2024 annual averages — commercial 18.77 and industrial 9.17
cents kWh⁻¹ — enter the same module as named constants.

---

## Verifying you have the right data

Derived artifacts pin their inputs by SHA-256, so a substituted or updated file fails the
guards rather than silently changing a number:

| Artifact | SHA-256 |
|---|---|
| Koidra outdoor-weather file | `cb60a6ec04a090e63759d5ed05292beee90e65470acc9f55e5e50932c7933358` |
| Calibration v3 file | `c9bd2c27cd03df034bc2e360ac3a20a43f311308d0c11b43a29891a6d4c6c5e6` |
| Calibration v3 fingerprint | `408a4870dd1d789e06d420257661584ab92791976ceff01fa82c25d82f7727bc` |
| Koidra residual checkpoint | `e9056ea9a981b2bbd61a06f8cf33612a62272bc173667b1e929f075d2fbbcb27` |
| Selected synthetic-v4 checkpoint (seed 2, step 825) | `9ebb313c9e6d3d15d48e705bd7d5541af5931b27ab8e9174f75b09be2310a7eb` |
| Matched online-ridge artifact | `fcaa0398c1d931a17708fb6b468a86106bc4218dc37a9154beed208cd1b8168c` |
