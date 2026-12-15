# Figure 11 source data

Panels use the completed electrified-price matched arm. Both controllers were
re-optimized at the price multipliers stored in the native traces.

- `fig11_energy_cells.csv` -- absolute energy metrics per controller and crop-response regime.
- `fig11_energy_paired.csv` -- paired Proposed-minus-zero-context effects, all 5 regimes retained.
- `fig11_energy_summary.json` -- assumptions, design means, favourable-cell counts,
  actual optimization multipliers, and input hashes.

Assumptions, with provenance:

- Heat pump: Carnot-fraction model, second-law efficiency
  0.35, sink
  45.0 degC, clipped to
  [1.5, 5.0].
- Grid CO2e: EPA eGRID2023 rev.2, NYUP total output rate,
  0.11013 kg CO2e per kWh.
- Electricity price: EIA New York commercial average revenue, Feb 2026,
  0.1877 USD per kWh.
- Purchased enrichment CO2 carries an embodied factor of
  0.0 kg CO2e per kg by default; the
  breakeven value at which the absolute CO2e advantage is cancelled is
  0.1207.

Boundaries: delivered heat is a flux at the greenhouse air, not metered facility
energy. Distribution losses, dehumidification, fans, pumps, lighting, and irrigation
are outside the three-actuator model. The matched arm improves production and energy
intensity while increasing purchased enrichment carbon; panel b retains that trade-off.
