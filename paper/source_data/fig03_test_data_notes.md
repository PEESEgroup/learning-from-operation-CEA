Suggested caption

Fig. 3 | Recorded test inputs and measured states. a, Recorded outdoor solar radiation, temperature and relative humidity over the complete 43-d aligned Reference record. b, Measured indoor CO2, air temperature and relative humidity at 15-min resolution; grey bands show the common controller-scoring ranges. c, CO2, ventilation and heating action inputs mapped from logged actuator status because metered resource flows were not published. The three panels define the recorded transition channels used in the prediction audit. The recorded outdoor weather drives the primary closed-loop replay; crop growth, indoor climate, commands and outcomes in the controller comparisons remain simulated. Source data are provided as CSV files.

Risk and interpretation notes

- The action channels are documented proxies in the implemented Koidra input mapping, not metered CO2, ventilation or heating flows.
- The greenhouse record is one continuous measured trajectory and is not an independent closed-loop field trial.
- Synthetic winter, spring, summer and autumn profiles remain a separate equipment-capacity stress test.

Reproduction and QA

- Command: `.venv\Scripts\python.exe paper\make_figures.py --only calibration`
- Designed size: 178 mm by 104 mm; editable SVG/PDF plus 300-dpi PNG and 600-dpi LZW TIFF.
- Complete physical-unit channels are written to `paper/source_data/fig03_test_data_record.csv`.
