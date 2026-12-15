import pandas as pd

from modeling.lettuce_response import LettuceResponseDataset


def test_destructive_replicates_are_aggregated_by_treatment_and_day(tmp_path):
    rows = []
    for ppfd in (200, 400):
        for day in range(2, 9):
            for replicate in range(4):
                rows.append(
                    {
                        "Experiment": "EXP1",
                        "T_air": 20,
                        "T_root": 18,
                        "PPFD": ppfd,
                        "RH_photo": 75,
                        "RH_dark": 85,
                        "Days after Transplanting": day,
                        "cum par (mol/pl)": day * ppfd / 1000,
                        "FW_Shoot": day + replicate,
                        "DW_Total": 0.1 * (day + replicate),
                        "DW_Shoot": 0.08 * (day + replicate),
                        "DW_Root": 0.02 * (day + replicate),
                        "Leaf area": 10 * (day + replicate),
                    }
                )
    path = tmp_path / "original_dataset_lettuce.xlsx"
    pd.DataFrame(rows).to_excel(path, sheet_name="data", index=False)
    dataset = LettuceResponseDataset(path)
    treatments = dataset.treatments()

    assert len(treatments) == 2
    assert treatments[0].inputs.shape == (7, 7)
    assert treatments[0].outputs.shape == (7, 3)
    assert treatments[0].outputs[0, 0] == 3.5
    assert set(treatments[0].replicate_counts) == {4}
