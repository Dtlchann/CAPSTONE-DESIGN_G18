# Multi-objective cold chain distribution optimization

An anonymized research snapshot for Company X. Model inputs are transformed values, not raw purchase orders. Entity labels are IDs; numerical parameters and matrices are unchanged. Coordinates and route distances remain and may permit re-identification; obtain permission before public release.

## Reproduction

```bash
python -m pip install -r requirements.txt
python optimize.py data/Model_Input.xlsx --phase base --out Base_Results
python optimize.py data/Model_Input.xlsx --config config/scenarios.json --scenario S01 S02 S03b S03a S03 S04 S05 S06 S07 S08 S09 S13 S14 S15 S16 --out Experiment_Results
```

The configuration preserves historical scenario IDs. See the Scenario ID map sheet in Sensitivity_Summary.xlsx for report IDs. Base results are archived summary workbooks, not a complete original run directory. Sensitivity CSV/JSON files are archived outputs with text anonymization; original hashes and paths, where present, are historical and not evidence of an exact match to the public workbook. Charts and workbook formulas are not retained in this release; numerical cached values are retained. No new full experiment was run. The current-system baseline is reconstructed and not strictly feasible under all proposed constraints. No feasible solution found is not proof of infeasibility.

Reference: https://doi.org/10.1007/s40747-025-02021-5
