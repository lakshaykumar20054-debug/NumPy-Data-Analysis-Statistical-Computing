# NumPy Statistical Analysis — UCI Online Retail

## Data provenance
- Source: UCI Machine Learning Repository, Online Retail
- URL: https://archive.ics.uci.edu/dataset/352/online+retail
- DOI: https://doi.org/10.24432/C5BW33
- License: CC BY 4.0; retain attribution.
- Original source contains 541,909 transaction rows.

## Analysis
Downloads the original workbook, filters valid positive-quantity/positive-price non-cancelled sales lines, then aggregates actual observations by month and country. NumPy calculates descriptive statistics, percentiles, exploratory z-score flags and a correlation matrix.

Revenue = Quantity × UnitPrice. The source has no cost field, so profit is not calculated. Z-score flags are exploratory indicators, not proof of data errors.

## Run
```bash
python -m pip install -r requirements.txt
python prepare_data.py
python analysis.py
```
Outputs are written to `outputs/`.
