"""NumPy statistics on real UCI Online Retail month-country aggregates."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
source = ROOT / "data" / "numeric_sample.csv"
out = ROOT / "outputs"
out.mkdir(exist_ok=True)
if not source.exists():
    raise FileNotFoundError("Run python prepare_data.py first.")
df = pd.read_csv(source)
metrics = ["Revenue", "Units_Sold", "Unique_Invoices", "Unique_Products"]
arr = df[metrics].to_numpy(dtype=np.float64)
print("Rows and columns:", df.shape)
print("Missing metric values:", int(df[metrics].isna().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))
means, medians = np.mean(arr, axis=0), np.median(arr, axis=0)
stds = np.std(arr, axis=0)
summary = pd.DataFrame({
    "metric": metrics, "mean": means, "median": medians, "std_dev": stds,
    "min": np.min(arr, axis=0), "p90": np.percentile(arr, 90, axis=0),
    "max": np.max(arr, axis=0),
    "zscore_abs_gt_3_count": (np.abs(np.divide(arr-means, stds,
        out=np.zeros_like(arr), where=stds != 0)) > 3).sum(axis=0)
})
summary.to_csv(out / "numpy_summary.csv", index=False)
pd.DataFrame(np.corrcoef(arr, rowvar=False), index=metrics, columns=metrics).to_csv(out / "correlation_matrix.csv")
print(summary.to_string(index=False))
print("Saved outputs/numpy_summary.csv and outputs/correlation_matrix.csv")
