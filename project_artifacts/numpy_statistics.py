from pathlib import Path
import numpy as np
import pandas as pd

path=Path("data/Online Retail.xlsx")
if not path.exists():
    raise FileNotFoundError("Download UCI Online Retail.xlsx: https://archive.ics.uci.edu/dataset/352/online+retail")
df=pd.read_excel(path)
qty=pd.to_numeric(df.Quantity,errors="coerce").to_numpy(dtype=float)
price=pd.to_numeric(df.UnitPrice,errors="coerce").to_numpy(dtype=float)
cancel=df.InvoiceNo.astype("string").str.startswith("C",na=False).to_numpy()
valid=np.isfinite(qty)&np.isfinite(price)&(qty>0)&(price>0)&(~cancel)
for label,arr in [("Units per line",qty[valid]),("Unit price GBP",price[valid]),("Line sales GBP",(qty*price)[valid])]:
 print("\n",label,"count",arr.size,"mean",np.mean(arr),"median",np.median(arr),"std",np.std(arr),"quartiles",np.percentile(arr,[25,50,75]))
print("\nQuantity-price correlation:",np.corrcoef(qty[valid],price[valid])[0,1])
print("Correlation is descriptive, not causal.")