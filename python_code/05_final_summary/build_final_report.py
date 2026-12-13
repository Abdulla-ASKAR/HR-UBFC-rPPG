"""Step 5: collect all subjects into final_results.xlsx.

Run:  python3 final_2/python_code/05_final_summary/build_final_report.py
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "03_hr_estimation"))   # same metric code as step 3
sys.path.insert(0, str(HERE.parent / "04_subject_excel"))   # same Excel style as step 4
from estimate_hr import metrics
from export_subject_excel import save_excel

folders = sorted(ROOT.glob("subject*"), key=lambda p: int(p.name[7:]))
read = lambda folder, name: pd.read_csv(folder / name)

windows = pd.concat([read(f, "hr_windows.csv") for f in folders])
summary = pd.concat([read(f, "metrics.csv") for f in folders])
columns = ["subject", "windows_scored", "windows_total", "mean_reference_hr_bpm",
           "mean_estimated_hr_bpm", "mae_bpm", "mse_bpm2", "rmse_bpm", "mape_pct",
           "bias_bpm", "pearson_r"]
# OVERALL comes from all windows together, not from an average of subject averages.
summary = pd.concat([summary, metrics(windows, "OVERALL")])[columns]

save_excel(ROOT / "final_results.xlsx", {
    "Summary": summary,
    "All HR windows": windows,
    "Timing audit": pd.concat([read(f, "timing_alignment.csv") for f in folders]),
})
print(summary.tail(1).round(2).to_string(index=False))
