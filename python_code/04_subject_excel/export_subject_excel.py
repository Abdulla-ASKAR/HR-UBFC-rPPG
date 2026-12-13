"""Step 4: make ground_truth.xlsx and processing.xlsx for every subject.

Run:  python3 final_2/python_code/04_subject_excel/export_subject_excel.py
"""
from pathlib import Path

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[2]


def save_excel(path, sheets):
    """Write {sheet name: table} to Excel with a blue bold header row."""
    with pd.ExcelWriter(path) as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor="1F4E78")
            for col in sheet.columns:
                width = max(len(str(c.value or "")) for c in col)
                sheet.column_dimensions[get_column_letter(col[0].column)].width = min(width + 2, 30)


if __name__ == "__main__":
    read = lambda folder, name: pd.read_csv(folder / name)
    for folder in sorted(ROOT.glob("subject*"), key=lambda p: int(p.name[7:])):
        save_excel(folder / "ground_truth.xlsx", {"Ground Truth": read(folder, "ground_truth.csv")})
        save_excel(folder / "processing.xlsx", {
            "Landmark outlines": read(folder, "roi_landmarks.csv"),
            "Green extraction": read(folder, "regions_green.csv"),
            "HR windows": read(folder, "hr_windows.csv"),
            "Metrics": read(folder, "metrics.csv"),
            "Timing": read(folder, "timing_alignment.csv"),
        })
        print(folder.name, "done")
