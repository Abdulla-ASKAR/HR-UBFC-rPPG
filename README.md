# Heart rate from the green channel (forehead + both cheeks)

Standalone project: 42 subjects, own data, own MediaPipe model, own code.
Full explanation of every method: `steps_explained.txt`.

## Code (one folder per step), run from the project folder
```bash
python3 final_2/python_code/01_landmark_tracking/track_landmarks.py       # MediaPipe face mesh -> roi_landmarks.csv, landmarks.mp4
python3 final_2/python_code/02_green_extraction/extract_green.py          # skin pixels -> regions_green.csv, roi_detected.mp4
python3 final_2/python_code/03_hr_estimation/estimate_hr.py               # hr_windows.csv, metrics.csv, timing_alignment.csv
python3 final_2/python_code/04_subject_excel/export_subject_excel.py      # ground_truth.xlsx, processing.xlsx
python3 final_2/python_code/05_final_summary/build_final_report.py        # final_results.xlsx
```
Steps 1 and 2 accept one subject, e.g. `... track_landmarks.py subject5`.
Needs: mediapipe, opencv-python, numpy, scipy, pandas, openpyxl.

## Result (42 subjects, 320 windows)
| | basic baseline* | this project |
|---|---|---|
| MAE (BPM) | 19.05 | **3.82** |
| RMSE (BPM) | 29.11 | **7.02** |
| MAPE (%) | - | **4.18** |
| Pearson r | 0.39 | **0.93** |

*forehead only, raw green signal, band-pass + Welch peak.
