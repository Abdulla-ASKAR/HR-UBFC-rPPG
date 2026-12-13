"""Step 3: heart rate from the green signals of forehead + both cheeks.

Run:  python3 final_2/python_code/03_hr_estimation/estimate_hr.py
Reads regions_green.csv and ground_truth.csv of every subject and writes
hr_windows.csv, metrics.csv and timing_alignment.csv into the subject folder.
No machine learning: only filters and an FFT.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ["forehead", "left_cheek", "right_cheek"]
WINDOW, STEP, TRIM = 20, 5, 5   # seconds
LOW, HIGH = 0.7, 3.0            # pulse band in Hz (42-180 BPM)
CLIP = 2                        # cut motion spikes above 2 x robust std
SMOOTH = 3                      # median of the last 3 window estimates


def clean_signal(green, fps):
    """Green -> frame-to-frame change -> remove spikes -> band-pass."""
    change = np.diff(green, prepend=green[0])                 # removes slow drift
    spread = 1.48 * np.median(np.abs(change - np.median(change)))   # robust std (MAD)
    change = np.clip(change, -CLIP * spread, CLIP * spread)
    band = butter(3, [LOW, HIGH], "bandpass", fs=fps, output="sos")
    return sosfiltfilt(band, change - change.mean())


def power_spectrum(piece, fps):
    """Zero-padded FFT power in the pulse band, scaled to sum to 1."""
    power = np.abs(np.fft.rfft(piece * np.hanning(len(piece)), 8192)) ** 2
    freq = np.fft.rfftfreq(8192, 1 / fps)
    keep = (freq >= LOW) & (freq <= HIGH)
    return freq[keep] * 60, power[keep] / power[keep].sum()      # BPM axis, shares


def process_subject(folder):
    sig = pd.read_csv(folder / "regions_green.csv")
    ref = pd.read_csv(folder / "ground_truth.csv")
    ref = ref[ref.hr_bpm > 10]                                    # <=10 BPM is invalid
    t = sig.timestamp_seconds.values
    fps = (len(t) - 1) / (t[-1] - t[0])
    filtered = [clean_signal(sig[r + "_green_mean"].interpolate().bfill().ffill().values, fps)
                for r in REGIONS]

    rows, history = [], []
    start, end = TRIM, t[-1] + 1 / fps - TRIM
    while start + WINDOW <= end:
        inside = (t >= start) & (t < start + WINDOW)
        spectra = [power_spectrum(f[inside], fps) for f in filtered]
        bpm = spectra[0][0]
        combined = sum(share for _, share in spectra)             # add the 3 regions
        history.append(bpm[np.argmax(combined)])
        truth = ref[(ref.timestamp_seconds >= start) & (ref.timestamp_seconds < start + WINDOW)].hr_bpm
        rows.append(dict(subject=folder.name, window_start_s=start, window_end_s=start + WINDOW,
                         estimated_hr_bpm=np.median(history[-SMOOTH:]),
                         reference_mean_hr_bpm=truth.mean(), reference_samples_used=len(truth)))
        start += STEP

    w = pd.DataFrame(rows)
    w["hr_error_bpm"] = w.estimated_hr_bpm - w.reference_mean_hr_bpm
    w["absolute_error_bpm"] = w.hr_error_bpm.abs()
    w["squared_error_bpm2"] = w.hr_error_bpm ** 2
    w["absolute_percentage_error_pct"] = w.absolute_error_bpm / w.reference_mean_hr_bpm * 100
    w = w.round(4)[["subject", "window_start_s", "window_end_s", "estimated_hr_bpm",
                    "reference_mean_hr_bpm", "hr_error_bpm", "absolute_error_bpm",
                    "squared_error_bpm2", "absolute_percentage_error_pct", "reference_samples_used"]]
    w.to_csv(folder / "hr_windows.csv", index=False)
    metrics(w, folder.name).to_csv(folder / "metrics.csv", index=False)

    truth_all = pd.read_csv(folder / "ground_truth.csv")
    pd.DataFrame([dict(subject=folder.name, video_frames=len(t), reference_rows=len(truth_all),
                       frame_count_match=len(t) == len(truth_all), video_end_s=t[-1],
                       reference_end_s=truth_all.timestamp_seconds.iloc[-1],
                       end_offset_reference_minus_video_s=truth_all.timestamp_seconds.iloc[-1] - t[-1],
                       face_detected_pct=100 * sig.face_detected.mean())]
                 ).to_csv(folder / "timing_alignment.csv", index=False)


def metrics(w, name):
    """MAE, MSE, RMSE, MAPE, bias and Pearson r for a set of windows."""
    ok = w.dropna(subset=["reference_mean_hr_bpm"])
    e = ok.hr_error_bpm
    r = ok.estimated_hr_bpm.corr(ok.reference_mean_hr_bpm) if len(ok) > 1 else np.nan
    return pd.DataFrame([dict(
        subject=name, windows_scored=len(ok), windows_total=len(w),
        mean_reference_hr_bpm=ok.reference_mean_hr_bpm.mean(),
        mean_estimated_hr_bpm=ok.estimated_hr_bpm.mean(),
        mae_bpm=e.abs().mean(), mse_bpm2=(e ** 2).mean(), rmse_bpm=np.sqrt((e ** 2).mean()),
        mape_pct=ok.absolute_percentage_error_pct.mean(), bias_bpm=e.mean(), pearson_r=r)])


if __name__ == "__main__":
    for folder in sorted(ROOT.glob("subject*"), key=lambda p: int(p.name[7:])):
        process_subject(folder)
        print(folder.name, "done")
