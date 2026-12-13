"""Step 2: green value of the skin pixels inside the forehead and cheek outlines.

Run:  python3 final_2/python_code/02_green_extraction/extract_green.py            (all subjects)
      python3 final_2/python_code/02_green_extraction/extract_green.py subject5   (one subject)
Needs step 1 first. Output per subject:
  regions_green.csv : per frame and region, valid skin pixels + mean green
  roi_detected.mp4  : video where the kept skin pixels are tinted green
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ["forehead", "left_cheek", "right_cheek"]


def skin_mask(frame, region):
    """Keep only skin-coloured pixels inside the region (no glare, no dark hair)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(hsv, (0, 15, 60), (25, 160, 250)) | cv2.inRange(hsv, (130, 15, 60), (179, 160, 250))
    skin[cv2.inRange(hsv, (0, 0, 235), (179, 35, 255)) > 0] = 0
    return cv2.bitwise_and(region, skin)


def read_outline(text):
    return np.array([[int(v) for v in p.split(",")] for p in text.split()], np.int32)


def extract(folder):
    marks = pd.read_csv(folder / "roi_landmarks.csv").fillna("")
    video = cv2.VideoCapture(str(folder / "vid.mp4"))
    fps = video.get(cv2.CAP_PROP_FPS)
    size = (int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out = cv2.VideoWriter(str(folder / "roi_detected.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rows = []
    for _, mark in marks.iterrows():
        ok, frame = video.read()
        if not ok:
            raise RuntimeError(f"{folder.name}: video has fewer frames than roi_landmarks.csv")
        row = {"subject": folder.name, "frame_index": mark.frame_index,
               "timestamp_seconds": mark.timestamp_seconds, "face_detected": mark.face_detected}
        shown = frame.copy()
        for name in REGIONS:
            row[name + "_valid_pixels"], row[name + "_green_mean"] = 0, np.nan
            if mark[name + "_outline"] == "":
                continue
            poly = read_outline(mark[name + "_outline"])
            region = np.zeros(frame.shape[:2], np.uint8)
            cv2.fillPoly(region, [poly], 255)
            mask = skin_mask(frame, region)
            if cv2.countNonZero(mask):
                row[name + "_valid_pixels"] = cv2.countNonZero(mask)
                row[name + "_green_mean"] = round(cv2.mean(frame, mask=mask)[1], 6)   # BGR: index 1 = green
                shown[mask > 0] = (0.6 * shown[mask > 0] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
            cv2.polylines(shown, [poly], True, (0, 255, 255), 1)
        rows.append(row)
        out.write(shown)
    out.release()
    pd.DataFrame(rows).to_csv(folder / "regions_green.csv", index=False)
    return folder.name


if __name__ == "__main__":
    names = sys.argv[1:] or [p.name for p in ROOT.glob("subject*")]
    folders = [ROOT / n for n in sorted(names, key=lambda n: int(n[7:]))]
    with Pool(5) as pool:
        for name in pool.imap_unordered(extract, folders):
            print(name, "done", flush=True)
