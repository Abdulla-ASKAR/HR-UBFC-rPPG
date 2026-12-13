"""Step 1: track the face with MediaPipe and save the forehead + cheek outlines.

Run:  python3 final_2/python_code/01_landmark_tracking/track_landmarks.py            (all subjects)
      python3 final_2/python_code/01_landmark_tracking/track_landmarks.py subject5   (one subject)
Output per subject:
  roi_landmarks.csv : the 3 region outlines (pixel coordinates) for every frame
  landmarks.mp4     : video with the MediaPipe face-mesh points and the outlines
The face points come from the MediaPipe FaceLandmarker model (models/face_landmarker.task).
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "face_landmarker.task"

# MediaPipe face-mesh point numbers that outline each region.
REGIONS = {
    "forehead":    [54, 103, 109, 10, 338, 297, 332, 284, 300, 293, 296, 336, 107, 66, 63, 70],
    "left_cheek":  [116, 117, 118, 119, 100, 142, 203, 206, 207, 187, 123],
    "right_cheek": [345, 346, 347, 348, 329, 371, 423, 426, 427, 411, 352],
}
SHRINK = {"forehead": 0.65, "left_cheek": 0.85, "right_cheek": 0.85}  # keep the inner part
COLORS = {"forehead": (0, 255, 255), "left_cheek": (255, 255, 0), "right_cheek": (255, 0, 255)}


def outline(face, name, w, h):
    """Region outline in pixels, shrunk towards its centre."""
    pts = np.array([[face[i].x * w, face[i].y * h] for i in REGIONS[name]])
    centre = pts.mean(axis=0)
    pts = centre + (pts - centre) * SHRINK[name]
    if name == "forehead":
        pts[:, 1] -= 0.015 * h                       # move up a little
    return pts.astype(np.int32)


def track(folder):
    video = cv2.VideoCapture(str(folder / "vid.mp4"))
    fps = video.get(cv2.CAP_PROP_FPS)
    w, h = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(folder / "landmarks.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1)   # VIDEO = follows the face over time
    rows = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as model:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            t_ms = video.get(cv2.CAP_PROP_POS_MSEC)
            result = model.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), round(t_ms))
            row = {"frame_index": len(rows), "timestamp_seconds": t_ms / 1000,
                   "face_detected": bool(result.face_landmarks)}
            if result.face_landmarks:
                face = result.face_landmarks[0]
                for p in face:                                         # the model's face-mesh points
                    cv2.circle(frame, (int(p.x * w), int(p.y * h)), 1, (0, 255, 0), -1)
            for name in REGIONS:
                row[name + "_outline"] = ""
                if result.face_landmarks:
                    poly = outline(face, name, w, h)
                    row[name + "_outline"] = " ".join(f"{x},{y}" for x, y in poly)
                    cv2.polylines(frame, [poly], True, COLORS[name], 2)
            rows.append(row)
            out.write(frame)
    out.release()
    pd.DataFrame(rows).to_csv(folder / "roi_landmarks.csv", index=False)
    return folder.name


if __name__ == "__main__":
    names = sys.argv[1:] or [p.name for p in ROOT.glob("subject*")]
    folders = [ROOT / n for n in sorted(names, key=lambda n: int(n[7:]))]
    with Pool(5) as pool:
        for name in pool.imap_unordered(track, folders):
            print(name, "done", flush=True)
