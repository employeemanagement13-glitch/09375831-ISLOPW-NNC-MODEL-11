"""Compare predictions with/without tight OpenCV face crops on real photos."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL = tf.keras.models.load_model(ROOT / "emotion_recognition_model.keras")
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def to_input(gray48: np.ndarray) -> np.ndarray:
    return gray48.astype(np.float32).reshape(1, 48, 48, 1)


def predict(gray48: np.ndarray):
    preds = MODEL.predict(to_input(gray48), verbose=0)[0]
    top = int(np.argmax(preds))
    return LABELS[top], float(preds[top]), preds


def center_crop_gray(bgr, size=48):
    h, w = bgr.shape[:2]
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    crop = bgr[y0 : y0 + side, x0 : x0 + side]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)


def face_crop_gray(bgr, size=48, pad=0.1):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None, []
    # largest face
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + pad)
    x0 = int(max(0, cx - side / 2))
    y0 = int(max(0, cy - side / 2))
    x1 = int(min(bgr.shape[1], cx + side / 2))
    y1 = int(min(bgr.shape[0], cy + side / 2))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None, faces
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA), faces


def luma_browser_style(bgr, size=48):
    """Approximate browser canvas path: center square + JS luma coeffs on resized RGB."""
    h, w = bgr.shape[:2]
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    crop = bgr[y0 : y0 + side, x0 : x0 + side]
    rgb = cv2.cvtColor(cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return gray


def main():
    out_dir = ROOT / "site" / "test_faces" / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "site" / "test_faces").glob("*.jpg"))
    print(f"{'file':16} {'center':18} {'face10%':18} {'face0%':18} {'browser':18}")
    for p in files:
        bgr = cv2.imread(str(p))
        if bgr is None:
            print(p.name, "READ FAIL")
            continue
        c = center_crop_gray(bgr)
        ct, cp, _ = predict(c)
        Image.fromarray(c).save(out_dir / f"{p.stem}_center.png")

        f10, faces = face_crop_gray(bgr, pad=0.10)
        f0, _ = face_crop_gray(bgr, pad=0.0)
        if f10 is not None:
            t10, p10, _ = predict(f10)
            Image.fromarray(f10).save(out_dir / f"{p.stem}_face10.png")
            s10 = f"{t10} {p10*100:.0f}%"
        else:
            s10 = "NO_FACE"
        if f0 is not None:
            t0, p0, _ = predict(f0)
            Image.fromarray(f0).save(out_dir / f"{p.stem}_face0.png")
            s0 = f"{t0} {p0*100:.0f}%"
        else:
            s0 = "NO_FACE"

        b = luma_browser_style(bgr)
        bt, bp, _ = predict(b)
        print(f"{p.name:16} {ct+' '+f'{cp*100:.0f}%':18} {s10:18} {s0:18} {bt+' '+f'{bp*100:.0f}%':18} faces={len(faces) if isinstance(faces, np.ndarray) or faces is not None else 0}")


if __name__ == "__main__":
    main()
