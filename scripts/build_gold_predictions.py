"""
Build gold-standard FER crops + expected Keras predictions for browser self-test.
Pipeline matches the intended web app:
  Haar face detect -> square crop pad=0.02 -> 48x48 gray (INTER_AREA) -> model(pixels 0..255)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
TEST = SITE / "test_faces"
SAMPLES = SITE / "samples"
GOLD = SITE / "gold"
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def face_crop_48(bgr: np.ndarray, pad: float = 0.02) -> np.ndarray | None:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * (1.0 + pad)
    x0 = int(max(0, cx - side / 2))
    y0 = int(max(0, cy - side / 2))
    x1 = int(min(bgr.shape[1], cx + side / 2))
    y1 = int(min(bgr.shape[0], cy + side / 2))
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)


def predict(model, gray48: np.ndarray):
    x = gray48.astype(np.float32).reshape(1, 48, 48, 1)
    probs = model.predict(x, verbose=0)[0]
    top = int(np.argmax(probs))
    return LABELS[top], float(probs[top]), [float(v) for v in probs]


def main():
    model = tf.keras.models.load_model(ROOT / "emotion_recognition_model.keras")
    GOLD.mkdir(parents=True, exist_ok=True)
    (GOLD / "crops").mkdir(exist_ok=True)

    results = []
    for path in sorted(TEST.glob("*.jpg")):
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        crop = face_crop_48(bgr)
        mode = "face"
        if crop is None:
            # upper-center fallback (same as web)
            h, w = bgr.shape[:2]
            side = min(h, w)
            x0 = (w - side) // 2
            y0 = int(max(0, (h - side) * 0.25))
            gray = cv2.cvtColor(bgr[y0 : y0 + side, x0 : x0 + side], cv2.COLOR_BGR2GRAY)
            crop = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
            mode = "center"

        top, conf, probs = predict(model, crop)
        out_png = GOLD / "crops" / f"{path.stem}.png"
        cv2.imwrite(str(out_png), crop)
        # also 192 display version
        cv2.imwrite(str(GOLD / "crops" / f"{path.stem}_192.png"), cv2.resize(crop, (192, 192), interpolation=cv2.INTER_NEAREST))

        entry = {
            "file": path.name,
            "mode": mode,
            "top": top,
            "confidence": round(conf, 6),
            "probs": probs,
            "crop": f"gold/crops/{path.stem}.png",
            "data01": (crop.astype(np.float32) / 255.0).flatten().tolist(),
        }
        results.append(entry)
        print(f"{path.name:16} [{mode:6}] -> {top:8} {conf*100:5.1f}%")

    # Build presets from highest-confidence crop per class (real faces only)
    by_class: dict[str, dict] = {}
    for r in results:
        if r["mode"] != "face":
            continue
        cur = by_class.get(r["top"])
        if cur is None or r["confidence"] > cur["confidence"]:
            by_class[r["top"]] = r

    presets = {}
    for emotion, r in by_class.items():
        src = GOLD / "crops" / f"{Path(r['file']).stem}_192.png"
        dest = SAMPLES / f"{emotion.lower()}.png"
        dest.write_bytes(src.read_bytes())
        presets[emotion.lower()] = {
            "file": f"samples/{emotion.lower()}.png",
            "expected": emotion,
            "confidence": r["confidence"],
            "source": r["file"],
        }
        print(f"PRESET {emotion} <- {r['file']} ({r['confidence']*100:.1f}%)")

    payload = {
        "labels": LABELS,
        "images": [{k: v for k, v in r.items() if k != "data01"} for r in results],
        "tensors": {r["file"]: {"data": r["data01"], "keras": r["probs"], "top": r["top"]} for r in results},
        "presets": presets,
    }
    (GOLD / "expectations.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {GOLD / 'expectations.json'}")
    print("Preset coverage:", sorted(presets.keys()))


if __name__ == "__main__":
    main()
