"""Compare preprocessing configs against human-expected emotion labels."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL = tf.keras.models.load_model(ROOT / "emotion_recognition_model.keras")
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

EXPECTED = {
    "angry_look.jpg": "Angry",
    "big_smile.jpg": "Happy",
    "grimace.jpg": "Angry",
    "happy_1.jpg": "Happy",
    "happy_2.jpg": "Happy",
    "laugh.jpg": "Happy",
    "man_smile.jpg": "Happy",
    "neutral_1.jpg": "Neutral",
    "neutral_2.jpg": "Neutral",
    "shock.jpg": "Surprise",
    "smile_3.jpg": "Happy",
    "soft_smile.jpg": "Happy",
    "surprise_1.jpg": "Surprise",
    "thoughtful.jpg": "Neutral",
    "wide_eyes.jpg": "Surprise",
    "woman_look.jpg": "Neutral",
}


def face_crop(bgr, pad=0.25, equalize=False):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    faces = CASCADE.detectMultiScale(gray, 1.08, 4, minSize=(40, 40))
    if len(faces) == 0:
        h, w = gray.shape
        side = min(h, w)
        x0 = (w - side) // 2
        y0 = int(max(0, (h - side) * 0.25))
        crop = gray[y0 : y0 + side, x0 : x0 + side]
    else:
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cx, cy = x + w / 2, y + h / 2
        side = max(w, h) * (1 + pad)
        x0 = int(max(0, cx - side / 2))
        y0 = int(max(0, cy - side / 2))
        x1 = int(min(bgr.shape[1], cx + side / 2))
        y1 = int(min(bgr.shape[0], cy + side / 2))
        crop = gray[y0:y1, x0:x1]
    if equalize:
        crop = cv2.equalizeHist(crop)
    return cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)


def predict(gray48, tta=False, scale255=True):
    x = gray48.astype(np.float32).reshape(1, 48, 48, 1)
    if not scale255:
        x = x / 255.0
    p = MODEL.predict(x, verbose=0)[0]
    if tta:
        xf = np.flip(x, axis=2)
        p = (p + MODEL.predict(xf, verbose=0)[0]) / 2
    return LABELS[int(np.argmax(p))], float(np.max(p)), p


def main():
    configs = [
        ("pad0.02", dict(pad=0.02, equalize=False), False),
        ("pad0.25", dict(pad=0.25, equalize=False), False),
        ("pad0.25+eq", dict(pad=0.25, equalize=True), False),
        ("pad0.25+eq+tta", dict(pad=0.25, equalize=True), True),
        ("pad0.35+eq+tta", dict(pad=0.35, equalize=True), True),
    ]
    for name, kw, tta in configs:
        ok = 0
        print("\n===", name, "===")
        for f, exp in EXPECTED.items():
            bgr = cv2.imread(str(ROOT / "site" / "test_faces" / f))
            g = face_crop(bgr, **kw)
            top, conf, _ = predict(g, tta=tta)
            hit = top == exp
            ok += hit
            mark = "OK" if hit else "XX"
            print(f"{mark} {f:16} exp={exp:8} got={top:8} {conf*100:5.1f}%")
        print(f"ACCURACY {ok}/{len(EXPECTED)} = {ok/len(EXPECTED)*100:.1f}%")


if __name__ == "__main__":
    main()
