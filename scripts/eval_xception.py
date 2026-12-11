"""Evaluate oarriaga mini-XCEPTION on local test faces."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "_tmp_models" / "fer2013_mini_XCEPTION.102-0.66.hdf5"
# Classic FER order used by oarriaga (Neutral is last!)
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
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


def face_crop(bgr, size=64, pad=0.25):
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
        cx, cy = x + w / 2.0, y + h / 2.0
        side = max(w, h) * (1 + pad)
        x0 = int(max(0, cx - side / 2))
        y0 = int(max(0, cy - side / 2))
        x1 = int(min(bgr.shape[1], cx + side / 2))
        y1 = int(min(bgr.shape[0], cy + side / 2))
        crop = gray[y0:y1, x0:x1]
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    crop = cv2.equalizeHist(crop)
    return crop.astype(np.float32) / 255.0


def main():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.summary()
    print("input:", model.input_shape, "output:", model.output_shape)

    size = model.input_shape[1] or 64
    ok = 0
    for f, exp in EXPECTED.items():
        bgr = cv2.imread(str(ROOT / "site" / "test_faces" / f))
        g = face_crop(bgr, size=size, pad=0.25)
        x = g.reshape(1, size, size, 1)
        p = model.predict(x, verbose=0)[0]
        # also TTA
        pf = model.predict(np.flip(x, axis=2), verbose=0)[0]
        p = (p + pf) / 2
        top = LABELS[int(np.argmax(p))]
        conf = float(np.max(p))
        hit = top == exp
        ok += hit
        print(f"{'OK' if hit else 'XX'} {f:16} exp={exp:8} got={top:8} {conf*100:5.1f}%  {dict(zip(LABELS, [round(float(v)*100,1) for v in p]))}")
    print(f"ACCURACY {ok}/{len(EXPECTED)} = {ok/len(EXPECTED)*100:.1f}%")


if __name__ == "__main__":
    main()
