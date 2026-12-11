"""Predict current sample presets with the project Keras model."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL = tf.keras.models.load_model(ROOT / "emotion_recognition_model.keras")
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def main():
    for p in sorted((ROOT / "site" / "samples").glob("*.png")):
        if p.name.startswith("crop_"):
            continue
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(p.name, "READ FAIL")
            continue
        g = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
        x = g.astype(np.float32).reshape(1, 48, 48, 1)
        probs = MODEL.predict(x, verbose=0)[0]
        order = np.argsort(-probs)
        top3 = ", ".join(f"{LABELS[i]}={probs[i]*100:.1f}%" for i in order[:3])
        print(f"{p.name:14} -> {top3}")


if __name__ == "__main__":
    main()
