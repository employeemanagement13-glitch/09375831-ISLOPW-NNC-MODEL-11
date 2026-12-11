"""Rebuild sample presets from gold crops (no hist-eq, with flip TTA)."""
from __future__ import annotations

from pathlib import Path
import shutil

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
MODEL = tf.keras.models.load_model(ROOT / "emotion_recognition_model.keras")
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
GOLD = ROOT / "site" / "gold" / "crops"
SAMPLES = ROOT / "site" / "samples"


def predict(gray48):
    x = gray48.astype(np.float32).reshape(1, 48, 48, 1)
    p = MODEL.predict(x, verbose=0)[0]
    pf = MODEL.predict(np.flip(x, axis=2), verbose=0)[0]
    p = (p + pf) / 2
    i = int(np.argmax(p))
    return LABELS[i], float(p[i]), p


def main():
    best = {e: None for e in LABELS}

    # Prefer known-good preset_* if present
    for name, emotion in [
        ("preset_angry.png", "Angry"),
        ("preset_disgust.png", "Disgust"),
        ("preset_surprise.png", "Surprise"),
    ]:
        p = GOLD / name
        if not p.exists():
            continue
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        g48 = cv2.resize(g, (48, 48))
        top, conf, _ = predict(g48)
        print(f"preset file {name}: model={top} {conf*100:.1f}% (wanted {emotion})")
        if top == emotion:
            best[emotion] = (conf, p, g48)

    for p in sorted(GOLD.glob("*.png")):
        if "_192" in p.name:
            continue
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        g48 = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA)
        top, conf, probs = predict(g48)
        print(f"{p.name:24} -> {top:8} {conf*100:5.1f}%")
        cur = best[top]
        if cur is None or conf > cur[0]:
            best[top] = (conf, p, g48.copy())

    # Human-aligned overrides for classes we care about most
    overrides = {
        "Happy": ["big_smile.png", "laugh.png", "soft_smile.png", "happy_1.png"],
        "Neutral": ["wide_eyes.png", "woman_look.png", "man_smile.png"],
    }
    for emotion, names in overrides.items():
        for name in names:
            p = GOLD / name
            if not p.exists():
                continue
            g48 = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (48, 48))
            top, conf, _ = predict(g48)
            if top == emotion and (best[emotion] is None or conf >= best[emotion][0] * 0.95):
                best[emotion] = (conf, p, g48.copy())
                print(f"OVERRIDE {emotion} <- {name} {conf*100:.1f}%")
                break

    SAMPLES.mkdir(exist_ok=True)
    for emotion in LABELS:
        key = emotion.lower()
        out = SAMPLES / f"{key}.png"
        if best[emotion] is None:
            print("KEEP existing (no candidate):", out.name, out.exists())
            continue
        conf, src, g48 = best[emotion]
        big = cv2.resize(g48, (192, 192), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out), big)
        # also copy 192 source if available
        src192 = GOLD / f"{src.stem}_192.png"
        if src192.exists() and emotion in ("Happy", "Neutral"):
            shutil.copyfile(src192, out)
        top, conf2, _ = predict(cv2.resize(cv2.imread(str(out), cv2.IMREAD_GRAYSCALE), (48, 48)))
        print(f"WROTE {out.name:14} from {src.name:24} conf={conf*100:.1f}% verify={top} {conf2*100:.1f}%")


if __name__ == "__main__":
    main()
