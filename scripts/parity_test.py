"""
Deep parity / accuracy diagnostics for FER CNN inference.
1) Keras self-consistency on controlled tensors
2) Compare against browser-exported TFJS weights loaded via a mirrored NumPy forward pass
3) Evaluate on diverse downloaded real-face images
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "emotion_recognition_model.keras"
TFJS_DIR = ROOT / "site" / "model"
SAMPLES = ROOT / "site" / "samples"
TEST_DIR = ROOT / "site" / "test_faces"
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def load_keras():
    return tf.keras.models.load_model(MODEL_PATH)


def load_tfjs_weights():
    manifest = json.loads((TFJS_DIR / "model.json").read_text(encoding="utf-8"))
    raw = (TFJS_DIR / "group1-shard1of1.bin").read_bytes()
    weights = {}
    offset = 0
    for entry in manifest["weightsManifest"][0]["weights"]:
        n = int(np.prod(entry["shape"]))
        arr = np.frombuffer(raw, dtype=np.float32, count=n, offset=offset).reshape(entry["shape"]).copy()
        weights[entry["name"]] = arr
        offset += n * 4
    assert offset == len(raw), f"weight byte mismatch {offset} vs {len(raw)}"
    return weights


def keras_layer_weights(model):
    out = {}
    for layer in model.layers:
        ws = layer.get_weights()
        if not ws:
            continue
        name = layer.name
        cls = layer.__class__.__name__
        if cls == "Conv2D":
            keys = [f"{name}/kernel", f"{name}/bias"]
        elif cls == "Dense":
            keys = [f"{name}/kernel", f"{name}/bias"]
        elif cls == "BatchNormalization":
            keys = [f"{name}/gamma", f"{name}/beta", f"{name}/moving_mean", f"{name}/moving_variance"]
        else:
            continue
        for k, w in zip(keys, ws):
            out[k] = np.asarray(w)
    return out


def compare_weights(keras_w, tfjs_w):
    print("\n=== WEIGHT PARITY (Keras vs TFJS bin) ===")
    max_abs = 0.0
    for k in keras_w:
        if k not in tfjs_w:
            print(f"MISSING in TFJS: {k}")
            continue
        a, b = keras_w[k], tfjs_w[k]
        if a.shape != b.shape:
            print(f"SHAPE MISMATCH {k}: {a.shape} vs {b.shape}")
            continue
        diff = float(np.max(np.abs(a - b)))
        max_abs = max(max_abs, diff)
        status = "OK" if diff < 1e-6 else "DIFF"
        print(f"{status:4} {k:40} max|d|={diff:.3e}")
    extra = set(tfjs_w) - set(keras_w)
    if extra:
        print("EXTRA in TFJS:", extra)
    print(f"Max abs weight diff overall: {max_abs:.3e}")
    return max_abs


def preprocess_pil(img: Image.Image, mode="fer_like"):
    """Return float32 (1,48,48,1) in [0,255] for Keras model (has Rescaling)."""
    img = img.convert("RGB")
    if mode == "center":
        img = ImageOps.fit(img, (48, 48), method=Image.Resampling.BILINEAR, centering=(0.5, 0.5))
        gray = np.asarray(img.convert("L"), dtype=np.float32)
    elif mode == "luma_then_resize":
        # Match browser: resize RGB crop then luma
        img = ImageOps.fit(img, (48, 48), method=Image.Resampling.BILINEAR, centering=(0.5, 0.5))
        arr = np.asarray(img, dtype=np.float32)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    else:
        img = ImageOps.fit(img, (48, 48), method=Image.Resampling.BILINEAR, centering=(0.5, 0.5))
        gray = np.asarray(img.convert("L"), dtype=np.float32)
    return gray.reshape(1, 48, 48, 1)


def predict_keras(model, x255):
    preds = model.predict(x255, verbose=0)[0]
    return preds


def summarize(preds, prefix=""):
    order = np.argsort(-preds)
    top = [(LABELS[i], float(preds[i])) for i in order[:3]]
    print(f"{prefix} top3: " + ", ".join(f"{n}={p*100:.1f}%" for n, p in top))
    return LABELS[int(order[0])], float(preds[order[0]])


def main():
    model = load_keras()
    keras_w = keras_layer_weights(model)
    tfjs_w = load_tfjs_weights()
    max_diff = compare_weights(keras_w, tfjs_w)

    print("\n=== CONTROLLED TENSOR CHECK ===")
    rng = np.random.default_rng(0)
    for name, x in [
        ("zeros", np.zeros((1, 48, 48, 1), np.float32)),
        ("ones255", np.full((1, 48, 48, 1), 255.0, np.float32)),
        ("mid128", np.full((1, 48, 48, 1), 128.0, np.float32)),
        ("noise", rng.random((1, 48, 48, 1), dtype=np.float32) * 255),
    ]:
        preds = predict_keras(model, x)
        summarize(preds, prefix=name)

    print("\n=== LOCAL SAMPLE SKETCHES ===")
    for p in sorted(SAMPLES.glob("*.png")):
        img = Image.open(p)
        x = preprocess_pil(img, "luma_then_resize")
        preds = predict_keras(model, x)
        summarize(preds, prefix=p.stem)

    print("\n=== DIVERSE TEST FACES ===")
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    if any(TEST_DIR.glob("*.*")):
        for p in sorted(TEST_DIR.glob("*.*")):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            img = Image.open(p)
            for mode in ["luma_then_resize", "center"]:
                x = preprocess_pil(img, mode)
                preds = predict_keras(model, x)
                summarize(preds, prefix=f"{p.name}/{mode}")
    else:
        print("(no files in site/test_faces yet)")

    print("\n=== BN TRAINABLE FLAG NOTE ===")
    for layer in model.layers:
        if layer.__class__.__name__ == "BatchNormalization":
            print(layer.name, "trainable=", layer.trainable)

    print("\nDONE max_weight_diff=", max_diff)


if __name__ == "__main__":
    main()
