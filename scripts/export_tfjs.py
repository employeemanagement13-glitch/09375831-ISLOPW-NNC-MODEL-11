"""
Export Keras emotion CNN to TensorFlow.js Layers format.
Creates site/model/model.json + site/model/group1-shard1of1.bin

Rescaling is omitted: browser code divides pixels by 255 before predict().
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
KERAS_PATH = ROOT / "emotion_recognition_model.keras"
OUT_DIR = ROOT / "site" / "model"
LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def layer_topology(layer) -> dict | None:
    """Return Keras-style topology dict (snake_case) for TFJS loadLayersModel."""
    cls = layer.__class__.__name__
    cfg = layer.get_config()
    name = layer.name

    if cls in ("InputLayer", "Rescaling"):
        return None

    if cls == "Conv2D":
        config = {
            "name": name,
            "trainable": True,
            "dtype": "float32",
            "filters": int(cfg["filters"]),
            "kernel_size": list(cfg["kernel_size"]),
            "strides": list(cfg["strides"]),
            "padding": cfg["padding"],
            "data_format": "channels_last",
            "dilation_rate": list(cfg["dilation_rate"]),
            "activation": cfg.get("activation") or "linear",
            "use_bias": bool(cfg.get("use_bias", True)),
        }
        return {"class_name": "Conv2D", "config": config}

    if cls == "BatchNormalization":
        return {
            "class_name": "BatchNormalization",
            "config": {
                "name": name,
                "trainable": True,
                "dtype": "float32",
                "axis": int(cfg.get("axis", -1)),
                "momentum": float(cfg.get("momentum", 0.99)),
                "epsilon": float(cfg.get("epsilon", 0.001)),
                "center": bool(cfg.get("center", True)),
                "scale": bool(cfg.get("scale", True)),
            },
        }

    if cls == "MaxPooling2D":
        return {
            "class_name": "MaxPooling2D",
            "config": {
                "name": name,
                "trainable": True,
                "dtype": "float32",
                "pool_size": list(cfg["pool_size"]),
                "padding": cfg["padding"],
                "strides": list(cfg["strides"]),
                "data_format": "channels_last",
            },
        }

    if cls == "Flatten":
        return {
            "class_name": "Flatten",
            "config": {
                "name": name,
                "trainable": True,
                "dtype": "float32",
                "data_format": "channels_last",
            },
        }

    if cls == "Dense":
        return {
            "class_name": "Dense",
            "config": {
                "name": name,
                "trainable": True,
                "dtype": "float32",
                "units": int(cfg["units"]),
                "activation": cfg.get("activation") or "linear",
                "use_bias": bool(cfg.get("use_bias", True)),
            },
        }

    if cls == "Dropout":
        return {
            "class_name": "Dropout",
            "config": {
                "name": name,
                "trainable": True,
                "dtype": "float32",
                "rate": float(cfg["rate"]),
                "noise_shape": None,
                "seed": None,
            },
        }

    raise ValueError(f"Unsupported layer: {cls}")


def weight_names_for_layer(layer, n_weights: int) -> list[str]:
    cls = layer.__class__.__name__
    if cls == "Conv2D":
        return [f"{layer.name}/kernel", f"{layer.name}/bias"][:n_weights]
    if cls == "Dense":
        return [f"{layer.name}/kernel", f"{layer.name}/bias"][:n_weights]
    if cls == "BatchNormalization":
        return [
            f"{layer.name}/gamma",
            f"{layer.name}/beta",
            f"{layer.name}/moving_mean",
            f"{layer.name}/moving_variance",
        ][:n_weights]
    return [f"{layer.name}/weight_{i}" for i in range(n_weights)]


def main() -> None:
    print(f"Loading {KERAS_PATH}")
    model = tf.keras.models.load_model(KERAS_PATH)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    layers_json: list[dict] = []
    weight_entries: list[dict] = []
    weight_bytes = bytearray()

    for layer in model.layers:
        topo = layer_topology(layer)
        if topo is None:
            continue
        layers_json.append(topo)

        weights = layer.get_weights()
        if not weights:
            continue
        names = weight_names_for_layer(layer, len(weights))
        for name, arr in zip(names, weights):
            arr = np.asarray(arr, dtype=np.float32)
            weight_entries.append({"name": name, "shape": list(arr.shape), "dtype": "float32"})
            weight_bytes.extend(arr.tobytes(order="C"))

    # First layer needs batch_input_shape for Sequential reconstruction
    layers_json[0]["config"]["batch_input_shape"] = [None, 48, 48, 1]

    model_json = {
        "modelTopology": {
            "class_name": "Sequential",
            "config": {
                "name": "sequential",
                "layers": layers_json,
            },
            "keras_version": "2.15.0",
            "backend": "tensorflow",
        },
        "format": "layers-model",
        "generatedBy": "keras-v3-custom-export",
        "convertedBy": "custom-export-script",
        "weightsManifest": [
            {
                "paths": ["group1-shard1of1.bin"],
                "weights": weight_entries,
            }
        ],
    }

    (OUT_DIR / "model.json").write_text(json.dumps(model_json), encoding="utf-8")
    (OUT_DIR / "group1-shard1of1.bin").write_bytes(bytes(weight_bytes))
    (OUT_DIR / "labels.json").write_text(json.dumps(LABELS), encoding="utf-8")

    print(f"Exported to {OUT_DIR}")
    print(f"Weights: {len(weight_entries)} tensors, {len(weight_bytes)} bytes")

    # Quick sanity prediction on mid-gray image
    x = np.full((1, 48, 48, 1), 128.0, dtype=np.float32)
    preds = model.predict(x, verbose=0)[0]
    print("Mid-gray prediction:", {LABELS[i]: round(float(preds[i]), 4) for i in range(7)})


if __name__ == "__main__":
    main()
