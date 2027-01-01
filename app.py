"""URVARA backend: existing multi-crop model plus the newly trained tomato model."""
import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import tf_keras
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
STATIC = ROOT / "static"
MODEL_DIR = ROOT / "urvara_model"
app = Flask(__name__)


def load_legacy_model():
    """Load the original 25-class model embedded in the supplied website."""
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    match = re.search(r'id="leafpack"[^>]*>(.*?)</script>', page, re.S)
    if not match:
        raise RuntimeError("Original embedded model (leafpack) was not found in static/index.html")
    pack = json.loads(match.group(1))

    # The embedded legacy model was exported with an `optional` InputLayer
    # field that legacy tf_keras does not accept. It is not needed to build
    # this model, so remove it recursively before deserializing.
    def strip_unsupported_config(value):
        if isinstance(value, dict):
            value.pop("optional", None)
            for child in value.values():
                strip_unsupported_config(child)
        elif isinstance(value, list):
            for child in value:
                strip_unsupported_config(child)

    strip_unsupported_config(pack["topology"])
    model = tf_keras.models.model_from_json(json.dumps(pack["topology"]))
    raw, offset, weights = base64.b64decode(pack["w"]), 0, {}
    for spec in pack["specs"]:
        dtype = spec.get("quantization", {}).get("dtype", spec["dtype"])
        count = int(np.prod(spec["shape"]))
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
        offset += arr.nbytes
        weights[spec["name"]] = arr.astype("float32").reshape(spec["shape"])
    model.set_weights([weights[v.name.split(":")[0]] for v in model.weights])
    return model, pack["meta"]["classes"]


def load_tomato_model():
    path = MODEL_DIR / "urvara_leaf.keras"
    labels_path = MODEL_DIR / "labels.json"
    if not path.exists() or not labels_path.exists():
        raise RuntimeError("Tomato model files are missing from urvara_model/")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    # The training notebook saves a standard Keras .keras model.
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(path, compile=False)
    except Exception:
        # Compatibility fallback for environments using the tf_keras package.
        model = tf_keras.models.load_model(path, compile=False)
    if int(model.output_shape[-1]) != len(labels):
        raise RuntimeError("Tomato model output count does not match labels.json")
    return model, labels


LEGACY_MODEL, LEGACY_CLASSES = load_legacy_model()
try:
    TOMATO_MODEL, TOMATO_LABELS = load_tomato_model()
    TOMATO_STATUS = "loaded"
except Exception as exc:
    TOMATO_MODEL, TOMATO_LABELS = None, []
    TOMATO_STATUS = str(exc)

# Map the trained tomato labels into the original website's established class order.
TOMATO_TO_LEGACY = {
    "Tomato___Bacterial_spot": "tomato|bacterial_spot",
    "Tomato___Early_blight": "tomato|early_blight",
    "Tomato___Late_blight": "tomato|late_blight",
    "Tomato___Leaf_Mold": "tomato|leaf_mold",
    "Tomato___Septoria_leaf_spot": "tomato|septoria",
    "Tomato___Spider_mites Two-spotted_spider_mite": "tomato|spider_mites",
    "Tomato___Target_Spot": "tomato|septoria",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "tomato|yellow_leaf_curl",
    "Tomato___Tomato_mosaic_virus": "tomato|mosaic_virus",
    "Tomato___healthy": "tomato|healthy",
}
LEGACY_INDEX = {name: i for i, name in enumerate(LEGACY_CLASSES)}


def decode_image(data):
    if not isinstance(data, str) or "," not in data:
        raise ValueError("Image must be a base64 data URL")
    raw = base64.b64decode(data.split(",", 1)[1], validate=True)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def legacy_preprocess(image):
    centre = ImageOps.fit(image, (160, 160))
    padded = ImageOps.pad(image, (160, 160), color=(196, 208, 196))
    views = [centre, ImageOps.mirror(centre), padded]
    return np.stack([np.asarray(v, dtype="float32") / 127.5 - 1 for v in views])


def tomato_preprocess(image):
    # Matches notebook: tf.image.resize to 224x224, float32 pixel range 0..255.
    resized = image.resize((224, 224), Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)


def predict_probabilities(image, crop):
    if crop == "tomato" and TOMATO_MODEL is not None:
        raw = np.asarray(TOMATO_MODEL.predict(tomato_preprocess(image), verbose=0))[0]
        result = np.zeros(len(LEGACY_CLASSES), dtype=np.float32)
        for label, probability in zip(TOMATO_LABELS, raw):
            target = TOMATO_TO_LEGACY.get(label)
            if target in LEGACY_INDEX:
                result[LEGACY_INDEX[target]] += float(probability)
        total = float(result.sum())
        if total > 0:
            result /= total
            return result
    # Auto / other crop selection retains the original 25-class model.
    return LEGACY_MODEL.predict(legacy_preprocess(image), verbose=0).mean(axis=0)


@app.get("/")
def home():
    return send_from_directory(STATIC, "index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", legacy_model="loaded", tomato_model=TOMATO_STATUS,
                   tomato_classes=len(TOMATO_LABELS))


@app.post("/predict")
def predict():
    try:
        payload = request.get_json(force=True) or {}
        image = decode_image(payload.get("image"))
        crop = str(payload.get("crop", "auto")).lower()
        if crop not in {"auto", "tomato", "potato", "maize", "grapes", "soybean", "pepper", "other"}:
            crop = "auto"
        probs = predict_probabilities(image, crop)
        if len(probs) != len(LEGACY_CLASSES) or not np.isfinite(probs).all():
            raise RuntimeError("Model returned invalid probabilities")
        return jsonify(probs=probs.astype(float).tolist(), model_used=("tomato_specialist" if crop == "tomato" and TOMATO_MODEL is not None else "original_multicrop"))
    except (ValueError, TypeError, KeyError) as exc:
        return jsonify(error=f"Invalid image request: {exc}"), 400
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the server log."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
