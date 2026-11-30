"""Local image classification and Grad-CAM web application."""

import base64
import io
import json
import logging
import math
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "web"
MODEL_PATH = ROOT / "models" / "MobileNetV2_flip_finetuned.keras"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000
logger = logging.getLogger(__name__)


def decode_image(data):
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG", "WEBP"}:
                raise ValueError("Please upload a JPEG, PNG, or WebP image.")
            image.load()
            return np.asarray(image.convert("RGB"))


class Classifier:
    def __init__(self):
        self.model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        self.base = self.model.get_layer("mobilenetv2_1.00_224")
        self.pool = self.model.get_layer("global_average_pooling2d")
        self.features = self.model.get_layer("flip_features")
        self.dropout = self.model.get_layer("dropout_1")
        self.classifier = self.model.get_layer("flip_classifier")
        self.lock = Lock()

    def predict(self, pixels):
        image = tf.image.resize(tf.convert_to_tensor(pixels), (224, 224))
        batch = tf.expand_dims(tf.cast(image, tf.float32), 0)
        inputs = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
        with self.lock, tf.GradientTape() as tape:
            tape.watch(inputs)
            activations = self.base(inputs, training=False)
            features = self.dropout(self.features(self.pool(activations)), training=False)
            logit = tf.squeeze(tf.matmul(features, self.classifier.kernel) + self.classifier.bias)
            probability = float(tf.sigmoid(logit))
            if not math.isfinite(probability):
                raise ValueError("The model produced a non-finite probability.")
            not_flipping = probability >= 0.5
            score = logit if not_flipping else -logit
        gradients = tape.gradient(score, activations)
        if gradients is None:
            raise ValueError("Grad-CAM gradients are unavailable.")
        weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
        heatmap = tf.nn.relu(tf.reduce_sum(weights * activations, axis=-1))[0]
        maximum = float(tf.reduce_max(heatmap))
        if not math.isfinite(maximum):
            raise ValueError("The Grad-CAM heatmap is non-finite.")
        has_attribution = maximum > 0
        heatmap = heatmap / maximum if has_attribution else tf.zeros_like(heatmap)
        heatmap = tf.image.resize(heatmap[..., None], (224, 224))[..., 0].numpy()
        original = np.clip(image.numpy(), 0, 255).astype(np.uint8)
        colors = (colormaps["jet"](heatmap)[..., :3] * 255).astype(np.uint8)
        alpha = (heatmap * 0.5)[..., None]
        overlay = Image.fromarray(
            np.clip(original * (1 - alpha) + colors * alpha, 0, 255).astype(np.uint8)
        )
        output = io.BytesIO()
        overlay.save(output, format="PNG")
        return {
            "label": "Not Flipping" if not_flipping else "Flipping",
            "confidence": probability if not_flipping else 1 - probability,
            "overlay": "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii"),
            "has_attribution": has_attribution,
        }


class Handler(BaseHTTPRequestHandler):
    classifier = None
    files = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/style.css": ("style.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    }

    def send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_bytes(status, "application/json; charset=utf-8", json.dumps(data).encode())

    def do_GET(self):
        if self.path not in self.files:
            self.send_error(404)
            return
        filename, content_type = self.files[self.path]
        self.send_bytes(200, content_type, (WEB_ROOT / filename).read_bytes())

    def do_POST(self):
        if self.path != "/predict":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.send_json(400, {"error": "A valid image upload is required."})
            return
        if length <= 0 or length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"error": "Choose an image smaller than 10 MB."})
            return
        try:
            pixels = decode_image(self.rfile.read(length))
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
                Image.DecompressionBombWarning):
            self.send_json(400, {"error": "Could not read the image. Use a valid JPEG, PNG, or WebP."})
            return
        try:
            result = self.classifier.predict(pixels)
        except (ValueError, tf.errors.OpError):
            logger.exception("Prediction failed")
            self.send_json(500, {"error": "Prediction failed. Check the server output for details."})
            return
        self.send_json(200, result)


def main():
    logging.basicConfig(level=logging.INFO)
    Handler.classifier = Classifier()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Open http://127.0.0.1:8000", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
