from flask import Flask, request, jsonify
from flask_cors import CORS

import tensorflow as tf
import numpy as np
import json
import os

from PIL import Image
from io import BytesIO

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load trained model
model = tf.keras.models.load_model(
    "brain_tumor_model.keras",
    compile=False
)

# Load class names
with open("class_names.json", "r") as f:
    classes = json.load(f)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "REMBRANE backend is running"
    })


@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["file"]

    try:
        # Read and process MRI image
        img = Image.open(BytesIO(file.read()))
        img = img.convert("RGB")
        img = img.resize((224, 224))

        arr = np.array(img, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)

        # AI prediction
        pred = model.predict(arr, verbose=0)[0]

        # Get probabilities
        probs = {
            classes[i]: round(float(pred[i]) * 100, 2)
            for i in range(len(classes))
        }

        result = classes[int(np.argmax(pred))]

        return jsonify({
            "predicted_class": result,
            "probabilities": probs
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)