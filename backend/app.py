
from flask import Flask, request, jsonify
from flask_cors import CORS

import tensorflow as tf
import numpy as np
import json
import base64

from PIL import Image
from io import BytesIO

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# =====================================
# LOAD TRAINED MODEL
# =====================================

model = tf.keras.models.load_model(
    "brain_tumor_model.keras",
    compile=False
)

with open("class_names.json", "r") as f:
    classes = json.load(f)


# =====================================
# GRAD-CAM SETUP
# =====================================

base_model = model.get_layer("mobilenetv2_1.00_224")

last_conv_layer = base_model.get_layer("out_relu")

feature_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=[
        last_conv_layer.output,
        base_model.output
    ]
)

rescaling_layer = model.get_layer("rescaling")

pooling_layer = model.get_layer("global_average_pooling2d")
dropout_layer = model.get_layer("dropout")
dense_layer = model.get_layer("dense")


# =====================================
# GENERATE GRAD-CAM
# =====================================

def generate_gradcam(img_array, class_index):

    img_tensor = tf.convert_to_tensor(
        img_array,
        dtype=tf.float32
    )

    # Apply the same preprocessing as the original model
    processed = rescaling_layer(img_tensor)

    with tf.GradientTape() as tape:

        conv_outputs, base_output = feature_model(
            processed,
            training=False
        )

        tape.watch(conv_outputs)

        x = pooling_layer(base_output)
        x = dropout_layer(x, training=False)
        predictions = dense_layer(x)

        class_score = predictions[:, class_index]

    # Calculate gradients
    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    # Calculate channel importance
    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    # Generate heatmap
    cam = tf.reduce_sum(
        conv_outputs * weights[:, tf.newaxis, tf.newaxis, :],
        axis=-1
    )

    cam = tf.nn.relu(cam)

    cam = cam[0]

    cam = cam / (
        tf.reduce_max(cam) + 1e-8
    )

    cam = cam.numpy()

    # Resize heatmap
    heatmap = Image.fromarray(
        np.uint8(cam * 255)
    )

    heatmap = heatmap.resize(
        (224, 224),
        Image.Resampling.BILINEAR
    )

    heatmap = np.array(heatmap).astype(np.float32) / 255.0

    # Create Jet-style colour map
    red = np.clip(
        1.5 - np.abs(4 * heatmap - 3),
        0, 1
    )

    green = np.clip(
        1.5 - np.abs(4 * heatmap - 2),
        0, 1
    )

    blue = np.clip(
        1.5 - np.abs(4 * heatmap - 1),
        0, 1
    )

    colored_heatmap = np.stack(
        [red, green, blue],
        axis=-1
    )

    # Original MRI image
    original = img_array[0] / 255.0

    # Blend original image and heatmap
    overlay = (
        0.6 * original +
        0.4 * colored_heatmap
    )

    overlay = np.clip(
        overlay * 255,
        0, 255
    ).astype(np.uint8)

    # Convert to PNG
    output = BytesIO()

    Image.fromarray(overlay).save(
        output,
        format="PNG"
    )

    output.seek(0)

    # Encode image for JSON response
    encoded = base64.b64encode(
        output.getvalue()
    ).decode("utf-8")

    return "data:image/png;base64," + encoded


# =====================================
# HEALTH CHECK
# =====================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "REMBRANE backend is running"
    })


# =====================================
# MRI PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:

        return jsonify({
            "error": "No image uploaded"
        }), 400

    file = request.files["file"]

    try:

        # Read MRI image
        img = Image.open(
            BytesIO(file.read())
        )

        img = img.convert("RGB")

        img = img.resize((224, 224))

        arr = np.array(
            img,
            dtype=np.float32
        )

        arr = np.expand_dims(
            arr,
            axis=0
        )

        # Original AI prediction
        pred = model.predict(
            arr,
            verbose=0
        )[0]

        # Class probabilities
        probs = {
            classes[i]: round(
                float(pred[i]) * 100,
                2
            )
            for i in range(len(classes))
        }

        result_index = int(np.argmax(pred))

        result = classes[result_index]

        confidence = round(
            float(pred[result_index]) * 100,
            2
        )

        # Generate Grad-CAM
        heatmap = generate_gradcam(
            arr,
            result_index
        )

        return jsonify({

            "predicted_class": result,

            "confidence": confidence,

            "probabilities": probs,

            "heatmap": heatmap

        })

    except Exception as e:

        print("Prediction error:", str(e))

        return jsonify({
            "error": str(e)
        }), 500


# =====================================
# RUN SERVER
# =====================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
