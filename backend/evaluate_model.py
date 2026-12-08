import tensorflow as tf
import numpy as np

from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 224
BATCH_SIZE = 16

classes = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

# Load test dataset
test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_names=classes,
    label_mode="int",
    shuffle=False
)

# Load trained model
model = tf.keras.models.load_model("brain_tumor_model.keras")

# Get actual labels
y_true = np.concatenate([
    y.numpy() for x, y in test_ds
])

# Get predictions
pred = model.predict(test_ds)
y_pred = np.argmax(pred, axis=1)

# Evaluation
loss, acc = model.evaluate(test_ds)

report = classification_report(
    y_true,
    y_pred,
    target_names=classes
)

cm = confusion_matrix(y_true, y_pred)

with open("evaluation_results.txt", "w") as f:
    f.write("REMBRANE MODEL EVALUATION\n\n")

    f.write(f"Test Accuracy: {acc * 100:.2f}%\n")
    f.write(f"Test Loss: {loss:.4f}\n\n")

    f.write("CLASSIFICATION REPORT:\n")
    f.write(report)

    f.write("\nCONFUSION MATRIX:\n")
    f.write(str(cm))

print("Evaluation saved to evaluation_results.txt")