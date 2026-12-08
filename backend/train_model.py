import tensorflow as tf
import json
import os
import numpy as np

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.utils.class_weight import compute_class_weight

# Settings
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 12

path = "dataset"

classes = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

# Load training data
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(path, "train"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_names=classes,
    label_mode="int"
)

# Load validation data
val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(path, "val"),
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_names=classes,
    label_mode="int"
)

# Calculate class weights
counts = np.array([1534, 1035, 551, 1040])

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(4),
    y=np.repeat(np.arange(4), counts)
)

class_weights = dict(enumerate(weights))

# Improve data loading
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# Data augmentation
augmentation = models.Sequential([
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1)
])

# Load pretrained CNN
base = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base.trainable = False

# Build REMBRANE model
inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

x = augmentation(inp)
x = layers.Rescaling(1./127.5, offset=-1)(x)

x = base(x, training=False)

x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)

out = layers.Dense(4, activation="softmax")(x)

model = models.Model(inp, out)

# Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "brain_tumor_model.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# Save class names
with open("class_names.json", "w") as f:
    json.dump(classes, f)

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

print("\nREMBRANE training completed!")