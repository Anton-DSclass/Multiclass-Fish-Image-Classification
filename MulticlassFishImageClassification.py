import os, json, random, numpy as np, tensorflow as tf
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from PIL import Image

print("TensorFlow version:", tf.__version__)

# =========================
# REPRODUCIBILITY
# =========================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================
# PATHS (WINDOWS)
# =========================
ROOT = Path(r"C:\Users\ANTON\Documents\VS Code\Project-05")
DATA_ROOT = ROOT / "data"
ARTIFACTS = ROOT / "fish_artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

# =========================
# HYPERPARAMETERS
# =========================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
PATIENCE = 4
USE_CLASS_WEIGHTS = True
FINE_TUNE_LAST_N_LAYERS = 50
AUTOTUNE = tf.data.AUTOTUNE

# =========================
# DATASET LOADING
# =========================
train_dir = DATA_ROOT / "train"
val_dir   = DATA_ROOT / "val"
test_dir  = DATA_ROOT / "test"

def make_ds(dir_path, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        directory=str(dir_path),
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        seed=SEED
    )

train_ds = make_ds(train_dir, shuffle=True)
val_ds   = make_ds(val_dir, shuffle=False)
test_ds  = make_ds(test_dir, shuffle=False)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Classes:", class_names)

# Save class indices
with open(ARTIFACTS / "class_indices.json", "w") as f:
    json.dump({i: c for i, c in enumerate(class_names)}, f, indent=2)

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)
test_ds  = test_ds.prefetch(AUTOTUNE)

# =========================
# DATA AUGMENTATION
# =========================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# =========================
# CLASS WEIGHTS
# =========================
def compute_class_weights(dataset, num_classes):
    counts = np.zeros(num_classes, dtype=np.int64)
    for _, y in dataset.unbatch():
        counts[int(y.numpy())] += 1
    weights = 1.0 / np.maximum(counts, 1)
    weights = weights / weights.sum() * num_classes
    return {i: float(weights[i]) for i in range(num_classes)}

class_weights = None
if USE_CLASS_WEIGHTS:
    class_weights = compute_class_weights(train_ds, num_classes)
    print("Class weights:", class_weights)

# =========================
# MODEL – EfficientNetB0
# =========================
def build_model(num_classes):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling="avg"
    )

    base.trainable = True
    for layer in base.layers[:-FINE_TUNE_LAST_N_LAYERS]:
        layer.trainable = False

    preprocess = tf.keras.applications.efficientnet.preprocess_input

    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = preprocess(inputs)
    x = data_augmentation(x)
    x = base(x, training=False)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs, outputs)

model = build_model(num_classes)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================
# CALLBACKS
# =========================
BEST_MODEL_PATH = ARTIFACTS / "best_fish_model.keras"

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2
    )
]

# =========================
# TRAINING
# =========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=2
)

# =========================
# TEST EVALUATION
# =========================
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"Test Accuracy: {test_acc:.4f}")

# =========================
# CLASSIFICATION REPORT
# =========================
y_true, y_pred = [], []

for x_batch, y_batch in test_ds:
    preds = model.predict(x_batch, verbose=0)
    y_true.extend(y_batch.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# =========================
# SAVE & EXPORT FINAL MODEL
# =========================
best_model = tf.keras.models.load_model(BEST_MODEL_PATH)

final_model_path = ARTIFACTS / "final_fish_model.keras"
best_model.save(final_model_path)

export_path = ARTIFACTS / "final_fish_model"
best_model.export(export_path)

print("✅ Final model saved at:", final_model_path)
print("✅ SavedModel exported at:", export_path)
print("✅ Class indices saved")
