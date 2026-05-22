"""
Entrenamiento del modelo de clasificación de frutas y verduras v2
- Frutas: nombre + estado (verde, maduro, dañado)
- Verduras: nombre + estado (fresco, dañado)
TensorFlow 2.x con Transfer Learning (MobileNetV2)
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from pathlib import Path
import matplotlib.pyplot as plt

# ── Configuración ─────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR  = BASE_DIR / "models"
LOGS_DIR    = BASE_DIR / "logs"
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

IMG_SIZE       = (224, 224)
BATCH_SIZE     = 32
EPOCHS_FROZEN  = 10
EPOCHS_FINE    = 20
LEARNING_RATE  = 1e-3
FINE_TUNE_LR   = 1e-5

# ── Clases ────────────────────────────────────────────────────
FRUIT_CLASSES = [
    "apple_green",      "apple_ripe",      "apple_damaged",
    "banana_green",     "banana_ripe",     "banana_damaged",
    "orange_green",     "orange_ripe",     "orange_damaged",
    "strawberry_green", "strawberry_ripe", "strawberry_damaged",
    "mango_green",      "mango_ripe",      "mango_damaged",
    "grape_green",      "grape_ripe",      "grape_damaged",
    "pear_green",       "pear_ripe",       "pear_damaged",
    "pineapple_green",  "pineapple_ripe",  "pineapple_damaged",
]

VEGGIE_CLASSES = [
    "carrot_fresh",   "carrot_damaged",
    "broccoli_fresh", "broccoli_damaged",
    "tomato_fresh",   "tomato_damaged",
    "potato_fresh",   "potato_damaged",
    "onion_fresh",    "onion_damaged",
    "lettuce_fresh",  "lettuce_damaged",
    "pepper_fresh",   "pepper_damaged",
    "cucumber_fresh", "cucumber_damaged",
]

ALL_CLASSES = FRUIT_CLASSES + VEGGIE_CLASSES


def build_flat_dataset():
    images, labels = [], []

    # ── Frutas ────────────────────────────────────────────────
    fruits_dir = DATASET_DIR / "fruits"
    if fruits_dir.exists():
        for fruit_dir in fruits_dir.iterdir():
            if not fruit_dir.is_dir():
                continue
            for state in ["green", "ripe", "damaged"]:
                state_dir = fruit_dir / state
                if not state_dir.exists():
                    continue
                cls = f"{fruit_dir.name}_{state}"
                if cls not in ALL_CLASSES:
                    continue
                for img in state_dir.glob("*.[jJpP][pPnN][gGwW]*"):
                    images.append(str(img))
                    labels.append(ALL_CLASSES.index(cls))

    # ── Verduras ──────────────────────────────────────────────
    veggies_dir = DATASET_DIR / "vegetables"
    if veggies_dir.exists():
        for veggie_dir in veggies_dir.iterdir():
            if not veggie_dir.is_dir():
                continue
            for state in ["fresh", "damaged"]:
                state_dir = veggie_dir / state
                if not state_dir.exists():
                    continue
                cls = f"{veggie_dir.name}_{state}"
                if cls not in ALL_CLASSES:
                    continue
                for img in state_dir.glob("*.[jJpP][pPnN][gGwW]*"):
                    images.append(str(img))
                    labels.append(ALL_CLASSES.index(cls))

    return np.array(images), np.array(labels)


def create_tf_dataset(images, labels, augment=False):
    def load_image(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    def augment_image(img, label):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.random_saturation(img, 0.8, 1.2)
        img = tf.image.random_hue(img, 0.05)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(num_classes):
    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs), base_model


def train():
    print("=" * 65)
    print("  FreshScan v2 — Clasificador Frutas y Verduras (con estados)")
    print("=" * 65)

    images, labels = build_flat_dataset()
    total = len(images)

    if total == 0:
        print("\n❌ No se encontraron imágenes en el dataset.")
        print("   Consulta README.md para instrucciones de carga.")
        return

    print(f"\n✅ Total imágenes: {total}")
    unique, counts = np.unique(labels, return_counts=True)
    print("\n  FRUTAS:")
    for idx, cnt in zip(unique, counts):
        cls = ALL_CLASSES[idx]
        if cls in FRUIT_CLASSES:
            print(f"    {cls}: {cnt}")
    print("\n  VERDURAS:")
    for idx, cnt in zip(unique, counts):
        cls = ALL_CLASSES[idx]
        if cls in VEGGIE_CLASSES:
            print(f"    {cls}: {cnt}")

    # Split
    idx_perm = np.random.permutation(total)
    split    = int(total * 0.8)
    train_ds = create_tf_dataset(images[idx_perm[:split]], labels[idx_perm[:split]], augment=True)
    val_ds   = create_tf_dataset(images[idx_perm[split:]], labels[idx_perm[split:]])

    num_classes = len(ALL_CLASSES)
    model, base_model = build_model(num_classes)

    # Guardar metadatos
    metadata = {
        "classes":       ALL_CLASSES,
        "fruit_classes": FRUIT_CLASSES,
        "veggie_classes": VEGGIE_CLASSES,
        "img_size":      list(IMG_SIZE),
        "num_classes":   num_classes,
        "version":       "2.0"
    }
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    cb_list = [
        callbacks.ModelCheckpoint(
            str(MODELS_DIR / "best_model.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6, restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, verbose=1
        ),
        callbacks.TensorBoard(log_dir=str(LOGS_DIR))
    ]

    # ── Fase 1: base congelada ────────────────────────────────
    print(f"\n🔒 Fase 1: {EPOCHS_FROZEN} épocas (base congelada)")
    model.compile(
        optimizer=optimizers.Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    h1 = model.fit(train_ds, validation_data=val_ds,
                   epochs=EPOCHS_FROZEN, callbacks=cb_list)

    # ── Fase 2: fine-tuning ───────────────────────────────────
    print(f"\n🔓 Fase 2: {EPOCHS_FINE} épocas (fine-tuning)")
    base_model.trainable = True
    for layer in base_model.layers[:-50]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(FINE_TUNE_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=EPOCHS_FINE, callbacks=cb_list)

    model.save(str(MODELS_DIR / "classifier.keras"))
    print(f"\n✅ Modelo guardado en: {MODELS_DIR / 'classifier.keras'}")

    _plot(h1, h2)


def _plot(h1, h2):
    acc     = h1.history["accuracy"]     + h2.history["accuracy"]
    val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss    = h1.history["loss"]         + h2.history["loss"]
    val_loss= h1.history["val_loss"]     + h2.history["val_loss"]
    split   = len(h1.history["accuracy"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    for ax, train_v, val_v, title in [
        (ax1, acc, val_acc, "Accuracy"),
        (ax2, loss, val_loss, "Loss")
    ]:
        ax.plot(train_v, label="Train")
        ax.plot(val_v,   label="Validation")
        ax.axvline(split - 1, color="gray", linestyle="--", label="Fine-tune")
        ax.set_title(title); ax.legend(); ax.set_xlabel("Época")

    plt.tight_layout()
    out = BASE_DIR / "training_history.png"
    plt.savefig(str(out), dpi=150)
    plt.close()
    print(f"   Gráfica guardada en: {out}")


if __name__ == "__main__":
    train()
