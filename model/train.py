from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Tuple

import tensorflow as tf
from tensorflow.keras import Model, layers, optimizers
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ===============================
# LOGGING
# ===============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ===============================
# CONFIG
# ===============================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

IMG_HEIGHT = 224
IMG_WIDTH = 224
BATCH_SIZE = 32
RANDOM_SEED = 42
VALIDATION_SPLIT = 0.2

# Phase 1 – train head only (base frozen)
EPOCHS_HEAD = 15
LR_HEAD = 1e-3

# Phase 2 – fine-tune top layers of base model
EPOCHS_FINETUNE = 10
LR_FINETUNE = 1e-5
FINETUNE_FROM_LAYER = -30          # unfreeze last 30 layers of MobileNetV2

MODEL_PATH = MODEL_DIR / "crop_model.keras"
CLASS_INDICES_PATH = MODEL_DIR / "class_indices.json"
LOGS_DIR = MODEL_DIR / "logs"


# ===============================
# DATA GENERATORS
# ===============================

def build_data_generators(
    dataset_dir: Path,
) -> Tuple[
    tf.keras.preprocessing.image.DirectoryIterator,
    tf.keras.preprocessing.image.DirectoryIterator,
]:
    """Return (train_generator, val_generator) from *dataset_dir*.

    Augmentation is applied only to training images.
    Both generators rescale pixel values to [-1, 1] to match
    ``mobilenet_v2.preprocess_input`` semantics (scale=1/127.5, offset=-1).

    Directory-level augmentation complements (does not duplicate) in-graph
    ``RandomFlip`` / ``RandomRotation`` in ``build_model``.
    """
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Dataset directory not found at {dataset_dir}. "
            "Expected structure: dataset/<class_name>/<images>."
        )

    # MobileNetV2 expects pixels in [-1, 1].
    # We apply the scaling here so both branches are identical and
    # the model does NOT need an internal preprocess layer.
    preprocess_kwargs = dict(
        rescale=1.0 / 127.5,
        preprocessing_function=lambda x: x - 1.0,  # finalises [-1, 1] range
    )

    train_datagen = ImageDataGenerator(
        **preprocess_kwargs,
        validation_split=VALIDATION_SPLIT,
        rotation_range=25,
        width_shift_range=0.2,
        height_shift_range=0.2,
        zoom_range=0.2,
        shear_range=0.15,
        fill_mode="nearest",
    )

    # Validation: ONLY rescaling, no augmentation.
    val_datagen = ImageDataGenerator(
        **preprocess_kwargs,
        validation_split=VALIDATION_SPLIT,
    )

    common = dict(
        directory=dataset_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        seed=RANDOM_SEED,
    )

    train_generator = train_datagen.flow_from_directory(
        **common, subset="training", shuffle=True
    )
    val_generator = val_datagen.flow_from_directory(
        **common, subset="validation", shuffle=False
    )

    log.info(
        "Dataset loaded — %d training samples, %d validation samples, %d classes.",
        train_generator.samples,
        val_generator.samples,
        train_generator.num_classes,
    )
    return train_generator, val_generator


# ===============================
# MODEL (TRANSFER LEARNING)
# ===============================

def build_model(num_classes: int) -> tuple[Model, Model]:
    """Build a MobileNetV2-based classifier with a custom head.

    The base model is frozen for Phase 1; call ``unfreeze_top_layers``
    before Phase 2 fine-tuning.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False   # Phase 1: freeze entire base

    inputs = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3), name="image_input")

    # Data augmentation baked into the graph (applied at train time only).
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.07)(x)

    x = base_model(x, training=False)   # BN layers stay in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR_HEAD),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    log.info("Model built — %d trainable params.", model.count_params())
    return model, base_model


def unfreeze_top_layers(model: Model, base_model: Model, from_layer: int) -> None:
    """Unfreeze the last *abs(from_layer)* layers of *base_model* for fine-tuning."""
    base_model.trainable = True
    for layer in base_model.layers[:from_layer]:
        layer.trainable = False

    n_trainable = sum(1 for l in base_model.layers if l.trainable)
    log.info("Fine-tuning: %d/%d base layers unfrozen.", n_trainable, len(base_model.layers))

    # Re-compile with a lower learning rate
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR_FINETUNE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )


# ===============================
# CALLBACKS
# ===============================

def make_callbacks(phase: str) -> list:
    """Return a list of Keras callbacks appropriate for *phase* ('head' or 'finetune')."""
    phase_model_path = MODEL_DIR / f"crop_model_{phase}.keras"

    return [
        ModelCheckpoint(
            filepath=str(phase_model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-8,
            verbose=1,
        ),
        TensorBoard(
            log_dir=str(LOGS_DIR / phase),
            histogram_freq=1,
        ),
    ]


# ===============================
# TRAINING PIPELINE
# ===============================

def train() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    train_gen, val_gen = build_data_generators(DATASET_DIR)

    # ── Phase 1: train custom head only ──────────────────────────────────────
    log.info("=== Phase 1: Training head (base frozen) for up to %d epochs ===", EPOCHS_HEAD)
    model, base_model = build_model(num_classes=train_gen.num_classes)

    model.fit(
        train_gen,
        epochs=EPOCHS_HEAD,
        validation_data=val_gen,
        callbacks=make_callbacks("head"),
    )

    # ── Phase 2: fine-tune top layers ────────────────────────────────────────
    log.info(
        "=== Phase 2: Fine-tuning top %d base layers for up to %d epochs ===",
        abs(FINETUNE_FROM_LAYER),
        EPOCHS_FINETUNE,
    )
    unfreeze_top_layers(model, base_model, from_layer=FINETUNE_FROM_LAYER)

    model.fit(
        train_gen,
        epochs=EPOCHS_FINETUNE,
        validation_data=val_gen,
        callbacks=make_callbacks("finetune"),
    )

    # ── Persist final artefacts ───────────────────────────────────────────────
    model.save(MODEL_PATH)
    log.info("Final model saved → %s", MODEL_PATH)

    with CLASS_INDICES_PATH.open("w", encoding="utf-8") as f:
        json.dump(train_gen.class_indices, f, indent=2)
    log.info("Class indices saved → %s", CLASS_INDICES_PATH)


if __name__ == "__main__":
    train()
