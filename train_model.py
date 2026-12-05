"""
Two-stage transfer learning for medical image classification.
"""

import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import (
    MobileNetV3Small, EfficientNetB0, ResNet50, DenseNet121
)
from tensorflow.keras.layers import (
    Dense, GlobalAveragePooling2D, Dropout, BatchNormalization, Input
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2
from sklearn.utils.class_weight import compute_class_weight

from config import (
    DATA_DIR, MODELS_DIR, LOGS_DIR, DATASETS, IMG_SIZE, BATCH_SIZE,
    EPOCHS_STAGE1, EPOCHS_STAGE2, LEARNING_RATE_STAGE1, LEARNING_RATE_STAGE2,
    FINE_TUNE_LAYERS, BACKBONES, SEED
)
from preprocessing import get_preprocessing


def get_backbone(name: str, input_shape):
    name = name.lower()
    if name == "mobilenetv3small":
        return MobileNetV3Small(weights="imagenet", include_top=False,
                                input_shape=input_shape, minimalistic=False)
    if name == "efficientnetb0":
        return EfficientNetB0(weights="imagenet", include_top=False,
                              input_shape=input_shape)
    if name == "resnet50":
        return ResNet50(weights="imagenet", include_top=False,
                        input_shape=input_shape)
    if name == "densenet121":
        return DenseNet121(weights="imagenet", include_top=False,
                           input_shape=input_shape)
    raise ValueError(f"Unknown backbone: {name}")


def build_model(backbone_name: str, num_classes: int, trainable_base: bool = False):
    input_shape = (IMG_SIZE, IMG_SIZE, 3)
    base = get_backbone(backbone_name, input_shape)
    base.trainable = trainable_base

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation="relu", kernel_regularizer=l2(1e-4))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=base.input, outputs=outputs)
    return model, base


def get_generators(dataset_key: str, backbone_name: str):
    classes = DATASETS[dataset_key]["classes"]
    data_root = DATA_DIR / dataset_key

    # Backbone-specific preprocessing (None = model expects raw 0-255 pixels).
    # NOTE: no rescale=1./255 here, it would break the pretrained features.
    preprocess_fn = get_preprocessing(backbone_name)

    # Mild medical-friendly augmentation
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        brightness_range=[0.85, 1.15],
        fill_mode="nearest"
    )
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)

    train_gen = train_datagen.flow_from_directory(
        data_root / "train",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=classes,
        shuffle=True,
        seed=SEED
    )
    val_gen = val_datagen.flow_from_directory(
        data_root / "val",
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=classes,
        shuffle=False
    )
    return train_gen, val_gen


def compute_weights(train_gen):
    labels = train_gen.classes
    class_weights = compute_class_weight(
        "balanced", classes=np.unique(labels), y=labels
    )
    return {int(i): float(w) for i, w in enumerate(class_weights)}


def make_callbacks(checkpoint):
    """Fresh early-stopping / LR callbacks per stage, shared checkpoint."""
    return [
        checkpoint,
        EarlyStopping(monitor="val_accuracy", patience=4,
                      restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["xray", "derma"], required=True)
    parser.add_argument("--backbone", default="MobileNetV3Small",
                        choices=BACKBONES)
    args = parser.parse_args()

    dataset_key = args.dataset
    backbone = args.backbone
    classes = DATASETS[dataset_key]["classes"]
    num_classes = len(classes)

    print(f"Dataset : {DATASETS[dataset_key]['name']}")
    print(f"Backbone: {backbone}")
    print(f"Classes : {classes}")

    train_gen, val_gen = get_generators(dataset_key, backbone)
    class_weight = compute_weights(train_gen)
    print("Class weights:", class_weight)

    model_path = MODELS_DIR / f"{dataset_key}_{backbone}.keras"
    checkpoint = ModelCheckpoint(str(model_path), monitor="val_accuracy",
                                 save_best_only=True, verbose=1)

    # ---------- Stage 1 ----------
    print("\n===== STAGE 1: Frozen base =====")
    model, base = build_model(backbone, num_classes, trainable_base=False)
    model.compile(
        optimizer=Adam(LEARNING_RATE_STAGE1),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_gen,
        epochs=EPOCHS_STAGE1,
        validation_data=val_gen,
        class_weight=class_weight,
        callbacks=make_callbacks(checkpoint)
    )

    # ---------- Stage 2 ----------
    print("\n===== STAGE 2: Fine-tuning =====")
    base.trainable = True
    for layer in base.layers[:-FINE_TUNE_LAYERS]:
        layer.trainable = False
    # Keep BatchNorm layers frozen: stabilises fine-tuning on small datasets
    for layer in base.layers:
        if isinstance(layer, BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=Adam(LEARNING_RATE_STAGE2),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_gen,
        epochs=EPOCHS_STAGE2,
        validation_data=val_gen,
        class_weight=class_weight,
        callbacks=make_callbacks(checkpoint)
    )

    print(f"\nBest model saved → {model_path}")


if __name__ == "__main__":
    main()