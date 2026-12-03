"""Train EcoSort: MobileNetV2 + new 6-class head.

Stage 1: the MobileNetV2 base is frozen, only the new head learns.
Stage 2: unfreeze the top part of the base and fine-tune with a small
         learning rate.

Only the train and validation sets are used here. The test set is touched
once, in evaluate.py.

Run 1 (first try):  python src/train.py --run run1 --stage2_epochs 10 --fine_tune_from 100 --fine_tune_lr 1e-5
Run 2 (final):      python src/train.py --run run2
"""

import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import CLASSES, IMG_SIZE, MODEL_DIR, RESULTS_DIR, SEED
from data import make_dataset

import argparse

p = argparse.ArgumentParser()
p.add_argument("--run", default="run2", help="name used for the saved files")
p.add_argument("--stage1_epochs", type=int, default=10)
p.add_argument("--stage2_epochs", type=int, default=15)
p.add_argument("--fine_tune_from", type=int, default=80,
               help="MobileNetV2 base has 154 layers; layers from here on are trained in stage 2")
p.add_argument("--fine_tune_lr", type=float, default=1e-4)
args = p.parse_args()

STAGE1_EPOCHS = args.stage1_epochs
STAGE2_EPOCHS = args.stage2_epochs
FINE_TUNE_FROM = args.fine_tune_from


def build_model():
    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
        layers.RandomContrast(0.2),
    ], name="augmentation")

    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = augment(inputs)  # only active during training
    x = keras.applications.mobilenet_v2.preprocess_input(x)  # 0-255 -> -1..1
    x = base(x, training=False)  # keep BatchNorm in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
    return keras.Model(inputs, outputs, name="ecosort"), base


def main():
    tf.keras.utils.set_random_seed(SEED)
    train_ds = make_dataset("train", shuffle=True)
    val_ds = make_dataset("val")

    model, base = build_model()

    # --- Stage 1: train only the head ---
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=STAGE1_EPOCHS)

    # --- Stage 2: fine-tune the top of the base ---
    base.trainable = True
    for layer in base.layers[:FINE_TUNE_FROM]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(args.fine_tune_lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    best = keras.callbacks.ModelCheckpoint(
        MODEL_DIR / f"ecosort_{args.run}.keras", monitor="val_accuracy", save_best_only=True)
    h2 = model.fit(train_ds, validation_data=val_ds,
                   epochs=STAGE1_EPOCHS + STAGE2_EPOCHS, initial_epoch=STAGE1_EPOCHS,
                   callbacks=[best])

    history = {k: h1.history[k] + h2.history[k] for k in h1.history}
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / f"training_history_{args.run}.json", "w") as fh:
        json.dump(history, fh, indent=1)
    print("Best val accuracy:", max(history["val_accuracy"]))


if __name__ == "__main__":
    MODEL_DIR.mkdir(exist_ok=True)
    main()
