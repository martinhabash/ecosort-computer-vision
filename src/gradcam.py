"""Grad-CAM: shows which part of the photo pushed the model toward its answer.

The model's last convolution layer makes a 7x7 grid of features. We weigh each
feature map by how much it changes the score of the chosen class, add them up,
and stretch the 7x7 map back over the photo.
"""

import numpy as np
import tensorflow as tf
from PIL import Image

from predict import prepare


def heatmap(model, image, class_index=None):
    """Returns a 224x224 array with values from 0 to 1."""
    x = tf.convert_to_tensor(prepare(image))
    x = model.get_layer("augmentation")(x, training=False)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)  # same scaling as training: 0-255 -> -1..1
    base = model.get_layer("mobilenetv2_1.00_224")
    gap = model.get_layer("global_average_pooling2d")
    drop = model.get_layer("dropout")
    dense = model.get_layer("dense")

    with tf.GradientTape() as tape:
        maps = base(x, training=False)  # (1, 7, 7, 1280)
        tape.watch(maps)
        scores = dense(drop(gap(maps), training=False))
        if class_index is None:
            class_index = int(tf.argmax(scores[0]))
        target = scores[:, class_index]
    grads = tape.gradient(target, maps)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * maps, axis=-1))[0].numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam = np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((224, 224), Image.BICUBIC)) / 255.0
    return cam


def overlay(image, cam, strength=0.55):
    """Blend a blue-to-red heat map over the photo (square, 224 px)."""
    from matplotlib import colormaps
    from PIL import ImageOps

    base = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
    colors = (colormaps["jet"](cam)[..., :3] * 255).astype("uint8")
    blend = (np.asarray(base) * (1 - strength * cam[..., None]) + colors * (strength * cam[..., None]))
    return Image.fromarray(blend.astype("uint8")).resize((448, 448), Image.BICUBIC)
