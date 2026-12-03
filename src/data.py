"""Loading images into tf.data pipelines."""

import csv

import tensorflow as tf

from config import BATCH_SIZE, CLASSES, DATA_DIR, IMG_SIZE, SEED, SPLIT_DIR


def read_split(name):
    with open(SPLIT_DIR / f"{name}.csv") as fh:
        rows = list(csv.DictReader(fh))
    paths = [str(DATA_DIR / r["path"]) for r in rows]
    labels = [CLASSES.index(r["label"]) for r in rows]
    return paths, labels


def load_image(path):
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img  # values 0-255, the model does its own preprocessing


def make_dataset(name, shuffle=False):
    paths, labels = read_split(name)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED)
    ds = ds.map(lambda p, y: (load_image(p), y), num_parallel_calls=tf.data.AUTOTUNE)
    # small dataset, keep decoded images in memory after the first epoch
    ds = ds.cache() if not shuffle else ds
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
