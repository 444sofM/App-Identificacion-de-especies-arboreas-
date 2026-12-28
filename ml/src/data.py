import csv
import os
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from config import BATCH_SIZE, CLASS_NAMES, IMAGE_SIZES, RANDOM_SEED


PREPROCESSORS = {
    "MobileNetV2": tf.keras.applications.mobilenet_v2.preprocess_input,
    "InceptionV3": tf.keras.applications.inception_v3.preprocess_input,
    "ResNet50V2": tf.keras.applications.resnet_v2.preprocess_input,
    "ResNet101V2": tf.keras.applications.resnet_v2.preprocess_input,
    "ResNet152V2": tf.keras.applications.resnet_v2.preprocess_input,
    "InceptionResNetV2": tf.keras.applications.inception_resnet_v2.preprocess_input,
    "VGG16": tf.keras.applications.vgg16.preprocess_input,
}


def load_samples(csv_path):
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not {"ruta", "especie"}.issubset(reader.fieldnames):
            raise ValueError("El CSV debe contener las columnas ruta y especie.")
        paths = []
        labels = []
        for row in reader:
            path = row.get("ruta")
            species = row.get("especie")
            if not path or not path.strip():
                raise ValueError("Hay una imagen sin ruta en el CSV.")
            if species not in CLASS_NAMES:
                raise ValueError(f"Especie no reconocida: {species}")
            paths.append(path)
            labels.append(CLASS_NAMES.index(species))

    if not paths:
        raise ValueError("El CSV no contiene imágenes.")
    return paths, labels


def architecture_settings(architecture):
    if architecture not in IMAGE_SIZES or architecture not in PREPROCESSORS:
        raise ValueError(f"Arquitectura no reconocida: {architecture}")
    return IMAGE_SIZES[architecture], PREPROCESSORS[architecture]


def _read_image(path):
    # Pillow también permite leer las imágenes WebP presentes en el conjunto.
    if isinstance(path, np.ndarray):
        path = path.item()
    with Image.open(os.fsdecode(path)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def load_resized_image(path, image_size):
    image = tf.numpy_function(_read_image, [path], tf.uint8)
    image.set_shape((None, None, 3))
    return tf.image.resize(image, image_size)


def create_augmentation():
    # Los factores corresponden a ±10 grados, brillo ±10 % y zoom ±10 %.
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=RANDOM_SEED),
        tf.keras.layers.RandomRotation(10 / 360, seed=RANDOM_SEED + 1),
        tf.keras.layers.RandomBrightness(0.1, value_range=(0, 255), seed=RANDOM_SEED + 2),
        tf.keras.layers.RandomZoom(0.1, seed=RANDOM_SEED + 3),
    ])


def create_dataset(csv_path, architecture, training=False):
    """Crea lotes de imágenes preprocesadas y etiquetas enteras de 0 a 9."""
    image_size, preprocess_input = architecture_settings(architecture)
    paths, labels = load_samples(csv_path)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(len(paths), seed=RANDOM_SEED, reshuffle_each_iteration=True)

    def load(path, label):
        return load_resized_image(path, image_size), label

    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    if training:
        augmentation = create_augmentation()
        dataset = dataset.map(
            lambda image, label: (augmentation(image, training=True), label),
            num_parallel_calls=1,
            deterministic=True,
        )
    dataset = dataset.map(
        lambda image, label: (preprocess_input(image), label),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    return dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def calculate_class_weights(csv_path):
    """Calcula pesos equilibrados usando únicamente el CSV proporcionado."""
    _, labels = load_samples(csv_path)
    counts = Counter(labels)
    missing = [CLASS_NAMES[index] for index in range(len(CLASS_NAMES)) if index not in counts]
    if missing:
        raise ValueError("Faltan especies en el CSV de entrenamiento: " + ", ".join(missing))
    total = len(labels)
    return {
        index: total / (len(CLASS_NAMES) * counts[index])
        for index in range(len(CLASS_NAMES))
    }
