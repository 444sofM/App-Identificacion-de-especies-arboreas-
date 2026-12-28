import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from config import CLASS_NAMES, IMAGE_SIZES, OUTPUTS_DIR, RANDOM_SEED
from data import architecture_settings, create_augmentation, load_resized_image, load_samples


def save_preview(csv_path, architecture, output_path):
    image_size, _ = architecture_settings(architecture)
    paths, labels = load_samples(csv_path)
    samples = tf.data.Dataset.from_tensor_slices((paths, labels))
    samples = samples.shuffle(len(paths), seed=RANDOM_SEED, reshuffle_each_iteration=False).repeat().take(16)
    augmentation = create_augmentation()
    figure, axes = plt.subplots(4, 4, figsize=(12, 12))

    try:
        for axis, (path, label) in zip(axes.flat, samples):
            image = load_resized_image(path, image_size)
            image = augmentation(image, training=True)
            image = tf.cast(tf.clip_by_value(image, 0, 255), tf.uint8)
            axis.imshow(image.numpy())
            axis.set_title(CLASS_NAMES[int(label.numpy())], fontsize=8)
            axis.axis("off")
        figure.tight_layout()
        # La vista previa se guarda antes del preprocess_input para conservar los colores visibles.
        with Path(output_path).open("xb") as output_file:
            figure.savefig(output_file, format="png")
    finally:
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Guardar 16 imágenes aumentadas del CSV de entrenamiento.")
    parser.add_argument("--csv", required=True, help="Ruta del CSV de entrenamiento.")
    parser.add_argument("--architecture", required=True, choices=IMAGE_SIZES, help="Arquitectura del modelo.")
    args = parser.parse_args()
    output = OUTPUTS_DIR / "augmented_grid.png"
    save_preview(args.csv, args.architecture, output)
    print(f"Cuadrícula guardada en: {output}")
