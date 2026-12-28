import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import CLASS_NAMES, IMAGE_SIZES
from data import calculate_class_weights, create_dataset
from preview_augmentation import save_preview


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        pixels = np.zeros((12, 16, 3), dtype=np.uint8)
        pixels[:, :8] = (120, 70, 30)
        pixels[:, 8:] = (10, 160, 240)
        self.image = self.root / "árbol.webp"
        Image.fromarray(pixels).save(self.image, lossless=True)
        self.csv_path = self.root / "images.csv"
        with self.csv_path.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=("ruta", "especie"))
            writer.writeheader()
            for species in CLASS_NAMES:
                writer.writerow({"ruta": str(self.image), "especie": species})
            writer.writerow({"ruta": str(self.image), "especie": CLASS_NAMES[0]})

    def test_sizes_and_preprocessing_for_all_architectures(self):
        with Image.open(self.image) as image:
            pixels = np.asarray(image.convert("RGB"))
        preprocessors = {
            "MobileNetV2": tf.keras.applications.mobilenet_v2.preprocess_input,
            "InceptionV3": tf.keras.applications.inception_v3.preprocess_input,
            "ResNet50V2": tf.keras.applications.resnet_v2.preprocess_input,
            "ResNet101V2": tf.keras.applications.resnet_v2.preprocess_input,
            "ResNet152V2": tf.keras.applications.resnet_v2.preprocess_input,
            "InceptionResNetV2": tf.keras.applications.inception_resnet_v2.preprocess_input,
            "VGG16": tf.keras.applications.vgg16.preprocess_input,
        }
        for architecture, size in IMAGE_SIZES.items():
            with self.subTest(architecture=architecture):
                images, labels = next(iter(create_dataset(self.csv_path, architecture)))
                expected = preprocessors[architecture](tf.image.resize(pixels, size))
                self.assertEqual(tuple(images.shape), (11, *size, 3))
                np.testing.assert_allclose(images[0].numpy(), expected.numpy(), atol=1e-4)
                self.assertEqual(labels.numpy().tolist(), list(range(10)) + [0])

    def test_augmentation_is_only_applied_to_training(self):
        evaluation, _ = next(iter(create_dataset(self.csv_path, "MobileNetV2", training=False)))
        repeated, _ = next(iter(create_dataset(self.csv_path, "MobileNetV2", training=False)))
        training, _ = next(iter(create_dataset(self.csv_path, "MobileNetV2", training=True)))
        training_repeated, _ = next(iter(create_dataset(self.csv_path, "MobileNetV2", training=True)))
        np.testing.assert_array_equal(evaluation.numpy(), repeated.numpy())
        np.testing.assert_array_equal(training.numpy(), training_repeated.numpy())
        self.assertFalse(np.array_equal(evaluation[0].numpy(), training[0].numpy()))

    def test_balanced_class_weights(self):
        weights = calculate_class_weights(self.csv_path)
        self.assertAlmostEqual(weights[0], 11 / 20)
        self.assertAlmostEqual(weights[1], 11 / 10)
        self.assertEqual(len(weights), len(CLASS_NAMES))

    def test_missing_class_and_unknown_architecture_fail(self):
        with self.assertRaisesRegex(ValueError, "Arquitectura"):
            create_dataset(self.csv_path, "unknown")
        with self.csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=("ruta", "especie"))
            writer.writeheader()
            writer.writerow({"ruta": str(self.image), "especie": CLASS_NAMES[0]})
        with self.assertRaisesRegex(ValueError, "Faltan especies"):
            calculate_class_weights(self.csv_path)

    def test_preview_is_saved_without_overwriting(self):
        output = self.root / "preview.png"
        save_preview(self.csv_path, "MobileNetV2", output)
        with Image.open(output) as image:
            self.assertEqual(image.format, "PNG")
        with self.assertRaises(FileExistsError):
            save_preview(self.csv_path, "MobileNetV2", output)


if __name__ == "__main__":
    unittest.main()
