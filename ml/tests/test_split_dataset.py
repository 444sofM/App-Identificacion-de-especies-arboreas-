import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from config import CLASS_NAMES
from split_dataset import create_splits, validate_splits


def row(path, species, origin, group_id):
    return {"ruta": str(path), "especie": species, "origen": origin, "group_id": group_id}


class ValidateSplitsTests(unittest.TestCase):
    def setUp(self):
        self.train = [row("train.jpg", CLASS_NAMES[0], "real_db", "train-group")]
        self.val = [row("val.jpg", CLASS_NAMES[0], "campo", "val-group")]
        self.test = [row("test.jpg", CLASS_NAMES[0], "real_db", "test-group")]

    def test_accepts_disjoint_groups_and_synthetic_training(self):
        self.train.append(row("synthetic.png", CLASS_NAMES[0], "sintetica", ""))
        validate_splits(self.train, self.val, self.test)

    def test_rejects_synthetic_validation_and_test(self):
        for part in (self.val, self.test):
            with self.subTest(part=part):
                part.append(row("synthetic.png", CLASS_NAMES[0], "sintetica", ""))
                with self.assertRaisesRegex(ValueError, "sintética"):
                    validate_splits(self.train, self.val, self.test)
                part.pop()

    def test_rejects_group_overlap_between_any_two_splits(self):
        parts = (self.train, self.val, self.test)
        for left, right in ((0, 1), (0, 2), (1, 2)):
            with self.subTest(left=left, right=right):
                original = parts[right][0]["group_id"]
                parts[right][0]["group_id"] = parts[left][0]["group_id"]
                with self.assertRaisesRegex(ValueError, "group_id compartidos"):
                    validate_splits(*parts)
                parts[right][0]["group_id"] = original

    def test_rejects_missing_real_group(self):
        self.val[0]["group_id"] = " "
        with self.assertRaisesRegex(ValueError, "Falta group_id"):
            validate_splits(self.train, self.val, self.test)


class CreateSplitsTests(unittest.TestCase):
    def test_creates_reproducible_grouped_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for species_index, species in enumerate(CLASS_NAMES):
                for group_index in range(7):
                    for image_index in range(2):
                        path = root / f"{species_index}-{group_index}-{image_index}.jpg"
                        path.write_bytes(path.name.encode())
                        rows.append(row(path, species, "real_db", f"{species_index}-{group_index}"))
            synthetic_path = root / "synthetic.png"
            synthetic_path.write_bytes(b"synthetic")
            rows.append(row(synthetic_path, CLASS_NAMES[0], "sintetica", ""))
            manifest = root / "manifest.csv"
            with manifest.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=("ruta", "especie", "origen", "group_id"))
                writer.writeheader()
                writer.writerows(rows)

            first = root / "first"
            second = root / "second"
            first.mkdir()
            second.mkdir()
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                create_splits(manifest, first)
                create_splits(manifest, second)
            outputs = {}
            for name in ("train.csv", "val.csv", "test.csv", "train_real_only.csv"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
                with (first / name).open(encoding="utf-8-sig", newline="") as f:
                    outputs[name] = list(csv.DictReader(f))
            validate_splits(outputs["train.csv"], outputs["val.csv"], outputs["test.csv"])
            self.assertEqual(
                outputs["train_real_only.csv"],
                [item for item in outputs["train.csv"] if item["origen"] != "sintetica"],
            )
            self.assertEqual(sum(len(outputs[name]) for name in ("train.csv", "val.csv", "test.csv")), len(rows))
            for name in ("train.csv", "val.csv", "test.csv"):
                self.assertEqual({item["especie"] for item in outputs[name]}, set(CLASS_NAMES))
            line = next(line for line in report.getvalue().splitlines() if line.startswith(CLASS_NAMES[0]))
            expected_counts = [
                sum(item["especie"] == CLASS_NAMES[0] for item in outputs[name])
                for name in ("train.csv", "train_real_only.csv", "val.csv", "test.csv")
            ]
            self.assertEqual([int(value) for value in line[28:].split()], expected_counts)

    def test_rejects_missing_groups_without_writing_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.csv"
            with manifest.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=("ruta", "especie", "origen", "group_id"))
                writer.writeheader()
                writer.writerow(row(root / "image.jpg", CLASS_NAMES[0], "real_db", ""))
            with self.assertRaisesRegex(ValueError, "Faltan group_id"):
                create_splits(manifest, root)
            self.assertEqual(sorted(path.name for path in root.iterdir()), ["manifest.csv"])

    def test_rejects_exact_duplicates_without_writing_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "first.jpg"
            second = root / "second.jpg"
            first.write_bytes(b"identical")
            second.write_bytes(b"identical")
            manifest = root / "manifest.csv"
            with manifest.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=("ruta", "especie", "origen", "group_id"))
                writer.writeheader()
                writer.writerows([
                    row(first, CLASS_NAMES[0], "real_db", "one"),
                    row(second, CLASS_NAMES[0], "real_db", "two"),
                ])
            with self.assertRaisesRegex(ValueError, "idénticas"):
                create_splits(manifest, root)
            self.assertFalse((root / "train.csv").exists())


if __name__ == "__main__":
    unittest.main()
