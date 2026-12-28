import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from clean_manifest import choose_representative, clean_manifest
from config import CLASS_NAMES
from report_duplicates import find_duplicates, load_manifest, print_cross_species, write_report


class DuplicateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.manifest = root / "manifest.csv"
        self.output = root / "manifest_clean.csv"
        self.report = root / "duplicates.csv"
        first = root / "a_real.png"
        second = root / "b_synthetic.png"
        conflict_a = root / "c_conflict.png"
        conflict_b = root / "d_conflict.png"
        unique = root / "e_unique.png"
        Image.new("RGB", (4, 4), "red").save(first)
        second.write_bytes(first.read_bytes())
        Image.new("RGB", (5, 5), "blue").save(conflict_a)
        conflict_b.write_bytes(conflict_a.read_bytes())
        Image.new("RGB", (6, 6), "green").save(unique)
        self.rows = [
            {"ruta": str(first), "especie": CLASS_NAMES[0], "origen": "campo", "group_id": ""},
            {"ruta": str(second), "especie": CLASS_NAMES[0], "origen": "sintetica", "group_id": ""},
            {"ruta": str(conflict_a), "especie": CLASS_NAMES[1], "origen": "real_db", "group_id": ""},
            {"ruta": str(conflict_b), "especie": CLASS_NAMES[2], "origen": "campo", "group_id": ""},
            {"ruta": str(unique), "especie": CLASS_NAMES[3], "origen": "real_db", "group_id": ""},
        ]
        with self.manifest.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("ruta", "especie", "origen", "group_id"))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_report_flags_cross_species_and_origins(self):
        _, rows = load_manifest(self.manifest)
        duplicates = find_duplicates(rows)
        self.assertEqual(len(duplicates), 2)
        write_report(duplicates, self.report)
        with self.report.open(encoding="utf-8-sig", newline="") as file:
            report_rows = list(csv.DictReader(file))
        self.assertEqual(len(report_rows), 4)
        by_path = {row["ruta"]: row for row in report_rows}
        self.assertEqual(by_path[self.rows[0]["ruta"]]["cruza_especies"], "no")
        self.assertEqual(by_path[self.rows[0]["ruta"]]["cruza_origenes"], "si")
        self.assertEqual(by_path[self.rows[2]["ruta"]]["cruza_especies"], "si")
        self.assertEqual(by_path[self.rows[2]["ruta"]]["cruza_origenes"], "si")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_cross_species(duplicates)
        self.assertIn(self.rows[2]["ruta"], output.getvalue())
        self.assertIn(self.rows[3]["especie"], output.getvalue())

    def test_dry_run_and_cleaning_preserve_originals(self):
        original_bytes = {row["ruta"]: Path(row["ruta"]).read_bytes() for row in self.rows}
        with contextlib.redirect_stdout(io.StringIO()):
            result = clean_manifest(self.manifest, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual([row["estado"] for row in result], [
            "incluida", "excluida", "excluida", "excluida", "incluida"
        ])
        self.assertEqual(result[1]["motivo"], "duplicado_misma_especie")
        self.assertEqual(result[2]["motivo"], "duplicado_entre_especies")
        self.assertEqual(result[3]["motivo"], "duplicado_entre_especies")
        with contextlib.redirect_stdout(io.StringIO()):
            clean_manifest(self.manifest, self.output, apply=True)
        with self.output.open(encoding="utf-8-sig", newline="") as file:
            self.assertEqual(list(csv.DictReader(file)), result)
        self.assertEqual(original_bytes, {path: Path(path).read_bytes() for path in original_bytes})

    def test_real_priority_then_resolution_then_path(self):
        root = self.manifest.parent
        small = root / "small.png"
        large = root / "large.png"
        synthetic = root / "synthetic.png"
        Image.new("RGB", (3, 3)).save(small)
        Image.new("RGB", (6, 6)).save(large)
        Image.new("RGB", (20, 20)).save(synthetic)
        candidates = [
            {"ruta": str(small), "origen": "real_db"},
            {"ruta": str(large), "origen": "campo"},
            {"ruta": str(synthetic), "origen": "sintetica"},
        ]
        self.assertEqual(choose_representative(candidates)["ruta"], str(large))
        equal = [
            {"ruta": self.rows[1]["ruta"], "origen": "real_db"},
            {"ruta": self.rows[0]["ruta"], "origen": "campo"},
        ]
        self.assertEqual(choose_representative(equal)["ruta"], self.rows[0]["ruta"])

    def test_refuses_to_overwrite_clean_manifest(self):
        self.output.write_text("original", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            clean_manifest(self.manifest, self.output, apply=True)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "original")


if __name__ == "__main__":
    unittest.main()
