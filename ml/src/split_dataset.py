import csv
import hashlib
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from config import CLASS_NAMES, DATA_DIR, RANDOM_SEED


FIELDS = ("ruta", "especie", "origen", "group_id")
REAL_ORIGINS = {"real_db", "campo"}
OUTPUT_NAMES = ("train.csv", "val.csv", "test.csv", "train_real_only.csv")


def read_manifest(path: Path) -> list:
    with path.open(encoding="utf-8-sig", newline="") as manifest_file:
        reader = csv.DictReader(manifest_file)
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in FIELDS):
            raise ValueError("El manifiesto debe contener ruta, especie, origen y group_id.")
        rows = list(reader)

    if not rows:
        raise ValueError("El manifiesto está vacío.")
    for row in rows:
        if any(row.get(field) is None for field in FIELDS):
            raise ValueError("Hay una fila incompleta en el manifiesto.")
        if row["especie"] not in CLASS_NAMES:
            raise ValueError(f"Especie no reconocida: {row['especie']}")
        if row["origen"] not in REAL_ORIGINS | {"sintetica"}:
            raise ValueError(f"Origen no reconocido: {row['origen']}")
        row["group_id"] = row["group_id"].strip()
        if row["origen"] in REAL_ORIGINS and not row["group_id"]:
            raise ValueError(
                "Faltan group_id de imágenes reales. Complétalos antes de dividir; "
                "no se puede garantizar la separación de individuos u observaciones."
            )
    return rows


def check_duplicates(rows: list) -> None:
    hashes = {}
    for row in rows:
        path = Path(row["ruta"])
        if not path.is_absolute():
            raise ValueError(f"La ruta de la imagen no es absoluta: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                digest.update(chunk)
        key = digest.digest()
        if key in hashes:
            raise ValueError(
                f"Hay imágenes idénticas sin resolver:\n  {hashes[key]}\n  {path}\n"
                "Revísalas y elimina del manifiesto las filas duplicadas; no borres las imágenes originales."
            )
        hashes[key] = path


def validate_splits(train: list, val: list, test: list) -> None:
    for name, rows in (("train", train), ("val", val), ("test", test)):
        for row in rows:
            if name != "train" and row["origen"] == "sintetica":
                raise ValueError(f"Hay una imagen sintética en {name}: {row['ruta']}")
            if row["origen"] in REAL_ORIGINS and not row["group_id"].strip():
                raise ValueError(f"Falta group_id de una imagen real en {name}: {row['ruta']}")

    group_sets = [
        {row["group_id"].strip() for row in rows if row["group_id"].strip()}
        for rows in (train, val, test)
    ]
    for left, right in combinations(range(3), 2):
        overlap = group_sets[left] & group_sets[right]
        if overlap:
            names = ("train", "val", "test")
            raise ValueError(
                f"Hay group_id compartidos entre {names[left]} y {names[right]}: "
                + ", ".join(sorted(overlap))
            )


def split_real_images(real: list, synthetic: list) -> tuple:
    labels = [row["especie"] for row in real]
    groups = [row["group_id"] for row in real]
    groups_by_species = {
        species: {row["group_id"] for row in real if row["especie"] == species}
        for species in CLASS_NAMES
    }
    insufficient = [species for species, group_ids in groups_by_species.items() if len(group_ids) < 3]
    if insufficient:
        raise ValueError(
            "Cada especie necesita al menos tres grupos reales diferentes: " + ", ".join(insufficient)
        )

    # Se buscan dos particiones de tamaño parecido al 15 % entre varios pliegues estratificados.
    folds_count = min(7, min(len(group_ids) for group_ids in groups_by_species.values()))
    splitter = StratifiedGroupKFold(n_splits=folds_count, shuffle=True, random_state=RANDOM_SEED)
    folds = [
        list(indices)
        for _, indices in splitter.split(list(range(len(real))), labels, groups)
    ]
    totals = Counter(labels)
    synthetic_groups = {row["group_id"] for row in synthetic if row["group_id"]}
    best = None

    for val_index, test_index in combinations(range(folds_count), 2):
        val = [real[index] for index in folds[val_index]]
        test = [real[index] for index in folds[test_index]]
        train = [
            real[index]
            for fold_index, fold in enumerate(folds)
            if fold_index not in (val_index, test_index)
            for index in fold
        ]
        if synthetic_groups & {row["group_id"] for row in val + test}:
            continue
        counts = [Counter(row["especie"] for row in part) for part in (train, val, test)]
        if any(counts_for_part[species] == 0 for counts_for_part in counts for species in CLASS_NAMES):
            continue
        score = sum(
            (counts[index][species] / totals[species] - target) ** 2
            for index, target in enumerate((0.70, 0.15, 0.15))
            for species in CLASS_NAMES
        )
        if best is None or score < best[0]:
            best = (score, train, val, test)

    if best is None:
        raise ValueError(
            "No se encontró una división válida entre los pliegues probados. "
            "Revisa los grupos y la representación de cada especie."
        )
    return best[1], best[2], best[3]


def create_splits(manifest_path: Path, output_dir: Path) -> None:
    output_paths = [output_dir / name for name in OUTPUT_NAMES]
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError("No se sobrescribirán archivos existentes: " + ", ".join(map(str, existing)))

    rows = read_manifest(manifest_path)
    check_duplicates(rows)
    real = [row for row in rows if row["origen"] in REAL_ORIGINS]
    synthetic = [row for row in rows if row["origen"] == "sintetica"]
    train_real, val, test = split_real_images(real, synthetic)
    train = train_real + synthetic
    validate_splits(train, val, test)

    for path, part in zip(output_paths, (train, val, test, train_real)):
        with path.open("x", encoding="utf-8-sig", newline="") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(part)

    print("Conteos por especie y conjunto (train incluye imágenes sintéticas):")
    print(f"{'Especie':28} {'train':>8} {'train E1':>9} {'val':>8} {'test':>8}")
    for species in CLASS_NAMES:
        values = [sum(row["especie"] == species for row in part) for part in (train, train_real, val, test)]
        print(f"{species:28} {values[0]:8} {values[1]:9} {values[2]:8} {values[3]:8}")

    print("\nPorcentajes por especie (solo imágenes reales):")
    print(f"{'Especie':28} {'train':>9} {'val':>9} {'test':>9}")
    for species in CLASS_NAMES:
        total = sum(row["especie"] == species for row in real)
        values = [sum(row["especie"] == species for row in part) for part in (train_real, val, test)]
        cells = [f"{value / total:.1%}" for value in values]
        print(f"{species:28} {cells[0]:>9} {cells[1]:>9} {cells[2]:>9}")
    print(f"\nImágenes sintéticas añadidas solo a train: {len(synthetic)}")
    if any(not row["group_id"] for row in synthetic):
        print("Aviso: algunas imágenes sintéticas no tienen group_id; su relación con otros grupos es desconocida.")
    print("Las proporciones son aproximadas y dependen de los grupos disponibles.")
    print("Archivos creados: " + ", ".join(str(path) for path in output_paths))


if __name__ == "__main__":
    try:
        create_splits(DATA_DIR / "manifest.csv", DATA_DIR)
    except (OSError, ValueError) as error:
        print(f"Error al dividir el conjunto: {error}", file=sys.stderr)
        sys.exit(1)
