import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

from config import CLASS_NAMES, DATA_DIR, OUTPUTS_DIR


MANIFEST_FIELDS = ("ruta", "especie", "origen", "group_id")
REPORT_FIELDS = ("hash", "ruta", "especie", "origen", "cruza_especies", "cruza_origenes")
ORIGINS = {"real_db", "campo", "sintetica"}


def load_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or any(field not in reader.fieldnames for field in MANIFEST_FIELDS):
            raise ValueError("El manifiesto debe contener ruta, especie, origen y group_id.")
        fields = reader.fieldnames
        rows = list(reader)
    if not rows:
        raise ValueError("El manifiesto no contiene imágenes.")
    for row in rows:
        if any(row.get(field) is None for field in MANIFEST_FIELDS):
            raise ValueError("El manifiesto contiene una fila incompleta.")
        if not row["ruta"] or not Path(row["ruta"]).is_absolute():
            raise ValueError(f"Ruta de imagen no válida: {row['ruta']}")
        if row["especie"] not in CLASS_NAMES:
            raise ValueError(f"Especie no reconocida: {row['especie']}")
        if row["origen"] not in ORIGINS:
            raise ValueError(f"Origen no reconocido: {row['origen']}")
    return fields, rows


def find_duplicates(rows):
    hashes = defaultdict(list)
    for row in rows:
        digest = hashlib.sha256()
        with Path(row["ruta"]).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[digest.hexdigest()].append(row)
    return {digest: group for digest, group in hashes.items() if len(group) > 1}


def write_report(duplicates, output_path):
    with Path(output_path).open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for digest, group in sorted(duplicates.items()):
            cross_species = len({row["especie"] for row in group}) > 1
            cross_origins = len({row["origen"] for row in group}) > 1
            for row in sorted(group, key=lambda item: item["ruta"].casefold()):
                writer.writerow({
                    "hash": digest,
                    "ruta": row["ruta"],
                    "especie": row["especie"],
                    "origen": row["origen"],
                    "cruza_especies": "si" if cross_species else "no",
                    "cruza_origenes": "si" if cross_origins else "no",
                })


def print_cross_species(duplicates):
    cross_species = [
        (digest, group) for digest, group in sorted(duplicates.items())
        if len({row["especie"] for row in group}) > 1
    ]
    print(f"Grupos de duplicados exactos: {len(duplicates)}")
    print(f"Grupos entre especies: {len(cross_species)}")
    print(f"Grupos entre orígenes: {sum(len({row['origen'] for row in group}) > 1 for group in duplicates.values())}")
    for digest, group in cross_species:
        print(f"\nGrupo entre especies, hash {digest}:")
        for row in group:
            print(f"  {row['especie']} | {row['origen']} | {row['ruta']}")


if __name__ == "__main__":
    try:
        _, rows = load_manifest(DATA_DIR / "manifest.csv")
        duplicates = find_duplicates(rows)
        output = OUTPUTS_DIR / "duplicates_report.csv"
        write_report(duplicates, output)
        print_cross_species(duplicates)
        print(f"\nReporte guardado en: {output}")
    except (OSError, ValueError) as error:
        print(f"Error al generar el reporte: {error}", file=sys.stderr)
        sys.exit(1)
